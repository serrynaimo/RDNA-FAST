// ROCmFPX [TAG_FEW_BF16] BF16 weights times up to 32 columns of f32 activations, each weight read once.
//
// A CUDA block has 16 rows and all columns (one or two groups of 16), its 8 warps take turns at 64 values of K, a cache line of
// each row. The bf16 WMMA takes the weights as they are. An activation is split in its upper 16 bits, a bf16 value, and the bf16
// rounding of the rest, two products: 16 bits of each activation count instead of 8.
//
// The two halves of a warp read 32 of the 64 values each and swap them, as in few-nvfp4.cu: on RDNA3 a WMMA wants the same 16
// values in both halves, on RDNA4 (WF16_GFX12) 8 different ones, there is nothing to swap there.
//
// The idea of the 8 warps per 16 rows and of the split is from Citri's drafter kernel (kazuho/citri-museglimmer15-rx7900xtx, MIT).

#include "few-bf16.cuh"
#include "wmma-f16.cuh"

#include <cstdlib>

#if defined(GGML_USE_HIP)
typedef uint32_t fb_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t fb_u32x8 __attribute__((ext_vector_type(8)));
#endif // defined(GGML_USE_HIP)

static constexpr int FB_NCOLS  = 16; // src1 columns and
static constexpr int FB_NROWS  = 16; // src0 rows of a WMMA
static constexpr int FB_NWARPS = 8;  // they split K in steps of
static constexpr int FB_NK     = 64; // values

#if defined(WF16_AVAILABLE)
// the 16 activations at p: the upper halves of the bits, and what they leave out rounded to bf16
static __device__ __forceinline__ void fb_split16(const float4 * p, fb_u32x8 & hi, fb_u32x8 & lo) {
    const auto rest = [](const float v) {
        return __float_as_uint(v - __uint_as_float(__float_as_uint(v) & 0xFFFF0000u)) + 0x8000u;
    };
    const auto pack = [](const uint32_t a, const uint32_t b) { return __builtin_amdgcn_perm(b, a, 0x07060302u); };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = p[i];
        hi[2*i + 0] = pack(__float_as_uint(v.x), __float_as_uint(v.y));
        hi[2*i + 1] = pack(__float_as_uint(v.z), __float_as_uint(v.w));
        lo[2*i + 0] = pack(rest(v.x), rest(v.y));
        lo[2*i + 1] = pack(rest(v.z), rest(v.w));
    }
}

#if !defined(WF16_GFX12)
// the value of the same lane in the other half of the wave
static __device__ __forceinline__ fb_u32x8 fb_swap_halves(const fb_u32x8 v) {
    fb_u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xFEDCBA98u, true, false);
    }
    return r;
}
#endif // !defined(WF16_GFX12)
#endif // defined(WF16_AVAILABLE)

// blockIdx.x: the 16 rows
template <int ncg>
__launch_bounds__(FB_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_few_bf16(const char * x, const char * y, char * dst, const int nsteps, const int nrows_x, const int ncols,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst) {
#if defined(WF16_AVAILABLE)
    extern __shared__ float buf_sum_few_bf16[];

    const int lane = threadIdx.x;
    const int l    = lane % 16;
    const int h    = lane / 16;
    const int row  = blockIdx.x*FB_NROWS + l;

    // the lanes past the last row or column read that one again, their results are not written
    const fb_u32x4 * xr = (const fb_u32x4 *) (x + int64_t(min(row, nrows_x - 1))*stride_row_x) + 4*h;
    const float4   * yc[ncg];
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        yc[c] = (const float4 *) (y + int64_t(min(c*FB_NCOLS + l, ncols - 1))*stride_col_y) + 8*h;
    }

    wf16_sums acc[ncg] = {};

    struct fb_weights {
        fb_u32x4 v[4];
    };
    const auto load_x = [&](const int k) {
        const fb_u32x4 * p = xr + k*(FB_NK*2/16);
        return fb_weights{{p[0], p[1], p[2], p[3]}};
    };

    fb_weights next = load_x(min(threadIdx.y, nsteps - 1));
    for (int k = threadIdx.y; k < nsteps; k += FB_NWARPS) {
        const fb_weights w = next;
        if (k + FB_NWARPS < nsteps) {
            next = load_x(k + FB_NWARPS); // under way while the current ones are used
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const fb_u32x8 b = __builtin_shufflevector(w.v[2*g], w.v[2*g + 1], 0, 1, 2, 3, 4, 5, 6, 7);
#if !defined(WF16_GFX12)
            const fb_u32x8 b_other = fb_swap_halves(b);
#endif // !defined(WF16_GFX12)
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                fb_u32x8 hi, lo;
                fb_split16(yc[c] + k*(FB_NK*4/16) + 4*g, hi, lo);
#if defined(WF16_GFX12)
                const fb_u32x4 b0 = __builtin_shufflevector(b, b, 0, 1, 2, 3);
                const fb_u32x4 b1 = __builtin_shufflevector(b, b, 4, 5, 6, 7);
                acc[c] = wf16_mma_bf16(__builtin_shufflevector(hi, hi, 0, 1, 2, 3), b0, acc[c]);
                acc[c] = wf16_mma_bf16(__builtin_shufflevector(lo, lo, 0, 1, 2, 3), b0, acc[c]);
                acc[c] = wf16_mma_bf16(__builtin_shufflevector(hi, hi, 4, 5, 6, 7), b1, acc[c]);
                acc[c] = wf16_mma_bf16(__builtin_shufflevector(lo, lo, 4, 5, 6, 7), b1, acc[c]);
#else
                acc[c] = wf16_mma_bf16(hi,                 b,       acc[c]);
                acc[c] = wf16_mma_bf16(lo,                 b,       acc[c]);
                acc[c] = wf16_mma_bf16(fb_swap_halves(hi), b_other, acc[c]);
                acc[c] = wf16_mma_bf16(fb_swap_halves(lo), b_other, acc[c]);
#endif // defined(WF16_GFX12)
            }
        }
    }

    // reduce the sums over the warps
    float * buf_sum = buf_sum_few_bf16;
    if (threadIdx.y > 0) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                buf_sum[(((threadIdx.y - 1)*ncg + c)*8 + v)*WARP_SIZE + lane] = acc[c][v];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0 || row >= nrows_x) {
        return;
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int col = c*FB_NCOLS + wf16_row(h, v);
            if (col >= ncols) {
                continue;
            }
            float sum = acc[c][v];
#pragma unroll
            for (int w = 0; w < FB_NWARPS - 1; ++w) {
                sum += buf_sum[((w*ncg + c)*8 + v)*WARP_SIZE + lane];
            }
            *(float *) (dst + int64_t(col)*stride_col_dst + row*sizeof(float)) = sum;
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nsteps, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif // defined(WF16_AVAILABLE)
}

bool ggml_cuda_few_bf16_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
#if defined(GGML_USE_HIP)
    static const bool off = getenv("ROCMFPX_FEW_BF16") && atoi(getenv("ROCMFPX_FEW_BF16")) == 0;
    if (off || !wf16_supported(cc) || src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] < 4 || src1->ne[1] > 2*FB_NCOLS || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    return src0->ne[0] >= 1024 && src0->ne[0] % FB_NK == 0 && src0->nb[0] == sizeof(ggml_bf16_t) && src1->nb[0] == sizeof(float) &&
        dst->nb[0] == sizeof(float) && ggml_cuda_is_aligned(src0, 16) && ggml_cuda_is_aligned(src1, 16);
#else
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_few_bf16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const auto launch = [&](auto kernel, const int ncg) {
        const ggml_cuda_kernel_launch_params params(dim3((ne01 + FB_NROWS - 1)/FB_NROWS, 1, 1), dim3(WARP_SIZE, FB_NWARPS, 1),
            (FB_NWARPS - 1)*ncg*8*WARP_SIZE*sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(kernel, params, (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
            (int) (ne00/FB_NK), (int) ne01, (int) ne11, (int64_t) nb01, (int64_t) nb11, (int64_t) nb1);
    };
    if (ne11 <= FB_NCOLS) {
        launch(mul_mat_few_bf16<1>, 1);
    } else {
        launch(mul_mat_few_bf16<2>, 2);
    }
}
