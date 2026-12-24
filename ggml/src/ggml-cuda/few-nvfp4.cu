// ROCmFPX [TAG_FEW_NVFP4] NVFP4 weights (E2M1 codes, a UE4M3 scale per 16 values) times a few columns of activations on RDNA3.
//
// The few-row MMQ of the other 4-bit types quantizes the activations to int8 and scales the int32 WMMA results per 32 values.
// NVFP4 has a scale per 16 values, so that takes a conversion and a multiply-add per 16 values and result. Here the weights are
// decoded to f16 with their scale in them (exact, see fn_decode) and v_wmma_f32_16x16x16_f16 accumulates all of K itself.
// The activations are f16 too, there is no int8 rounding.
//
// On RDNA3 a WMMA wants the 16 rows of A and B in both halves of the wave32: lane l holds row l%16, 16 values of K. Each half
// computes its own results (lane l: the columns 2v + l/16 of row l%16) from its own copy, so the two halves may take the 16
// value groups of a block in a different order. That halves the decoding: half h decodes the groups 2h and 2h + 1 of a block
// of 64 values, swaps them with the other half (v_permlanex16) and multiplies its own group first, then the other one.
//
// Up to 16 columns the weights come from VRAM as fast as they are used: the big matrices load the codes of a warp's next block
// before the work on the current one (ahead), and the activations of the other half come from the other half too instead of a
// second load. Measure that on a whole model or on a matrix over 80 MB: smaller ones repeat out of the Infinity Cache, there
// it looked slower. Whole passes of Muse Glimmer 1.5 30B (RX 7900 XT, 2026-12-24, 16 columns): 35.5 -> 31.9 ms, Q4_K 34.8.
// From 17 columns on a CUDA block takes 2 or 4 groups of 16 columns, which share the decoded weights.

#include "few-nvfp4.cuh"

#if defined(GGML_USE_HIP)
typedef uint32_t fn_u32x4  __attribute__((ext_vector_type(4)));
typedef _Float16 fn_half2  __attribute__((ext_vector_type(2)));
typedef _Float16 fn_half16 __attribute__((ext_vector_type(16)));
typedef uint32_t fn_u32x8  __attribute__((ext_vector_type(8)));
typedef float    fn_float8 __attribute__((ext_vector_type(8)));
#endif // defined(GGML_USE_HIP)

static constexpr int FN_NCOLS  = 16; // src1 columns and
static constexpr int FN_NROWS  = 16; // src0 rows of a WMMA
static constexpr int FN_NWARPS = 4;  // they split K in blocks of 64 values
static constexpr int FN_NGROUP = QK_NVFP4/QK_NVFP4_SUB;

// src1 as f16: per channel [block of 64 values][group of 16 values][column, padded to 16][2], 8 values each

// blockIdx: the block of 64 values, 16 columns, the channel
static constexpr int FN_CONVERT_THREADS = FN_NGROUP*FN_NCOLS*2;

static __global__ void few_nvfp4_convert_src1(const float * __restrict__ x, half2 * __restrict__ y, const int ncols,
        const int64_t s11, const int64_t s12, const int64_t s13, const int nchannels) {
    const int kb      = blockIdx.x;
    const int channel = blockIdx.z % nchannels;
    const int sample  = blockIdx.z / nchannels;

    const int     g         = threadIdx.x / (2*FN_NCOLS);
    const int     m         = blockIdx.y*FN_NCOLS + threadIdx.x % (2*FN_NCOLS) / 2;
    const int     i         = threadIdx.x % 2;
    const int64_t ncols_pad = gridDim.y*FN_NCOLS;

    half2 * d = y + ((((int64_t) blockIdx.z*gridDim.x + kb)*FN_NGROUP + g)*ncols_pad + m)*8 + i*4;
    if (m >= ncols) {
        const half2 zero = make_half2(0.0f, 0.0f);
        d[0] = zero; d[1] = zero; d[2] = zero; d[3] = zero;
        return;
    }
    const float4 * s = (const float4 *) (x + sample*s13 + channel*s12 + m*s11 + kb*QK_NVFP4 + g*QK_NVFP4_SUB + i*8);
    const float4 a = s[0];
    const float4 b = s[1];
    d[0] = make_half2(a.x, a.y);
    d[1] = make_half2(a.z, a.w);
    d[2] = make_half2(b.x, b.y);
    d[3] = make_half2(b.z, b.w);
}

#if defined(GGML_USE_HIP) && defined(RDNA3)
// Four codes as two pairs of f16: idx holds their magnitudes (3 bits) and sign their sign bits (bit 7) in the 4 bytes.
// The E2M1 magnitudes times 256 are f16 values with a zero low byte, one byte permute looks up their high bytes. The bits of
// the UE4M3 scale in the exponent and mantissa of an f16 are scale/256 (s holds it twice). Factors and product are exact in f16.
static __device__ __forceinline__ void fn_decode4(const uint32_t idx, const uint32_t sign, const fn_half2 s, uint32_t & w0, uint32_t & w1) {
    const uint32_t hb = __builtin_amdgcn_perm(0x66646260u, 0x5E5C5800u, idx) | sign;
    w0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(fn_half2, __builtin_amdgcn_perm(0u, hb, 0x010C000Cu))*s);
    w1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(fn_half2, __builtin_amdgcn_perm(0u, hb, 0x030C020Cu))*s);
}

// The 16 values of a group: byte i of its 8 code bytes (q0, q1) holds the values i (low nibble) and i + 8 (high nibble).
static __device__ __forceinline__ fn_u32x8 fn_decode16(const uint32_t q0, const uint32_t q1, const uint32_t scale) {
    // 0x7F is a NaN and reads as 0, as on the CPU
    const uint32_t sc = scale == 0x7Fu ? 0u : __umul24(scale, 0x00800080u); // (scale << 7) * 0x10001, unsigned: bit 23 is set
    const fn_half2 s  = __builtin_bit_cast(fn_half2, sc);
    uint32_t w[8];
    fn_decode4( q0       & 0x07070707u, (q0 << 4) & 0x80808080u, s, w[0], w[1]);
    fn_decode4( q1       & 0x07070707u, (q1 << 4) & 0x80808080u, s, w[2], w[3]);
    fn_decode4((q0 >> 4) & 0x07070707u,  q0       & 0x80808080u, s, w[4], w[5]);
    fn_decode4((q1 >> 4) & 0x07070707u,  q1       & 0x80808080u, s, w[6], w[7]);
    return fn_u32x8{w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]};
}

// the value of the same lane in the other half of the wave
static __device__ __forceinline__ fn_u32x8 fn_swap_halves(const fn_u32x8 v) {
#define FN_SWAP(i) __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xFEDCBA98u, true, false)
    return fn_u32x8{FN_SWAP(0), FN_SWAP(1), FN_SWAP(2), FN_SWAP(3), FN_SWAP(4), FN_SWAP(5), FN_SWAP(6), FN_SWAP(7)};
#undef FN_SWAP
}

static __device__ __forceinline__ fn_half16 fn_load_y(const fn_u32x4 * y) {
    const fn_u32x4 lo = y[0];
    const fn_u32x4 hi = y[1];
    return __builtin_bit_cast(fn_half16, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

// A CUDA block has nmt tiles of 16 rows and ncg groups of 16 columns. half: at most 8 columns. ahead: see above.
// blockIdx: the row tiles, the column groups from col0 on, the channel
template <int ncg, bool half, int nmt, bool ahead>
__launch_bounds__(FN_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_few_nvfp4(const char * x, const half2 * y_ptr, const float * x_scale, float * dst,
        const int nblocks, const int nrows_x, const int ncols, const int col0, const int64_t stride_row_x, const int64_t stride_col_dst,
        const int nchannels, const int channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_dst) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    static_assert(!half || ncg == 1, "half: a part of one column group");
    extern __shared__ float buf_sum_few_nvfp4[];

    const int lane = threadIdx.x;
    const int l    = lane % 16;
    const int h    = lane / 16;
    const int row0 = blockIdx.x*(nmt*FN_NROWS);
    const int colb = col0 + blockIdx.y*(ncg*FN_NCOLS);

    const int channel = blockIdx.z % nchannels;
    const int sample  = blockIdx.z / nchannels;
    x   += int64_t(sample/sample_ratio)*stride_sample_x + int64_t(channel/channel_ratio)*stride_channel_x;
    dst += int64_t(sample)*stride_sample_dst + int64_t(channel)*stride_channel_dst + colb*stride_col_dst;

    // half: the lanes of the unused columns 8-15 read the columns 0-7 again, their results are not written
    const int        yg = 2*((ncols + FN_NCOLS - 1)/FN_NCOLS*FN_NCOLS); // fn_u32x4 per group of 16 values
    const fn_u32x4 * y  = (const fn_u32x4 *) y_ptr + int64_t(blockIdx.z)*nblocks*(FN_NGROUP*yg) + 2*(colb + (half ? l % 8 : l));

    const uint32_t * xr[nmt];
#pragma unroll
    for (int t = 0; t < nmt; ++t) {
        xr[t] = (const uint32_t *) (x + int64_t(min(row0 + t*FN_NROWS + l, nrows_x - 1))*stride_row_x);
    }

    fn_float8 acc[nmt][ncg] = {};

    // the scales and codes of the groups 2h and 2h + 1 of a block
    struct fn_codes {
        uint32_t d[nmt];
        uint32_t q[nmt][4];
    };
    const auto load_x = [&](const int kb, fn_codes & c) {
#pragma unroll
        for (int t = 0; t < nmt; ++t) {
            const uint32_t * xb = xr[t] + kb*int(sizeof(block_nvfp4)/4);
            c.d[t] = xb[0] >> (16*h);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                c.q[t][i] = xb[1 + 4*h + i];
            }
        }
    };
    const auto load_own   = [&](const fn_u32x4 * yb, const int g, const int c) { return fn_load_y(yb + (2*h + g)*yg + c*(2*FN_NCOLS)); };
    const auto load_other = [&](const fn_u32x4 * yb, const int g, const int c, const fn_half16 & own) {
        return ahead ? __builtin_bit_cast(fn_half16, fn_swap_halves(__builtin_bit_cast(fn_u32x8, own))) : fn_load_y(yb + (2*(1 - h) + g)*yg + c*(2*FN_NCOLS));
    };
    const auto vec_dot = [&](const int kb, const fn_codes & x) {
        const fn_u32x4 * yb = y + int64_t(kb)*(FN_NGROUP*yg);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            fn_u32x8 b_own[nmt];
            fn_u32x8 b_other[nmt];
#pragma unroll
            for (int t = 0; t < nmt; ++t) {
                b_own[t]   = fn_decode16(x.q[t][2*g + 0], x.q[t][2*g + 1], (x.d[t] >> (8*g)) & 0x7Fu);
                b_other[t] = fn_swap_halves(b_own[t]);
            }
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const fn_half16 a_own   = load_own(yb, g, c);
                const fn_half16 a_other = load_other(yb, g, c, a_own);
#pragma unroll
                for (int t = 0; t < nmt; ++t) {
                    acc[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_own,   __builtin_bit_cast(fn_half16, b_own[t]),   acc[t][c]);
                    acc[t][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_other, __builtin_bit_cast(fn_half16, b_other[t]), acc[t][c]);
                }
            }
        }
    };

    if constexpr (!ahead) {
        for (int kb = threadIdx.y; kb < nblocks; kb += FN_NWARPS) {
            fn_codes c;
            load_x(kb, c);
            vec_dot(kb, c);
        }
    } else {
        fn_codes next;
        load_x(threadIdx.y, next);
        for (int kb = threadIdx.y; kb < nblocks; kb += FN_NWARPS) {
            const fn_codes c = next;
            if (kb + FN_NWARPS < nblocks) {
                load_x(kb + FN_NWARPS, next);
            }
            vec_dot(kb, c);
        }
    }

    // reduce the sums over the warps
    constexpr int nv = half ? 4 : 8;
    float * buf_sum = buf_sum_few_nvfp4;
    if (threadIdx.y > 0) {
#pragma unroll
        for (int t = 0; t < nmt; ++t) {
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
#pragma unroll
                for (int v = 0; v < nv; ++v) {
                    buf_sum[((((threadIdx.y - 1)*nmt + t)*ncg + c)*nv + v)*WARP_SIZE + lane] = acc[t][c][v];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
    const float scale = x_scale ? *x_scale : 1.0f;
#pragma unroll
    for (int t = 0; t < nmt; ++t) {
        const int i = row0 + t*FN_NROWS + l;
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int v = 0; v < nv; ++v) {
                float sum = acc[t][c][v];
#pragma unroll
                for (int w = 0; w < FN_NWARPS - 1; ++w) {
                    sum += buf_sum[(((w*nmt + t)*ncg + c)*nv + v)*WARP_SIZE + lane];
                }
                const int j = c*FN_NCOLS + 2*v + h;
                if (i < nrows_x && colb + j < ncols) {
                    dst[int64_t(j)*stride_col_dst + i] = scale*sum;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, x_scale, dst, nblocks, nrows_x, ncols, col0, stride_row_x, stride_col_dst, nchannels, channel_ratio,
        stride_channel_x, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

bool ggml_cuda_few_nvfp4_supported(const ggml_tensor * src0, const ggml_tensor * src1, const int cc) {
#if defined(GGML_USE_HIP)
    static const bool off = getenv("ROCMFPX_FEW_NVFP4") && atoi(getenv("ROCMFPX_FEW_NVFP4")) == 0;
    // Whole passes of Muse Glimmer 1.5 30B on an RX 7900 XT, 2026-12-24, NVFP4 / Q4_K in ms: 8 columns 30.8 / 31.5, 16 31.9 / 34.8,
    // 32 45.8 / 58.6, 64 66.4 / 92.2, 256 228 / 278. MMVQ is faster up to 3 columns, from 512 columns on the WMMA GEMM takes over
    // ([TAG_WMMA_GEMM_NVFP4]). RDNA3.5 is not measured and keeps its own path from 17 columns on.
    const int64_t max_cols = GGML_CUDA_CC_IS_RDNA3_0(cc) ? 511 : FN_NCOLS;
    if (off || !GGML_CUDA_CC_IS_RDNA3(cc) || src0->type != GGML_TYPE_NVFP4 || src1->ne[1] < 4 || src1->ne[1] > max_cols) {
        return false;
    }
    return src0->ne[0] >= 2048 && src0->ne[0] % QK_NVFP4 == 0 && ggml_cuda_is_aligned(src0, 4) && ggml_cuda_is_aligned(src1, 16);
#else
    GGML_UNUSED_VARS(src0, src1, cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

// ngroups: the number of blocks with ncg column groups, from column col0 on
template <int ncg, bool half>
static void launch_mul_mat_few_nvfp4(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const half2 * y, const float * x_scale, const int col0, const int ngroups, const int nsm, cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const auto launch = [&](auto kernel, const int nmt) {
        const int  nbytes_shared = (FN_NWARPS - 1)*nmt*ncg*(half ? 4 : 8)*WARP_SIZE*sizeof(float);
        const dim3 block_nums((ne01 + nmt*FN_NROWS - 1)/(nmt*FN_NROWS), ngroups, ne12*ne13);
        const dim3 block_dims(WARP_SIZE, FN_NWARPS, 1);
        const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);
        ggml_cuda_kernel_launch(kernel, params,
            (const char *) src0->data, y, x_scale, (float *) dst->data,
            (int) (ne00/QK_NVFP4), (int) ne01, (int) ne1, col0, (int64_t) nb01, (int64_t) (nb1/sizeof(float)),
            (int) ne12, (int) (ne12/ne02), (int64_t) nb02, (int64_t) (nb2/sizeof(float)),
            (int) (ne13/ne03), (int64_t) nb03, (int64_t) (nb3/sizeof(float)));
    };
    // big: 32-row tiles would give every CU at least 2 blocks, the rule of [TAG_MMQ_FEW_WMMA_NMT]
    const bool big = ne01*ngroups >= int64_t(nsm)*2*(2*FN_NROWS);
    if constexpr (ncg == 1) {
        if (big) {
            launch(mul_mat_few_nvfp4<ncg, half, 1, true>, 1);
            return;
        }
    } else if (big) {
        launch(mul_mat_few_nvfp4<ncg, half, 2, false>, 2);
        return;
    }
    launch(mul_mat_few_nvfp4<ncg, half, 1, false>, 1);
}

void ggml_cuda_mul_mat_few_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale_t) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(nb00 == sizeof(block_nvfp4) && nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    cudaStream_t  stream  = ctx.stream();
    const int     nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int     nblocks = ne00/QK_NVFP4;
    const int     ncg_all = (ne11 + FN_NCOLS - 1)/FN_NCOLS;
    const float * x_scale = x_scale_t ? (const float *) x_scale_t->data : nullptr;

    ggml_cuda_pool_alloc<half2> y(ctx.pool(), ne12*ne13*ne00*ncg_all*FN_NCOLS/2);
    few_nvfp4_convert_src1<<<dim3(nblocks, ncg_all, ne12*ne13), FN_CONVERT_THREADS, 0, stream>>>((const float *) src1->data, y.get(), (int) ne11,
        nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float), (int) ne12);

    if (ne11 <= FN_NCOLS/2) {
        launch_mul_mat_few_nvfp4<1, true>(src0, src1, dst, y.get(), x_scale, 0, 1, nsm, stream);
        return;
    }
    int cg = 0;
    if (const int n = ncg_all/4; n > 0) {
        launch_mul_mat_few_nvfp4<4, false>(src0, src1, dst, y.get(), x_scale, 0, n, nsm, stream);
        cg = 4*n;
    }
    if (const int n = (ncg_all - cg)/2; n > 0) {
        launch_mul_mat_few_nvfp4<2, false>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
        cg += 2*n;
    }
    if (const int n = ncg_all - cg; n > 0) {
        launch_mul_mat_few_nvfp4<1, false>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
    }
}
