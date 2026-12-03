#include "kv-rot-store.cuh"
#include "convert.cuh"

#include <algorithm>
#include <type_traits>

// [RDNA-FAST] [TAG_KV_ROT_STORE] see kv-rot-store.cuh

// rows per warp of the one-block form (32 warps)
#define KV_ROT_STORE_RPW (GGML_CUDA_KV_ROT_STORE_MAX_ROWS/32)

// quantize_f32_q4_0_block for the 32 values of a block held one per lane: the serial loop keeps the first value of
// the largest magnitude, 0 if none is above 0
static __device__ __forceinline__ void kv_rot_store_q4_0(const float v, block_q4_0 * y, const int lane) {
    const float a    = fabsf(v);
    const float amax = warp_reduce_max<WARP_SIZE>(a);

    int first = a == amax ? lane : WARP_SIZE;
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        first = min(first, ggml_cuda_shfl_xor(first, o, WARP_SIZE));
    }
    const float vsel = ggml_cuda_shfl(v, first & (WARP_SIZE - 1), WARP_SIZE);
    const float vmax = amax > 0.0f && first < WARP_SIZE ? vsel : 0.0f;

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    const float x0 = v*id;
    const float x1 = ggml_cuda_shfl(v, (lane + QK4_0/2) & (WARP_SIZE - 1), WARP_SIZE)*id;

    const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
    const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

    if (lane < QK4_0/2) {
        y->qs[lane] = xi0 | (xi1 << 4);
    }
    if (lane == 0) {
        y->d = d;
    }
}

// quantize_f32_q8_0_block for the 32 values of a block held one per lane
static __device__ __forceinline__ void kv_rot_store_q8_0(const float v, block_q8_0 * y, const int lane) {
    const float amax = warp_reduce_max<WARP_SIZE>(fmaxf(0.0f, fabsf(v)));

    const float d  = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->qs[lane] = roundf(v*id);
    if (lane == 0) {
        y->d = d;
    }
}

// one warp per row r = h + H*(t + T*s), lane l holds the values l, l + 32, ... of the row; the one-block form takes
// up to KV_ROT_STORE_RPW rows per warp. All reads come before the barrier, all writes after it.
template <int D, bool rms, typename dst_t, bool store, typename idx_t>
__launch_bounds__(1024, 1)
static __global__ void k_kv_rot_store(const ggml_cuda_kv_rot_store_params p, const int n_rows, const int rpw) {
    static_assert(D % WARP_SIZE == 0 && D/4 <= WARP_SIZE, "one warp per row of at most 128 values");
    constexpr int EL = D/WARP_SIZE;

    const int lane    = threadIdx.x;
    const int warp    = blockIdx.x*blockDim.y + threadIdx.y;
    const int n_warps = gridDim.x*blockDim.y;

    float reg[KV_ROT_STORE_RPW][EL];

    ggml_cuda_pdl_sync();

#pragma unroll
    for (int k = 0; k < KV_ROT_STORE_RPW; ++k) {
        const int r = warp + k*n_warps;
        if (k >= rpw || r >= n_rows) {
            break;
        }
        const int h  = r % p.H;
        const int ts = r / p.H;
        const int t  = ts % p.T;
        const int s  = ts / p.T;

        const float * xr = p.x + s*p.xs3 + t*p.xs2 + h*p.xs1;
        float v[EL];

        if constexpr (rms) {
            // rms_norm_f32<32, 1, do_vec>: 4 consecutive values per thread
            float tmp = 0.0f;
            if (lane < D/4) {
                const float4 x4 = ((const float4 *) xr)[lane];
                tmp += x4.x*x4.x + x4.y*x4.y + x4.z*x4.z + x4.w*x4.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, WARP_SIZE>(tmp, (float *) nullptr);
            const float scale = rsqrtf(tmp / p.D + p.eps);
#pragma unroll
            for (int i = 0; i < EL; ++i) {
                v[i] = scale*xr[i*WARP_SIZE + lane];
            }
        } else {
            // l2_norm_f32<32>, l2_clip_f32<32, has_w, false, has_f>
            const float * wr = p.w ? p.w + s*p.ws3 + t*p.ws2 + h*p.ws1 : nullptr;
            // their loop over the columns is not unrolled: tmp = fma(x_i, x_i, tmp) in column order. Unrolled, x0*x0 + x1*x1
            // may be contracted into fma(x0, x0, x1*x1), which rounds differently: the chain is spelled out
            float tmp = 0.0f;
#pragma unroll
            for (int i = 0; i < EL; ++i) {
                const float xi = wr ? __fmul_rn(xr[i*WARP_SIZE + lane], wr[i*WARP_SIZE + lane]) : xr[i*WARP_SIZE + lane];
                v[i] = xi;
                tmp = fmaf(xi, xi, tmp);
            }
            tmp = block_reduce<block_reduce_method::SUM, WARP_SIZE>(tmp, (float *) nullptr);
            const float l2 = rsqrtf(fmaxf(tmp, p.eps * p.eps));
            const float fc = p.f ? p.f[s*p.fs3 + t*p.fs2] : 1.0f;
#pragma unroll
            for (int i = 0; i < EL; ++i) {
                const float yi = l2*v[i];
                v[i] = p.f ? __fmul_rn(yi, fc) : yi;
            }
        }

        // fwht_cuda<n_rot> on each n_rot-wide block of the row: the stages within the warp, then those between the
        // registers of a block
#pragma unroll
        for (int i = 0; i < EL; ++i) {
            reg[k][i] = v[i] * p.rot_scale;
        }
#pragma unroll
        for (int hh = 1; hh < WARP_SIZE; hh *= 2) {
#pragma unroll
            for (int i = 0; i < EL; ++i) {
                const float val  = reg[k][i];
                const float val2 = ggml_cuda_shfl_xor(val, hh, WARP_SIZE);
                reg[k][i] = (lane & hh) == 0 ? val + val2 : val2 - val;
            }
        }
#pragma unroll
        for (int step = 1; step < EL; step *= 2) {
            if (WARP_SIZE*step < p.n_rot) {
#pragma unroll
                for (int j = 0; j < EL; j += 2*step) {
#pragma unroll
                    for (int kk = 0; kk < step; ++kk) {
                        const float a = reg[k][j + kk];
                        const float b = reg[k][j + kk + step];
                        reg[k][j + kk]        = a + b;
                        reg[k][j + kk + step] = a - b;
                    }
                }
            }
        }
    }

    __syncthreads();

#pragma unroll
    for (int k = 0; k < KV_ROT_STORE_RPW; ++k) {
        const int r = warp + k*n_warps;
        if (k >= rpw || r >= n_rows) {
            break;
        }
        if constexpr (!store) {
            float * d = (float *) p.dst + (int64_t) r*D;
#pragma unroll
            for (int i = 0; i < EL; ++i) {
                d[i*WARP_SIZE + lane] = reg[k][i];
            }
        } else {
            const int     h   = r % p.H;
            const int     t   = (r / p.H) % p.T;
            const int64_t row = ((const idx_t *) p.idx)[t*p.idx_s0];
            char *        dr  = (char *) p.dst + row*p.dst_nb1;

            if constexpr (std::is_same_v<dst_t, half>) {
                half * d = (half *) dr + h*D;
#pragma unroll
                for (int i = 0; i < EL; ++i) {
                    d[i*WARP_SIZE + lane] = ggml_cuda_cast<half>(reg[k][i]);
                }
            } else if constexpr (std::is_same_v<dst_t, block_q4_0>) {
                static_assert(QK4_0 == WARP_SIZE, "one block per register");
                block_q4_0 * y = (block_q4_0 *) dr + h*(D/QK4_0);
#pragma unroll
                for (int i = 0; i < EL; ++i) {
                    kv_rot_store_q4_0(reg[k][i], y + i, lane);
                }
            } else {
                static_assert(std::is_same_v<dst_t, block_q8_0> && QK8_0 == WARP_SIZE, "one block per register");
                block_q8_0 * y = (block_q8_0 *) dr + h*(D/QK8_0);
#pragma unroll
                for (int i = 0; i < EL; ++i) {
                    kv_rot_store_q8_0(reg[k][i], y + i, lane);
                }
            }
        }
    }
}

template <int D, bool rms, typename dst_t>
static void kv_rot_store_launch_store(const ggml_cuda_kv_rot_store_params & p, const ggml_cuda_kernel_launch_params & lp,
        const int n_rows, const int rpw) {
    if (p.idx_type == GGML_TYPE_I64) {
        ggml_cuda_kernel_launch(k_kv_rot_store<D, rms, dst_t, true, int64_t>, lp, p, n_rows, rpw);
    } else {
        GGML_ASSERT(p.idx_type == GGML_TYPE_I32);
        ggml_cuda_kernel_launch(k_kv_rot_store<D, rms, dst_t, true, int32_t>, lp, p, n_rows, rpw);
    }
}

template <int D, bool rms>
static void kv_rot_store_launch(const ggml_cuda_kv_rot_store_params & p, cudaStream_t stream) {
    const int n_rows = p.H*p.T*p.S;

    dim3 grid;
    dim3 block;
    int  rpw;
    if (n_rows <= GGML_CUDA_KV_ROT_STORE_MAX_ROWS) {
        const int n_warps = std::min(n_rows, 32);
        rpw   = (n_rows + n_warps - 1)/n_warps;
        grid  = dim3(1, 1, 1);
        block = dim3(WARP_SIZE, n_warps, 1);
    } else {
        GGML_ASSERT(!p.overlap);
        rpw   = 1;
        grid  = dim3((n_rows + 3)/4, 1, 1);
        block = dim3(WARP_SIZE, 4, 1);
    }
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);

    switch (p.dst_type) {
        case GGML_TYPE_F32:
            ggml_cuda_kernel_launch(k_kv_rot_store<D, rms, float, false, int32_t>, lp, p, n_rows, rpw);
            break;
        case GGML_TYPE_F16:
            kv_rot_store_launch_store<D, rms, half>(p, lp, n_rows, rpw);
            break;
        case GGML_TYPE_Q4_0:
            kv_rot_store_launch_store<D, rms, block_q4_0>(p, lp, n_rows, rpw);
            break;
        case GGML_TYPE_Q8_0:
            kv_rot_store_launch_store<D, rms, block_q8_0>(p, lp, n_rows, rpw);
            break;
        default:
            GGML_ABORT("kv_rot_store: unsupported type");
    }
}

// [TAG_ROT_GATE] one warp per n_rot-wide row r of x: fwht_cuda<N> (lane l holds the values l, l + 32, ...), then
// unary_gated_op_kernel<op_sigmoid>'s sigmoid(gate) * value for the row's place in [nc, T]
template <int N>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void k_rot_gate(const float * x, const float * gate, float * dst, const int64_t n_rows, const int64_t nc,
        const int64_t gate_s1, const int64_t dst_s1, const float scale) {
    constexpr int EL = N/WARP_SIZE;

    const int64_t r = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();

    float reg[EL];
#pragma unroll
    for (int i = 0; i < EL; ++i) {
        reg[i] = x[r*N + i*WARP_SIZE + lane] * scale;
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int i = 0; i < EL; ++i) {
            const float val  = reg[i];
            const float val2 = ggml_cuda_shfl_xor(val, h, WARP_SIZE);
            reg[i] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int step = 1; step < EL; step *= 2) {
#pragma unroll
        for (int j = 0; j < EL; j += 2*step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float a = reg[j + k];
                const float b = reg[j + k + step];
                reg[j + k]        = a + b;
                reg[j + k + step] = a - b;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < EL; ++i) {
        const int64_t e = r*N + i*WARP_SIZE + lane;
        const int64_t t = e / nc;
        const int64_t c = e - t*nc;
        const float   g = gate[t*gate_s1 + c];
        dst[t*dst_s1 + c] = (1.0f / (1.0f + expf(-g))) * reg[i];
    }
}

bool ggml_cuda_rot_gate_supported(const int n_rot) {
    return n_rot == 64 || n_rot == 128;
}

void ggml_cuda_op_rot_gate(ggml_backend_cuda_context & ctx, const float * x, const float * gate, float * dst, const int n_rot,
        const int64_t nc, const int64_t T, const int64_t gate_s1, const int64_t dst_s1) {
    GGML_ASSERT(ggml_cuda_rot_gate_supported(n_rot) && (nc*T) % n_rot == 0);

    const int64_t n_rows = nc*T/n_rot;
    const float   scale  = 1 / sqrtf(n_rot);  // as ggml_cuda_op_fwht_impl
    const ggml_cuda_kernel_launch_params lp(dim3((n_rows + 3)/4, 1, 1), dim3(WARP_SIZE, 4, 1), 0, ctx.stream());
    if (n_rot == 64) {
        ggml_cuda_kernel_launch(k_rot_gate<64>, lp, x, gate, dst, n_rows, nc, gate_s1, dst_s1, scale);
    } else {
        ggml_cuda_kernel_launch(k_rot_gate<128>, lp, x, gate, dst, n_rows, nc, gate_s1, dst_s1, scale);
    }
}

bool ggml_cuda_kv_rot_store_supported(const int D, const int n_rot, const ggml_type dst_type) {
    return D == 128 && (n_rot == 64 || n_rot == 128) &&
           (dst_type == GGML_TYPE_F32 || dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_Q4_0 || dst_type == GGML_TYPE_Q8_0);
}

void ggml_cuda_op_kv_rot_store(ggml_backend_cuda_context & ctx, const ggml_cuda_kv_rot_store_params & p) {
    GGML_ASSERT(ggml_cuda_kv_rot_store_supported(p.D, p.n_rot, p.dst_type));
    GGML_ASSERT(p.dst_type == GGML_TYPE_F32 || p.S == 1);

    cudaStream_t stream = ctx.stream();
    if (p.rms) {
        kv_rot_store_launch<128, true>(p, stream);
    } else {
        kv_rot_store_launch<128, false>(p, stream);
    }
}
