// ROCmFPX [TAG_Q8_GROUP] Q8_0 mat-vec on F32 activations for 1-2 columns, and several of them in one launch.
//
// From Makdok's llama.cpp-inkling2-amd (MIT, ggml/src/ggml-cuda/inkling2-fused.cu: ink2_mmv_q8_0_f32_rows / _mr /
// _group, and the grouping pass of its graph_optimize), measured there on an RX 7900 XTX. Two things over MMVQ:
//  - no q8_1 copy of the activations: a warp owns 2 rows and reads a step's activations once for both (float4 loads);
//    each lane takes 16 weight bytes of a block per step
//  - the small products that read the same activations (Inkling 2: q, k, v, gate, r of a layer; the r product is under
//    1 MB and latency-bound alone) share one grid, so the GPU streams them back to back; graph_optimize puts them next
//    to each other, graph_compute launches each run once
// RX 7900 XT (2026-12-03, windows dec9 + dec10, Inkling 2 Mini NVFP4 in the prod shape): one-token decode 71.8 -> 78.6
// t/s (single launches 77.3), two slots 112.0 -> 117.4 t/s; KLD vs the Q8_0 reference lower than MMVQ's (ub 8 0.005837
// vs 0.006261, ub 1 0.005388 vs 0.006182: no 8-bit copy of the activations). test-backend-ops perf, the four layer
// products of Inkling: 1 column 17.0 us vs MMVQ 25.2; from 3 columns MMVQ is faster alone and the same end to end, so
// 1-2 columns only. Rows per warp 1/2/4 and warps per block 1-8 swept: 2 rows per warp best, warps per block noise.
#include "mmv-q8-group.cuh"
#include "unary.cuh"

#include <algorithm>

// the sums of the NR rows that start at xr[0..NR) with the NT activation columns, over the warp: every lane holds them
// in sum[r*NT + t]
template <int NT, int NR, int NBYTES>
static __device__ __forceinline__ void mmv_q8_f32_sums(const block_q8_0 * const (&xr)[NR], const float * __restrict__ y,
        const int nblocks, const int stride_y, float (&sum)[NR*NT]) {
    constexpr int lanes_b = QK8_0/NBYTES;     // lanes per block
    constexpr int step    = WARP_SIZE/lanes_b; // blocks per step

    const int lane = threadIdx.x;
    const int q    = lane % lanes_b;

#pragma unroll
    for (int k = 0; k < NR*NT; ++k) {
        sum[k] = 0.0f;
    }

    for (int b = lane/lanes_b; b < nblocks; b += step) {
        float yv[NT*NBYTES];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 * y4 = (const float4 *) (y + (int64_t) t*stride_y + b*QK8_0 + q*NBYTES);
#pragma unroll
            for (int i = 0; i < NBYTES/4; ++i) {
                const float4 v = y4[i];
                yv[t*NBYTES + 4*i + 0] = v.x;
                yv[t*NBYTES + 4*i + 1] = v.y;
                yv[t*NBYTES + 4*i + 2] = v.z;
                yv[t*NBYTES + 4*i + 3] = v.w;
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const block_q8_0 * blk = xr[r] + b;
            const float d = __half2float(blk->d);
            const uint16_t * w16 = (const uint16_t *) (blk->qs + q*NBYTES); // the quants start 2 bytes into the block
            int w[NBYTES/4];
#pragma unroll
            for (int i = 0; i < NBYTES/4; ++i) {
                w[i] = int(w16[2*i]) | (int(w16[2*i + 1]) << 16);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < NBYTES; ++i) {
                    s += float(int8_t(w[i/4] >> (8*(i % 4))))*yv[t*NBYTES + i];
                }
                sum[r*NT + t] += d*s;
            }
        }
    }

#pragma unroll
    for (int k = 0; k < NR*NT; ++k) {
        sum[k] = warp_reduce_sum(sum[k]);
    }
}

template <int NT, int NR, int NBYTES>
static __device__ __forceinline__ void mmv_q8_f32_rows(const block_q8_0 * __restrict__ x, const float * __restrict__ y,
        float * __restrict__ dst, const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst,
        const int64_t row0) {
    const block_q8_0 * xr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        xr[r] = x + (row0 + r)*stride_row;
    }
    float sum[NR*NT];
    mmv_q8_f32_sums<NT, NR, NBYTES>(xr, y, nblocks, stride_y, sum);
    if (threadIdx.x == 0) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                dst[(int64_t) t*stride_dst + row0 + r] = sum[r*NT + t];
            }
        }
    }
}

template <int NT, int NR, int NBYTES>
static __global__ void mmv_q8_f32(const block_q8_0 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst) {
    const int64_t row0 = ((int64_t) blockIdx.x*blockDim.y + threadIdx.y)*NR;
    mmv_q8_f32_rows<NT, NR, NBYTES>(x, y, dst, nblocks, stride_row, stride_y, stride_dst, row0);
}

// [TAG_Q8_GLU] a gate and an up product on the same activations and their SWIGLU in one kernel: a warp's two rows are
// the gate row and the up row of one output. For Qwen4's shared expert (2 x 2048 x 512) at one token MMVQ fused the
// three nodes too, but on an 8-bit copy of the activations; at two columns (n-gram verify) it did not fuse them.
// RX 7900 XT (2026-12-13, LuceQwen4-35B-Fast UD-Q4_K_XL): streaming from VRAM 5.36 -> 4.82 us at one column, 6.88 ->
// 4.96 us at two; in the decode graph 8.3 -> 6.0 us per call (40 per token, op profile); KL divergence of the decode path
// within noise (0.0502 / 0.0504, 4 chunks).
template <int NT>
static __global__ void mmv_q8_f32_glu(const block_q8_0 * __restrict__ xg, const block_q8_0 * __restrict__ xu,
        const float * __restrict__ y, float * __restrict__ dst, const int nblocks, const int64_t stride_row,
        const int stride_y, const int stride_dst) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const block_q8_0 * xr[2] = { xg + row*stride_row, xu + row*stride_row };
    float sum[2*NT];
    mmv_q8_f32_sums<NT, 2, 16>(xr, y, nblocks, stride_y, sum);
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            dst[(int64_t) t*stride_dst + row] = ggml_cuda_op_silu_single(sum[t])*sum[NT + t];
        }
    }
}

// the products of a group: those of product k are the blocks [blk_end[k - 1], blk_end[k]); picked with constant indices
// (dynamic indexing of the argument arrays would put them in scratch)
struct mmv_q8_group_args {
    const block_q8_0 * x         [GGML_CUDA_Q8_GROUP_MAX];
    float            * dst       [GGML_CUDA_Q8_GROUP_MAX];
    const float      * y         [GGML_CUDA_Q8_GROUP_MAX];
    int64_t            stride_row[GGML_CUDA_Q8_GROUP_MAX];
    int                stride_dst[GGML_CUDA_Q8_GROUP_MAX];
    int                stride_y  [GGML_CUDA_Q8_GROUP_MAX];
    int                blk_end   [GGML_CUDA_Q8_GROUP_MAX];
    int                n;
};

template <int NT, int NR, int NBYTES>
static __global__ void mmv_q8_f32_group(const mmv_q8_group_args a, const int nblocks) {
    const block_q8_0 * x  = a.x[0];
    float            * d  = a.dst[0];
    const float      * y  = a.y[0];
    int64_t            sr = a.stride_row[0];
    int                sd = a.stride_dst[0];
    int                sy = a.stride_y[0];
    int                b0 = 0;
#pragma unroll
    for (int k = 1; k < GGML_CUDA_Q8_GROUP_MAX; ++k) {
        if (k < a.n && (int) blockIdx.x >= a.blk_end[k - 1]) {
            x  = a.x[k];
            d  = a.dst[k];
            y  = a.y[k];
            sr = a.stride_row[k];
            sd = a.stride_dst[k];
            sy = a.stride_y[k];
            b0 = a.blk_end[k - 1];
        }
    }
    const int64_t row0 = ((int64_t) ((int) blockIdx.x - b0)*blockDim.y + threadIdx.y)*NR;
    mmv_q8_f32_rows<NT, NR, NBYTES>(x, y, d, nblocks, sr, sy, sd, row0);
}

// [TAG_Q8_PAIRS] two Q8_0 blocks are 68 bytes: from a dword-aligned row with an even number of blocks every pair starts on
// a dword, so a lane takes a pair (64 weights) with four 16-byte loads and one 4-byte load, where the kernel above makes
// eight 2-byte loads per 16 weight bytes (a block's quants start 2 bytes in). The first block's quants are re-aligned in
// registers (alignbyte). L lanes share a row (L <= 32: rows side by side in a warp, L = 64 / 128: 2 / 4 warps per row
// with a shared-memory sum), so short rows keep every lane busy and long rows with few of them (Qwen4's 8192 x 260
// mixers) spread over enough warps to keep the reads in flight. Any row count: no row grain.
typedef uint32_t q8p_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

template <int NT>
static __device__ __forceinline__ void q8p_dot_pair(const uint8_t * __restrict__ xp, const float * __restrict__ y,
        const int stride_y, float * sum) {
    uint32_t w[17];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const q8p_u32x4 v = ((const q8p_u32x4 *) xp)[i];
        w[4*i + 0] = v.x;
        w[4*i + 1] = v.y;
        w[4*i + 2] = v.z;
        w[4*i + 3] = v.w;
    }
    w[16] = *(const uint32_t *) (xp + 64);
    const float d0 = __half2float(__ushort_as_half((unsigned short) (w[0] & 0xffffu)));
    const float d1 = __half2float(__ushort_as_half((unsigned short) (w[8] >> 16)));
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4 * y4 = (const float4 *) (y + (int64_t) t*stride_y);
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int    q = (int) __builtin_amdgcn_alignbyte(w[j + 1], w[j], 2);
            const float4 v = y4[j];
            s0 += float((int8_t) (q >>  0))*v.x;
            s0 += float((int8_t) (q >>  8))*v.y;
            s0 += float((int8_t) (q >> 16))*v.z;
            s0 += float((int8_t) (q >> 24))*v.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int    q = (int) w[9 + j];
            const float4 v = y4[8 + j];
            s1 += float((int8_t) (q >>  0))*v.x;
            s1 += float((int8_t) (q >>  8))*v.y;
            s1 += float((int8_t) (q >> 16))*v.z;
            s1 += float((int8_t) (q >> 24))*v.w;
        }
        sum[t] += d0*s0 + d1*s1;
    }
}

// the sums of a row over its L lanes; true on the thread that holds them (every thread of the block must call it)
template <int NT, int L>
static __device__ __forceinline__ bool mmv_q8p_row_sum(const uint8_t * __restrict__ x, const float * __restrict__ y,
        const int npairs, const int64_t stride_row, const int stride_y, const int64_t row, const int64_t nrows, float * sum) {
    const int lr = threadIdx.x % L;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        sum[t] = 0.0f;
    }
    if (row < nrows) {
        const uint8_t * xr = x + row*stride_row;
        for (int p = lr; p < npairs; p += L) {
            q8p_dot_pair<NT>(xr + (int64_t) p*(2*sizeof(block_q8_0)), y + (int64_t) p*(2*QK8_0), stride_y, sum);
        }
    }
    if constexpr (L <= WARP_SIZE) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sum[t] = warp_reduce_sum<L>(sum[t]);
        }
        return lr == 0;
    } else {
        constexpr int NW = L/WARP_SIZE;
        __shared__ float part[NT][NW];
        const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sum[t] = warp_reduce_sum(sum[t]);
            if (threadIdx.x % WARP_SIZE == 0) {
                part[t][warp] = sum[t];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = part[t][0];
#pragma unroll
                for (int k = 1; k < NW; ++k) {
                    v += part[t][k];
                }
                sum[t] = v;
            }
        }
        return threadIdx.x == 0;
    }
}

template <int NT, int L>
static __device__ __forceinline__ void mmv_q8p_row(const uint8_t * __restrict__ x, const float * __restrict__ y,
        float * __restrict__ dst, const int npairs, const int64_t stride_row, const int stride_y, const int stride_dst,
        const int64_t row, const int64_t nrows) {
    float sum[NT];
    if (mmv_q8p_row_sum<NT, L>(x, y, npairs, stride_row, stride_y, row, nrows, sum) && row < nrows) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            dst[(int64_t) t*stride_dst + row] = sum[t];
        }
    }
}

// [TAG_HC_Q8P] Qwen4's hyper-connection mix at decode, the elementwise ops in the products' kernels:
//  - down-inject (rows: the low-rank lo, then the hc inject rows), SCALE 1/hc, SILU on the lo view:
//    dst_scale = s*(W y) (all rows: the inject view reads them later), dst_silu = silu of its first n_silu rows
//  - up (hc x n_embd rows) and the gated stream mean DSV4_HC_PRE:
//    dst[i, t] = s * sum_c x[i, c, t] * sigmoid((W y)[c*n_embd + i, t]), summed over c as dsv4_hc_pre does
template <int NT, int L>
__launch_bounds__(L < 64 ? 64 : L, 1)
static __global__ void mmv_q8p_scale_silu(const uint8_t * __restrict__ x, const float * __restrict__ y,
        float * __restrict__ dst_scale, float * __restrict__ dst_silu, const int npairs, const int64_t stride_row,
        const int stride_y, const int stride_scale, const int stride_silu, const int64_t nrows, const int64_t n_silu,
        const float scale) {
    constexpr int R = (L < 64 ? 64 : L)/L;
    const int64_t row = (int64_t) blockIdx.x*R + threadIdx.x/L;
    float sum[NT];
    if (mmv_q8p_row_sum<NT, L>(x, y, npairs, stride_row, stride_y, row, nrows, sum) && row < nrows) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = sum[t]*scale;
            dst_scale[(int64_t) t*stride_scale + row] = v;
            if (row < n_silu) {
                dst_silu[(int64_t) t*stride_silu + row] = ggml_cuda_op_silu_single(v);
            }
        }
    }
}

template <int NT, int L, int HC>
__launch_bounds__(64, 1)
static __global__ void mmv_q8p_hc_pre(const uint8_t * __restrict__ x, const float * __restrict__ y,
        const float * __restrict__ xs, float * __restrict__ dst, const int npairs, const int64_t stride_row,
        const int stride_y, const int64_t n_embd, const int64_t sx1, const int64_t sx2, const int64_t sd1, const float scale) {
    static_assert(L <= 64/HC && (64/L) % HC == 0, "a block holds whole embedding columns");
    constexpr int RB  = 64/L;  // rows per block
    constexpr int IPB = RB/HC; // embedding columns per block
    const int     slot = threadIdx.x / L;
    const int     k    = slot / HC;
    const int     c    = slot % HC;
    const int64_t i0   = (int64_t) blockIdx.x*IPB;
    float sum[NT];
    __shared__ float wv[NT][RB];
    if (mmv_q8p_row_sum<NT, L>(x, y, npairs, stride_row, stride_y, c*n_embd + i0 + k, HC*n_embd, sum)) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            wv[t][slot] = 1.0f / (1.0f + expf(-sum[t]));
        }
    }
    __syncthreads();
    if (threadIdx.x < IPB*NT) {
        const int kk = threadIdx.x % IPB;
        const int t  = threadIdx.x / IPB;
        const int64_t i = i0 + kk;
        float acc = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            acc += xs[i + ih*sx1 + t*sx2] * wv[t][kk*HC + ih];
        }
        dst[i + t*sd1] = scale*acc;
    }
}

template <int NT, int L>
__launch_bounds__(L < 64 ? 64 : L, 1)
static __global__ void mmv_q8p(const uint8_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int npairs, const int64_t stride_row, const int stride_y, const int stride_dst, const int64_t nrows) {
    constexpr int R = (L < 64 ? 64 : L)/L; // rows per block
    const int64_t row = (int64_t) blockIdx.x*R + threadIdx.x/L;
    mmv_q8p_row<NT, L>(x, y, dst, npairs, stride_row, stride_y, stride_dst, row, nrows);
}

struct mmv_q8p_group_args {
    const uint8_t * x         [GGML_CUDA_Q8_GROUP_MAX];
    float         * dst       [GGML_CUDA_Q8_GROUP_MAX];
    const float   * y         [GGML_CUDA_Q8_GROUP_MAX];
    int64_t         stride_row[GGML_CUDA_Q8_GROUP_MAX];
    int64_t         nrows     [GGML_CUDA_Q8_GROUP_MAX];
    int             stride_dst[GGML_CUDA_Q8_GROUP_MAX];
    int             stride_y  [GGML_CUDA_Q8_GROUP_MAX];
    int             blk_end   [GGML_CUDA_Q8_GROUP_MAX];
    int             n;
};

template <int NT, int L>
__launch_bounds__(L < 64 ? 64 : L, 1)
static __global__ void mmv_q8p_group(const mmv_q8p_group_args a, const int npairs) {
    constexpr int R = (L < 64 ? 64 : L)/L;
    const uint8_t * x  = a.x[0];
    float         * d  = a.dst[0];
    const float   * y  = a.y[0];
    int64_t         sr = a.stride_row[0];
    int64_t         nr = a.nrows[0];
    int             sd = a.stride_dst[0];
    int             sy = a.stride_y[0];
    int             b0 = 0;
#pragma unroll
    for (int k = 1; k < GGML_CUDA_Q8_GROUP_MAX; ++k) {
        if (k < a.n && (int) blockIdx.x >= a.blk_end[k - 1]) {
            x  = a.x[k];
            d  = a.dst[k];
            y  = a.y[k];
            sr = a.stride_row[k];
            nr = a.nrows[k];
            sd = a.stride_dst[k];
            sy = a.stride_y[k];
            b0 = a.blk_end[k - 1];
        }
    }
    const int64_t row = (int64_t) ((int) blockIdx.x - b0)*R + threadIdx.x/L;
    mmv_q8p_row<NT, L>(x, y, d, npairs, sr, sy, sd, row, nr);
}

static bool q8p_ok(const ggml_tensor * src0) {
    return (src0->ne[0]/QK8_0) % 2 == 0 && ((uintptr_t) src0->data) % 4 == 0 && src0->nb[1] % 4 == 0;
}

// RX 7900 XT (2026-12-13, test-mmv-cold, Qwen4's Q8_0 shapes streaming from VRAM): the kernel above is as fast or up to
// 9% faster wherever it runs (8192 x 256, 512 x 2048, 2048 x 512, 2048 x 4096, the 248320-row head); the pairs take the
// rows off its grain (260 x 8192: 5.0 us on MMVQ, 4.6 here; 10.6 / 7.1 at 2 columns)
static bool q8p_use(const ggml_tensor * src0) {
    return q8p_ok(src0) && src0->ne[1] % 8 != 0; // MMV_Q8_ROW_GRAIN (static_assert below)
}

// lanes per row: every pair of a row in flight at once up to 128 lanes; big matrices fewer, while >= 8192 warps remain
static int q8p_lanes(const int64_t npairs, const int64_t nrows) {
    int L = 4;
    while (L < 128 && 2*L <= npairs) {
        L *= 2;
    }
    while (L > 4 && nrows*(L/2)/WARP_SIZE >= 8192) {
        L /= 2;
    }
    return L;
}

static int q8p_rows_per_block(const int L) {
    return (L < 64 ? 64 : L)/L;
}

template <int NT>
static void mmv_q8p_launch(const int L, const int nblk, cudaStream_t stream, const uint8_t * x, const float * y, float * d,
        const int npairs, const int64_t stride_row, const int stride_y, const int stride_dst, const int64_t nrows) {
    switch (L) {
        case   4: mmv_q8p<NT,   4><<<nblk,  64, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        case   8: mmv_q8p<NT,   8><<<nblk,  64, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        case  16: mmv_q8p<NT,  16><<<nblk,  64, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        case  32: mmv_q8p<NT,  32><<<nblk,  64, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        case  64: mmv_q8p<NT,  64><<<nblk,  64, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        case 128: mmv_q8p<NT, 128><<<nblk, 128, 0, stream>>>(x, y, d, npairs, stride_row, stride_y, stride_dst, nrows); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int NT>
static void mmv_q8p_group_launch(const int L, const int nblk, cudaStream_t stream, const mmv_q8p_group_args & a, const int npairs) {
    switch (L) {
        case   4: mmv_q8p_group<NT,   4><<<nblk,  64, 0, stream>>>(a, npairs); break;
        case   8: mmv_q8p_group<NT,   8><<<nblk,  64, 0, stream>>>(a, npairs); break;
        case  16: mmv_q8p_group<NT,  16><<<nblk,  64, 0, stream>>>(a, npairs); break;
        case  32: mmv_q8p_group<NT,  32><<<nblk,  64, 0, stream>>>(a, npairs); break;
        case  64: mmv_q8p_group<NT,  64><<<nblk,  64, 0, stream>>>(a, npairs); break;
        case 128: mmv_q8p_group<NT, 128><<<nblk, 128, 0, stream>>>(a, npairs); break;
        default: GGML_ABORT("fatal error");
    }
}

static constexpr int MMV_Q8_NR        = 2; // rows per warp
static constexpr int MMV_Q8_WPB       = 4; // warps per block
static constexpr int MMV_Q8_MAX_COLS  = 2;
static constexpr int MMV_Q8_ROW_GRAIN = MMV_Q8_NR*MMV_Q8_WPB;
static_assert(MMV_Q8_ROW_GRAIN == 8, "q8p_use takes the rows off this grain");

bool ggml_cuda_mul_mat_q8_f32_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // RDNA3.0 only: measured on gfx1100 (Strix Halo, RDNA3.5, not yet)
    return GGML_CUDA_CC_IS_RDNA3_0(cc) &&
        src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= MMV_Q8_MAX_COLS &&
        src0->ne[0] % QK8_0 == 0 && src1->ne[0] == src0->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] &&
        (src0->ne[1] % MMV_Q8_ROW_GRAIN == 0 || q8p_ok(src0)) && src0->ne[1] < ((int64_t) 1 << 30) &&
        ggml_is_contiguous(src0) &&
        src1->nb[0] == sizeof(float) && (src1->nb[1]/sizeof(float)) % 4 == 0 && ((uintptr_t) src1->data) % 16 == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0;
}

template <int NT>
static void mmv_q8_launch(const int64_t nrows, cudaStream_t stream, const block_q8_0 * x, const float * y, float * d,
        const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst) {
    const dim3 grid((unsigned) (nrows/MMV_Q8_ROW_GRAIN), 1, 1);
    const dim3 block(WARP_SIZE, MMV_Q8_WPB, 1);
    mmv_q8_f32<NT, MMV_Q8_NR, 16><<<grid, block, 0, stream>>>(x, y, d, nblocks, stride_row, stride_y, stride_dst);
}

template <int NT>
static void mmv_q8_group_launch(const int nblk, cudaStream_t stream, const mmv_q8_group_args & a, const int nblocks) {
    const dim3 grid((unsigned) nblk, 1, 1);
    const dim3 block(WARP_SIZE, MMV_Q8_WPB, 1);
    mmv_q8_f32_group<NT, MMV_Q8_NR, 16><<<grid, block, 0, stream>>>(a, nblocks);
}

void ggml_cuda_mul_mat_q8_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int          nblocks    = (int) (src0->ne[0]/QK8_0);
    const int64_t      stride_row = src0->nb[1]/sizeof(block_q8_0);
    const int          stride_y   = (int) (src1->nb[1]/sizeof(float));
    const int          stride_dst = (int) (dst->nb[1]/sizeof(float));
    const int64_t      nrows      = src0->ne[1];
    const block_q8_0 * x          = (const block_q8_0 *) src0->data;
    const float      * y          = (const float *) src1->data;
    float            * d          = (float *) dst->data;
    cudaStream_t       stream     = ctx.stream();
    if (q8p_use(src0)) {
        const int npairs = nblocks/2;
        const int L      = q8p_lanes(npairs, nrows);
        const int R      = q8p_rows_per_block(L);
        const int nblk   = (int) ((nrows + R - 1)/R);
        switch (src1->ne[1]) {
            case 1: mmv_q8p_launch<1>(L, nblk, stream, (const uint8_t *) src0->data, y, d, npairs, src0->nb[1], stride_y, stride_dst, nrows); break;
            case 2: mmv_q8p_launch<2>(L, nblk, stream, (const uint8_t *) src0->data, y, d, npairs, src0->nb[1], stride_y, stride_dst, nrows); break;
            default: GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (src1->ne[1]) {
        case 1: mmv_q8_launch<1>(nrows, stream, x, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        case 2: mmv_q8_launch<2>(nrows, stream, x, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// [TAG_Q8_GLU]
bool ggml_cuda_mul_mat_q8_f32_glu_ok(const int cc, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    return up->op == GGML_OP_MUL_MAT && gate->op == GGML_OP_MUL_MAT && up->src[1] == gate->src[1] &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, up->src[0], up->src[1], up) &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, gate->src[0], gate->src[1], gate) &&
        ggml_are_same_shape(up->src[0], gate->src[0]) && up->src[0]->nb[1] == gate->src[0]->nb[1] &&
        up->src[0]->ne[1] % MMV_Q8_WPB == 0 &&
        glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->src[0] == gate && glu->src[1] == up &&
        ggml_get_op_params_i32(glu, 1) == 0 && glu->type == GGML_TYPE_F32 && ggml_are_same_shape(glu, up) &&
        glu->nb[0] == sizeof(float) && glu->nb[1] == up->nb[1];
}

void ggml_cuda_mul_mat_q8_f32_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    const ggml_tensor * src1       = up->src[1];
    const int           nblocks    = (int) (up->src[0]->ne[0]/QK8_0);
    const int64_t       stride_row = up->src[0]->nb[1]/sizeof(block_q8_0);
    const int           stride_y   = (int) (src1->nb[1]/sizeof(float));
    const int           stride_dst = (int) (glu->nb[1]/sizeof(float));
    const dim3 grid((unsigned) (up->src[0]->ne[1]/MMV_Q8_WPB), 1, 1);
    const dim3 block(WARP_SIZE, MMV_Q8_WPB, 1);
    const block_q8_0 * xg = (const block_q8_0 *) gate->src[0]->data;
    const block_q8_0 * xu = (const block_q8_0 *) up->src[0]->data;
    const float      * y  = (const float *) src1->data;
    float            * d  = (float *) glu->data;
    cudaStream_t stream = ctx.stream();
    switch (src1->ne[1]) {
        case 1: mmv_q8_f32_glu<1><<<grid, block, 0, stream>>>(xg, xu, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        case 2: mmv_q8_f32_glu<2><<<grid, block, 0, stream>>>(xg, xu, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mul_mat_q8_f32_group_ok(const int cc, const ggml_tensor * a, const ggml_tensor * b, const bool same_src1) {
    return a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT && (!same_src1 || a->src[1] == b->src[1]) &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a) &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, b->src[0], b->src[1], b) &&
        a->src[0]->ne[0] == b->src[0]->ne[0] && a->src[1]->ne[1] == b->src[1]->ne[1] &&
        q8p_use(a->src[0]) == q8p_use(b->src[0]) &&
        (q8p_use(a->src[0]) || (a->src[0]->ne[1] % MMV_Q8_ROW_GRAIN == 0 && b->src[0]->ne[1] % MMV_Q8_ROW_GRAIN == 0));
}

void ggml_cuda_mul_mat_q8_f32_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_Q8_GROUP_MAX);
    const int ncols = (int) dsts[0]->src[1]->ne[1];
    if (q8p_use(dsts[0]->src[0])) {
        // one lane count for the launch: the one of the largest product
        const int npairs = (int) (dsts[0]->src[0]->ne[0]/QK8_0/2);
        int64_t   maxrows = 0;
        for (int k = 0; k < n; ++k) {
            maxrows = std::max(maxrows, dsts[k]->src[0]->ne[1]);
        }
        const int L = q8p_lanes(npairs, maxrows);
        const int R = q8p_rows_per_block(L);
        mmv_q8p_group_args a = {};
        a.n = n;
        int nblk = 0;
        for (int k = 0; k < n; ++k) {
            const ggml_tensor * dst  = dsts[k];
            const ggml_tensor * src0 = dst->src[0];
            const ggml_tensor * src1 = dst->src[1];
            GGML_ASSERT(src1->ne[1] == ncols && src0->ne[0] == dsts[0]->src[0]->ne[0] && q8p_use(src0));
            a.x[k]          = (const uint8_t *) src0->data;
            a.dst[k]        = (float *) dst->data;
            a.y[k]          = (const float *) src1->data;
            a.stride_row[k] = src0->nb[1];
            a.nrows[k]      = src0->ne[1];
            a.stride_dst[k] = (int) (dst->nb[1]/sizeof(float));
            a.stride_y[k]   = (int) (src1->nb[1]/sizeof(float));
            nblk           += (int) ((src0->ne[1] + R - 1)/R);
            a.blk_end[k]    = nblk;
        }
        cudaStream_t stream = ctx.stream();
        switch (ncols) {
            case 1: mmv_q8p_group_launch<1>(L, nblk, stream, a, npairs); break;
            case 2: mmv_q8p_group_launch<2>(L, nblk, stream, a, npairs); break;
            default: GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    mmv_q8_group_args a = {};
    a.n = n;
    int nblk = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * dst  = dsts[k];
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        GGML_ASSERT(src1->ne[1] == ncols && src0->ne[0] == dsts[0]->src[0]->ne[0] && src0->ne[1] % MMV_Q8_ROW_GRAIN == 0);
        a.x[k]          = (const block_q8_0 *) src0->data;
        a.dst[k]        = (float *) dst->data;
        a.y[k]          = (const float *) src1->data;
        a.stride_row[k] = src0->nb[1]/sizeof(block_q8_0);
        a.stride_dst[k] = (int) (dst->nb[1]/sizeof(float));
        a.stride_y[k]   = (int) (src1->nb[1]/sizeof(float));
        nblk           += (int) (src0->ne[1]/MMV_Q8_ROW_GRAIN);
        a.blk_end[k]    = nblk;
    }
    const int    nblocks = (int) (dsts[0]->src[0]->ne[0]/QK8_0);
    cudaStream_t stream  = ctx.stream();
    switch (ncols) {
        case 1: mmv_q8_group_launch<1>(nblk, stream, a, nblocks); break;
        case 2: mmv_q8_group_launch<2>(nblk, stream, a, nblocks); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// [TAG_F32_PAIR] two F32 products on the same activations in one launch, a block of L lanes per row: the rows of a, then
// those of b. Qwen4's router (2048 x 256, F32) and its shared-expert gate (2048 x 1) read the same normed hidden state:
// on MMVF the router took 256 threads per row on 8-byte loads and a block-wide sum (4.7 us, 449 GB/s streaming from
// VRAM), the gate a launch of its own.
template <int NT, int L>
__launch_bounds__(L, 1)
static __global__ void mmv_f32_pair(const float * __restrict__ xa, const float * __restrict__ xb, const float * __restrict__ y,
        float * __restrict__ da, float * __restrict__ db, const int k4, const int64_t sra, const int64_t srb, const int na,
        const int stride_y, const int sda, const int sdb) {
    const int     blk  = blockIdx.x;
    const bool    in_a = blk < na;
    const int64_t row  = in_a ? blk : blk - na;
    const float4 * x4  = (const float4 *) (in_a ? xa + row*sra : xb + row*srb);

    float sum[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        sum[t] = 0.0f;
    }
#pragma unroll 4
    for (int i = threadIdx.x; i < k4; i += L) {
        const float4 w = x4[i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 v = ((const float4 *) (y + (int64_t) t*stride_y))[i];
            sum[t] += w.x*v.x + w.y*v.y + w.z*v.z + w.w*v.w;
        }
    }
    constexpr int NW = L/WARP_SIZE;
    __shared__ float part[NT][NW];
    const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        sum[t] = warp_reduce_sum(sum[t]);
        if (threadIdx.x % WARP_SIZE == 0) {
            part[t][warp] = sum[t];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float *   d  = in_a ? da : db;
        const int sd = in_a ? sda : sdb;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = part[t][0];
#pragma unroll
            for (int k = 1; k < NW; ++k) {
                v += part[t][k];
            }
            d[(int64_t) t*sd + row] = v;
        }
    }
}

static constexpr int F32_PAIR_LANES = 64;

static bool f32_pair_operand_ok(const ggml_tensor * mm) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    return mm->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] % 4 == 0 && w->nb[1] % 16 == 0 &&
        ((uintptr_t) w->data) % 16 == 0 &&
        y->ne[0] == w->ne[0] && y->ne[1] >= 1 && y->ne[1] <= 2 && y->ne[2] == 1 && y->ne[3] == 1 && y->nb[0] == sizeof(float) &&
        y->nb[1] % 16 == 0 && ((uintptr_t) y->data) % 16 == 0 &&
        mm->nb[0] == sizeof(float) && mm->nb[1] % sizeof(float) == 0 && mm->ne[2] == 1 && mm->ne[3] == 1;
}

bool ggml_cuda_f32_pair_ok(const int cc, const ggml_tensor * a, const ggml_tensor * b) {
    return GGML_CUDA_CC_IS_RDNA3_0(cc) && f32_pair_operand_ok(a) && f32_pair_operand_ok(b) && a->src[1] == b->src[1] &&
        a->src[0]->ne[0] == b->src[0]->ne[0] && a->src[0]->ne[1] + b->src[0]->ne[1] < ((int64_t) 1 << 30);
}

bool ggml_cuda_try_f32_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * a = cgraph->nodes[i];
    const ggml_tensor * b = cgraph->nodes[i + 1];
    if (!ggml_cuda_f32_pair_ok(cc, a, b)) {
        return false;
    }
    // no output may overlap the input or the other output (graph_optimize's alloc deps keep them apart)
    const auto overlap = [](const ggml_tensor * x, const ggml_tensor * z) {
        const char * x0 = (const char *) x->data;
        const char * z0 = (const char *) z->data;
        return x0 < z0 + ggml_nbytes(z) && z0 < x0 + ggml_nbytes(x);
    };
    if (overlap(a, a->src[1]) || overlap(b, a->src[1]) || overlap(a, b)) {
        return false;
    }
    const ggml_tensor * y = a->src[1];
    const int     k4  = (int) (a->src[0]->ne[0]/4);
    const int     na  = (int) a->src[0]->ne[1];
    const int     nb  = (int) b->src[0]->ne[1];
    const float * xa  = (const float *) a->src[0]->data;
    const float * xb  = (const float *) b->src[0]->data;
    const float * yv  = (const float *) y->data;
    float *       da  = (float *) a->data;
    float *       db  = (float *) b->data;
    const int64_t sra = a->src[0]->nb[1]/sizeof(float);
    const int64_t srb = b->src[0]->nb[1]/sizeof(float);
    const int     sy  = (int) (y->nb[1]/sizeof(float));
    const int     sda = (int) (a->nb[1]/sizeof(float));
    const int     sdb = (int) (b->nb[1]/sizeof(float));
    cudaStream_t  stream = ctx.stream();
    constexpr int L = F32_PAIR_LANES;
    if (y->ne[1] == 1) {
        mmv_f32_pair<1, L><<<na + nb, L, 0, stream>>>(xa, xb, yv, da, db, k4, sra, srb, na, sy, sda, sdb);
    } else {
        mmv_f32_pair<2, L><<<na + nb, L, 0, stream>>>(xa, xb, yv, da, db, k4, sra, srb, na, sy, sda, sdb);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool q8_group_is_weight(const ggml_tensor * t) {
    return t->buffer != nullptr && t->view_src == nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

int ggml_cuda_q8_group_reorder(const int cc, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    // [TAG_HC_Q8P] the index of the gated stream mix that fuses with the product at idx (ggml_cuda_try_fuse_hc_q8p), -1 if none
    const auto hc_pre_of = [cc, cgraph](const int idx) {
        const ggml_tensor * t = cgraph->nodes[idx];
        if (t->op != GGML_OP_MUL_MAT) {
            return -1;
        }
        int j = idx + 1;
        while (j < cgraph->n_nodes && j <= idx + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        return j < cgraph->n_nodes && j <= idx + 4 && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE &&
            ggml_cuda_hc_up_pre_ok(cc, t, cgraph->nodes[j]) ? j : -1;
    };
    // a product whose next node is a GLU or a bias ADD on it stays where it is: those fuse with the product, as does the
    // HC stream mix behind its views
    const auto fused_with_next = [cgraph, &hc_pre_of](const int idx) {
        if (idx + 1 >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * n = cgraph->nodes[idx + 1];
        const ggml_tensor * t = cgraph->nodes[idx];
        if ((n->op == GGML_OP_GLU || n->op == GGML_OP_ADD) && (n->src[0] == t || n->src[1] == t)) {
            return true;
        }
        return hc_pre_of(idx) >= 0;
    };
    // the fused up product reads its activations while the kernel writes the stream mix: keep them alive until the mix is
    // allocated, or the allocator may hand their memory to it (the fusion's memory check then refuses it)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const int j = hc_pre_of(i);
        if (j >= 0) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], cgraph->nodes[j]);
            params->add_alloc_dep(params->user_data, cgraph->nodes[j]->src[0], cgraph->nodes[j]);
        }
    }
    // [TAG_Q8_GLU] the fused gate/up reads the activations while it writes the GLU: keep them alive until the GLU is
    // allocated. Once the pair below moved the shared-expert gate up to the router, the shared expert's products were the
    // last readers of its input, and in one of Qwen4's 40 layers the allocator gave that memory to the GLU (the fusion then
    // refused the overlap)
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        ggml_tensor * glu = cgraph->nodes[i + 2];
        if (glu->op == GGML_OP_GLU && glu->src[0] != nullptr && glu->src[1] != nullptr &&
                ((glu->src[0] == cgraph->nodes[i] && glu->src[1] == cgraph->nodes[i + 1]) ||
                 (glu->src[0] == cgraph->nodes[i + 1] && glu->src[1] == cgraph->nodes[i])) &&
                ggml_cuda_mul_mat_q8_f32_glu_ok(cc, glu->src[1], glu->src[0], glu)) {
            params->add_alloc_dep(params->user_data, glu->src[1]->src[1], glu);
        }
    }
    int n_groups = 0;
    // [TAG_F32_PAIR] a small F32 product (at most 8 rows) on the activations of a bigger one (at least 32 rows) moves
    // behind it; it needs nothing else, so the order stays valid
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || a->src[0]->type != GGML_TYPE_F32 || a->src[0]->ne[1] < 32 || !q8_group_is_weight(a->src[0]) ||
                fused_with_next(i)) {
            continue;
        }
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 256; ++j) {
            ggml_tensor * b = cgraph->nodes[j];
            if (b->op != GGML_OP_MUL_MAT || b->src[1] != a->src[1] || b->src[0]->ne[1] > 8 || !q8_group_is_weight(b->src[0]) ||
                    !ggml_cuda_f32_pair_ok(cc, a, b)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
            // the launch reads the activations while it writes both outputs
            params->add_alloc_dep(params->user_data, a->src[1], b);
            params->add_alloc_dep(params->user_data, a, b);
            n_groups++;
            i++;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || !ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a) || !q8_group_is_weight(a->src[0]) ||
                fused_with_next(i)) {
            continue;
        }
        // a later product joins when its activations are ready at node i: the same activations as a, or other ones that
        // no node between computes or writes in place (e.g. the q, k and v inputs of a looped layer, each with its own
        // gate). A product needs nothing else (its weights are leaves), so moving it up keeps a valid order.
        int k = 1;
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 512 && k < GGML_CUDA_Q8_GROUP_MAX; ++j) {
            ggml_tensor * b = cgraph->nodes[j];
            if (b->op != GGML_OP_MUL_MAT || !q8_group_is_weight(b->src[0]) || !ggml_cuda_mul_mat_q8_f32_group_ok(cc, a, b, false) ||
                    fused_with_next(j)) {
                continue;
            }
            bool ready = true;
            if (b->src[1] != a->src[1]) {
                const ggml_tensor * y  = b->src[1];
                const ggml_tensor * yr = y->view_src ? y->view_src : y;
                for (int q = i; q < j && ready; ++q) {
                    const ggml_tensor * nq = cgraph->nodes[q];
                    ready = nq != yr && (nq != y || ggml_cuda_is_view_or_noop(y)) &&
                        !(nq->view_src == yr && !ggml_cuda_is_view_or_noop(nq));
                }
            }
            if (ready) {
                std::rotate(cgraph->nodes + i + k, cgraph->nodes + j, cgraph->nodes + j + 1);
                k++;
            }
        }
        if (k > 1) {
            // the launch reads every input while it writes every output: keep the inputs and the earlier outputs alive
            // until the last output is allocated, so the allocator cannot hand their memory to a later output
            ggml_tensor * last = cgraph->nodes[i + k - 1];
            for (int q = i; q < i + k; ++q) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[q]->src[1], last);
                if (q < i + k - 1) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[q], last);
                }
            }
            n_groups++;
            i += k - 1;
        }
    }
    return n_groups;
}

int ggml_cuda_try_q8_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_MUL_MAT || !ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a)) {
        return 0;
    }
    int k = 1;
    while (k < GGML_CUDA_Q8_GROUP_MAX && i + k < cgraph->n_nodes && ggml_cuda_mul_mat_q8_f32_group_ok(cc, a, cgraph->nodes[i + k], false)) {
        k++;
    }
    if (k < 2) {
        return 0;
    }
    // no output may overlap an input or another output (the alloc deps of graph_optimize keep them apart; this guards
    // graphs it did not see)
    const auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    for (int q = 0; q < k; ++q) {
        for (int r = 0; r < k; ++r) {
            if (overlap(cgraph->nodes[i + q], cgraph->nodes[i + r]->src[1])) {
                return 0;
            }
        }
        for (int r = 0; r < q; ++r) {
            if (overlap(cgraph->nodes[i + q], cgraph->nodes[i + r])) {
                return 0;
            }
        }
    }
    ggml_cuda_mul_mat_q8_f32_group(ctx, cgraph->nodes + i, k);
    return k - 1;
}

// [TAG_HC_Q8P]
static bool hc_q8p_product_ok(const int cc, const ggml_tensor * mm) {
    return mm->op == GGML_OP_MUL_MAT && ggml_cuda_mul_mat_q8_f32_supported(cc, mm->src[0], mm->src[1], mm) && q8p_ok(mm->src[0]) &&
        ggml_is_contiguous(mm);
}

bool ggml_cuda_hc_down_silu_ok(const int cc, const ggml_tensor * mm, const ggml_tensor * sc, const ggml_tensor * silu) {
    if (!hc_q8p_product_ok(cc, mm) || sc->op != GGML_OP_SCALE || sc->src[0] != mm || !ggml_is_contiguous(sc) ||
            !ggml_are_same_shape(sc, mm) || sc->type != GGML_TYPE_F32) {
        return false;
    }
    float s, b;
    memcpy(&s, (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) sc->op_params + 1, sizeof(float));
    if (b != 0.0f) {
        return false;
    }
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(silu)) {
        return false;
    }
    const ggml_tensor * v = silu->src[0];
    return v->view_src == sc && v->view_offs == 0 && v->type == GGML_TYPE_F32 && v->nb[0] == sizeof(float) &&
        v->ne[0] <= sc->ne[0] && v->ne[1] == sc->ne[1] && v->ne[2] == 1 && v->ne[3] == 1 && (v->ne[1] == 1 || v->nb[1] == sc->nb[1]);
}

void ggml_cuda_hc_down_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * sc, ggml_tensor * silu) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t nrows  = src0->ne[1];
    const int     npairs = (int) (src0->ne[0]/QK8_0/2);
    const int     L      = q8p_lanes(npairs, nrows);
    const int     R      = q8p_rows_per_block(L);
    const int     nblk   = (int) ((nrows + R - 1)/R);
    float s;
    memcpy(&s, (const float *) sc->op_params + 0, sizeof(float));
    const uint8_t * x  = (const uint8_t *) src0->data;
    const float   * y  = (const float *) src1->data;
    float         * ds = (float *) sc->data;
    float         * df = (float *) silu->data;
    const int sy = (int) (src1->nb[1]/sizeof(float));
    const int ss = (int) (sc->nb[1]/sizeof(float));
    const int sf = (int) (silu->nb[1]/sizeof(float));
    const int64_t nsilu = silu->ne[0];
    cudaStream_t stream = ctx.stream();
#define HC_DS_LAUNCH(NT, LL) mmv_q8p_scale_silu<NT, LL><<<nblk, LL < 64 ? 64 : LL, 0, stream>>>(x, y, ds, df, npairs, src0->nb[1], sy, ss, sf, nrows, nsilu, s)
#define HC_DS_SWITCH(NT) switch (L) { case 4: HC_DS_LAUNCH(NT, 4); break; case 8: HC_DS_LAUNCH(NT, 8); break; case 16: HC_DS_LAUNCH(NT, 16); break; \
        case 32: HC_DS_LAUNCH(NT, 32); break; case 64: HC_DS_LAUNCH(NT, 64); break; case 128: HC_DS_LAUNCH(NT, 128); break; default: GGML_ABORT("fatal error"); }
    if (src1->ne[1] == 1) {
        HC_DS_SWITCH(1)
    } else {
        HC_DS_SWITCH(2)
    }
#undef HC_DS_SWITCH
#undef HC_DS_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

static constexpr int HC_Q8P_HC = 4;

bool ggml_cuda_hc_up_pre_ok(const int cc, const ggml_tensor * mm, const ggml_tensor * pre) {
    if (!hc_q8p_product_ok(cc, mm) || pre->op != GGML_OP_DSV4_HC_PRE || pre->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }
    const ggml_tensor * xs = pre->src[0];
    const ggml_tensor * g  = pre->src[1];
    const int64_t n_embd = xs->ne[0];
    const int64_t hc     = xs->ne[1];
    const int64_t nt     = xs->ne[2];
    const int     npairs = (int) (mm->src[0]->ne[0]/QK8_0/2);
    const int     L      = q8p_lanes(npairs, mm->src[0]->ne[1]);
    // the gate is the product reshaped to [n_embd, hc, nt]; x and the output plain F32 rows
    return hc == HC_Q8P_HC && (g == mm || g->view_src == mm) && g->view_offs == 0 && ggml_is_contiguous(g) &&
        ggml_nelements(g) == ggml_nelements(mm) && g->ne[0] == n_embd && g->ne[1] == hc && g->ne[2] == nt &&
        mm->ne[0] == n_embd*hc && mm->ne[1] == nt && nt <= 2 &&
        xs->type == GGML_TYPE_F32 && xs->nb[0] == sizeof(float) && xs->nb[1] % sizeof(float) == 0 && xs->nb[2] % sizeof(float) == 0 &&
        pre->nb[0] == sizeof(float) && pre->ne[0] == n_embd && pre->ne[1] == nt &&
        L <= 64/HC_Q8P_HC && n_embd % ((64/L)/HC_Q8P_HC) == 0;
}

void ggml_cuda_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * xs   = pre->src[0];
    const int64_t n_embd = xs->ne[0];
    const int     npairs = (int) (src0->ne[0]/QK8_0/2);
    const int     L      = q8p_lanes(npairs, src0->ne[1]);
    const int     nblk   = (int) (n_embd/((64/L)/HC_Q8P_HC));
    const float   s      = ggml_get_op_params_f32(pre, 0);
    const uint8_t * x  = (const uint8_t *) src0->data;
    const float   * y  = (const float *) src1->data;
    const float   * xp = (const float *) xs->data;
    float         * d  = (float *) pre->data;
    const int     sy  = (int) (src1->nb[1]/sizeof(float));
    const int64_t sx1 = xs->nb[1]/sizeof(float);
    const int64_t sx2 = xs->nb[2]/sizeof(float);
    const int64_t sd1 = pre->nb[1]/sizeof(float);
    cudaStream_t stream = ctx.stream();
#define HC_UP_LAUNCH(NT, LL) mmv_q8p_hc_pre<NT, LL, HC_Q8P_HC><<<nblk, 64, 0, stream>>>(x, y, xp, d, npairs, src0->nb[1], sy, n_embd, sx1, sx2, sd1, s)
#define HC_UP_SWITCH(NT) switch (L) { case 4: HC_UP_LAUNCH(NT, 4); break; case 8: HC_UP_LAUNCH(NT, 8); break; case 16: HC_UP_LAUNCH(NT, 16); break; \
        default: GGML_ABORT("fatal error"); }
    if (src1->ne[1] == 1) {
        HC_UP_SWITCH(1)
    } else {
        HC_UP_SWITCH(2)
    }
#undef HC_UP_SWITCH
#undef HC_UP_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
