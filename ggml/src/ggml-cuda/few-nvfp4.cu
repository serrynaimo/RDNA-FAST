// ROCmFPX [TAG_FEW_NVFP4] NVFP4 weights (E2M1 codes, a UE4M3 scale per 16 values) times columns of activations as f16 WMMA.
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
// On RDNA4 (WF16_GFX12, see wmma-f16.cuh) a lane holds 8 values of K, the half h another 8 than the other
// half, and which ones is free as long as A and B agree. So half h decodes the groups 2h and 2h + 1 as well and takes them in two
// steps of 8 values each: as many WMMAs and codes per lane as on RDNA3, and nothing to swap.
//
// Up to 16 columns the weights come from VRAM as fast as they are used: the big matrices load the codes of a warp's next block
// before the work on the current one (ahead), and the activations of the other half come from the other half too instead of a
// second load. Measure that on a whole model or on a matrix over 80 MB: smaller ones repeat out of the Infinity Cache, there
// it looked slower. Whole passes of Muse Glimmer 1.5 30B (RX 7900 XT, 2026-12-24, 16 columns): 35.5 -> 31.9 ms, Q4_K 34.8.
// From 17 columns on a CUDA block takes 2 or 4 groups of 16 columns, which share the decoded weights.
//
// [TAG_NVFP4_TILES] In the file the 36-byte blocks of a row follow each other, so the lanes of a warp read 16 places that are a row
// apart. The tiled layout keeps the 512 bytes of codes that a warp reads in one step together, and their 64 bytes of scales. Whole passes of the same model
// (2026-12-25), file / tiled in ms: 1 column 23.3 / 23.3, 4 29.7 / 28.0, 8 30.5 / 28.8, 16 31.7 / 29.6, 32 44.9 / 43.8, 64 65.1 / 65.0,
// 256 225 / 207, 512 491 / 380, 1024 869 / 742 (the file layout with the WMMA GEMM from 512 columns on).

#include "few-nvfp4.cuh"
#include "wmma-f16.cuh"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#if defined(GGML_USE_HIP)
typedef uint32_t fn_u32x4  __attribute__((ext_vector_type(4)));
typedef _Float16 fn_half2  __attribute__((ext_vector_type(2)));
typedef _Float16 fn_half16 __attribute__((ext_vector_type(16)));
typedef uint32_t fn_u32x8  __attribute__((ext_vector_type(8)));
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

#if defined(WF16_AVAILABLE)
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

// 16 rows in the tiled layout (ggml_cuda_nvfp4_tiles): first the codes, 512 bytes per block of 64 values, 16 bytes with the
// groups 0 and 1 of each row, then 16 bytes with the groups 2 and 3 of each row, then the scales, 4 bytes per row and block
struct fn_tile {
    const fn_u32x4 * q;
    const uint32_t * d;
    __device__ __forceinline__ fn_tile(const char * x, const int row, const int nrows, const int nblocks, const int64_t stride_row) {
        q = (const fn_u32x4 *) (x + int64_t(min(row, nrows - FN_NROWS))*stride_row);
        d = (const uint32_t *) (q + int64_t(nblocks)*(2*FN_NROWS));
    }
};

#endif // defined(WF16_AVAILABLE)

// A CUDA block has nmt tiles of 16 rows and ncg groups of 16 columns. half: at most 8 columns. ahead: see above.
// blockIdx: the row tiles, the column groups from col0 on, the channel
template <int ncg, bool half, int nmt, bool ahead, bool tiled>
__launch_bounds__(FN_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_few_nvfp4(const char * x, const half2 * y_ptr, const float * x_scale, float * dst,
        const int nblocks, const int nrows_x, const int ncols, const int col0, const int64_t stride_row_x, const int64_t stride_col_dst,
        const int nchannels, const int channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_dst) {
#if defined(WF16_AVAILABLE)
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

    // tiled: the scales (4 per row) and codes (16 bytes per half and row) of a block lie together, see fn_tile
    const uint32_t * xd[nmt];
    const uint32_t * xq[nmt];
#pragma unroll
    for (int t = 0; t < nmt; ++t) {
        if constexpr (tiled) {
            const fn_tile xt(x, row0 + t*FN_NROWS, nrows_x, nblocks, stride_row_x);
            xd[t] = xt.d + l;
            xq[t] = (const uint32_t *) (xt.q + 16*h + l);
        } else {
            xd[t] = (const uint32_t *) (x + int64_t(min(row0 + t*FN_NROWS + l, nrows_x - 1))*stride_row_x);
            xq[t] = xd[t] + 1 + 4*h;
        }
    }

    wf16_sums acc[nmt][ncg] = {};

    // the scales and codes of the groups 2h and 2h + 1 of a block
    struct fn_codes {
        uint32_t d[nmt];
        uint32_t q[nmt][4];
    };
    const auto load_x = [&](const int kb, fn_codes & c) {
#pragma unroll
        for (int t = 0; t < nmt; ++t) {
            constexpr int sd = tiled ? FN_NROWS : int(sizeof(block_nvfp4)/4);
            constexpr int sq = tiled ? 2*FN_NROWS*4 : int(sizeof(block_nvfp4)/4);
            c.d[t] = xd[t][kb*sd] >> (16*h);
            const uint32_t * q = xq[t] + kb*sq;
            if constexpr (tiled) {
                const fn_u32x4 v = *(const fn_u32x4 *) q;
                c.q[t][0] = v[0]; c.q[t][1] = v[1]; c.q[t][2] = v[2]; c.q[t][3] = v[3];
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c.q[t][i] = q[i];
                }
            }
        }
    };
#if defined(WF16_GFX12)
    const auto vec_dot = [&](const int kb, const fn_codes & x) {
        const fn_u32x4 * yb = y + int64_t(kb)*(FN_NGROUP*yg);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            fn_u32x8 b[nmt];
#pragma unroll
            for (int t = 0; t < nmt; ++t) {
                b[t] = fn_decode16(x.q[t][2*g + 0], x.q[t][2*g + 1], (x.d[t] >> (8*g)) & 0x7Fu);
            }
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const fn_u32x4 * ya = yb + (2*h + g)*yg + c*(2*FN_NCOLS);
                const fn_u32x4   a0 = ya[0];
                const fn_u32x4   a1 = ya[1];
#pragma unroll
                for (int t = 0; t < nmt; ++t) {
                    acc[t][c] = wf16_mma(a0, __builtin_shufflevector(b[t], b[t], 0, 1, 2, 3), acc[t][c]);
                    acc[t][c] = wf16_mma(a1, __builtin_shufflevector(b[t], b[t], 4, 5, 6, 7), acc[t][c]);
                }
            }
        }
    };
#else
    const auto load_own   = [&](const fn_u32x4 * yb, const int g, const int c) { return wf16_load(yb + (2*h + g)*yg + c*(2*FN_NCOLS), h); };
    const auto load_other = [&](const fn_u32x4 * yb, const int g, const int c, const wf16_frag & own) {
        return ahead ? __builtin_bit_cast(wf16_frag, fn_swap_halves(__builtin_bit_cast(fn_u32x8, own))) : wf16_load(yb + (2*(1 - h) + g)*yg + c*(2*FN_NCOLS), h);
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
                const wf16_frag a_own   = load_own(yb, g, c);
                const wf16_frag a_other = load_other(yb, g, c, a_own);
#pragma unroll
                for (int t = 0; t < nmt; ++t) {
                    acc[t][c] = wf16_mma(a_own,   __builtin_bit_cast(wf16_frag, b_own[t]),   acc[t][c]);
                    acc[t][c] = wf16_mma(a_other, __builtin_bit_cast(wf16_frag, b_other[t]), acc[t][c]);
                }
            }
        }
    };
#endif // defined(WF16_GFX12)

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

    // reduce the sums over the warps. half: the columns 0-7 are 4 sums of each lane, on RDNA4 all 8 of the lanes 0-15
#if defined(WF16_GFX12)
    constexpr int nv = 8;
    constexpr int nl = half ? 16 : WARP_SIZE;
#else
    constexpr int nv = half ? 4 : 8;
    constexpr int nl = WARP_SIZE;
#endif // defined(WF16_GFX12)
    float * buf_sum = buf_sum_few_nvfp4;
    if (threadIdx.y > 0 && (nl == WARP_SIZE || lane < nl)) {
#pragma unroll
        for (int t = 0; t < nmt; ++t) {
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
#pragma unroll
                for (int v = 0; v < nv; ++v) {
                    buf_sum[((((threadIdx.y - 1)*nmt + t)*ncg + c)*nv + v)*nl + lane] = acc[t][c][v];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0 || (nl < WARP_SIZE && lane >= nl)) {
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
                    sum += buf_sum[(((w*nmt + t)*ncg + c)*nv + v)*nl + lane];
                }
                const int j = c*FN_NCOLS + wf16_row(h, v);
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
#endif // defined(WF16_AVAILABLE)
}

// Tiled weights times 1 or 2 columns: the f16 weights times the f32 activations, nothing to convert before. A block has 16 rows, a
// lane the half of each block that it holds in the other kernels.
template <int ncols>
__launch_bounds__(FN_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_vec_nvfp4_tiled(const char * x, const float * y, const float * x_scale, float * dst,
        const int nblocks, const int nrows_x, const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst) {
#if defined(WF16_AVAILABLE)
    extern __shared__ float buf_sum_few_nvfp4[];

    const int lane = threadIdx.x;
    const int l    = lane % 16;
    const int h    = lane / 16;
    const int row0 = blockIdx.x*FN_NROWS;

    const fn_tile xt(x, row0, nrows_x, nblocks, stride_row_x);
    const uint32_t * xd = xt.d + l;
    const fn_u32x4 * xq = xt.q + 16*h + l;

    float acc[ncols] = {};
    for (int kb = threadIdx.y; kb < nblocks; kb += FN_NWARPS) {
        const uint32_t d = xd[kb*FN_NROWS];
        const fn_u32x4 q = xq[kb*(2*FN_NROWS)];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const fn_half16 w = __builtin_bit_cast(fn_half16, fn_decode16(q[2*g + 0], q[2*g + 1], (d >> (16*h + 8*g)) & 0x7Fu));
#pragma unroll
            for (int c = 0; c < ncols; ++c) {
                const float4 * yb = (const float4 *) (y + c*stride_col_y) + (kb*FN_NGROUP + 2*h + g)*4;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = yb[i];
                    acc[c] = fmaf((float) w[4*i + 0], v.x, acc[c]);
                    acc[c] = fmaf((float) w[4*i + 1], v.y, acc[c]);
                    acc[c] = fmaf((float) w[4*i + 2], v.z, acc[c]);
                    acc[c] = fmaf((float) w[4*i + 3], v.w, acc[c]);
                }
            }
        }
    }

    // reduce the sums over the halves and warps
    float * buf_sum = buf_sum_few_nvfp4;
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        buf_sum[(threadIdx.y*ncols + c)*WARP_SIZE + lane] = acc[c];
    }
    __syncthreads();
    if (threadIdx.y > 0 || h > 0) {
        return;
    }
    const float scale = x_scale ? *x_scale : 1.0f;
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < FN_NWARPS; ++w) {
            sum += buf_sum[(w*ncols + c)*WARP_SIZE + l] + buf_sum[(w*ncols + c)*WARP_SIZE + 16 + l];
        }
        dst[c*stride_col_dst + row0 + l] = scale*sum;
    }
#else
    GGML_UNUSED_VARS(x, y, x_scale, dst, nblocks, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif // defined(WF16_AVAILABLE)
}

// Tiled weights times 256 columns per block: its 4 warps work on the same 4 tiles of 16 rows and all of K, with 64 columns each.
// Each warp decodes one tile of a block of 64 values into the shared memory for all of them. Two buffers: the next block is
// decoded while the current one is used, its codes were loaded one step before.
static constexpr int FN_SHARED_NMT = FN_NWARPS;
static constexpr int FN_SHARED_NCG = 4;
static constexpr int FN_SHARED_BUF = FN_SHARED_NMT*QK_NVFP4*FN_NROWS*sizeof(half); // bytes per block of 64 values

__launch_bounds__(FN_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_shared_nvfp4_tiled(const char * x, const half2 * y_ptr, const float * x_scale, float * dst,
        const int nblocks, const int nrows_x, const int ncols, const int64_t stride_row_x, const int64_t stride_col_dst) {
#if defined(WF16_AVAILABLE)
    extern __shared__ __align__(16) fn_u32x4 buf_x_few_nvfp4[];
    constexpr int nmt = FN_SHARED_NMT;
    constexpr int ncg = FN_SHARED_NCG;

    const int warp = threadIdx.y;
    const int l    = threadIdx.x % 16;
    const int h    = threadIdx.x / 16;
    const int row0 = blockIdx.x*(nmt*FN_NROWS);
    const int colb = (blockIdx.y*FN_NWARPS + warp)*(ncg*FN_NCOLS);

    const int        yg = 2*((ncols + FN_NCOLS - 1)/FN_NCOLS*FN_NCOLS); // fn_u32x4 per group of 16 values
    const fn_u32x4 * y  = (const fn_u32x4 *) y_ptr + 2*(colb + l);

    const fn_tile xt(x, row0 + warp*FN_NROWS, nrows_x, nblocks, stride_row_x);
    struct fn_codes {
        uint32_t d;
        fn_u32x4 q;
    };
    const auto load_x = [&](const int kb) {
        return fn_codes{xt.d[kb*FN_NROWS + l] >> (16*h), xt.q[kb*(2*FN_NROWS) + 16*h + l]};
    };
    const auto buf = [&](const int kb, const int t, const int g) {
        return buf_x_few_nvfp4 + (kb % 2)*(FN_SHARED_BUF/sizeof(fn_u32x4)) + ((t*FN_NGROUP + g)*FN_NROWS + l)*2;
    };
    const auto decode = [&](const int kb, const fn_codes & c) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const fn_u32x8 v = fn_decode16(c.q[2*g + 0], c.q[2*g + 1], (c.d >> (8*g)) & 0x7Fu);
            fn_u32x4 * b = buf(kb, warp, 2*h + g);
            b[0] = __builtin_shufflevector(v, v, 0, 1, 2, 3);
            b[1] = __builtin_shufflevector(v, v, 4, 5, 6, 7);
        }
    };

    wf16_sums acc[nmt][ncg] = {};
    decode(0, load_x(0));
    fn_codes next = load_x(min(1, nblocks - 1));
    __syncthreads();
    for (int kb = 0; kb < nblocks; ++kb) {
        const fn_codes c = next;
        if (kb + 2 < nblocks) {
            next = load_x(kb + 2);
        }
        if (kb + 1 < nblocks) {
            decode(kb + 1, c);
        }
        const fn_u32x4 * yb = y + int64_t(kb)*(FN_NGROUP*yg);
#pragma unroll
        for (int g = 0; g < FN_NGROUP; ++g) {
            wf16_frag b[nmt];
#pragma unroll
            for (int t = 0; t < nmt; ++t) {
                b[t] = wf16_load(buf(kb, t, g), h);
            }
#pragma unroll
            for (int j = 0; j < ncg; ++j) {
                const wf16_frag a = wf16_load(yb + g*yg + j*(2*FN_NCOLS), h);
#pragma unroll
                for (int t = 0; t < nmt; ++t) {
                    acc[t][j] = wf16_mma(a, b[t], acc[t][j]);
                }
            }
        }
        __syncthreads();
    }

    const float scale = x_scale ? *x_scale : 1.0f;
#pragma unroll
    for (int t = 0; t < nmt; ++t) {
        const int i = row0 + t*FN_NROWS + l;
#pragma unroll
        for (int j = 0; j < ncg; ++j) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int col = colb + j*FN_NCOLS + wf16_row(h, v);
                if (i < nrows_x && col < ncols) {
                    dst[int64_t(col)*stride_col_dst + i] = scale*acc[t][j][v];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, x_scale, dst, nblocks, nrows_x, ncols, stride_row_x, stride_col_dst);
    NO_DEVICE_CODE;
#endif // defined(WF16_AVAILABLE)
}

bool ggml_cuda_few_nvfp4_supported(const ggml_tensor * src0, const ggml_tensor * src1, const int cc) {
#if defined(GGML_USE_HIP)
    static const bool off = getenv("ROCMFPX_FEW_NVFP4") && atoi(getenv("ROCMFPX_FEW_NVFP4")) == 0;
    // Whole passes of Muse Glimmer 1.5 30B on an RX 7900 XT, 2026-12-24, NVFP4 / Q4_K in ms: 8 columns 30.8 / 31.5, 16 31.9 / 34.8,
    // 32 45.8 / 58.6, 64 66.4 / 92.2, 256 228 / 278. MMVQ is faster up to 3 columns, from 512 columns on the WMMA GEMM takes over
    // ([TAG_WMMA_GEMM_NVFP4]). RDNA3.5 has the same matrix cores and int8 MMQ needs the same two steps per 16 values there, so it
    // takes this path for the same numbers of columns since 2026-12-27, without a measurement. So does RDNA4: its int8 WMMA has
    // twice the rate of the f16 one, but int8 MMQ is not bound by that rate (16% of it on the RX 7900 XT, see moe-wmma.cu).
    const int64_t max_cols = 511;
    if (off || !wf16_supported(cc) || src0->type != GGML_TYPE_NVFP4 || src1->ne[1] < 4 || src1->ne[1] > max_cols) {
        return false;
    }
    return src0->ne[0] >= 2048 && src0->ne[0] % QK_NVFP4 == 0 && ggml_cuda_is_aligned(src0, 4) && ggml_cuda_is_aligned(src1, 16);
#else
    GGML_UNUSED_VARS(src0, src1, cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

// ngroups: the number of blocks with ncg column groups, from column col0 on
template <int ncg, bool half, bool tiled>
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
            launch(mul_mat_few_nvfp4<ncg, half, 1, true, tiled>, 1);
            return;
        }
    } else if (big) {
        launch(mul_mat_few_nvfp4<ncg, half, 2, false, tiled>, 2);
        return;
    }
    launch(mul_mat_few_nvfp4<ncg, half, 1, false, tiled>, 1);
}

static void few_nvfp4_convert(const ggml_tensor * src1, half2 * y, const int64_t ncg, cudaStream_t stream) {
    few_nvfp4_convert_src1<<<dim3(src1->ne[0]/QK_NVFP4, ncg, src1->ne[2]*src1->ne[3]), FN_CONVERT_THREADS, 0, stream>>>((const float *) src1->data, y,
        (int) src1->ne[1], src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), (int) src1->ne[2]);
}

void ggml_cuda_mul_mat_few_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale_t) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(nb00 == sizeof(block_nvfp4) && nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    cudaStream_t  stream  = ctx.stream();
    const int     nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int     ncg_all = (ne11 + FN_NCOLS - 1)/FN_NCOLS;
    const float * x_scale = x_scale_t ? (const float *) x_scale_t->data : nullptr;

    ggml_cuda_pool_alloc<half2> y(ctx.pool(), ne12*ne13*ne00*ncg_all*FN_NCOLS/2);
    few_nvfp4_convert(src1, y.get(), ncg_all, stream);

    if (ne11 <= FN_NCOLS/2) {
        launch_mul_mat_few_nvfp4<1, true, false>(src0, src1, dst, y.get(), x_scale, 0, 1, nsm, stream);
        return;
    }
    int cg = 0;
    if (const int n = ncg_all/4; n > 0) {
        launch_mul_mat_few_nvfp4<4, false, false>(src0, src1, dst, y.get(), x_scale, 0, n, nsm, stream);
        cg = 4*n;
    }
    if (const int n = (ncg_all - cg)/2; n > 0) {
        launch_mul_mat_few_nvfp4<2, false, false>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
        cg += 2*n;
    }
    if (const int n = ncg_all - cg; n > 0) {
        launch_mul_mat_few_nvfp4<1, false, false>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
    }
}

bool ggml_cuda_nvfp4_tiles_supported(const int cc) {
#if defined(GGML_USE_HIP)
    static const bool off = getenv("ROCMFPX_FEW_NVFP4") && atoi(getenv("ROCMFPX_FEW_NVFP4")) == 0;
    return !off && wf16_supported(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_nvfp4_tiles_fit(const ggml_tensor * t) {
    return t->type == GGML_TYPE_NVFP4 && !t->view_src && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1 &&
        t->ne[0] % QK_NVFP4 == 0 && t->ne[1] % FN_NROWS == 0;
}

// the rows of one tile, nblocks*16 blocks, between the two layouts
static void nvfp4_convert_tile(char * tiled, char * file, const int64_t nblocks, const bool to_tiled) {
    constexpr size_t nq = sizeof(block_nvfp4::qs)/2;
    static_assert(sizeof(block_nvfp4) == 36 && nq == 16, "unexpected NVFP4 block");
    for (int64_t kb = 0; kb < nblocks; ++kb) {
        char * q = tiled + kb*(2*FN_NROWS*nq);
        char * d = tiled + nblocks*(2*FN_NROWS*nq) + kb*(FN_NROWS*4);
        for (int r = 0; r < FN_NROWS; ++r) {
            block_nvfp4 * b = (block_nvfp4 *) (file + (r*nblocks + kb)*sizeof(block_nvfp4));
            if (to_tiled) {
                memcpy(d + 4*r, b->d, 4);
                memcpy(q + nq*r, b->qs, nq);
                memcpy(q + nq*(FN_NROWS + r), b->qs + nq, nq);
            } else {
                memcpy(b->d, d + 4*r, 4);
                memcpy(b->qs, q + nq*r, nq);
                memcpy(b->qs + nq, q + nq*(FN_NROWS + r), nq);
            }
        }
    }
}

void ggml_cuda_nvfp4_convert_tiles(void * tiled, void * file, const int64_t nblocks, const int64_t ntiles, const bool to_tiled) {
    const int64_t size  = nblocks*FN_NROWS*sizeof(block_nvfp4);
    const auto    range = [&](const int64_t t0, const int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            nvfp4_convert_tile((char *) tiled + t*size, (char *) file + t*size, nblocks, to_tiled);
        }
    };
    // a thread per 4 MB, at most 8
    const int64_t nth = std::max<int64_t>(1, std::min<int64_t>({ntiles, ntiles*size/(4 << 20), 8, std::thread::hardware_concurrency()/2}));
    std::vector<std::thread> threads;
    for (int64_t i = 1; i < nth; ++i) {
        threads.emplace_back(range, ntiles*i/nth, ntiles*(i + 1)/nth);
    }
    range(0, ntiles/nth);
    for (std::thread & t : threads) {
        t.join();
    }
}

bool ggml_cuda_mul_mat_nvfp4_tiled_supported(const ggml_tensor * dst) {
    const ggml_tensor * src1 = dst->src[1];
    return ggml_cuda_nvfp4_tiles_fit(dst->src[0]) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
        ggml_get_op_params_i32(dst, 1) == GGML_HINT_NONE;
}

// one matrix of activations
static void mul_mat_nvfp4_tiled_2d(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const float * x_scale) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream  = ctx.stream();
    const int    nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int    nblocks = ne00/QK_NVFP4;

    if (ne11 <= 2) {
        const ggml_cuda_kernel_launch_params params(dim3(ne01/FN_NROWS, 1, 1), dim3(WARP_SIZE, FN_NWARPS, 1), FN_NWARPS*ne11*WARP_SIZE*sizeof(float), stream);
        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params, (const char *) src0->data, (const float *) src1->data, x_scale, (float *) dst->data,
                nblocks, (int) ne01, (int64_t) nb01, (int64_t) (nb11/sizeof(float)), (int64_t) (nb1/sizeof(float)));
        };
        if (ne11 == 1) {
            launch(mul_mat_vec_nvfp4_tiled<1>);
        } else {
            launch(mul_mat_vec_nvfp4_tiled<2>);
        }
        return;
    }

    const int ncg_all = (ne11 + FN_NCOLS - 1)/FN_NCOLS;
    ggml_cuda_pool_alloc<half2> y(ctx.pool(), ne10*ncg_all*FN_NCOLS/2);
    few_nvfp4_convert(src1, y.get(), ncg_all, stream);

    if (ne11 <= FN_NCOLS/2) {
        launch_mul_mat_few_nvfp4<1, true, true>(src0, src1, dst, y.get(), x_scale, 0, 1, nsm, stream);
        return;
    }
    int cg = 0; // column groups done
    // the blocks of the shared decode have all of K, so matrices with few rows would leave CUs idle: those split K instead
    if (const int n = ncg_all/(FN_NWARPS*FN_SHARED_NCG); n > 0 && ne01 >= 1024) {
        const dim3 block_nums((ne01 + FN_SHARED_NMT*FN_NROWS - 1)/(FN_SHARED_NMT*FN_NROWS), n, 1);
        const ggml_cuda_kernel_launch_params params(block_nums, dim3(WARP_SIZE, FN_NWARPS, 1), 2*FN_SHARED_BUF, stream);
        ggml_cuda_kernel_launch(mul_mat_shared_nvfp4_tiled, params, (const char *) src0->data, (const half2 *) y.get(), x_scale, (float *) dst->data,
            nblocks, (int) ne01, (int) ne1, (int64_t) nb01, (int64_t) (nb1/sizeof(float)));
        cg = n*FN_NWARPS*FN_SHARED_NCG;
    }
    if (const int n = (ncg_all - cg)/4; n > 0) {
        launch_mul_mat_few_nvfp4<4, false, true>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
        cg += 4*n;
    }
    if (const int n = (ncg_all - cg)/2; n > 0) {
        launch_mul_mat_few_nvfp4<2, false, true>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
        cg += 2*n;
    }
    if (const int n = ncg_all - cg; n > 0) {
        launch_mul_mat_few_nvfp4<1, false, true>(src0, src1, dst, y.get(), x_scale, cg*FN_NCOLS, n, nsm, stream);
    }
}

void ggml_cuda_mul_mat_nvfp4_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale_t) {
    GGML_ASSERT(ggml_cuda_nvfp4_tiles_fit(src0) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    const float * x_scale = x_scale_t ? (const float *) x_scale_t->data : nullptr;

    // several matrices of activations: all as one if they follow each other, else one at a time
    ggml_tensor y = *src1;
    ggml_tensor d = *dst;
    const int64_t n = src1->ne[2]*src1->ne[3];
    y.ne[2] = y.ne[3] = d.ne[2] = d.ne[3] = 1;
    if (n == 1 || ggml_is_contiguous(src1)) {
        y.ne[1] = d.ne[1] = src1->ne[1]*n;
        mul_mat_nvfp4_tiled_2d(ctx, src0, &y, &d, x_scale);
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        y.data = (char *) src1->data + i % src1->ne[2]*src1->nb[2] + i / src1->ne[2]*src1->nb[3];
        d.data = (char *) dst->data  + i*dst->nb[2];
        mul_mat_nvfp4_tiled_2d(ctx, src0, &y, &d, x_scale);
    }
}
