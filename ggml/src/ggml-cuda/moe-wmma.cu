// ROCmFPX [TAG_MOE_WMMA] routed experts at prompt batch sizes on RDNA3 / RDNA3.5 as an f16 WMMA grouped GEMM.
// Learned from vulkan_tf's Inkling MoE path (2026-12-02): MMQ's int8 tiles rescale every 16/32-value block in f32
// and stay near 20 TFLOPS on a 7900 XT, while an f16 GEMM accumulates in f32 over the whole K. Here the activations
// are gathered per expert as f16 once, each token tile decodes its 4-bit weights to f16 in LDS (exact: an e2m1 value
// times a ue4m3 scale is an f16 value), and v_wmma_f32_16x16x16_f16 does the rest. At prompt sizes an expert sees
// few tokens (~32 at a 512 batch with 128 experts, top 8), so a weight tile is decoded about once per product.
#include "moe-wmma.cuh"
#include "mmid.cuh"

static constexpr int MW_BK = 64; // K per tile: one NVFP4 block

#if defined(GGML_USE_HIP)
typedef _Float16 mw_half2  __attribute__((ext_vector_type(2)));
typedef _Float16 mw_half8  __attribute__((ext_vector_type(8)));
// native vectors for everything kept in registers: HIP's uint4 is a struct around a union, which SROA cannot split,
// so an array of them stayed in scratch
typedef uint32_t mw_u32x2  __attribute__((ext_vector_type(2)));
typedef uint32_t mw_u32x4  __attribute__((ext_vector_type(4)));
typedef _Float16 mw_half16 __attribute__((ext_vector_type(16)));
typedef float    mw_float8 __attribute__((ext_vector_type(8)));

// Four e2m1 codes (low nibbles of the four bytes of n) times a sub-block scale, as two f16 pairs. The e2m1
// magnitudes times 256 are f16 values with a zero low byte, so one byte permute looks them up; the ue4m3 scale's bits
// shifted into an f16's exponent and mantissa read as scale/256 (s2 holds it twice). Both factors and the product are
// exact in f16.
static __device__ __forceinline__ mw_u32x2 mw_fp4x4_to_f16(const uint32_t n, const uint32_t s2) {
    const uint32_t hb = __builtin_amdgcn_perm(0x66646260u, 0x5E5C5800u, n & 0x07070707u) | ((n & 0x08080808u) << 4);
    const mw_half2 s  = __builtin_bit_cast(mw_half2, s2);
    return mw_u32x2{
        __builtin_bit_cast(uint32_t, __builtin_bit_cast(mw_half2, __builtin_amdgcn_perm(0u, hb, 0x010C000Cu)) * s),
        __builtin_bit_cast(uint32_t, __builtin_bit_cast(mw_half2, __builtin_amdgcn_perm(0u, hb, 0x030C020Cu)) * s)};
}

// One 16x16 WMMA operand fragment from LDS: lane l holds row l%16, K 0..15 of the fragment.
static __device__ __forceinline__ mw_half16 mw_frag(const _Float16 * p) {
    const mw_half8 lo = *(const mw_half8 *) (p + 0);
    const mw_half8 hi = *(const mw_half8 *) (p + 8);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
#endif // defined(GGML_USE_HIP)

// The compact activations: row r of the expert-sorted order is src1's flattened row ids_src1[r], as f16. A row whose
// largest magnitude passes 2^14 is stored divided by a power of two (row_scale, exact), so f16 cannot overflow; the
// GEMM multiplies its results back.
static __global__ void moe_wmma_gather_f16(const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        half * __restrict__ y, float * __restrict__ row_scale, const int K, const int64_t s11) {
    const int row = blockIdx.x;
    const float4 * s = (const float4 *) (src1 + (int64_t) ids_src1[row]*s11);
    uint4 * d = (uint4 *) (y + (int64_t) row*K);

    float amax = 0.0f;
    for (int c = threadIdx.x; c < K/4; c += blockDim.x) {
        const float4 a = s[c];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    __shared__ float red[32];
    amax = warp_reduce_max(amax);
    const int warp = threadIdx.x / WARP_SIZE;
    if (threadIdx.x % WARP_SIZE == 0) {
        red[warp] = amax;
    }
    __syncthreads();
    amax = 0.0f;
    for (int w = 0; w < (int) (blockDim.x / WARP_SIZE); ++w) {
        amax = fmaxf(amax, red[w]);
    }
    // a power of two at least amax/2^14 (frexp: amax = m * 2^e with m in [0.5, 1)); inf/nan rows keep scale 1
    int e = 0;
    frexpf(amax * (1.0f/16384.0f), &e);
    const float scale = amax > 16384.0f && amax <= FLT_MAX ? ldexpf(1.0f, e) : 1.0f;
    const float inv   = 1.0f/scale;
    if (threadIdx.x == 0) {
        row_scale[row] = scale;
    }

    for (int c = threadIdx.x; c < K/8; c += blockDim.x) {
        const float4 a = s[2*c + 0];
        const float4 b = s[2*c + 1];
        const half2 h0 = __floats2half2_rn(a.x*inv, a.y*inv);
        const half2 h1 = __floats2half2_rn(a.z*inv, a.w*inv);
        const half2 h2 = __floats2half2_rn(b.x*inv, b.y*inv);
        const half2 h3 = __floats2half2_rn(b.z*inv, b.w*inv);
        uint4 o;
        memcpy(&o.x, &h0, 4);
        memcpy(&o.y, &h1, 4);
        memcpy(&o.z, &h2, 4);
        memcpy(&o.w, &h3, 4);
        d[c] = o;
    }
}

// The token tiles of all experts as (expert, first compact row), -1 past the end, in two lists: tiles of BM rows
// (an expert's last tile among them if it has more than BM/2 rows) and the last tiles of up to BM/2 rows, which a
// kernel with half the rows takes (at a 512 batch with 128 experts and top 8 about half of the experts end in one).
// One block; the per-expert tile counts are scanned in chunks of the block size.
static __global__ void moe_wmma_tiles(const int32_t * __restrict__ expert_bounds, const int n_experts, const int BM,
        int2 * __restrict__ tiles, const int max_tiles, int2 * __restrict__ tiles_half, const int max_tiles_half) {
    __shared__ int scan[256];
    __shared__ int carry;
    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();
    for (int e0 = 0; e0 < n_experts; e0 += blockDim.x) {
        const int e    = e0 + threadIdx.x;
        const int lo   = e < n_experts ? expert_bounds[e]     : 0;
        const int hi   = e < n_experts ? expert_bounds[e + 1] : 0;
        const int full = (hi - lo)/BM;
        const int rest = (hi - lo) - full*BM;
        const int half = rest > 0 && rest <= BM/2;
        const int n    = full + (rest > 0 && !half); // tiles of BM rows
        scan[threadIdx.x] = n | (half << 16);
        __syncthreads();
        for (int off = 1; off < (int) blockDim.x; off <<= 1) {
            const int v = threadIdx.x >= (unsigned) off ? scan[threadIdx.x - off] : 0;
            __syncthreads();
            scan[threadIdx.x] += v;
            __syncthreads();
        }
        const int incl  = carry + scan[threadIdx.x];
        const int first = (incl & 0xFFFF) - n;
        for (int t = 0; t < n && first + t < max_tiles; ++t) {
            tiles[first + t] = make_int2(e, lo + t*BM);
        }
        const int first_half = (incl >> 16) - half;
        if (half && first_half < max_tiles_half) {
            tiles_half[first_half] = make_int2(e, lo + full*BM);
        }
        __syncthreads();
        if (threadIdx.x == blockDim.x - 1) {
            carry = incl;
        }
        __syncthreads();
    }
    for (int t = (carry & 0xFFFF) + threadIdx.x; t < max_tiles; t += blockDim.x) {
        tiles[t] = make_int2(-1, 0);
    }
    for (int t = (carry >> 16) + threadIdx.x; t < max_tiles_half; t += blockDim.x) {
        tiles_half[t] = make_int2(-1, 0);
    }
}

// One block per (BN output columns, token tile of up to BM rows of one expert); a warp owns (16*WTM) x (16*WTN) of the
// BM x BN tile. Per K tile of 64: the activation rows come as f16, the weight rows as one NVFP4 block each (4 sub-blocks
// of 16 values with their own scale), decoded on the way into LDS; the next K tile's global reads are issued before
// this one's WMMAs.
template <int BM, int BN, int WTM, int WTN>
static __global__ void __launch_bounds__((BM/(16*WTM))*(BN/(16*WTN))*32) mul_mat_id_moe_wmma_nvfp4(
        const char * __restrict__ x, const half * __restrict__ y, const float * __restrict__ row_scale,
        const float * __restrict__ x_scale, const int2 * __restrict__ tiles, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int K, const int64_t sx1,
        const int64_t sx2, const int64_t sd) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    constexpr int LDS     = MW_BK + 8; // halves per LDS row: 144 B, the 16 rows of a b128 read hit distinct banks
    constexpr int WARPS_M = BM/(16*WTM);
    constexpr int WARPS_N = BN/(16*WTN);
    constexpr int NT      = WARPS_M*WARPS_N*32;
    constexpr int A_PER   = BM*(MW_BK/8)/NT; // uint4 of the activation tile per thread
    static_assert(A_PER >= 1 && A_PER*NT == BM*(MW_BK/8), "activation tile split");
    constexpr int B_PER   = BN*4/NT;         // 16-value sub-blocks of the weight tile per thread
    static_assert(B_PER >= 1 && B_PER*NT == BN*4, "weight tile split");

    const int2 tile = tiles[blockIdx.y];
    if (tile.x < 0) {
        return;
    }
    const int expert = tile.x;
    const int row0   = tile.y;
    const int nrows  = min(BM, expert_bounds[expert + 1] - row0);
    const int col0   = blockIdx.x*BN;

    __shared__ __align__(16) _Float16 As[BM*LDS];
    __shared__ __align__(16) _Float16 Bs[BN*LDS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wm   = (tid >> 5) / WARPS_N;
    const int wn   = (tid >> 5) % WARPS_N;

    // No per-thread pointer arrays here: at this register pressure they end up in scratch. Activation row j of this
    // thread is tid/8 + j*NT/8 (rows past the tile's end read its last row; their results are not written); weight
    // sub-block g = tid + q*NT is row g/4 = tid/4 + q*NT/4, sub-block g%4 = tid%4.
    const mw_u32x4 * ya = (const mw_u32x4 *) (y + (int64_t) row0*K) + tid % (MW_BK/8);
    const int        ka = K/8;                                     // uint4 per activation row
    const int        sb = tid & 3;
    const uint32_t * xw = (const uint32_t *) (x + expert*sx2 + (int64_t) (col0 + tid/4)*sx1); // 9 dwords per block
    const int64_t    sq = (int64_t) (NT/4)*(sx1/4);                // dwords between q and q+1

    // The prefetch registers are plain arrays written and read only with unrolled constant indices (a lambda capturing
    // them by reference left them in scratch, and every K tile then waited for its own prefetch).
    mw_u32x4 ra[A_PER];
    uint32_t rd[B_PER], r0[B_PER], r1[B_PER];

#define MW_LOAD(kt_)                                                                   \
    _Pragma("unroll")                                                                  \
    for (int j = 0; j < A_PER; ++j) {                                                  \
        const int i = min(tid/(MW_BK/8) + j*(NT/(MW_BK/8)), nrows - 1);                \
        ra[j] = ya[i*ka + (kt_)*(MW_BK/8)];                                            \
    }                                                                                  \
    _Pragma("unroll")                                                                  \
    for (int q = 0; q < B_PER; ++q) {                                                  \
        const uint32_t * bq = xw + q*sq + 9*(kt_);                                     \
        rd[q] = bq[0];                                                                 \
        r0[q] = bq[1 + 2*sb];                                                          \
        r1[q] = bq[2 + 2*sb];                                                          \
    }

    mw_float8 acc[WTM][WTN] = {};
    const int nkt = K / MW_BK;
    MW_LOAD(0)
    for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int j = 0; j < A_PER; ++j) {
            const int idx = tid + j*NT;
            *(mw_u32x4 *) (As + (idx / (MW_BK/8))*LDS + 8*(idx % (MW_BK/8))) = ra[j];
        }
#pragma unroll
        for (int q = 0; q < B_PER; ++q) {
            uint32_t sc = (rd[q] >> (8*sb)) & 0x7Fu;
            sc = sc == 0x7Fu ? 0u : sc << 7;   // NaN scales read as 0, as on the CPU
            sc |= sc << 16;
            const mw_u32x2 h0 = mw_fp4x4_to_f16( r0[q]       & 0x0F0F0F0Fu, sc); // values  0.. 3
            const mw_u32x2 h1 = mw_fp4x4_to_f16( r1[q]       & 0x0F0F0F0Fu, sc); // values  4.. 7
            const mw_u32x2 h2 = mw_fp4x4_to_f16((r0[q] >> 4) & 0x0F0F0F0Fu, sc); // values  8..11
            const mw_u32x2 h3 = mw_fp4x4_to_f16((r1[q] >> 4) & 0x0F0F0F0Fu, sc); // values 12..15
            _Float16 * d = Bs + ((tid + q*NT)/4)*LDS + 16*sb;
            *(mw_u32x4 *) (d + 0) = __builtin_shufflevector(h0, h1, 0, 1, 2, 3);
            *(mw_u32x4 *) (d + 8) = __builtin_shufflevector(h2, h3, 0, 1, 2, 3);
        }
        __syncthreads();
        const int kn = kt + 1 < nkt ? kt + 1 : kt; // the last pass reads its own tile again (cached, unused)
        MW_LOAD(kn)
#pragma unroll
        for (int kk = 0; kk < MW_BK; kk += 16) {
            mw_half16 a[WTM], b[WTN];
#pragma unroll
            for (int i = 0; i < WTM; ++i) {
                a[i] = mw_frag(As + (wm*16*WTM + 16*i + (lane & 15))*LDS + kk);
            }
#pragma unroll
            for (int j = 0; j < WTN; ++j) {
                b[j] = mw_frag(Bs + (wn*16*WTN + 16*j + (lane & 15))*LDS + kk);
            }
#pragma unroll
            for (int i = 0; i < WTM; ++i) {
#pragma unroll
                for (int j = 0; j < WTN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#undef MW_LOAD

    // the expert's own scale when the graph's MUL by it is fused in (row_scale is a power of two: the product is exact)
    const float es = x_scale ? x_scale[expert] : 1.0f;
    // C layout: element v of lane l is row 2v + l/16, column l%16 of the 16x16 tile
#pragma unroll
    for (int i = 0; i < WTM; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m = wm*16*WTM + 16*i + 2*v + (lane >> 4);
            if (m < nrows) {
                const float rs = row_scale[row0 + m]*es;
                float * d = dst + (int64_t) ids_dst[row0 + m]*sd + col0 + wn*16*WTN + (lane & 15);
#pragma unroll
                for (int j = 0; j < WTN; ++j) {
                    d[16*j] = acc[i][j][v]*rs;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, row_scale, x_scale, tiles, ids_dst, expert_bounds, dst, K, sx1, sx2, sd);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

// below this many tokens per call MMQ stays (measured on gfx1100 with test-backend-ops, see the perf cases)
static constexpr int64_t MW_MIN_TOKENS = 256;

bool ggml_cuda_moe_wmma_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
#if defined(GGML_USE_HIP)
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    return K % MW_BK == 0 && N % 128 == 0 && src0->ne[3] == 1 &&
        src0->nb[1] == (size_t) (K/QK_NVFP4)*sizeof(block_nvfp4) && src0->nb[2] % 4 == 0 &&
        src1->ne[0] == K && src1->ne[3] == 1 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 &&
        src1->nb[2] % src1->nb[1] == 0 && ((uintptr_t) src1->data) % 16 == 0 &&
        (src1->ne[1] == 1 || src1->ne[1] == n_used) &&
        dst->ne[0] == N && dst->ne[1] == n_used && dst->nb[0] == sizeof(float) && dst->nb[2] == dst->ne[1]*dst->nb[1] &&
        ids->nb[0] == sizeof(int32_t) && ids->ne[1] == src1->ne[2] &&
        src1->ne[2] >= MW_MIN_TOKENS && src0->ne[2] >= 8 &&
        src1->ne[2]*n_used/32 + src0->ne[2] < 65536; // tile counts are packed in 16 bits, and the grid's y limit
#else
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

template <int BM, int BN, int WTM, int WTN>
static void moe_wmma_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const int32_t * expert_bounds,
        const half * y, const float * row_scale, const float * x_scale, const int32_t * ids_dst, float * dst_d,
        const int64_t n_rows, const int64_t sd, cudaStream_t stream) {
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int n_experts = (int) src0->ne[2];
    const int max_tiles = (int) ((n_rows + BM - 1)/BM + n_experts);
    // the last tile of an expert with up to BM/2 rows goes to the same kernel with half the warp rows
    static_assert(WTM % 2 == 0, "half tiles need an even WTM");
    constexpr int BMH = BM/2, WTMH = WTM/2;
    constexpr int NT  = (BM/(16*WTM))*(BN/(16*WTN))*32;
    static_assert((BMH/(16*WTMH))*(BN/(16*WTN))*32 == NT, "half tiles keep the warp layout");
    const int max_half = n_experts;
    ggml_cuda_pool_alloc<int2> tiles(ctx.pool(), max_tiles + max_half);
    moe_wmma_tiles<<<1, 256, 0, stream>>>(expert_bounds, n_experts, BM, tiles.get(), max_tiles, tiles.get() + max_tiles, max_half);
    mul_mat_id_moe_wmma_nvfp4<BM, BN, WTM, WTN><<<dim3((unsigned) (N/BN), (unsigned) max_tiles, 1), NT, 0, stream>>>(
        (const char *) src0->data, y, row_scale, x_scale, tiles.get(),
        ids_dst, expert_bounds, dst_d, (int) K, (int64_t) src0->nb[1], (int64_t) src0->nb[2], sd);
    mul_mat_id_moe_wmma_nvfp4<BMH, BN, WTMH, WTN><<<dim3((unsigned) (N/BN), (unsigned) max_half, 1), NT, 0, stream>>>(
        (const char *) src0->data, y, row_scale, x_scale, tiles.get() + max_tiles,
        ids_dst, expert_bounds, dst_d, (int) K, (int64_t) src0->nb[1], (int64_t) src0->nb[2], sd);
}

void ggml_cuda_mul_mat_id_moe_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * x_scale) {
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(!x_scale || (x_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(x_scale) && ggml_nelements(x_scale) == src0->ne[2]));
    const float * x_scale_d = x_scale ? (const float *) x_scale->data : nullptr;

    const int64_t K         = src0->ne[0];
    const int     n_experts = (int) src0->ne[2];
    const int     n_used    = (int) ids->ne[0];
    const int     n_tokens  = (int) src1->ne[2];
    const int64_t n_rows    = (int64_t) n_tokens*n_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), n_experts + 1);
    {
        const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
        const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
        if (!ggml_cuda_launch_mm_ids_bounded(ctx, (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                n_experts, n_tokens, n_used, (int) src1->ne[1], si1, sis1, false, stream)) {
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
                n_experts, n_tokens, n_used, (int) src1->ne[1], si1, sis1, /*write_inverse =*/ false, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_cuda_pool_alloc<half>  y(ctx.pool(), n_rows*K);
    ggml_cuda_pool_alloc<float> row_scale(ctx.pool(), n_rows);
    moe_wmma_gather_f16<<<(unsigned) n_rows, 128, 0, stream>>>((const float *) src1->data, ids_src1.get(), y.get(),
        row_scale.get(), (int) K, (int64_t) (src1->nb[1] / sizeof(float)));
    CUDA_CHECK(cudaGetLastError());

    float * dst_d = (float *) dst->data;
    const int64_t sd = dst->nb[1] / sizeof(float);
    // 32-row tiles while an expert averages up to 48 rows (a 512 batch with 128 experts, top 8), 64 above
    // (measured on gfx1100 with the test-backend-ops perf cases over 8 tile shapes; all within ~15%)
    if (n_rows <= 48*n_experts) {
        moe_wmma_launch<32, 128, 2, 2>(ctx, src0, expert_bounds.get(), y.get(), row_scale.get(), x_scale_d, ids_dst.get(), dst_d, n_rows, sd, stream);
    } else {
        moe_wmma_launch<64, 128, 2, 2>(ctx, src0, expert_bounds.get(), y.get(), row_scale.get(), x_scale_d, ids_dst.get(), dst_d, n_rows, sd, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
