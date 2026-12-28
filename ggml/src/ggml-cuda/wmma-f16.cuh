#pragma once

// ROCmFPX [TAG_WMMA_F16] The 16 x 16 x 16 WMMA with f16 factors and f32 sums, C = A * B^T, for the kernels that lay out their
// data themselves (qsa, lightning-indexer, moe-wmma, few-nvfp4, few-bf16, gated_delta_net): one source for gfx11 (RDNA3, RDNA3.5) and
// gfx12 (RDNA4), whose instructions split the matrices differently over a wave32:
//   A and B: lane l holds values of row l%16, gfx11 all 16 of them (both halves of the wave the same), gfx12 only the
//            values [8*(l/16), 8*(l/16) + 8)
//   C:       element v of lane l belongs to row l%16 of B and to row 2*v + l/16 (gfx11) or 8*(l/16) + v (gfx12) of A
// (AMD's "Using the Matrix Cores of AMD RDNA 4 architecture GPUs"; ggml_cuda_mma::tile in mma.cuh has the same layouts.)
//
// The gfx12 side was written without an RDNA4 card. -DGGML_HIP_WMMA_GFX12_EMU builds it for RDNA3 instead, with the gfx12
// instruction put together from the gfx11 one and permlanes. That runs all of its code but the instruction itself, so
// test-backend-ops and whole models can check it. What the instruction does is known from RDNA4 cards: the layouts above are
// those of AMD's sample code and of llama.cpp's attention (fattn-mma-f16.cuh, tuned on gfx1201), and that attention in its
// RDNA4 form passes its tests on an RX 7900 XT with the same emulation (2026-12-27). ROCMFPX_RDNA4_KERNELS=0 turns it off.

#include "common.cuh"

#include <cstdlib>

#if defined(RDNA4) || (defined(RDNA3) && defined(GGML_HIP_WMMA_GFX12_EMU))
#define WF16_GFX12
#endif

#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
#define WF16_AVAILABLE
#endif

// does a device with compute capability cc run the kernels that are written with this header?
static inline bool wf16_supported(const int cc) {
#if defined(GGML_USE_HIP)
    static const bool rdna4 = !getenv("ROCMFPX_RDNA4_KERNELS") || atoi(getenv("ROCMFPX_RDNA4_KERNELS")) != 0;
    return GGML_CUDA_CC_IS_RDNA3(cc) || (rdna4 && GGML_CUDA_CC_IS_RDNA4(cc));
#else
    GGML_UNUSED(cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

#if defined(GGML_USE_HIP)
// values per lane of A and B
#if defined(WF16_GFX12)
#define WF16_NK 8
#else
#define WF16_NK 16
#endif

typedef _Float16 wf16_frag __attribute__((ext_vector_type(WF16_NK)));
typedef float    wf16_sums __attribute__((ext_vector_type(8)));
typedef uint32_t wf16_u32x4 __attribute__((ext_vector_type(4)));

// the first value of the row that a lane of half h (lane/16) holds
static __device__ __forceinline__ int wf16_k0(const int h) {
#if defined(WF16_GFX12)
    return 8*h;
#else
    GGML_UNUSED(h);
    return 0;
#endif // defined(WF16_GFX12)
}

// the row of A that element v of a lane of half h belongs to
static __device__ __forceinline__ int wf16_row(const int h, const int v) {
#if defined(WF16_GFX12)
    return 8*h + v;
#else
    return 2*v + h;
#endif // defined(WF16_GFX12)
}

// the values of a lane of half h from the 16 values of its row at p (16 byte aligned)
static __device__ __forceinline__ wf16_frag wf16_load(const void * p, const int h) {
    const wf16_u32x4 * q = (const wf16_u32x4 *) p;
#if defined(WF16_GFX12)
    return __builtin_bit_cast(wf16_frag, q[h]);
#else
    GGML_UNUSED(h);
    const wf16_u32x4 lo = q[0];
    const wf16_u32x4 hi = q[1];
    return __builtin_bit_cast(wf16_frag, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
#endif // defined(WF16_GFX12)
}

#if defined(WF16_GFX12) && defined(RDNA3)
// the value of the same lane in the other half of the wave
static __device__ __forceinline__ uint32_t wf16_other(const uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
}

template <bool bf16 = false>
static __device__ __forceinline__ wf16_sums wf16_mma_gfx12_emu(const wf16_frag a, const wf16_frag b, const wf16_sums c) {
    typedef _Float16 half16  __attribute__((ext_vector_type(16)));
    typedef short    short16 __attribute__((ext_vector_type(16)));
    const int h = (__builtin_amdgcn_mbcnt_lo(~0u, 0u) >> 4) & 1;
    const auto both = [&](const wf16_frag f) {
        const wf16_u32x4 u = __builtin_bit_cast(wf16_u32x4, f);
        uint32_t r[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t own   = u[i];
            const uint32_t other = wf16_other(own);
            r[i + 0] = h ? other : own;
            r[i + 4] = h ? own   : other;
        }
        return __builtin_bit_cast(half16, r);
    };
    // the sums between the rows 8*h + v and 2*v + h: element e of half g is row r, so it is in half r/8 (gfx12) or r%2 (gfx11)
    float own[8], other[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        own[v]   = c[v];
        other[v] = __builtin_bit_cast(float, wf16_other(__builtin_bit_cast(uint32_t, own[v])));
    }
    wf16_sums s;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        // row 2*v + h is element (2*v + h) % 8 of half v/4
        const float r0 = v/4 == 0 ? own[(2*v) % 8]       : other[(2*v) % 8];       // h == 0
        const float r1 = v/4 == 1 ? own[(2*v + 1) % 8]   : other[(2*v + 1) % 8];   // h == 1
        s[v] = h ? r1 : r0;
    }
    if constexpr (bf16) {
        s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(short16, both(a)), __builtin_bit_cast(short16, both(b)), s);
    } else {
        s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(both(a), both(b), s);
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        own[v]   = s[v];
        other[v] = __builtin_bit_cast(float, wf16_other(__builtin_bit_cast(uint32_t, own[v])));
    }
    wf16_sums d;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        // row 8*h + v is element 4*h + v/2 of half v%2
        const float r0 = v % 2 == 0 ? own[v/2]     : other[v/2];     // h == 0
        const float r1 = v % 2 == 1 ? own[4 + v/2] : other[4 + v/2]; // h == 1
        d[v] = h ? r1 : r0;
    }
    return d;
}
#endif // defined(WF16_GFX12) && defined(RDNA3)

// c + A * B^T; V: any vector type with the WF16_NK values of a lane
template <typename V, typename S>
static __device__ __forceinline__ S wf16_mma(const V a, const V b, const S c) {
    static_assert(sizeof(V) == sizeof(wf16_frag) && sizeof(S) == sizeof(wf16_sums), "unexpected operands");
#if defined(RDNA4)
    return __builtin_bit_cast(S, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        __builtin_bit_cast(wf16_frag, a), __builtin_bit_cast(wf16_frag, b), __builtin_bit_cast(wf16_sums, c)));
#elif defined(WF16_GFX12)
    return __builtin_bit_cast(S, wf16_mma_gfx12_emu(
        __builtin_bit_cast(wf16_frag, a), __builtin_bit_cast(wf16_frag, b), __builtin_bit_cast(wf16_sums, c)));
#elif defined(RDNA3)
    return __builtin_bit_cast(S, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        __builtin_bit_cast(wf16_frag, a), __builtin_bit_cast(wf16_frag, b), __builtin_bit_cast(wf16_sums, c)));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    NO_DEVICE_CODE;
    return c;
#endif // defined(RDNA4)
}

// the same with bf16 factors, V: any vector type with the bits of the WF16_NK values of a lane
template <typename V, typename S>
static __device__ __forceinline__ S wf16_mma_bf16(const V a, const V b, const S c) {
    typedef short wf16_bits __attribute__((ext_vector_type(WF16_NK)));
    static_assert(sizeof(V) == sizeof(wf16_bits) && sizeof(S) == sizeof(wf16_sums), "unexpected operands");
#if defined(RDNA4)
    return __builtin_bit_cast(S, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(wf16_bits, a), __builtin_bit_cast(wf16_bits, b), __builtin_bit_cast(wf16_sums, c)));
#elif defined(WF16_GFX12)
    return __builtin_bit_cast(S, wf16_mma_gfx12_emu<true>(
        __builtin_bit_cast(wf16_frag, a), __builtin_bit_cast(wf16_frag, b), __builtin_bit_cast(wf16_sums, c)));
#elif defined(RDNA3)
    return __builtin_bit_cast(S, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        __builtin_bit_cast(wf16_bits, a), __builtin_bit_cast(wf16_bits, b), __builtin_bit_cast(wf16_sums, c)));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    NO_DEVICE_CODE;
    return c;
#endif // defined(RDNA4)
}
#endif // defined(GGML_USE_HIP)
