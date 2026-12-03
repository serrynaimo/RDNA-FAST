#pragma once

#include "common.cuh"

// [RDNA-FAST] [TAG_KV_ROT_STORE] the inputs of a Hadamard-rotated KV cache in one kernel, one warp per head row:
// the row's norm (L2 with an optional per-column weight before it and an optional per-token factor after it, or RMS
// without a weight), the rotation of its n_rot-wide blocks (MUL_MAT with GGML_HINT_SRC0_IS_HADAMARD, the FWHT) and
// either the F32 result (Q) or its store into the cache rows (the SET_ROWS of K and V). Each step rounds like the
// kernel it replaces (l2_norm_f32 / l2_clip_f32, the vector rms_norm_f32 of 32 threads, fwht_cuda, the quantize
// functions of cpy-utils.cuh), so the result is the same bits as the separate ops.
struct ggml_cuda_kv_rot_store_params {
    // x: rows of D contiguous floats, [D, H, T, S]; strides in floats
    const float * x;
    int64_t xs1, xs2, xs3;
    int     D, H, T, S;

    bool  rms;   // RMS norm, else L2
    float eps;   // the op parameter of the norm

    // L2 only, both optional: w [D, H or 1, T or 1, S or 1] (a stride of 0 broadcasts), f one value per (T, S)
    const float * w;
    int64_t ws1, ws2, ws3;
    const float * f;
    int64_t fs2, fs3;

    int   n_rot;      // width of the Hadamard blocks, 64 or 128 (at most D)
    float rot_scale;  // 1/sqrtf(n_rot), computed like the FWHT op does

    // F32: dst holds the rotated rows like the MUL_MAT output; F16/Q4_0/Q8_0: dst is a cache of rows of D*H values,
    // row idx[t*idx_s0] gets the T token's heads
    ggml_type    dst_type;
    void *       dst;
    size_t       dst_nb1;
    const void * idx;
    ggml_type    idx_type;
    int64_t      idx_s0;

    // dst may overlap x, w or f: the kernel then runs as one block that reads everything before it writes
    bool overlap;
};

// the most rows one block takes (the form for an overlapping dst and for small batches)
#define GGML_CUDA_KV_ROT_STORE_MAX_ROWS 256

bool ggml_cuda_kv_rot_store_supported(int D, int n_rot, ggml_type dst_type);

void ggml_cuda_op_kv_rot_store(ggml_backend_cuda_context & ctx, const ggml_cuda_kv_rot_store_params & p);

// [RDNA-FAST] [TAG_ROT_GATE] the rotation back of the attention output and the sigmoid gate after it, one kernel:
// dst[t, c] = sigmoid(gate[t, c]) * fwht(x)[t*nc + c], x the n_rot-wide rows of the attention output (contiguous, nc*T
// floats), gate and dst rows of nc floats (row strides in floats). Rounds like fwht_cuda and unary_gated_op_kernel.
// dst may be x itself (each warp reads its row before it writes it) or the gate with its strides (each thread reads
// the gate value of the place it writes), it must not overlap them otherwise.
bool ggml_cuda_rot_gate_supported(int n_rot);

void ggml_cuda_op_rot_gate(ggml_backend_cuda_context & ctx, const float * x, const float * gate, float * dst, int n_rot,
        int64_t nc, int64_t T, int64_t gate_s1, int64_t dst_s1);
