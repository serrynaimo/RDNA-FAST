#pragma once

#include "common.cuh"

// fused op chains of the Inkling 2 graph (upstream #33060)
// [RDNA-FAST] only the loop controller is taken here: the SiTU gate, the depth mix and the short conv chains are our
// [TAG_INKLING_FUSIONS] situ.cu / depth-mix.cu and [TAG_INKLING_CONV_CHAIN] conv-chain.cu, the L2 clip is in norm.cu

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_TOKENS 8

// loop controller: gate = w_down . [n(a); n(b)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
// n = rms_norm with eps (norm), or none when a and b are already normalized ([RDNA-FAST] our graph normalizes cur and
// the messages once and shares the norms, so a and b are those norms and cur and msg the raw rows)
// all rows are contiguous floats, strides in elements; the gate lives in a pool buffer between the two kernels
struct ggml_cuda_loop_ctrl_args {
    const float * a;   int64_t a_s1;    // [n, T]
    const float * b;   int64_t b_s1;    // [n, T]
    bool          norm;
    float         eps;
    const float * cur; int64_t cur_s1;  // [n, T]
    const float * msg; int64_t msg_s1;  // [n, T]
    const float * wd;  int64_t wd_s1;   // [2n, rank]
    const float * wg;  int64_t wg_s1;   // [rank, n]
    const float * wf;  int64_t wf_s1;   // [rank, n]
    float       * dst; int64_t dst_s1;  // [n, T]
    int           n;
    int           rank;
    int           T;
};

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctrl_args & args);
