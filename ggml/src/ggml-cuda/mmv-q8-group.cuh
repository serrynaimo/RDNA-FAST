#pragma once
// ROCmFPX [TAG_Q8_GROUP] Q8_0 mat-vec on F32 activations (1-2 columns), alone or several products in one launch
#include "common.cuh"
#include "ggml-backend-impl.h"

static constexpr int GGML_CUDA_Q8_GROUP_MAX = 6; // products per grouped launch

// this path takes the product (RDNA3.0, Q8_0 weights, 1-2 F32 columns, plain 2D shapes)
bool ggml_cuda_mul_mat_q8_f32_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_q8_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// [TAG_Q8_GLU] glu = SWIGLU(gate, up) of two products on the same activations, in one kernel
bool ggml_cuda_mul_mat_q8_f32_glu_ok(int cc, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
void ggml_cuda_mul_mat_q8_f32_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

// b can share a launch with a: both supported, weights of the same K, the same number of columns; same_src1: also the
// same activations
bool ggml_cuda_mul_mat_q8_f32_group_ok(int cc, const ggml_tensor * a, const ggml_tensor * b, bool same_src1);
// dsts[0..n): MUL_MAT nodes that passed group_ok with dsts[0]
void ggml_cuda_mul_mat_q8_f32_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// [TAG_F32_PAIR] a and b (F32 weights of the same K, the same 1-2 F32 activation columns) in one launch
bool ggml_cuda_f32_pair_ok(int cc, const ggml_tensor * a, const ggml_tensor * b);
// graph_compute: nodes i and i + 1 as one launch if they pair; true if done
bool ggml_cuda_try_f32_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// graph_optimize: moves the grouped products of each run next to its first one (and the small F32 product of a pair
// behind its big one); returns the number of groups
int ggml_cuda_q8_group_reorder(int cc, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
// graph_compute: the products from node i on that run as one launch; returns the nodes to skip (0: none grouped)
int ggml_cuda_try_q8_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// [TAG_HC_Q8P] Qwen4's hyper-connection products at decode (1-2 columns) with their elementwise ops in one kernel:
// the down-inject product, its SCALE and the SILU of the lo view of that (scale = SCALE node, silu = SILU node) ...
bool ggml_cuda_hc_down_silu_ok(int cc, const ggml_tensor * mm, const ggml_tensor * scale, const ggml_tensor * silu);
void ggml_cuda_hc_down_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scale, ggml_tensor * silu);
// ... and the up product with the gated stream mean (pre = DSV4_HC_PRE node, gated, its gate the product)
bool ggml_cuda_hc_up_pre_ok(int cc, const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre);
