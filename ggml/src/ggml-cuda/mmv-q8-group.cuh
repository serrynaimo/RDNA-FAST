#pragma once
// ROCmFPX [TAG_Q8_GROUP] Q8_0 mat-vec on F32 activations (1-2 columns), alone or several products in one launch
#include "common.cuh"
#include "ggml-backend-impl.h"

static constexpr int GGML_CUDA_Q8_GROUP_MAX = 6; // products per grouped launch

// this path takes the product (RDNA3.0, Q8_0 weights, 1-2 F32 columns, plain 2D shapes)
bool ggml_cuda_mul_mat_q8_f32_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_q8_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// b can share a launch with a: both supported, weights of the same K, the same number of columns; same_src1: also the
// same activations
bool ggml_cuda_mul_mat_q8_f32_group_ok(int cc, const ggml_tensor * a, const ggml_tensor * b, bool same_src1);
// dsts[0..n): MUL_MAT nodes that passed group_ok with dsts[0]
void ggml_cuda_mul_mat_q8_f32_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// graph_optimize: moves the grouped products of each run next to its first one; returns the number of groups
int ggml_cuda_q8_group_reorder(int cc, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
// graph_compute: the products from node i on that run as one launch; returns the nodes to skip (0: none grouped)
int ggml_cuda_try_q8_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
