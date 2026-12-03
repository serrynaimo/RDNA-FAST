#pragma once

#include "common.cuh"

// ROCmFPX [TAG_REL_TABLE_SUB] dst = mul_mat(x, y) - s for an F32 x of K <= 32 columns shared by all of y's rows (not
// batched) and s one value per row of y ([1, ne11, ne12], any strides): one write-bound pass instead of a GEMM that
// writes the product and a SUB that reads it back (Inkling's relative-bias table minus the per-query sink logit).
// Returns false, and launches nothing, for shapes it does not take.
bool ggml_cuda_mul_mat_f32_smallk_sub(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * y,
        const ggml_tensor * s, ggml_tensor * dst);
