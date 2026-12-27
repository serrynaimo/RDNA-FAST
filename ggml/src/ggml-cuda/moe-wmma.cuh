#pragma once

#include "common.cuh"

// ROCmFPX [TAG_MOE_WMMA] routed experts at prompt batch sizes on RDNA3 / RDNA3.5 / RDNA4 as an f16 WMMA grouped GEMM, see moe-wmma.cu.
bool ggml_cuda_moe_wmma_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// x_scale: one F32 scale per expert that multiplies its products (the graph's fused MUL), or nullptr
void ggml_cuda_mul_mat_id_moe_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * x_scale = nullptr);
