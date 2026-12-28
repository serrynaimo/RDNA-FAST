#pragma once

#include "common.cuh"

// ROCmFPX [TAG_FEW_BF16] BF16 weights times a few columns (the draft blocks of DFlash, check passes) as a bf16 WMMA kernel
// (wmma-f16.cuh). ROCMFPX_FEW_BF16=0 turns it off.

bool ggml_cuda_few_bf16_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_few_bf16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
