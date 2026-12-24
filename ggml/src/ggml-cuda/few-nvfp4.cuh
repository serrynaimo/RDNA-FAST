#pragma once

#include "common.cuh"

// ROCmFPX [TAG_FEW_NVFP4] dense NVFP4 weights times 4-511 columns (the check passes of speculative decoding, parallel slots,
// short prompt batches) on RDNA3 as an f16 WMMA kernel. ROCMFPX_FEW_NVFP4=0 turns it off. Called through ggml_cuda_should_use_mmq_few and ggml_cuda_mul_mat_q_few.

bool ggml_cuda_few_nvfp4_supported(const ggml_tensor * src0, const ggml_tensor * src1, int cc);

// x_scale: the optional scalar weight scale of src0, applied in the write-back
void ggml_cuda_mul_mat_few_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale);
