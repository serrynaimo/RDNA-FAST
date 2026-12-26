#pragma once

#include "common.cuh"

// ROCmFPX [TAG_KV_PAGER] attention over a paged K/V cache (interface in ggml-kv-pager.h)
bool ggml_cuda_kv_paged_attn_supported(int device, const ggml_tensor * dst);
void ggml_cuda_op_kv_paged_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
