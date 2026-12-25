#pragma once

#include "common.cuh"

// ROCmFPX [TAG_FEW_NVFP4] dense NVFP4 weights in the layout of the file times 4-511 columns (the check passes of speculative
// decoding, parallel slots, short prompt batches) on RDNA3 as an f16 WMMA kernel. ROCMFPX_FEW_NVFP4=0 turns it off. Called through
// ggml_cuda_should_use_mmq_few and ggml_cuda_mul_mat_q_few.

bool ggml_cuda_few_nvfp4_supported(const ggml_tensor * src0, const ggml_tensor * src1, int cc);

// x_scale: the optional scalar weight scale of src0, applied in the write-back
void ggml_cuda_mul_mat_few_nvfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale);

// ROCmFPX [TAG_NVFP4_TILES] The matrices of a model in tiles of 16 rows, in the order in which the WMMA kernels read them. They
// live in a buffer type of their own (ggml_backend_cuda_device_get_weight_bufts), which converts them when they are written or
// read, and only these kernels see the layout. The model loader puts the NVFP4 weights of MUL_MAT there on RDNA3.0; --no-repack or
// ROCMFPX_FEW_NVFP4=0 leaves them as they are in the file. The kernels take any number of columns.

bool ggml_cuda_nvfp4_tiles_supported(int cc);

// can t be stored in tiles?
bool ggml_cuda_nvfp4_tiles_fit(const ggml_tensor * t);

// is t stored in tiles? (ggml-cuda.cu)
bool ggml_cuda_nvfp4_is_tiled(const ggml_tensor * t);

// ntiles tiles of nblocks*16 blocks each, on the host, in either direction
void ggml_cuda_nvfp4_convert_tiles(void * tiled, void * file, int64_t nblocks, int64_t ntiles, bool to_tiled);

bool ggml_cuda_mul_mat_nvfp4_tiled_supported(const ggml_tensor * dst);

void ggml_cuda_mul_mat_nvfp4_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * x_scale);
