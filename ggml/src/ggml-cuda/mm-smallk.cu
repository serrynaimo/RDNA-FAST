#include "mm-smallk.cuh"

// ROCmFPX [TAG_REL_TABLE_SUB] see mm-smallk.cuh. Thread j of the grid's x holds row j of x (K values) in registers; a
// block takes MSK_ROWS rows of y (and their s) into LDS and writes dst[c, j] for each of them: consecutive threads
// write consecutive floats. Inkling at 512 tokens: x [16, 1025], y [16, 24, 512] -> 50 MB of output per layer.
static constexpr int MSK_THREADS = 128;
static constexpr int MSK_ROWS    = 64;

template <int K>
static __global__ void __launch_bounds__(MSK_THREADS) mul_mat_f32_smallk_sub(
        const float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ s, float * __restrict__ dst,
        const int N, const int n_rows, const int ne11, const int64_t ss1, const int64_t ss2) {
    __shared__ float ys[MSK_ROWS*K];
    __shared__ float sv[MSK_ROWS];

    const int r0 = blockIdx.y*MSK_ROWS;
    const int nr = min(MSK_ROWS, n_rows - r0);
    for (int i = threadIdx.x; i < nr*K; i += MSK_THREADS) {
        ys[i] = y[(int64_t) r0*K + i];
    }
    for (int r = threadIdx.x; r < nr; r += MSK_THREADS) {
        const int c = r0 + r;
        sv[r] = s[(int64_t) (c % ne11)*ss1 + (int64_t) (c / ne11)*ss2];
    }
    __syncthreads();

    const int j = blockIdx.x*MSK_THREADS + threadIdx.x;
    if (j >= N) {
        return;
    }
    float xr[K];
#pragma unroll
    for (int k = 0; k < K; k += 4) {
        const float4 v = *(const float4 *) (x + (int64_t) j*K + k);
        xr[k + 0] = v.x;
        xr[k + 1] = v.y;
        xr[k + 2] = v.z;
        xr[k + 3] = v.w;
    }
    float * d = dst + (int64_t) r0*N + j;
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            acc += xr[k]*ys[r*K + k];
        }
        d[(int64_t) r*N] = acc - sv[r];
    }
}

bool ggml_cuda_mul_mat_f32_smallk_sub(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * y,
        const ggml_tensor * s, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA(cc)) {
        return false;
    }
    const int64_t K = x->ne[0];
    if (K != 16 && K != 32) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || !ggml_is_contiguous(dst) ||
            x->ne[2] != 1 || x->ne[3] != 1 || y->ne[0] != K || y->ne[3] != 1 ||
            dst->ne[0] != x->ne[1] || dst->ne[1] != y->ne[1] || dst->ne[2] != y->ne[2] || dst->ne[3] != 1 ||
            s->ne[0] != 1 || s->ne[1] != y->ne[1] || s->ne[2] != y->ne[2] || s->ne[3] != 1 ||
            s->nb[1] % sizeof(float) != 0 || s->nb[2] % sizeof(float) != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    const int64_t N      = x->ne[1];
    const int64_t n_rows = y->ne[1]*y->ne[2];
    if (N > INT32_MAX || n_rows > INT32_MAX || (n_rows + MSK_ROWS - 1)/MSK_ROWS > 65535) {
        return false;
    }

    const dim3 grid((unsigned) ((N + MSK_THREADS - 1)/MSK_THREADS), (unsigned) ((n_rows + MSK_ROWS - 1)/MSK_ROWS), 1);
    const float * x_d = (const float *) x->data;
    const float * y_d = (const float *) y->data;
    const float * s_d = (const float *) s->data;
    float *       d_d = (float *) dst->data;
    const int64_t ss1 = s->nb[1]/sizeof(float);
    const int64_t ss2 = s->nb[2]/sizeof(float);
    cudaStream_t stream = ctx.stream();
    if (K == 16) {
        mul_mat_f32_smallk_sub<16><<<grid, MSK_THREADS, 0, stream>>>(x_d, y_d, s_d, d_d, (int) N, (int) n_rows, (int) y->ne[1], ss1, ss2);
    } else {
        mul_mat_f32_smallk_sub<32><<<grid, MSK_THREADS, 0, stream>>>(x_d, y_d, s_d, d_d, (int) N, (int) n_rows, (int) y->ne[1], ss1, ss2);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
