#include "inkling2.cuh"

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

// one block per (rank row, token): the dot products of the two halves of the row with a and b, scaled by their rms
// norms when the kernel normalizes (the norm of a row is a scale of its dot product)
template <int block_size, bool norm>
static __global__ void loop_ctrl_down_f32(
        const float * a, const float * b, const float * w, float * gate, const int n,
        const int64_t a_s1, const int64_t b_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xa = a + t*a_s1;
    const float * xb = b + t*b_s1;
    const float * wr = w + r*w_s1;

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xa[i];
        const float m = xb[i];
        if constexpr (norm) {
            ss.x += c*c;
            ss.y += m*m;
        }
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    if constexpr (norm) {
        ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    }
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = norm ? rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y : dd.x + dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    // the lane that writes dst at (t, i) reads cur and msg there first and nothing else of dst, so dst may be either
    if (lane == 0) {
        const float c = cur[t*cur_s1 + i];
        const float m = msg[t*msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctrl_args & p) {
    GGML_ASSERT(p.T >= 1 && p.T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS && p.rank >= 1 && p.n >= 1);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> gate(ctx.pool(), (size_t) p.rank*p.T);

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(p.rank, p.T, 1), dim3(block_size, 1, 1), 0, stream);
        if (p.norm) {
            ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size, true>, params,
                    p.a, p.b, p.wd, gate.get(), p.n, p.a_s1, p.b_s1, p.wd_s1, (int64_t) p.rank, p.eps);
        } else {
            ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size, false>, params,
                    p.a, p.b, p.wd, gate.get(), p.n, p.a_s1, p.b_s1, p.wd_s1, (int64_t) p.rank, p.eps);
        }
    }
    {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((p.n + rows_per_block - 1)/rows_per_block, p.T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                p.cur, p.msg, (const float *) gate.get(), p.wg, p.wf, p.dst, p.n, p.rank,
                p.cur_s1, p.msg_s1, (int64_t) p.rank, p.wg_s1, p.wf_s1, p.dst_s1);
    }
}
