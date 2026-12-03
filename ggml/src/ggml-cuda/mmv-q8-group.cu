// ROCmFPX [TAG_Q8_GROUP] Q8_0 mat-vec on F32 activations for 1-2 columns, and several of them in one launch.
//
// From Makdok's llama.cpp-inkling2-amd (MIT, ggml/src/ggml-cuda/inkling2-fused.cu: ink2_mmv_q8_0_f32_rows / _mr /
// _group, and the grouping pass of its graph_optimize), measured there on an RX 7900 XTX. Two things over MMVQ:
//  - no q8_1 copy of the activations: a warp owns 2 rows and reads a step's activations once for both (float4 loads);
//    each lane takes 16 weight bytes of a block per step
//  - the small products that read the same activations (Inkling 2: q, k, v, gate, r of a layer; the r product is under
//    1 MB and latency-bound alone) share one grid, so the GPU streams them back to back; graph_optimize puts them next
//    to each other, graph_compute launches each run once
// RX 7900 XT (2026-12-03, windows dec9 + dec10, Inkling 2 Mini NVFP4 in the prod shape): one-token decode 71.8 -> 78.6
// t/s (single launches 77.3), two slots 112.0 -> 117.4 t/s; KLD vs the Q8_0 reference lower than MMVQ's (ub 8 0.005837
// vs 0.006261, ub 1 0.005388 vs 0.006182: no 8-bit copy of the activations). test-backend-ops perf, the four layer
// products of Inkling: 1 column 17.0 us vs MMVQ 25.2; from 3 columns MMVQ is faster alone and the same end to end, so
// 1-2 columns only. Rows per warp 1/2/4 and warps per block 1-8 swept: 2 rows per warp best, warps per block noise.
#include "mmv-q8-group.cuh"

#include <algorithm>

template <int NT, int NR, int NBYTES>
static __device__ __forceinline__ void mmv_q8_f32_rows(const block_q8_0 * __restrict__ x, const float * __restrict__ y,
        float * __restrict__ dst, const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst,
        const int64_t row0) {
    constexpr int lanes_b = QK8_0/NBYTES;     // lanes per block
    constexpr int step    = WARP_SIZE/lanes_b; // blocks per step

    const int lane = threadIdx.x;
    const int q    = lane % lanes_b;

    float sum[NR*NT];
#pragma unroll
    for (int k = 0; k < NR*NT; ++k) {
        sum[k] = 0.0f;
    }

    for (int b = lane/lanes_b; b < nblocks; b += step) {
        float yv[NT*NBYTES];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 * y4 = (const float4 *) (y + (int64_t) t*stride_y + b*QK8_0 + q*NBYTES);
#pragma unroll
            for (int i = 0; i < NBYTES/4; ++i) {
                const float4 v = y4[i];
                yv[t*NBYTES + 4*i + 0] = v.x;
                yv[t*NBYTES + 4*i + 1] = v.y;
                yv[t*NBYTES + 4*i + 2] = v.z;
                yv[t*NBYTES + 4*i + 3] = v.w;
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const block_q8_0 * blk = x + (row0 + r)*stride_row + b;
            const float d = __half2float(blk->d);
            const uint16_t * w16 = (const uint16_t *) (blk->qs + q*NBYTES); // the quants start 2 bytes into the block
            int w[NBYTES/4];
#pragma unroll
            for (int i = 0; i < NBYTES/4; ++i) {
                w[i] = int(w16[2*i]) | (int(w16[2*i + 1]) << 16);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < NBYTES; ++i) {
                    s += float(int8_t(w[i/4] >> (8*(i % 4))))*yv[t*NBYTES + i];
                }
                sum[r*NT + t] += d*s;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_reduce_sum(sum[r*NT + t]);
            if (lane == 0) {
                dst[(int64_t) t*stride_dst + row0 + r] = v;
            }
        }
    }
}

template <int NT, int NR, int NBYTES>
static __global__ void mmv_q8_f32(const block_q8_0 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst) {
    const int64_t row0 = ((int64_t) blockIdx.x*blockDim.y + threadIdx.y)*NR;
    mmv_q8_f32_rows<NT, NR, NBYTES>(x, y, dst, nblocks, stride_row, stride_y, stride_dst, row0);
}

// the products of a group: those of product k are the blocks [blk_end[k - 1], blk_end[k]); picked with constant indices
// (dynamic indexing of the argument arrays would put them in scratch)
struct mmv_q8_group_args {
    const block_q8_0 * x         [GGML_CUDA_Q8_GROUP_MAX];
    float            * dst       [GGML_CUDA_Q8_GROUP_MAX];
    const float      * y         [GGML_CUDA_Q8_GROUP_MAX];
    int64_t            stride_row[GGML_CUDA_Q8_GROUP_MAX];
    int                stride_dst[GGML_CUDA_Q8_GROUP_MAX];
    int                stride_y  [GGML_CUDA_Q8_GROUP_MAX];
    int                blk_end   [GGML_CUDA_Q8_GROUP_MAX];
    int                n;
};

template <int NT, int NR, int NBYTES>
static __global__ void mmv_q8_f32_group(const mmv_q8_group_args a, const int nblocks) {
    const block_q8_0 * x  = a.x[0];
    float            * d  = a.dst[0];
    const float      * y  = a.y[0];
    int64_t            sr = a.stride_row[0];
    int                sd = a.stride_dst[0];
    int                sy = a.stride_y[0];
    int                b0 = 0;
#pragma unroll
    for (int k = 1; k < GGML_CUDA_Q8_GROUP_MAX; ++k) {
        if (k < a.n && (int) blockIdx.x >= a.blk_end[k - 1]) {
            x  = a.x[k];
            d  = a.dst[k];
            y  = a.y[k];
            sr = a.stride_row[k];
            sd = a.stride_dst[k];
            sy = a.stride_y[k];
            b0 = a.blk_end[k - 1];
        }
    }
    const int64_t row0 = ((int64_t) ((int) blockIdx.x - b0)*blockDim.y + threadIdx.y)*NR;
    mmv_q8_f32_rows<NT, NR, NBYTES>(x, y, d, nblocks, sr, sy, sd, row0);
}

static constexpr int MMV_Q8_NR        = 2; // rows per warp
static constexpr int MMV_Q8_WPB       = 4; // warps per block
static constexpr int MMV_Q8_MAX_COLS  = 2;
static constexpr int MMV_Q8_ROW_GRAIN = MMV_Q8_NR*MMV_Q8_WPB;

bool ggml_cuda_mul_mat_q8_f32_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // RDNA3.0 only: measured on gfx1100 (Strix Halo, RDNA3.5, not yet)
    return GGML_CUDA_CC_IS_RDNA3_0(cc) &&
        src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= MMV_Q8_MAX_COLS &&
        src0->ne[0] % QK8_0 == 0 && src1->ne[0] == src0->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] &&
        src0->ne[1] % MMV_Q8_ROW_GRAIN == 0 && src0->ne[1] < ((int64_t) 1 << 30) &&
        ggml_is_contiguous(src0) &&
        src1->nb[0] == sizeof(float) && (src1->nb[1]/sizeof(float)) % 4 == 0 && ((uintptr_t) src1->data) % 16 == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0;
}

template <int NT>
static void mmv_q8_launch(const int64_t nrows, cudaStream_t stream, const block_q8_0 * x, const float * y, float * d,
        const int nblocks, const int64_t stride_row, const int stride_y, const int stride_dst) {
    const dim3 grid((unsigned) (nrows/MMV_Q8_ROW_GRAIN), 1, 1);
    const dim3 block(WARP_SIZE, MMV_Q8_WPB, 1);
    mmv_q8_f32<NT, MMV_Q8_NR, 16><<<grid, block, 0, stream>>>(x, y, d, nblocks, stride_row, stride_y, stride_dst);
}

template <int NT>
static void mmv_q8_group_launch(const int nblk, cudaStream_t stream, const mmv_q8_group_args & a, const int nblocks) {
    const dim3 grid((unsigned) nblk, 1, 1);
    const dim3 block(WARP_SIZE, MMV_Q8_WPB, 1);
    mmv_q8_f32_group<NT, MMV_Q8_NR, 16><<<grid, block, 0, stream>>>(a, nblocks);
}

void ggml_cuda_mul_mat_q8_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int          nblocks    = (int) (src0->ne[0]/QK8_0);
    const int64_t      stride_row = src0->nb[1]/sizeof(block_q8_0);
    const int          stride_y   = (int) (src1->nb[1]/sizeof(float));
    const int          stride_dst = (int) (dst->nb[1]/sizeof(float));
    const int64_t      nrows      = src0->ne[1];
    const block_q8_0 * x          = (const block_q8_0 *) src0->data;
    const float      * y          = (const float *) src1->data;
    float            * d          = (float *) dst->data;
    cudaStream_t       stream     = ctx.stream();
    switch (src1->ne[1]) {
        case 1: mmv_q8_launch<1>(nrows, stream, x, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        case 2: mmv_q8_launch<2>(nrows, stream, x, y, d, nblocks, stride_row, stride_y, stride_dst); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mul_mat_q8_f32_group_ok(const int cc, const ggml_tensor * a, const ggml_tensor * b, const bool same_src1) {
    return a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT && (!same_src1 || a->src[1] == b->src[1]) &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a) &&
        ggml_cuda_mul_mat_q8_f32_supported(cc, b->src[0], b->src[1], b) &&
        a->src[0]->ne[0] == b->src[0]->ne[0] && a->src[1]->ne[1] == b->src[1]->ne[1];
}

void ggml_cuda_mul_mat_q8_f32_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_Q8_GROUP_MAX);
    const int ncols = (int) dsts[0]->src[1]->ne[1];
    mmv_q8_group_args a = {};
    a.n = n;
    int nblk = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * dst  = dsts[k];
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        GGML_ASSERT(src1->ne[1] == ncols && src0->ne[0] == dsts[0]->src[0]->ne[0] && src0->ne[1] % MMV_Q8_ROW_GRAIN == 0);
        a.x[k]          = (const block_q8_0 *) src0->data;
        a.dst[k]        = (float *) dst->data;
        a.y[k]          = (const float *) src1->data;
        a.stride_row[k] = src0->nb[1]/sizeof(block_q8_0);
        a.stride_dst[k] = (int) (dst->nb[1]/sizeof(float));
        a.stride_y[k]   = (int) (src1->nb[1]/sizeof(float));
        nblk           += (int) (src0->ne[1]/MMV_Q8_ROW_GRAIN);
        a.blk_end[k]    = nblk;
    }
    const int    nblocks = (int) (dsts[0]->src[0]->ne[0]/QK8_0);
    cudaStream_t stream  = ctx.stream();
    switch (ncols) {
        case 1: mmv_q8_group_launch<1>(nblk, stream, a, nblocks); break;
        case 2: mmv_q8_group_launch<2>(nblk, stream, a, nblocks); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool q8_group_is_weight(const ggml_tensor * t) {
    return t->buffer != nullptr && t->view_src == nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

int ggml_cuda_q8_group_reorder(const int cc, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return 0;
    }
    // a product whose next node is a GLU or a bias ADD on it stays where it is: those fuse with the product
    const auto fused_with_next = [cgraph](const int idx) {
        if (idx + 1 >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * n = cgraph->nodes[idx + 1];
        const ggml_tensor * t = cgraph->nodes[idx];
        return (n->op == GGML_OP_GLU || n->op == GGML_OP_ADD) && (n->src[0] == t || n->src[1] == t);
    };
    int n_groups = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * a = cgraph->nodes[i];
        if (a->op != GGML_OP_MUL_MAT || !ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a) || !q8_group_is_weight(a->src[0]) ||
                fused_with_next(i)) {
            continue;
        }
        // a later product joins when its activations are ready at node i: the same activations as a, or other ones that
        // no node between computes or writes in place (e.g. the q, k and v inputs of a looped layer, each with its own
        // gate). A product needs nothing else (its weights are leaves), so moving it up keeps a valid order.
        int k = 1;
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 512 && k < GGML_CUDA_Q8_GROUP_MAX; ++j) {
            ggml_tensor * b = cgraph->nodes[j];
            if (b->op != GGML_OP_MUL_MAT || !q8_group_is_weight(b->src[0]) || !ggml_cuda_mul_mat_q8_f32_group_ok(cc, a, b, false) ||
                    fused_with_next(j)) {
                continue;
            }
            bool ready = true;
            if (b->src[1] != a->src[1]) {
                const ggml_tensor * y  = b->src[1];
                const ggml_tensor * yr = y->view_src ? y->view_src : y;
                for (int q = i; q < j && ready; ++q) {
                    const ggml_tensor * nq = cgraph->nodes[q];
                    ready = nq != yr && (nq != y || ggml_cuda_is_view_or_noop(y)) &&
                        !(nq->view_src == yr && !ggml_cuda_is_view_or_noop(nq));
                }
            }
            if (ready) {
                std::rotate(cgraph->nodes + i + k, cgraph->nodes + j, cgraph->nodes + j + 1);
                k++;
            }
        }
        if (k > 1) {
            // the launch reads every input while it writes every output: keep the inputs and the earlier outputs alive
            // until the last output is allocated, so the allocator cannot hand their memory to a later output
            ggml_tensor * last = cgraph->nodes[i + k - 1];
            for (int q = i; q < i + k; ++q) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[q]->src[1], last);
                if (q < i + k - 1) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[q], last);
                }
            }
            n_groups++;
            i += k - 1;
        }
    }
    return n_groups;
}

int ggml_cuda_try_q8_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_tensor * a = cgraph->nodes[i];
    if (a->op != GGML_OP_MUL_MAT || !ggml_cuda_mul_mat_q8_f32_supported(cc, a->src[0], a->src[1], a)) {
        return 0;
    }
    int k = 1;
    while (k < GGML_CUDA_Q8_GROUP_MAX && i + k < cgraph->n_nodes && ggml_cuda_mul_mat_q8_f32_group_ok(cc, a, cgraph->nodes[i + k], false)) {
        k++;
    }
    if (k < 2) {
        return 0;
    }
    // no output may overlap an input or another output (the alloc deps of graph_optimize keep them apart; this guards
    // graphs it did not see)
    const auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    for (int q = 0; q < k; ++q) {
        for (int r = 0; r < k; ++r) {
            if (overlap(cgraph->nodes[i + q], cgraph->nodes[i + r]->src[1])) {
                return 0;
            }
        }
        for (int r = 0; r < q; ++r) {
            if (overlap(cgraph->nodes[i + q], cgraph->nodes[i + r])) {
                return 0;
            }
        }
    }
    ggml_cuda_mul_mat_q8_f32_group(ctx, cgraph->nodes + i, k);
    return k - 1;
}
