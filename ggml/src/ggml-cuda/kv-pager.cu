// ROCmFPX [TAG_KV_PAGER] attention over a paged K/V cache, the device side (interface in ggml-kv-pager.h). The kernels
// that attend are the QSA ones: they see the layer's pool as a small cache and rows of pool cells as the selection.

#include "kv-pager.cuh"
#include "qsa.cuh"
#include "ggml-kv-pager.h"

#if defined(GGML_USE_HIP)

#include <chrono>
#include <thread>

static_assert(sizeof(ggml_kv_page_copy) == 20, "the kernels read the lists word by word");

struct kvp_layout {
    size_t k_row, v_row, stride;
    int    cells;
};

static __global__ void k_kvp_stamp(uint64_t * stamp, const uint64_t ticket) {
    __hip_atomic_store(stamp, ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// one workgroup per copy. STORE: slot -> host page, the listed rows; else host page -> slot, all of it
template <bool STORE>
static __global__ __launch_bounds__(128) void k_kvp_copy(
        const ggml_kv_page_copy * __restrict__ list, uint8_t * __restrict__ k, uint8_t * __restrict__ v,
        uint8_t * __restrict__ host, int32_t * __restrict__ table, const kvp_layout l) {
    __shared__ ggml_kv_page_copy c;
    const int tid = threadIdx.x;
    if (tid == 0) {
        c = list[blockIdx.x];
        if (c.prev >= 0) {
            table[c.prev] = -1;
        }
        table[c.page] = (c.rows & GGML_KV_PAGE_DROP) ? -1 : c.slot;
    }
    __syncthreads();

    uint8_t * hp = host + (size_t) c.host*l.stride;
    uint8_t * kp = k + (size_t) c.slot*l.cells*l.k_row;
    uint8_t * vp = v + (size_t) c.slot*l.cells*l.v_row;

    if constexpr (STORE) {
        const int nk = (int) (l.k_row/16), nv = (int) (l.v_row/16);
        for (int r = 0; r < l.cells; ++r) {
            if (!((c.rows >> r) & 1u)) {
                continue;
            }
            int4 * hk = (int4 *) (hp + r*l.k_row);
            int4 * hv = (int4 *) (hp + l.cells*l.k_row + r*l.v_row);
            const int4 * sk = (const int4 *) (kp + r*l.k_row);
            const int4 * sv = (const int4 *) (vp + r*l.v_row);
            for (int i = tid; i < nk; i += 128) { hk[i] = sk[i]; }
            for (int i = tid; i < nv; i += 128) { hv[i] = sv[i]; }
        }
    } else {
        const int nk = (int) (l.cells*l.k_row/16), nv = (int) (l.cells*l.v_row/16);
        const int4 * hk = (const int4 *) hp;
        const int4 * hv = hk + nk;
        for (int i = tid; i < nk; i += 128) { ((int4 *) kp)[i] = hk[i]; }
        for (int i = tid; i < nv; i += 128) { ((int4 *) vp)[i] = hv[i]; }
    }
}

// the cell a query selected, -1 if it is none or masked
template <typename M>
static __device__ __forceinline__ int kvp_cell(const int id, const M * __restrict__ mask, const int n_cells) {
    if (id < 0 || id >= n_cells) {
        return -1;
    }
    if (mask != nullptr) {
        float m;
        if constexpr (sizeof(M) == 2) { m = __half2float(mask[id]); } else { m = mask[id]; }
        if (m == -INFINITY) {
            return -1;
        }
    }
    return id;
}

// one workgroup per group of queries: the pages they read, as a bitmap
template <typename M>
static __global__ __launch_bounds__(256) void k_kvp_need(
        const char * __restrict__ ids, const size_t i1, const char * __restrict__ mask, const size_t m1,
        const int ns, const int nq, const int group, const int n_cells, uint32_t * __restrict__ need, const int words) {
    extern __shared__ uint32_t bits[];
    const int tid = threadIdx.x;
    const int q0 = blockIdx.x*group;
    const int n  = (min(nq, q0 + group) - q0)*ns;
    for (int w = tid; w < words; w += 256) { bits[w] = 0; }
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const int q = q0 + i/ns, j = i % ns;
        const int cell = kvp_cell<M>(((const int *) (ids + q*i1))[j], mask ? (const M *) (mask + q*m1) : nullptr, n_cells);
        if (cell >= 0) {
            const int page = cell >> 2;
            atomicOr(&bits[page >> 5], 1u << (page & 31));
        }
    }
    __syncthreads();
    uint32_t * out = need + (size_t) blockIdx.x*words;
    for (int w = tid; w < words; w += 256) { out[w] = bits[w]; }
}

// one workgroup per query: the selected cells as cells of the pool, ascending (the prompt kernel would have to sort them
// otherwise), then -1
template <typename M>
static __global__ __launch_bounds__(256) void k_kvp_translate(
        const char * __restrict__ ids, const size_t i1, const char * __restrict__ mask, const size_t m1,
        const int ns, const int n_cells, const int32_t * __restrict__ table, const int words, int * __restrict__ out,
        uint32_t * unmapped) {
    extern __shared__ uint32_t bits[]; // 4 per slot
    __shared__ int scan[256];
    const int tid = threadIdx.x, q = blockIdx.x;
    for (int w = tid; w < words; w += 256) { bits[w] = 0; }
    __syncthreads();
    const int * row = (const int *) (ids + q*i1);
    const M * mr = mask ? (const M *) (mask + q*m1) : nullptr;
    for (int j = tid; j < ns; j += 256) {
        const int cell = kvp_cell<M>(row[j], mr, n_cells);
        if (cell >= 0) {
            const int slot = table[cell >> 2];
            if (slot < 0 || (slot >> 3) >= words) {
                *unmapped = 1;
                continue;
            }
            atomicOr(&bits[slot >> 3], 1u << (4*(slot & 7) + (cell & 3)));
        }
    }
    __syncthreads();
    const int per = (words + 255)/256;
    const int lo = min(words, tid*per), hi = min(words, lo + per);
    int n = 0;
    for (int w = lo; w < hi; ++w) { n += __popc(bits[w]); }
    scan[tid] = n;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int x = tid >= off ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += x;
        __syncthreads();
    }
    int * dst = out + (size_t) q*ns;
    int o = scan[tid] - n;
    for (int w = lo; w < hi; ++w) {
        uint32_t b = bits[w];
        while (b) {
            dst[o++] = 32*w + (__ffs(b) - 1);
            b &= b - 1;
        }
    }
    for (int j = scan[255] + tid; j < ns; j += 256) { dst[j] = -1; }
}

// f16: the layouts the prompt kernel reads (qsa_pack_keys, qsa_pack_values), for the whole pool
static __global__ __launch_bounds__(256) void k_kvp_pack_f16(
        const uint8_t * __restrict__ k, const uint8_t * __restrict__ v, const size_t k1, const size_t k2, const size_t v1, const size_t v2,
        uint16_t * __restrict__ pk, uint16_t * __restrict__ pv, const int n_slots) {
    const int slot = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const size_t b = (size_t) head*n_slots + slot;
    for (int key = 0; key < 4; ++key) {
        const size_t cell = (size_t) slot*4 + key;
        pk[b*1024 + (size_t) (d/16)*64 + key*16 + d%16] = ((const uint16_t *) (k + cell*k1 + head*k2))[d];
        pv[b*1024 + (size_t) d*4 + key]                 = ((const uint16_t *) (v + cell*v1 + head*v2))[d];
    }
}

static void kvp_poke(void * stream) {
    // a query makes the driver submit what it still holds back
    (void) hipStreamQuery((hipStream_t) stream);
}

static void kvp_wait(ggml_kv_pager * p, const uint64_t ticket) {
    if (*p->stamp >= ticket) {
        return;
    }
    kvp_poke(p->stream);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 1; *p->stamp < ticket; ++i) {
        if (i % 4096 == 0) {
            kvp_poke(p->stream);
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                GGML_ABORT("the paged K/V attention got no answer from the GPU for 60 s");
            }
        }
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

struct kvp_op {
    ggml_backend_cuda_context & ctx;
    ggml_tensor *   dst;
    ggml_kv_pager * p;
    int             layer;

    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * ids  = dst->src[3];
    const ggml_tensor * mask = dst->src[4];

    const int    ns   = (int) ids->ne[0];
    const size_t ids1 = ids->ne[1] == 1 ? 0 : ids->nb[1]; // one row for all queries
    const int n_cells = p->n_pages*p->page_cells;

    static constexpr int GROUP = 16; // queries per bitmap

    int32_t * table() const { return p->table + (size_t) layer*p->n_pages; }

    void stamp(const uint64_t ticket) {
        k_kvp_stamp<<<1, 1, 0, ctx.stream()>>>(const_cast<uint64_t *>(p->stamp), ticket);
        CUDA_CHECK(cudaGetLastError());
    }

    template <bool STORE>
    void copies(const ggml_kv_page_copy * list, const int n) {
        const kvp_layout l = { p->k_row, p->v_row, p->host_stride, p->page_cells };
        k_kvp_copy<STORE><<<n, 128, 0, ctx.stream()>>>(list, (uint8_t *) k->data, (uint8_t *) v->data, p->host, table(), l);
        CUDA_CHECK(cudaGetLastError());
    }

    // bitmaps of queries [q0, q0 + n) into out, on the host when this returns
    void need(const int q0, const int n, const int group, uint32_t * out) {
        const int    groups = (n + group - 1)/group;
        const size_t lds    = (size_t) p->need_words*sizeof(uint32_t);
        const char * i = (const char *) ids->data + q0*ids1;
        const char * m = mask ? (const char *) mask->data + q0*mask->nb[1] : nullptr;
        if (mask && mask->type == GGML_TYPE_F16) {
            k_kvp_need<half><<<groups, 256, lds, ctx.stream()>>>(i, ids1, m, mask->nb[1], ns, n, group, n_cells, out, p->need_words);
        } else {
            k_kvp_need<float><<<groups, 256, lds, ctx.stream()>>>(i, ids1, m, mask ? mask->nb[1] : 0, ns, n, group, n_cells, out, p->need_words);
        }
        CUDA_CHECK(cudaGetLastError());
        const uint64_t t = ++p->ticket;
        stamp(t);
        kvp_wait(p, t);
    }

    void translate(const int q0, const int n, int * out) {
        const int    words = (p->n_slots + 7)/8;
        const size_t lds   = (size_t) words*sizeof(uint32_t);
        const char * i = (const char *) ids->data + q0*ids1;
        const char * m = mask ? (const char *) mask->data + q0*mask->nb[1] : nullptr;
        if (mask && mask->type == GGML_TYPE_F16) {
            k_kvp_translate<half><<<n, 256, lds, ctx.stream()>>>(i, ids1, m, mask->nb[1], ns, n_cells, table(), words, out, const_cast<uint32_t *>(p->unmapped));
        } else {
            k_kvp_translate<float><<<n, 256, lds, ctx.stream()>>>(i, ids1, m, mask ? mask->nb[1] : 0, ns, n_cells, table(), words, out, const_cast<uint32_t *>(p->unmapped));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // queries [q0, q0 + n), whose pages are resident
    void attend(const int q0, const int n) {
        ggml_cuda_pool_alloc<int> cells(ctx.pool(), (size_t) n*ns);
        translate(q0, n, cells.get());

        const int  gqa    = (int) (q->ne[2]/k->ne[2]);
        const bool prompt = n > 8 && (ggml_cuda_qsa_caps(ggml_cuda_info().devices[ctx.device].cc, k->ne[0], gqa, k->type, v->type) & GGML_CUDA_QSA_PROMPT);

        ggml_cuda_pool_alloc<uint16_t> pk(ctx.pool()), pv(ctx.pool());
        ggml_tensor tpk = {}, tpv = {};
        if (prompt && k->type == GGML_TYPE_F16) {
            pk.alloc((size_t) p->n_slots*k->ne[2]*1024);
            pv.alloc((size_t) p->n_slots*k->ne[2]*1024);
            k_kvp_pack_f16<<<dim3(p->n_slots, k->ne[2]), 256, 0, ctx.stream()>>>((const uint8_t *) k->data, (const uint8_t *) v->data,
                k->nb[1], k->nb[2], v->nb[1], v->nb[2], pk.get(), pv.get(), p->n_slots);
            CUDA_CHECK(cudaGetLastError());
            tpk.data = pk.get();
            tpv.data = pv.get();
        }

        const int step = prompt ? n : 8;
        for (int a = 0; a < n; a += step) {
            const int m = std::min(step, n - a);
            ggml_tensor tq = *q, ti = *ids, td = *dst;
            tq.ne[1] = m;
            tq.data  = (char *) q->data + (q0 + a)*q->nb[1];
            ti.ne[1] = m;
            ti.nb[1] = (size_t) ns*sizeof(int);
            ti.nb[2] = ti.nb[3] = ti.nb[1]*m;
            ti.data  = cells.get() + (size_t) a*ns;
            td.ne[2] = m;
            td.data  = (char *) dst->data + (q0 + a)*dst->nb[2];
            td.op    = GGML_OP_FLASH_ATTN_EXT;
            const float params[3] = { ggml_get_op_params_f32(dst, GGML_KV_PAGER_P_SCALE), 0.0f, 0.0f };
            memset(td.op_params, 0, sizeof(td.op_params));
            memcpy(td.op_params, params, sizeof(params));
            for (auto & s : td.src) { s = nullptr; }
            td.src[0] = &tq;
            td.src[1] = const_cast<ggml_tensor *>(k);
            td.src[2] = const_cast<ggml_tensor *>(v);
            td.src[5] = &ti;
            if (prompt) {
                td.src[8] = tpk.data ? &tpk : nullptr;
                td.src[9] = tpv.data ? &tpv : nullptr;
                ggml_cuda_flash_attn_ext_qsa(ctx, &td);
            } else {
                ggml_cuda_flash_attn_ext_qsa_decode(ctx, &td);
            }
        }
    }

    ggml_kv_page_copy * next_list(int & slot) {
        slot = (int) (p->list_next++ % (uint32_t) p->n_lists);
        kvp_wait(p, p->list_ticket[slot]);
        return p->lists + (size_t) slot*p->list_len;
    }

    void rounds(const int q0, const int n, const int group, const uint32_t * bitmaps) {
        const int groups = (n + group - 1)/group;
        for (int first = 0; first < groups; ) {
            int li, n_copies = 0;
            ggml_kv_page_copy * list = next_list(li);
            const uint64_t t = ++p->ticket;
            const int done = p->round(p->ctx, layer, bitmaps, groups, first, list, &n_copies, t);
            const int a = first*group, m = std::min(n - a, std::max(done, 1)*group);
            if (done <= 0) {
                // more pages than the pool has slots: one query at a time
                GGML_ASSERT(group > 1 && "one query needs more pages than the pool holds");
                uint32_t * single = p->need + (size_t) p->max_groups*p->need_words;
                need(q0 + a, m, 1, single);
                rounds(q0 + a, m, 1, single);
                first++;
                continue;
            }
            if (n_copies > 0) {
                copies<false>(list, n_copies);
                stamp(t);
                p->list_ticket[li] = t;
            }
            attend(q0 + a, m);
            first += done;
        }
    }

    void run() {
        p->poke   = kvp_poke;
        p->stream = ctx.stream();

        int li;
        ggml_kv_page_copy * list = next_list(li);
        const uint64_t t = ++p->ticket;
        const int n_stores = p->stores(p->ctx, layer, list, t);
        if (n_stores > 0) {
            copies<true>(list, n_stores);
            p->list_ticket[li] = t; // passed with the stamp of the bitmaps
        }
        const int nq    = (int) q->ne[1];
        const int group = nq <= 8 ? nq : GROUP;
        GGML_ASSERT((nq + group - 1)/group <= p->max_groups);
        need(0, nq, group, p->need);
        rounds(0, nq, group, p->need);
    }
};

static ggml_kv_pager * kvp_of(const ggml_tensor * dst) {
    const uint64_t lo = (uint32_t) ggml_get_op_params_i32(dst, GGML_KV_PAGER_P_PTR_LO);
    const uint64_t hi = (uint32_t) ggml_get_op_params_i32(dst, GGML_KV_PAGER_P_PTR_HI);
    return (ggml_kv_pager *) (uintptr_t) (lo | (hi << 32));
}

bool ggml_cuda_kv_paged_attn_supported(const int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * ids = dst->src[3];
    return q && k && v && ids &&
        (ggml_cuda_qsa_caps(ggml_cuda_info().devices[device].cc, k->ne[0], q->ne[2]/k->ne[2], k->type, v->type) & GGML_CUDA_QSA_DECODE) &&
        k->ne[1] % 4 == 0 && k->ne[1] <= 262140 && ids->ne[0] <= 2560 && ids->nb[0] == sizeof(int) &&
        k->nb[0] == ggml_type_size(k->type) && v->nb[0] == ggml_type_size(v->type) && k->nb[1] % 16 == 0 && v->nb[1] % 16 == 0 &&
        q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0;
}

void ggml_cuda_op_kv_paged_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_kv_pager * p = kvp_of(dst);
    const ggml_tensor * k = dst->src[1], * v = dst->src[2];
    GGML_ASSERT(p->page_cells == 4 && k->ne[1] == (int64_t) p->n_slots*p->page_cells);
    GGML_ASSERT(k->nb[1] == p->k_row && v->nb[1] == p->v_row && ggml_is_contiguous(dst));
    kvp_op op{ctx, dst, p, ggml_get_op_params_i32(dst, GGML_KV_PAGER_P_LAYER)};
    op.run();
}

#else // !defined(GGML_USE_HIP)

// attends with the QSA kernels, which are HIP only
bool ggml_cuda_kv_paged_attn_supported(int, const ggml_tensor *) { return false; }
void ggml_cuda_op_kv_paged_attn(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("paged K/V attention is HIP-only"); }

#endif // defined(GGML_USE_HIP)
