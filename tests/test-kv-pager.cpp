// ROCmFPX [TAG_KV_PAGER] the paged K/V cache: the host pager against a model of the cache, with a device that does its
// work late (as a GPU does), and with --gpu the op itself against attention computed here.

#include "../src/llama-kv-pager.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// the pager is compiled into this test, llama's logging is not
void llama_log_internal(ggml_log_level level, const char * format, ...);
void llama_log_internal(ggml_log_level /*level*/, const char * format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
}

static double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// not zeroed, like pinned memory that was used before
static void * plain_alloc(size_t n) {
    void * p = malloc(n);
    if (p) { memset(p, 0x5a, n); }
    return p;
}
static void   plain_free(void * p)  { free(p); }

//
// host side
//

struct late_device {
    std::deque<std::function<void()>> queue;
    std::mt19937 rng{7};

    void submit(std::function<void()> f) {
        queue.push_back(std::move(f));
        if (rng() % 4 == 0) {
            some();
        }
    }
    // the copies of a list run at the same time: in any order, the page table's updates among them
    void submit_unordered(std::vector<std::function<void()>> & f) {
        std::shuffle(f.begin(), f.end(), rng);
        for (auto & x : f) {
            submit(std::move(x));
        }
        f.clear();
    }
    void some() {
        for (size_t n = 1 + rng() % 3; n > 0 && !queue.empty(); --n) {
            queue.front()();
            queue.pop_front();
        }
    }
    static void poke(void * self) { ((late_device *) self)->some(); }
};

struct host_case {
    const char * name;
    int32_t n_layer, n_cells, n_slots, n_batch;
    size_t  ram_pages; // 0: all, no file
    int     n_steps;
};

static void test_host(const host_case & hc, const std::string & dir, uint32_t seed) {
    const size_t k_row = 48, v_row = 64; // small rows, so that a run covers many pages
    const auto t0 = std::chrono::steady_clock::now();
    late_device gpu;
    gpu.rng.seed(seed);

    const int32_t n_pages = hc.n_cells/4;
    std::vector<int32_t> table((size_t) hc.n_layer*n_pages, -1);

    llama_kv_pager_params par;
    par.n_layer    = hc.n_layer;
    par.n_cells    = hc.n_cells;
    par.n_slots    = hc.n_slots;
    par.n_batch    = hc.n_batch;
    par.k_row      = k_row;
    par.v_row      = v_row;
    par.ram_bytes  = hc.ram_pages*llama_kv_pager::page_stride(k_row, v_row);
    par.dir        = dir;
    par.table      = table.data();
    par.host_alloc = plain_alloc;
    par.host_free  = plain_free;
    llama_kv_pager pager(par);
    ggml_kv_pager * p = pager.device();
    p->poke   = late_device::poke;
    p->stream = &gpu;
    CHECK((hc.ram_pages != 0) == (pager.file_bytes() > 0));

    // the pools, and what each row should hold: a value made from (layer, cell, generation)
    std::vector<std::vector<uint8_t>> pk(hc.n_layer), pv(hc.n_layer);
    for (int il = 0; il < hc.n_layer; ++il) {
        pk[il].resize((size_t) hc.n_slots*4*k_row);
        pv[il].resize((size_t) hc.n_slots*4*v_row);
    }
    std::vector<uint32_t> gen(hc.n_cells, 0);
    const auto fill = [&](uint8_t * row, size_t n, int il, uint32_t cell, uint32_t g, bool v) {
        uint32_t x = (uint32_t) il*2654435761u ^ cell*2246822519u ^ g*3266489917u ^ (v ? 0x5bd1e995u : 0u);
        for (size_t i = 0; i < n; i += 4) {
            x = x*1664525u + 1013904223u;
            memcpy(row + i, &x, 4);
        }
    };
    const auto same = [&](const uint8_t * row, size_t n, int il, uint32_t cell, bool v) {
        uint8_t want[64];
        fill(want, n, il, cell, gen[cell], v);
        return memcmp(row, want, n) == 0;
    };

    std::mt19937 rng(hc.n_cells + hc.n_slots + seed);
    uint32_t head = 0, used = 0, serial = 0;
    size_t   n_checked = 0;

    for (int step = 0; step < hc.n_steps; ++step) {
        // a batch: mostly the next cells in a row, sometimes a rollback, sometimes scattered cells
        const int kind = rng() % 10;
        const int n = kind < 6 ? 1 + rng() % 5 : hc.n_batch;
        std::vector<uint32_t> cells;
        if (kind == 9 && used > 0) {
            for (int i = 0; i < n; ++i) { cells.push_back(rng() % used); }
            std::sort(cells.begin(), cells.end());
            cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
            std::shuffle(cells.begin(), cells.end(), rng);
        } else {
            if (kind == 8) { head = head > 7 ? head - rng() % 7 : 0; }
            if (head + n > (uint32_t) hc.n_cells) { head = rng() % 9; }
            for (int i = 0; i < n; ++i) { cells.push_back(head + i); }
            head += n;
            used = std::max(used, head);
        }
        pager.begin(cells.data(), (int32_t) cells.size());
        serial++;
        for (const uint32_t c : cells) { gen[c] = serial; }

        const int stop_at = rng() % 50 == 0 ? (int) (rng() % hc.n_layer) : hc.n_layer; // a graph that was aborted
        for (int il = 0; il < stop_at; ++il) {
            // set_rows
            for (const uint32_t c : cells) {
                const int64_t at = pager.pool_cell(il, c);
                CHECK(at >= 0 && at < (int64_t) hc.n_slots*4);
                gpu.submit([&, at, c, il, g = gen[c]] {
                    fill(pk[il].data() + at*k_row, k_row, il, c, g, false);
                    fill(pv[il].data() + at*v_row, v_row, il, c, g, true);
                });
            }
            int32_t * tab = table.data() + (size_t) il*n_pages;
            // the op: stores
            std::vector<ggml_kv_page_copy> list(p->list_len);
            const uint64_t t = ++p->ticket;
            const int32_t ns = p->stores(p->ctx, il, list.data(), t);
            std::vector<std::function<void()>> copies;
            for (int32_t i = 0; i < ns; ++i) {
                copies.push_back([c = list[i], tab] { if (c.prev >= 0) { tab[c.prev] = -1; } });
                copies.push_back([c = list[i], tab] { tab[c.page] = (c.rows & GGML_KV_PAGE_DROP) ? -1 : c.slot; });
                copies.push_back([&, c = list[i], il] {
                    uint8_t * h = p->host + c.host*p->host_stride;
                    for (int r = 0; r < 4; ++r) {
                        if (c.rows >> r & 1) {
                            memcpy(h + r*k_row,           pk[il].data() + (c.slot*4 + r)*k_row, k_row);
                            memcpy(h + 4*k_row + r*v_row, pv[il].data() + (c.slot*4 + r)*v_row, v_row);
                        }
                    }
                });
            }
            gpu.submit_unordered(copies);
            gpu.submit([&, t] { *p->stamp = t; });

            // selections: a slowly moving set of blocks, some more at random
            const int groups = 1 + rng() % std::min(4, p->max_groups);
            std::vector<uint32_t> need((size_t) groups*p->need_words, 0);
            const int per_group = std::min<int>(hc.n_slots, 1 + rng() % (hc.n_slots/2 + 1));
            for (int g = 0; g < groups; ++g) {
                for (int i = 0; i < per_group; ++i) {
                    const uint32_t c = rng() % 3 ? (uint32_t) ((step/8*131 + i*17) % used) : (uint32_t) (rng() % used);
                    if (gen[c]) { need[(size_t) g*p->need_words + (c/4)/32] |= 1u << (c/4 % 32); }
                }
            }
            for (int first = 0; first < groups; ) {
                int32_t n_copies = 0;
                const uint64_t tr = ++p->ticket;
                const int32_t done = p->round(p->ctx, il, need.data(), groups, first, list.data(), &n_copies, tr);
                CHECK(done > 0 && first + done <= groups && n_copies <= hc.n_slots);
                for (int32_t i = 0; i < n_copies; ++i) {
                    copies.push_back([c = list[i], tab] { if (c.prev >= 0) { tab[c.prev] = -1; } });
                    copies.push_back([c = list[i], tab] { tab[c.page] = c.slot; });
                    copies.push_back([&, c = list[i], il] {
                        const uint8_t * h = p->host + c.host*p->host_stride;
                        memcpy(pk[il].data() + (size_t) c.slot*4*k_row, h, 4*k_row);
                        memcpy(pv[il].data() + (size_t) c.slot*4*v_row, h + 4*k_row, 4*v_row);
                    });
                }
                gpu.submit_unordered(copies);
                gpu.submit([&, tr] { *p->stamp = tr; });
                // the attention: every row of every page of these groups, at this point of the stream
                gpu.submit([&, done, tab, il, gens = gen, bits = std::vector<uint32_t>(need.begin() + (size_t) first*p->need_words, need.begin() + (size_t) (first + done)*p->need_words)] {
                    for (int32_t w = 0; w < done*p->need_words; ++w) {
                        for (int b = 0; b < 32; ++b) {
                            if (!(bits[w] >> b & 1)) { continue; }
                            const int32_t page = (w % p->need_words)*32 + b;
                            CHECK(tab[page] >= 0);
                            for (int r = 0; r < 4; ++r) {
                                const uint32_t c = page*4 + r;
                                if (gens[c] == 0) { continue; }
                                uint8_t want[64];
                                fill(want, k_row, il, c, gens[c], false);
                                CHECK(memcmp(want, pk[il].data() + (size_t) (tab[page]*4 + r)*k_row, k_row) == 0);
                                fill(want, v_row, il, c, gens[c], true);
                                CHECK(memcmp(want, pv[il].data() + (size_t) (tab[page]*4 + r)*v_row, v_row) == 0);
                                n_checked++;
                            }
                        }
                    }
                });
                first += done;
            }
        }
        if (stop_at < hc.n_layer) {
            // the rows of an aborted batch are lost: write them again, as the cache would after a retry
            while (!gpu.queue.empty()) { gpu.some(); }
            for (int il = 0; il < hc.n_layer; ++il) {
                for (const uint32_t c : cells) {
                    uint8_t row[64];
                    if (il == 0) { gen[c] = serial + 1000000; }
                    fill(row, k_row, il, c, gen[c], false);
                    pager.write_rows(il, c, 1, false, row);
                    fill(row, v_row, il, c, gen[c], true);
                    pager.write_rows(il, c, 1, true, row);
                }
            }
        }
        if (step % 97 == 0) {
            // save a range, and restore another
            while (!gpu.queue.empty()) { gpu.some(); }
            const uint32_t c0 = rng() % used, n_rows = 1 + rng() % (used - c0);
            for (int il = 0; il < hc.n_layer; ++il) {
                std::vector<uint8_t> k(n_rows*k_row), v(n_rows*v_row);
                pager.read_rows(il, c0, n_rows, false, k.data());
                pager.read_rows(il, c0, n_rows, true,  v.data());
                for (uint32_t i = 0; i < n_rows; ++i) {
                    if (gen[c0 + i]) {
                        CHECK(same(k.data() + i*k_row, k_row, il, c0 + i, false));
                        CHECK(same(v.data() + i*v_row, v_row, il, c0 + i, true));
                    }
                }
            }
            // as a state is read: the K rows of all layers, then the V rows, now and then more than host memory holds
            const uint32_t w0 = rng() % used, m = 1 + rng() % std::min<uint32_t>(used - w0, step % 2 ? 300 : used);
            serial++;
            for (uint32_t i = 0; i < m; ++i) { gen[w0 + i] = serial; }
            for (int il_v = 0; il_v < 2*hc.n_layer; ++il_v) {
                const int    il  = il_v % hc.n_layer;
                const bool   v   = il_v >= hc.n_layer;
                const size_t row = v ? v_row : k_row;
                std::vector<uint8_t> x(m*row);
                for (uint32_t i = 0; i < m; ++i) {
                    fill(x.data() + i*row, row, il, w0 + i, serial, v);
                }
                pager.write_rows(il, w0, m, v, x.data());
            }
        }
        if (step == hc.n_steps*2/3) {
            while (!gpu.queue.empty()) { gpu.some(); }
            pager.clear();
            std::fill(gen.begin(), gen.end(), 0);
            head = used = 0;
        }
    }
    while (!gpu.queue.empty()) { gpu.some(); }
    const auto st = pager.stats();
    printf("%-22s ok: %6.1f k rows checked, %llu hits, %llu from host memory (%llu from the file in %llu reads), %llu written, %.1f s\n",
            hc.name, n_checked/1e3, (unsigned long long) st.n_hits, (unsigned long long) st.n_ram, (unsigned long long) st.n_file,
            (unsigned long long) st.n_reads, (unsigned long long) st.n_written, seconds_since(t0));
    fflush(stdout);
}

//
// the op
//

static ggml_backend_dev_t gpu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return dev;
        }
    }
    return nullptr;
}

static std::vector<float> rows_as_float(ggml_type type, const uint8_t * data, int64_t n) {
    std::vector<float> out(n);
    if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) data, out.data(), n);
    } else {
        ggml_get_type_traits(type)->to_float(data, out.data(), n);
    }
    return out;
}

struct gpu_case {
    ggml_type type;
    int       n_queries;
    int       n_head;
    bool      with_mask;
    bool      file;
    int       n_slots;
};

static constexpr int D = 256, KV_HEADS = 2, CELLS = 12288, N_IDS = 1027;

static bool test_gpu(ggml_backend_t backend, const gpu_case & gc, const std::string & dir) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using caps_t = uint32_t (*)(ggml_backend_dev_t, int64_t, int64_t, ggml_type, ggml_type);
    auto caps = (caps_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_qsa_caps");
    if (!caps || !(caps(ggml_backend_get_device(backend), D, gc.n_head/KV_HEADS, gc.type, gc.type) & 1)) {
        printf("skipped: the device has no kernels for block-sparse attention\n");
        return false;
    }

    std::mt19937 rng(gc.n_queries*31 + gc.type + gc.n_slots);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // the pool and the page table in VRAM
    ggml_init_params ip = { 16*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr pool_ctx(ggml_init(ip));
    ggml_tensor * pool_k = ggml_new_tensor_2d(pool_ctx.get(), gc.type, D*KV_HEADS, gc.n_slots*4);
    ggml_tensor * pool_v = ggml_new_tensor_2d(pool_ctx.get(), gc.type, D*KV_HEADS, gc.n_slots*4);
    ggml_tensor * table  = ggml_new_tensor_1d(pool_ctx.get(), GGML_TYPE_I32, CELLS/4);
    ggml_backend_buffer_ptr pool_buf(ggml_backend_alloc_ctx_tensors(pool_ctx.get(), backend));
    CHECK(pool_buf);
    ggml_backend_buffer_clear(pool_buf.get(), 0xff);

    llama_kv_pager_params par;
    par.n_layer    = 1;
    par.n_cells    = CELLS;
    par.n_slots    = gc.n_slots;
    par.n_batch    = std::max(gc.n_queries, 512);
    par.k_row      = pool_k->nb[1];
    par.v_row      = pool_v->nb[1];
    par.ram_bytes  = gc.file ? 1 : 0; // the least it can do with
    par.dir        = dir;
    par.table      = (int32_t *) table->data;
    par.host_alloc = (void * (*)(size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_mapped_alloc");
    par.host_free  = (void (*)(void *))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_mapped_free");
    llama_kv_pager pager(par);

    // the history, except the cells this batch writes (the last ones)
    std::vector<float> kf((size_t) CELLS*D*KV_HEADS), vf(kf.size());
    for (auto & x : kf) { x = gauss(rng); }
    for (auto & x : vf) { x = gauss(rng); }
    const int n_new = gc.n_queries, n_old = CELLS - n_new;
    std::vector<uint8_t> kq((size_t) CELLS*par.k_row), vq((size_t) CELLS*par.v_row);
    if (gc.type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(kf.data(), (ggml_fp16_t *) kq.data(), kf.size());
        ggml_fp32_to_fp16_row(vf.data(), (ggml_fp16_t *) vq.data(), vf.size());
    } else {
        ggml_quantize_chunk(gc.type, kf.data(), kq.data(), 0, CELLS, D*KV_HEADS, nullptr);
        ggml_quantize_chunk(gc.type, vf.data(), vq.data(), 0, CELLS, D*KV_HEADS, nullptr);
    }
    pager.write_rows(0, 0, n_old, false, kq.data());
    pager.write_rows(0, 0, n_old, true,  vq.data());

    std::vector<uint32_t> cells(n_new);
    for (int i = 0; i < n_new; ++i) { cells[i] = n_old + i; }
    pager.begin(cells.data(), n_new);

    // each query: whole blocks that move slowly from query to query, single cells at the end, some -1
    std::vector<int32_t> ids((size_t) N_IDS*gc.n_queries, -1);
    std::vector<float>   mask(gc.with_mask ? (size_t) CELLS*gc.n_queries : 0, 0.0f);
    std::vector<int> blocks(CELLS/4);
    for (int i = 0; i < CELLS/4; ++i) { blocks[i] = i; }
    std::shuffle(blocks.begin(), blocks.end(), rng);
    for (int q = 0; q < gc.n_queries; ++q) {
        for (int s = 0; s < 24; ++s) { std::swap(blocks[rng() % 256], blocks[rng() % blocks.size()]); }
        std::vector<int> row(blocks.begin(), blocks.begin() + 250);
        if (q % 3 == 0) { std::sort(row.begin(), row.end()); }
        int n = 0;
        for (const int b : row) { for (int i = 0; i < 4; ++i) { ids[(size_t) q*N_IDS + n++] = 4*b + i; } }
        for (int i = 0; i < 9; ++i) {
            const int c = rng() % CELLS;
            if (std::find(ids.begin() + (size_t) q*N_IDS, ids.begin() + (size_t) q*N_IDS + n, c) == ids.begin() + (size_t) q*N_IDS + n) {
                ids[(size_t) q*N_IDS + n++] = c;
            }
        }
        if (gc.with_mask) {
            for (int i = 0; i < CELLS; ++i) { if (rng() % 5 == 0) { mask[(size_t) q*CELLS + i] = -INFINITY; } }
        }
    }
    std::vector<float> qf((size_t) D*gc.n_queries*gc.n_head);
    for (auto & x : qf) { x = gauss(rng); }

    ggml_init_params gp = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(gp));
    ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, gc.n_queries, gc.n_head);
    ggml_tensor * i    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_IDS, gc.n_queries);
    ggml_tensor * m    = gc.with_mask ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, CELLS, gc.n_queries) : nullptr;
    ggml_tensor * k_in = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D*KV_HEADS, n_new);
    ggml_tensor * v_in = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D*KV_HEADS, n_new);
    ggml_tensor * at   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_new);
    ggml_tensor * k    = ggml_set_rows(ctx.get(), pool_k, k_in, at);
    ggml_tensor * v    = ggml_set_rows(ctx.get(), pool_v, v_in, at);
    k = ggml_permute(ctx.get(), ggml_reshape_3d(ctx.get(), k, D, KV_HEADS, gc.n_slots*4), 0, 2, 1, 3);
    v = ggml_permute(ctx.get(), ggml_reshape_3d(ctx.get(), v, D, KV_HEADS, gc.n_slots*4), 0, 2, 1, 3);
    const float scale = 1.0f/64.0f;
    ggml_tensor * out = ggml_kv_paged_attn(ctx.get(), q, k, v, i, m, pager.device(), 0, scale);
    CHECK(ggml_backend_supports_op(backend, out));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    CHECK(buf);
    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(i, ids.data(), 0, ggml_nbytes(i));
    if (m) {
        std::vector<ggml_fp16_t> mh(mask.size());
        ggml_fp32_to_fp16_row(mask.data(), mh.data(), mask.size());
        ggml_backend_tensor_set(m, mh.data(), 0, ggml_nbytes(m));
    }
    ggml_backend_tensor_set(k_in, kf.data() + (size_t) n_old*D*KV_HEADS, 0, ggml_nbytes(k_in));
    ggml_backend_tensor_set(v_in, vf.data() + (size_t) n_old*D*KV_HEADS, 0, ggml_nbytes(v_in));
    std::vector<int64_t> rows(n_new);
    for (int j = 0; j < n_new; ++j) { rows[j] = pager.pool_cell(0, cells[j]); }
    ggml_backend_tensor_set(at, rows.data(), 0, ggml_nbytes(at));

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    const double ms = seconds_since(t0)*1e3;
    CHECK(*pager.device()->unmapped == 0);
    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

    // the same attention, in float
    const std::vector<float> kx = rows_as_float(gc.type, kq.data(), kf.size()), vx = rows_as_float(gc.type, vq.data(), vf.size());
    std::vector<float> want(got.size(), 0.0f);
    std::vector<std::thread> pool;
    for (int t = 0; t < 6; ++t) {
        pool.emplace_back([&, t] {
            for (int qi = t; qi < gc.n_queries; qi += 6) {
                for (int h = 0; h < gc.n_head; ++h) {
                    const int kh = h/(gc.n_head/KV_HEADS);
                    const float * qr = qf.data() + ((size_t) h*gc.n_queries + qi)*D;
                    std::vector<std::pair<double, int>> w;
                    double top = -INFINITY, sum = 0.0;
                    for (int j = 0; j < N_IDS; ++j) {
                        const int c = ids[(size_t) qi*N_IDS + j];
                        if (c < 0 || (gc.with_mask && mask[(size_t) qi*CELLS + c] != 0.0f)) { continue; }
                        const float * kr = kx.data() + ((size_t) c*KV_HEADS + kh)*D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) { dot += (double) qr[d]*kr[d]; }
                        w.push_back({ dot*scale, c });
                        top = std::max(top, dot*scale);
                    }
                    for (auto & x : w) { x.first = std::exp(x.first - top); sum += x.first; }
                    float * o = want.data() + ((size_t) qi*gc.n_head + h)*D;
                    for (const auto & x : w) {
                        const float * vr = vx.data() + ((size_t) x.second*KV_HEADS + kh)*D;
                        for (int d = 0; d < D; ++d) { o[d] += (float) (x.first/sum*vr[d]); }
                    }
                }
            }
        });
    }
    for (auto & t : pool) { t.join(); }
    double err = 0.0, ref = 0.0;
    for (size_t j = 0; j < got.size(); ++j) {
        err += ((double) got[j] - want[j])*((double) got[j] - want[j]);
        ref += (double) want[j]*want[j];
    }
    const auto st = pager.stats();
    printf("%-5s %4d queries x %2d heads%s%s, %4d slots: error %.1e, %llu rounds, %llu pages copied (%llu read), %.2f ms\n",
            ggml_type_name(gc.type), gc.n_queries, gc.n_head, gc.with_mask ? ", mask" : "", gc.file ? ", file" : "", gc.n_slots, err/ref,
            (unsigned long long) st.n_rounds, (unsigned long long) st.n_ram, (unsigned long long) st.n_file, ms);
    fflush(stdout);
    CHECK(err/ref < 1e-5);
    return true;
}

int main(int argc, char ** argv) {
    bool gpu = false;
    uint32_t seed = 0;
    std::string dir = std::filesystem::temp_directory_path().string();
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--gpu")) {
            gpu = true;
        } else if (!strcmp(argv[i], "--dir") && i + 1 < argc) {
            dir = argv[++i];
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            seed = (uint32_t) atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [--gpu] [--dir DIR] [--seed N]\n", argv[0]);
            return 1;
        }
    }
    if (!gpu) {
        const host_case cases[] = {
            { "host memory only",     3,  4096,  80, 64,   0, 1500 },
            { "file, little memory",  3,  4096,  80, 64,   1, 1500 },
            { "file, more memory",    2,  8192, 128, 96, 900, 1500 },
            { "pool of one batch",    2,  2048,  96, 96,   1, 1500 },
        };
        std::vector<std::thread> pool;
        for (const auto & c : cases) {
            pool.emplace_back([&c, dir, seed] { test_host(c, dir, seed); });
        }
        for (auto & t : pool) { t.join(); }
        return 0;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = gpu_device();
    if (!dev) {
        printf("skipped: no GPU\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    CHECK(backend);
    const gpu_case cases[] = {
        { GGML_TYPE_Q8_0,   1, 16, false, false, 1100 },
        { GGML_TYPE_Q8_0,   1, 16, false, true,  1100 },
        { GGML_TYPE_Q8_0,   5, 16, true,  false, 1100 },
        { GGML_TYPE_Q8_0,  40, 16, true,  false, 1100 },
        { GGML_TYPE_Q8_0, 300, 16, false, false, 1100 },
        { GGML_TYPE_Q8_0, 300, 16, true,  true,  1100 },
        { GGML_TYPE_Q8_0, 300, 24, false, true,  2000 },
        { GGML_TYPE_Q8_0, 130, 10, false, false, 1100 }, // no prompt kernel for 5 heads per K/V head
        { GGML_TYPE_Q4_0,   1, 16, false, false, 1100 },
        { GGML_TYPE_Q4_0, 300, 16, false, true,  1100 },
        { GGML_TYPE_F16,    1, 16, false, false, 1100 },
        { GGML_TYPE_F16,    7, 24, true,  true,  1100 },
        { GGML_TYPE_F16,  300, 16, false, true,  1100 },
        { GGML_TYPE_F16,  300, 12, true,  false, 2000 },
    };
    for (const auto & c : cases) {
        if (!test_gpu(backend.get(), c, dir)) {
            break;
        }
    }
    return 0;
}
