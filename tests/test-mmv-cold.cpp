// [RDNA-FAST] [TAG_MMV_COLD] decode-shape mat-vec bench with the weights streamed from VRAM, as in real decode.
//
// test-backend-ops perf repeats one op on one weight, so a matrix below the 80 MB last-level cache (most of a MoE
// model's dense mat-vecs) is timed from the cache. Here every node of the graph reads its own copy of the weight and
// the copies cycle through at least 512 MB, so each read misses the cache as it does when a token walks 40 layers.
//
// Each product is followed by a SQR of its output, so that consecutive products cannot run as one grouped launch
// ([TAG_Q8_GROUP]); a graph of the SQRs alone is timed too and subtracted. --group drops the separators. --glu makes
// each node a gate and an up product of the case on the same activations and their SWIGLU (the fused FFN shape).
//
// usage: test-mmv-cold [-d ROCm0] [-r reps] [--mb 512] [--group] [--glu] case...
//   case = type:K:N[:cols]                 MUL_MAT, weight [K, N], cols activation columns
//        = type:K:N:cols:E:used[:b]        MUL_MAT_ID, weight [K, N, E], `used` experts per column; b = 1 broadcasts
//                                          one activation row to every expert (gate/up), b = used gives each expert
//                                          its own row (down)
// prints us per node and GB/s of weight bytes per node (a MUL_MAT_ID node counts the distinct experts it reads)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

struct mmv_case {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t   K = 0, N = 0, cols = 1, E = 0, used = 0, b = 1;
    std::string text;
};

static bool same_name(const char * a, const std::string & b) {
    if (strlen(a) != b.size()) return false;
    for (size_t i = 0; i < b.size(); ++i) {
        if (tolower((unsigned char) a[i]) != tolower((unsigned char) b[i])) return false;
    }
    return true;
}

static bool parse_case(const char * s, mmv_case & c) {
    c.text = s;
    std::vector<std::string> parts;
    std::string cur;
    for (const char * p = s; ; ++p) {
        if (*p == ':' || *p == 0) {
            parts.push_back(cur);
            cur.clear();
            if (*p == 0) break;
        } else {
            cur += *p;
        }
    }
    if (parts.size() < 3) return false;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && same_name(name, parts[0])) {
            c.type = (ggml_type) t;
        }
    }
    if (c.type == GGML_TYPE_COUNT) return false;
    c.K = atoll(parts[1].c_str());
    c.N = atoll(parts[2].c_str());
    if (parts.size() > 3) c.cols = atoll(parts[3].c_str());
    if (parts.size() > 5) {
        c.E    = atoll(parts[4].c_str());
        c.used = atoll(parts[5].c_str());
        c.b    = parts.size() > 6 ? atoll(parts[6].c_str()) : 1;
    }
    return c.K > 0 && c.N > 0 && c.cols > 0;
}

int main(int argc, char ** argv) {
    const char * dev_name = "ROCm0";
    int          reps     = 20;
    double       min_mb   = 512.0;
    bool         group    = false;
    bool         glu      = false;
    bool         exact    = false; // --exact: the first product against a double-precision one of the dequantized weights
    std::vector<mmv_case> cases;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-d") && i + 1 < argc) {
            dev_name = argv[++i];
        } else if (!strcmp(argv[i], "-r") && i + 1 < argc) {
            reps = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--group")) {
            group = true;
        } else if (!strcmp(argv[i], "--glu")) {
            glu = true;
        } else if (!strcmp(argv[i], "--exact")) {
            exact = true;
        } else if (!strcmp(argv[i], "--mb") && i + 1 < argc) {
            min_mb = atof(argv[++i]);
        } else {
            mmv_case c;
            if (!parse_case(argv[i], c)) {
                fprintf(stderr, "bad case: %s\n", argv[i]);
                return 1;
            }
            cases.push_back(c);
        }
    }
    if (cases.empty()) {
        fprintf(stderr, "usage: %s [-d ROCm0] [-r reps] [--mb 512] type:K:N[:cols[:E:used[:b]]] ...\n", argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(dev_name, nullptr);
    if (!backend) {
        fprintf(stderr, "no backend %s\n", dev_name);
        return 1;
    }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    printf("%-34s %6s %8s %9s %9s %8s %8s\n", "case", "copies", "nodes", "MB/node", "us/node", "GB/s", "sep us");
    for (const mmv_case & c : cases) {
        const bool    is_id     = c.E > 0;
        const int64_t E         = is_id ? c.E : 1;
        const size_t  row_bytes = ggml_row_size(c.type, c.K);
        const size_t  w_bytes   = row_bytes * c.N * E;

        // expert ids: a set per node (every node reads other experts, so the whole of each copy is in the cycle, as
        // when a token walks the layers), the same number of distinct experts in each set
        int64_t read_experts = 1;
        const int64_t n_id_sets = 64;
        std::vector<std::vector<int32_t>> ids(n_id_sets);
        if (is_id) {
            int64_t total_distinct = 0;
            for (int64_t s = 0; s < n_id_sets; ++s) {
                std::set<int32_t> distinct;
                ids[s].resize(c.used * c.cols);
                for (int64_t j = 0; j < c.cols; ++j) {
                    std::vector<int32_t> perm(E);
                    for (int64_t e = 0; e < E; ++e) perm[e] = (int32_t) e;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (int64_t u = 0; u < c.used; ++u) {
                        ids[s][j*c.used + u] = perm[u];
                        distinct.insert(perm[u]);
                    }
                }
                total_distinct += (int64_t) distinct.size();
            }
            read_experts = (total_distinct + n_id_sets/2) / n_id_sets;
        }
        const double mb_node = (double) row_bytes * c.N * read_experts * (glu ? 2 : 1) / 1e6;

        // copies: at least 512 MB of weights in the cycle (a MUL_MAT_ID copy counts in full: its experts are random)
        const int64_t copies = std::max<int64_t>(2, (int64_t) std::ceil(min_mb * 1e6 / (double) w_bytes));
        const int64_t nodes  = std::max<int64_t>(copies, std::min<int64_t>(2048, copies * 8));

        ggml_init_params ip = {
            /* .mem_size   = */ ggml_tensor_overhead() * (copies + 6*nodes + 96) + 2*ggml_graph_overhead_custom(4*nodes + 16, false),
            /* .mem_base   = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);

        std::vector<ggml_tensor *> w(copies);
        for (int64_t i = 0; i < copies; ++i) {
            w[i] = is_id ? ggml_new_tensor_3d(ctx_w, c.type, c.K, c.N, E) : ggml_new_tensor_2d(ctx_w, c.type, c.K, c.N);
        }
        // two activations, alternated so that neighbouring nodes never share an input (no multi-matrix fusion)
        ggml_tensor * x[2];
        std::vector<ggml_tensor *> tid;
        for (int i = 0; i < 2; ++i) {
            x[i] = is_id ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, c.b, c.cols) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.cols);
        }
        if (is_id) {
            for (int64_t s = 0; s < n_id_sets; ++s) {
                tid.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.used, c.cols));
            }
        }
        ggml_cgraph * gf  = ggml_new_graph_custom(ctx, 4*nodes + 16, false);
        ggml_cgraph * gfs = ggml_new_graph_custom(ctx, 4*nodes + 16, false); // the separators alone
        ggml_tensor * sep_in = nullptr;
        ggml_tensor * out0   = nullptr;
        for (int64_t n = 0; n < nodes; ++n) {
            const auto prod = [&](ggml_tensor * wt) {
                return is_id ? ggml_mul_mat_id(ctx, wt, x[n & 1], tid[n % n_id_sets]) : ggml_mul_mat(ctx, wt, x[n & 1]);
            };
            ggml_tensor * out = glu ? ggml_swiglu_split(ctx, prod(w[(2*n) % copies]), prod(w[(2*n + 1) % copies])) : prod(w[n % copies]);
            if (n == 0) {
                out0 = out;
            }
            ggml_build_forward_expand(gf, group ? out : ggml_sqr(ctx, out));
            if (!group) {
                if (!sep_in) {
                    sep_in = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, out->ne);
                }
                ggml_build_forward_expand(gfs, ggml_sqr(ctx, sep_in));
            }
        }

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
        ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf_w || !buf) {
            fprintf(stderr, "%s: allocation failed (%.0f MB of weights)\n", c.text.c_str(), copies * w_bytes / 1e6);
            return 1;
        }
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // one quantized slab of 4 MB worth of rows, repeated through every copy (values do not matter for speed)
        {
            const int64_t slab_rows = std::max<int64_t>(1, std::min<int64_t>(c.N * E, (int64_t) (4e6 / row_bytes)));
            std::vector<float> f(slab_rows * c.K);
            for (float & v : f) v = nd(rng) * 0.02f;
            std::vector<float> imat(c.K, 1.0f);
            std::vector<uint8_t> q(slab_rows * row_bytes);
            ggml_quantize_chunk(c.type, f.data(), q.data(), 0, slab_rows, c.K,
                                ggml_quantize_requires_imatrix(c.type) ? imat.data() : nullptr);
            for (int64_t i = 0; i < copies; ++i) {
                const size_t total = ggml_nbytes(w[i]);
                for (size_t off = 0; off < total; off += q.size()) {
                    ggml_backend_tensor_set(w[i], q.data(), off, std::min(q.size(), total - off));
                }
            }
        }
        std::vector<float> x0;
        for (int i = 0; i < 2; ++i) {
            std::vector<float> xv(ggml_nelements(x[i]));
            for (float & v : xv) v = nd(rng);
            ggml_backend_tensor_set(x[i], xv.data(), 0, xv.size() * sizeof(float));
            if (i == 0) {
                x0 = xv;
            }
        }
        for (size_t s = 0; s < tid.size(); ++s) {
            ggml_backend_tensor_set(tid[s], ids[s].data(), 0, ids[s].size() * sizeof(int32_t));
        }
        if (sep_in) {
            std::vector<float> sv(ggml_nelements(sep_in), 0.5f);
            ggml_backend_tensor_set(sep_in, sv.data(), 0, sv.size() * sizeof(float));
        }

        // warm-up (graph capture), then timed runs
        for (int i = 0; i < 3; ++i) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: compute failed\n", c.text.c_str());
                return 1;
            }
        }
        if (exact && !is_id && !glu) {
            // the error of the first product against the exact one of its quantized weights (double sums)
            std::vector<uint8_t> wq(ggml_nbytes(w[0]));
            ggml_backend_tensor_get(w[0], wq.data(), 0, wq.size());
            std::vector<float> got(ggml_nelements(out0));
            ggml_backend_tensor_get(out0, got.data(), 0, got.size() * sizeof(float));
            const auto * tr = ggml_get_type_traits(c.type);
            std::vector<float> row(c.K);
            double se = 0.0, sr = 0.0, emax = 0.0;
            for (int64_t r = 0; r < c.N; ++r) {
                tr->to_float(wq.data() + r*row_bytes, row.data(), c.K);
                for (int64_t j = 0; j < c.cols; ++j) {
                    double ref = 0.0;
                    for (int64_t k = 0; k < c.K; ++k) {
                        ref += (double) row[k] * (double) x0[j*c.K + k];
                    }
                    const double e = (double) got[j*c.N + r] - ref;
                    se += e*e; sr += ref*ref; emax = std::max(emax, std::fabs(e));
                }
            }
            const double rms_ref = std::sqrt(sr / (double) (c.N*c.cols));
            printf("%-34s exact: rms err / rms %.3e, max err / rms %.3e\n", c.text.c_str(), std::sqrt(se / (double) (c.N*c.cols)) / rms_ref,
                   emax / rms_ref);
            fflush(stdout);
        }
        const auto time_graph = [&](ggml_cgraph * g) {
            for (int i = 0; i < 2; ++i) {
                ggml_backend_graph_compute(backend, g);
            }
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = std::chrono::high_resolution_clock::now();
                ggml_backend_graph_compute(backend, g);
                ggml_backend_synchronize(backend);
                const auto t1 = std::chrono::high_resolution_clock::now();
                t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[t.size()/2];
        };
        const double t_all = time_graph(gf);
        const double t_sep = group ? 0.0 : time_graph(gfs);
        const double us_node = (t_all - t_sep) / (double) nodes;
        printf("%-34s %6lld %8lld %9.3f %9.2f %8.1f %8.2f\n", c.text.c_str(), (long long) copies, (long long) nodes, mb_node,
               us_node, mb_node * 1e3 / us_node, t_sep / (double) nodes);
        fflush(stdout);

        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
    }

    ggml_backend_free(backend);
    return 0;
}
