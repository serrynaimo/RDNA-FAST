// ROCmFPX [TAG_KV_PAGER] a tiny Qwen4 with random weights: the logits with a paged K/V cache against those with all of it
// in VRAM, through one scenario of prompts, single tokens, medium batches, two sequences, and a saved and restored state.
// Needs a GPU with the block-sparse attention kernels.

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t N_VOCAB = 256, N_LAYER = 4, N_HEAD = 16, N_HEAD_KV = 2, D_HEAD = 256, N_CTX = 12288;

struct metadata {
    gguf_context * ctx;
    static std::string name(llm_kv key) { return llama_arch_kv_name(LLM_ARCH_QWEN4EXP, key); }
    void add_kv(llm_kv key, uint32_t v)     { gguf_set_val_u32(ctx, name(key).c_str(), v); }
    void add_kv(llm_kv key, float v)        { gguf_set_val_f32(ctx, name(key).c_str(), v); }
    void add_kv(llm_kv key, const char * v) { gguf_set_val_str(ctx, name(key).c_str(), v); }
    void add_kv(llm_kv key, const std::vector<uint32_t> & v) { gguf_set_arr_data(ctx, name(key).c_str(), GGUF_TYPE_UINT32, v.data(), v.size()); }
};

static gguf_context_ptr make_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    metadata ms = { ret.get() };
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,           llama_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                     N_VOCAB);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                 N_CTX);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,               uint32_t(128));
    ms.add_kv(LLM_KV_FEATURES_LENGTH,                uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                    N_LAYER);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,           N_HEAD);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,        N_HEAD_KV);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,           D_HEAD);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,         D_HEAD);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,           uint32_t(128));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,        std::vector<uint32_t>({ 24, 20, 20, 0 }));
    ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,           uint32_t(0));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,      uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,      std::vector<uint32_t>(N_LAYER, 4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(512));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                   uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,              uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,     uint32_t(64));
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,                uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,                 uint32_t(256));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,                 uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,             uint32_t(4));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,                uint32_t(4));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                "no_vocab");
    return ret;
}

static void set_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    const int64_t n = ggml_nelements(tensor);
    std::vector<float> x(n);
    const auto is = [&](const char * s) { return strstr(tensor->name, s) != nullptr; };
    // sharp attention with a large share in the output, so that a wrong K/V row shows in the logits
    const float norm  = is("attn_q_norm") || is("attn_k_norm") ? 2.0f : is("norm") ? 1.0f : 0.0f;
    const float scale = is("attn_v.") || is("attn_output.") ? 10.0f : 1.0f;
    for (auto & v : x) {
        v = norm > 0.0f ? norm : scale*dis(gen);
        if (is("ssm_a")) {
            v = -std::fabs(v); // the recurrent state has to decay, or it grows until it overflows
        }
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, x.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->type == GGML_TYPE_F16);
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(x.data(), h.data(), n);
        ggml_backend_tensor_set(tensor, h.data(), 0, ggml_nbytes(tensor));
    }
}

struct config {
    const char * name;
    ggml_type type;
    size_t    vram_mib; // 0: not paged
    size_t    ram_mib;
    bool      file;
};

struct step_result {
    std::string        name;
    std::vector<float> logits;
    double             ms;
};

static std::vector<step_result> run(llama_model * model, const config & c, const std::string & dir) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = N_CTX;
    cp.n_batch         = 2048;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = 2;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.type_k          = c.type;
    cp.type_v          = c.type;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.sparse_kv_vram  = c.vram_mib << 20;
    cp.sparse_kv_ram   = c.ram_mib << 20;
    cp.sparse_kv_dir   = c.file ? dir.c_str() : nullptr;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        throw std::runtime_error("no context");
    }

    std::vector<step_result> out;
    std::mt19937 gen(5);
    llama_pos pos[2] = { 0, 0 };

    // tokens for the given sequences, the logits of the last few
    const auto feed = [&](const std::string & name, std::vector<std::pair<int, int>> parts) {
        const auto t0 = std::chrono::steady_clock::now();
        common_batch batch(ctx.get());
        int total = 0;
        for (const auto & [seq, n] : parts) { total += n; GGML_UNUSED(seq); }
        std::vector<int32_t> outputs;
        // a second sequence's tokens alternate with the first one's
        std::vector<int> left;
        for (const auto & p : parts) { left.push_back(p.second); }
        for (int i = 0; i < total; ) {
            for (size_t p = 0; p < parts.size(); ++p) {
                if (left[p] == 0) { continue; }
                const bool want = left[p] <= 8;
                const int32_t idx = batch.add((llama_token) (gen() % N_VOCAB), pos[parts[p].first]++, parts[p].first, want);
                if (want) { outputs.push_back(idx); }
                left[p]--;
                ++i;
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("decode failed at " + name);
        }
        step_result r;
        r.name = name;
        for (const int32_t idx : outputs) {
            const float * l = llama_get_logits_ith(ctx.get(), idx);
            r.logits.insert(r.logits.end(), l, l + N_VOCAB);
        }
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.push_back(std::move(r));
    };

    feed("short prompt", { { 0, 300 } });
    feed("token in a short cache", { { 0, 1 } });
    for (int i = 0; i < 4; ++i) { feed("prompt", { { 0, 2000 } }); }
    for (int i = 0; i < 6; ++i) { feed("token", { { 0, 1 } }); }
    feed("5 tokens", { { 0, 5 } });
    feed("40 tokens", { { 0, 40 } });
    feed("150 tokens", { { 0, 150 } });
    feed("second sequence", { { 1, 700 } });
    feed("second sequence, token", { { 1, 1 } });
    feed("both sequences", { { 0, 3 }, { 1, 3 } });
    feed("both sequences, more", { { 0, 200 }, { 1, 200 } });
    for (int i = 0; i < 3; ++i) { feed("both, a token each", { { 0, 1 }, { 1, 1 } }); }

    // save the first sequence, drop everything, restore it
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
    if (llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) != state.size()) {
        throw std::runtime_error("the state has another size than announced");
    }
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    feed("other content", { { 1, 0 }, { 1, 600 } });
    llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);
    if (llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) != state.size()) {
        throw std::runtime_error("the state was not restored");
    }
    feed("restored, token", { { 0, 1 } });
    feed("restored, prompt", { { 0, 600 } });
    for (int i = 0; i < 3; ++i) { feed("restored, token", { { 0, 1 } }); }
    return out;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size() && !a.empty());
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        e += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        r += (double) a[i]*a[i];
    }
    return e/r;
}

int main(int argc, char ** argv) {
    std::string dir = std::filesystem::temp_directory_path().string();
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) {
            dir = argv[++i];
        } else if (!strcmp(argv[i], "-v")) {
            verbose = true;
        } else {
            fprintf(stderr, "usage: %s [--dir DIR] [-v]\n", argv[0]);
            return 1;
        }
    }
    if (!verbose) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN || strstr(text, "paged K/V")) { fputs(text, stderr); }
        }, nullptr);
    }
    ggml_backend_load_all();
    llama_backend_init();

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    using caps_t = uint32_t (*)(ggml_backend_dev_t, int64_t, int64_t, ggml_type, ggml_type);
    auto caps = dev ? (caps_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_qsa_caps") : nullptr;
    if (!caps || !caps(dev, D_HEAD, N_HEAD/N_HEAD_KV, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)) {
        printf("skipped: no GPU with block-sparse attention kernels\n");
        return 0;
    }

    auto gguf = make_gguf();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { dev, nullptr };
    mp.devices = devs;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, nullptr, mp));
    if (!model) {
        fprintf(stderr, "no model\n");
        return 1;
    }

    // pools for about a fifth of the context, less than a batch selects: 2 layers, 4352 / 8192 bytes per page
    const config configs[] = {
        { "q8_0, host memory",  GGML_TYPE_Q8_0, 5, 0, false },
        { "q8_0, file",         GGML_TYPE_Q8_0, 5, 1, true  },
        { "f16, file",          GGML_TYPE_F16,  10, 1, true  },
    };
    int n_bad = 0;
    std::vector<step_result> want;
    ggml_type want_type = GGML_TYPE_COUNT;
    for (const auto & c : configs) {
        if (c.type != want_type) {
            want = run(model.get(), { "reference", c.type, 0, 0, false }, dir);
            want_type = c.type;
        }
        const auto got = run(model.get(), c, dir);
        printf("%s\n", c.name);
        for (size_t i = 0; i < got.size(); ++i) {
            const double e = nmse(want[i].logits, got[i].logits);
            const bool bad = !(e < 1e-6);
            n_bad += bad;
            const auto n_nan = [](const std::vector<float> & x) { return std::count_if(x.begin(), x.end(), [](float v) { return !std::isfinite(v); }); };
            printf("  %-26s error %.1e  %8.2f ms (all in VRAM %8.2f ms)%s", got[i].name.c_str(), e, got[i].ms, want[i].ms, bad ? "  FAILED" : "");
            if (n_nan(got[i].logits) || n_nan(want[i].logits)) {
                printf(", not finite: %d of %d, all in VRAM %d", (int) n_nan(got[i].logits), (int) got[i].logits.size(), (int) n_nan(want[i].logits));
            }
            printf("\n");
        }
        fflush(stdout);
    }
    llama_backend_free();
    printf("%s\n", n_bad ? "FAILED" : "OK");
    return n_bad ? 1 : 0;
}
