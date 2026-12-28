#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

// TODO: replace with #include "llama-ext.h" in the future
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llm_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;
    size_t seed = params.seed;
    std::hash<std::string> hasher;
    int ple_head = -1;
    const bool split_ple = std::sscanf(tensor->name, "ple_ngram_embd.%d.weight", &ple_head) == 1;
    seed ^= hasher(split_ple ? "per_layer_token_embd.weight" : tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, params.stdev);
    // Match the corresponding 16-row range of the joined PLE fixture.
    if (split_ple) {
        for (int i = 0; i < ple_head * 16 * 64; ++i) {
            dis(gen);
        }
    }

    // TODO: refactor per-tensor initialization logic in a cleaner way

    // note: Mamba A must be negative (state decay)
    const bool is_ssm_a = strstr(tensor->name, "ssm_a") != nullptr;
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            float val = dis(gen);
            tmp[i] = is_ssm_a ? -fabsf(val) : val;
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            float val = dis(gen);
            tmp[i] = ggml_fp32_to_fp16(is_ssm_a ? -fabsf(val) : val);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_Q3_0_ROCMFPX) {
        std::vector<float> src(ne);
        for (int64_t i = 0; i < ne; i++) {
            src[i] = dis(gen);
        }
        std::vector<uint8_t> tmp(ggml_nbytes(tensor));
        const size_t written = ggml_quantize_chunk(
            tensor->type, src.data(), tmp.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        GGML_ASSERT(written == tmp.size());
        ggml_backend_tensor_set(tensor, tmp.data(), 0, tmp.size());
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const bool split_ple = false, const bool mtp = false) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = mtp ? 3 : 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        n_embd = 128;
        n_head = 2;
        n_ff   = 192;
        n_layer = 5; // need at least 5 for swa_pattern (every 5th is full_attention)
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    } else if (arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 6; // a prelude block, the loop core [2, 4) and a coda block (the core is whole attn-res blocks of 2)
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, arch == LLM_ARCH_DEEPSEEK4 ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            arch == LLM_ARCH_DEEPSEEK4 ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_BEAM) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(5));
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    // [TAG_MTP_DEV_ROWS] one MTP block after the trunk, as in the Qwen3.8 dense models
    if (mtp && arch == LLM_ARCH_QWEN35) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        if (arch == LLM_ARCH_QWEN4EXP) {
            ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(mtp ? 1 : 0));
        }
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // Exercise the complete PLE lane with a compact, genuinely quantized
        // lookup table. Four heads occupy disjoint 16-row ranges; Q3 uses its
        // exact 64-value block width for each row.
        ms.add_kv(LLM_KV_PLE_LAYERS,             std::vector<uint32_t>{0});
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,         uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,    uint32_t(2));
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,        uint32_t(2));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,       uint32_t(n_vocab - 1));
        ms.add_kv(LLM_KV_PLE_IMAGE_TOKEN_ID,     uint32_t(n_vocab - 2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,
                  std::vector<uint64_t>{2654435761ULL, 2246822519ULL, 3266489917ULL});
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,
                  std::vector<uint64_t>{0, 16, 32, 48});
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,
                  std::vector<uint64_t>{16, 16, 16, 16});
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2_LOOP) {
        // two passes over the core [2, 4) with rank 8 message controllers: 6 + 2 cache slots
        ms.add_kv(LLM_KV_LOOP_START,     uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,       uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
    }
    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         arch == LLM_ARCH_DEEPSEEK4 ? uint32_t(4) : uint32_t(2)); // sqrtsoftplus : sigmoid
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   std::vector<float>({0.0f, 4.0f}));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, std::vector<float>({0.0f, 5.0f}));
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    // the looped Inkling 2: the conv width of the model and attn-res blocks of 2 (its loop core is whole blocks)
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 4 : 3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 2 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    if (arch == LLM_ARCH_QWEN4EXP) {
        const size_t ctx_size = 4 * ggml_tensor_overhead() + 1024;
        ggml_init_params params = { ctx_size, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
        for (int h = 0; h < (split_ple ? 4 : 1); ++h) {
            ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_Q3_0_ROCMFPX, 64, split_ple ? 16 : 64);
            if (split_ple) {
                ggml_format_name(table, "ple_ngram_embd.%d.weight", h);
            } else {
                ggml_set_name(table, "per_layer_token_embd.weight");
            }
            gguf_add_tensor(ms.gguf_ctx, table);
        }
        ggml_free(ctx);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0,
        bool mtp = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.load_mtp = mtp;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (mtp) {
        ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

static int test_qwen4exp_split_ple(const size_t seed, const float stdev) {
    auto joined = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    auto split = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, true);
    auto cpu = get_model_and_ctx(joined.get(), nullptr, seed, stdev, {});
    const auto tokens = get_tokens(32, 128, seed);
    const auto reference = get_logits(cpu.first.get(), cpu.second.get(), tokens);
    auto with_mtp = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, true, true);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto model = get_model_and_ctx(split.get(), nullptr, seed, stdev, {dev});
        const auto logits = get_logits(model.first.get(), model.second.get(), tokens);
        const double error = nmse(reference, logits);
        if (!(error <= 1e-4)) {
            std::fprintf(stderr, "FAIL split PLE vs joined on %s: NMSE=%g\n", ggml_backend_dev_name(dev), error);
            return 1;
        }
        FILE * file = tmpfile();
        if (file) {
            llama_model_saver saver(model.first.get());
            saver.add_kv_from_model();
            saver.add_tensors_from_model();
            saver.save(file);
            rewind(file);
            auto reloaded = get_model_and_ctx(nullptr, file, seed, stdev, {dev});
            const auto roundtrip = get_logits(reloaded.first.get(), reloaded.second.get(), tokens);
            fclose(file);
            if (roundtrip != logits) {
                std::fprintf(stderr, "FAIL split PLE roundtrip on %s\n", ggml_backend_dev_name(dev));
                return 1;
            }
        }
        std::printf("PASS split PLE on %s: 4 heads / 2 layers, joined NMSE=%g, roundtrip=%s\n",
                    ggml_backend_dev_name(dev), error, file ? "PASS" : "SKIP");

        auto target = get_model_and_ctx(with_mtp.get(), nullptr, seed, stdev, {dev});
        llama_set_embeddings_nextn(target.second.get(), true, false);
        const auto target_logits = get_logits(target.first.get(), target.second.get(), tokens);
        if (!(nmse(logits, target_logits) <= 1e-6)) {
            std::fprintf(stderr, "FAIL MTP metadata/hidden extraction changed target logits on %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
        auto draft = get_model_and_ctx(with_mtp.get(), nullptr, seed, stdev, {dev}, LLAMA_SPLIT_MODE_LAYER, false, nullptr, 0, true);
        llama_set_embeddings_nextn(draft.second.get(), true, true);
        const int n_embd = llama_model_n_embd_nextn(target.first.get());
        std::vector<float> hidden(n_embd);
        std::memcpy(hidden.data(), llama_get_embeddings_nextn_ith(target.second.get(), 0), n_embd * sizeof(float));
        common_batch batch(draft.second.get());
        const int32_t idx = batch.add(tokens[1], 0, 0, true);
        // the MTP head reads the target's hidden state through the batch's state embedding (upstream #29622 API)
        batch.set_embd_state(idx, { hidden.data(), 1, (size_t) n_embd });
        const int status = llama_process(draft.second.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (status != 0) {
            throw std::runtime_error("qwen4exp MTP fixture decode failed");
        }
        const float * draft_logits = llama_get_logits_ith(draft.second.get(), 0);
        for (int j = 0; j < 128; ++j) {
            if (!std::isfinite(draft_logits[j])) {
                throw std::runtime_error("qwen4exp MTP fixture produced non-finite logits");
            }
        }
        // the server makes the draft context with the target context as ctx_other, on a head with weights of its own too
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        ctx_params.ctx_other       = target.second.get();
        llama_context_ptr with_other(llama_init_from_model(draft.first.get(), ctx_params));
        if (!with_other) {
            std::fprintf(stderr, "FAIL MTP draft context with the target as ctx_other on %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
        llama_set_embeddings_nextn(with_other.get(), true, true);
        common_batch batch_other(with_other.get());
        const int32_t idx_other = batch_other.add(tokens[1], 0, 0, true);
        batch_other.set_embd_state(idx_other, { hidden.data(), 1, (size_t) n_embd });
        if (llama_process(with_other.get(), LLAMA_PROCESS_TYPE_DECODE, batch_other.get()) != 0) {
            throw std::runtime_error("qwen4exp MTP decode with ctx_other failed");
        }
        const std::vector<float> want(draft_logits, draft_logits + 128);
        const float * other_logits = llama_get_logits_ith(with_other.get(), 0);
        if (!(nmse(want, std::vector<float>(other_logits, other_logits + 128)) <= 1e-6)) {
            std::fprintf(stderr, "FAIL MTP draft logits with the target as ctx_other on %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
        std::printf("PASS MTP target hidden extraction and draft decode on %s\n", ggml_backend_dev_name(dev));
    }
    return 0;
}

// [TAG_MTP_DEV_ROWS] the MTP draft fed from the target's h_nextn device buffer (state rows, upstream #31927) against the
// host rows: the target rows of a two-ubatch prompt, the catch-up (K/V only, and with outputs) and the next draft step
// must match. On the CPU device the buffer is host memory and the path runs without events.
static int test_mtp_dev_rows(const llm_arch arch, const size_t seed, const float stdev) {
    const bool qwen4 = arch == LLM_ARCH_QWEN4EXP;
    auto gguf = get_gguf_ctx(arch, qwen4, qwen4, true);

    const uint32_t n_vocab  = 128;
    const uint32_t n_prompt = 100; // the test contexts run ubatches of 64: two ubatches
    const auto tokens = get_tokens(n_prompt + 1, n_vocab, seed);

    struct run_result {
        std::vector<float> h;           // [n_prompt, n_embd] target rows
        std::vector<float> logits_all;  // [n_prompt, n_vocab] catch-up logits, empty for the K/V-only catch-up
        std::vector<float> logits_step; // [n_vocab] the draft step after the catch-up
    };

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }

        // one model with its MTP block and two contexts on it, as the server runs draft-mtp: the MTP draft context comes
        // with the model, the target context is a default one
        auto draft = get_model_and_ctx(gguf.get(), nullptr, seed, stdev, {dev}, LLAMA_SPLIT_MODE_LAYER, false, nullptr, 0, true);
        llama_context_params tparams = llama_context_default_params();
        tparams.n_ctx           = 0;
        tparams.n_threads       = 4;
        tparams.n_threads_batch = 4;
        tparams.n_ubatch        = 64;
        llama_context_ptr target_ctx(llama_init_from_model(draft.first.get(), tparams));
        if (!target_ctx) {
            throw std::runtime_error("MTP device rows: failed to create the target context");
        }
        llama_context * ctx_tgt = target_ctx.get();
        llama_context * ctx_dft = draft.second.get();
        llama_set_embeddings_nextn(ctx_tgt, true, false);
        llama_set_embeddings_nextn(ctx_dft, true, true);

        const int32_t n_embd  = llama_model_n_embd_nextn(draft.first.get());
        const int32_t n_batch = (int32_t) llama_n_batch(ctx_tgt);

        // the pending row of the sequence (the last row of an earlier batch in the server)
        std::vector<float> pending(n_embd);
        for (int32_t j = 0; j < n_embd; ++j) {
            pending[j] = 0.01f * (float) ((j * 37) % 101 - 50);
        }

        auto run = [&](bool dev_rows, bool outputs) {
            run_result r;
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
            llama_memory_clear(llama_get_memory(ctx_dft), true);

            common_batch bt(ctx_tgt);
            for (uint32_t p = 0; p < n_prompt; ++p) {
                bt.add(tokens[p], p, 0, p == n_prompt - 1);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) {
                throw std::runtime_error("MTP device rows: target decode failed");
            }

            r.h.resize((size_t) n_prompt * n_embd);
            if (dev_rows) {
                if (!llama_get_embeddings_nextn_rows(ctx_tgt, 0, n_prompt, r.h.data()) ||
                    !llama_set_embeddings_nextn_rows(ctx_tgt, n_batch, 1, pending.data())) {
                    throw std::runtime_error("MTP device rows: row copy failed");
                }
            } else {
                for (uint32_t p = 0; p < n_prompt; ++p) {
                    std::memcpy(r.h.data() + (size_t) p * n_embd, llama_get_embeddings_nextn_ith(ctx_tgt, p), n_embd * sizeof(float));
                }
            }

            // the catch-up of process(): token k with the target row of position k - 1, the first with the pending row
            common_batch bd(ctx_dft);
            for (uint32_t k = 0; k < n_prompt; ++k) {
                const int32_t idx = bd.add(tokens[k], k, 0, outputs);
                if (dev_rows) {
                    bd.set_embd_state_row(idx, k == 0 ? n_batch : (int32_t) k - 1);
                } else {
                    const float * row = k == 0 ? pending.data() : r.h.data() + (size_t) (k - 1) * n_embd;
                    bd.set_embd_state(idx, { row, 1, (size_t) n_embd });
                }
            }
            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bd.get()) != 0) {
                throw std::runtime_error("MTP device rows: catch-up decode failed");
            }
            if (outputs) {
                for (uint32_t k = 0; k < n_prompt; ++k) {
                    const float * logits = llama_get_logits_ith(ctx_dft, k);
                    r.logits_all.insert(r.logits_all.end(), logits, logits + n_vocab);
                }
            }

            // the first draft step of draft(): the next token with the last target row, a host state as in the server
            common_batch bs(ctx_dft);
            const int32_t idx = bs.add(tokens[n_prompt], n_prompt, 0, true);
            bs.set_embd_state(idx, { r.h.data() + (size_t) (n_prompt - 1) * n_embd, 1, (size_t) n_embd });
            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bs.get()) != 0) {
                throw std::runtime_error("MTP device rows: draft step failed");
            }
            const float * logits = llama_get_logits_ith(ctx_dft, 0);
            r.logits_step.assign(logits, logits + n_vocab);
            return r;
        };

        const run_result host_kv  = run(false, false);
        const run_result host_out = run(false, true);

        if (!llama_set_embeddings_nextn_dev(ctx_tgt, true) || !llama_set_ctx_state_src(ctx_dft, ctx_tgt)) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(ctx_tgt, false);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                std::fprintf(stderr, "FAIL MTP device rows (%s) on %s: the device buffer is not available\n", llm_arch_name(arch), ggml_backend_dev_name(dev));
                return 1;
            }
            std::printf("SKIP MTP device rows (%s) on %s: the device buffer is not available\n", llm_arch_name(arch), ggml_backend_dev_name(dev));
            continue;
        }
        const run_result dev_kv  = run(true, false);
        const run_result dev_out = run(true, true);

        llama_set_ctx_state_src(ctx_dft, nullptr);
        llama_set_embeddings_nextn_dev(ctx_tgt, false);
        const run_result host_again = run(false, true);

        const struct { const char * what; const std::vector<float> & a; const std::vector<float> & b; } checks[] = {
            { "target rows",                              host_kv.h,            dev_kv.h               },
            { "draft step after a K/V-only catch-up",     host_kv.logits_step,  dev_kv.logits_step     },
            { "catch-up logits",                          host_out.logits_all,  dev_out.logits_all     },
            { "draft step after a catch-up with outputs", host_out.logits_step, dev_out.logits_step    },
            { "host rows after turning it off",           host_out.logits_step, host_again.logits_step },
        };
        for (const auto & c : checks) {
            if (c.a.empty() || c.a.size() != c.b.size()) {
                std::fprintf(stderr, "FAIL MTP device rows (%s) on %s: %s: size %zu vs %zu\n", llm_arch_name(arch), ggml_backend_dev_name(dev), c.what, c.a.size(), c.b.size());
                return 1;
            }
            bool finite = true;
            for (float v : c.a) {
                finite = finite && std::isfinite(v);
            }
            const double error = nmse(c.a, c.b);
            if (!finite || !(error <= 1e-12)) {
                std::fprintf(stderr, "FAIL MTP device rows (%s) on %s: %s: NMSE=%g, finite=%d\n", llm_arch_name(arch), ggml_backend_dev_name(dev), c.what, error, finite);
                return 1;
            }
        }
        std::printf("PASS MTP device rows (%s) on %s: target rows, K/V-only and full catch-up, draft step match the host rows\n",
                llm_arch_name(arch), ggml_backend_dev_name(dev));
    }
    return 0;
}

// [TAG_LAYER_INP_DEV] the layer inputs that a DFlash draft reads: small batches write them to a device buffer, the rows of the
// layers must be those of the host path, bigger batches still go to host memory
static int test_layer_inp_dev(const llm_arch arch, const size_t seed, const float stdev) {
    auto gguf = get_gguf_ctx(arch, false);

    const uint32_t n_vocab = 128;
    const uint32_t n_max   = 34;
    const auto tokens = get_tokens(n_max + 20, n_vocab, seed);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        auto model_and_ctx = get_model_and_ctx(gguf.get(), nullptr, seed, stdev, {dev});
        llama_context * ctx = model_and_ctx.second.get();

        const int32_t n_embd = llama_model_n_embd(model_and_ctx.first.get());
        const int32_t lids[] = { 1, 0 };
        for (const int32_t lid : lids) {
            llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
        }

        const auto run = [&](uint32_t n_tokens, bool want_dev) {
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch(ctx);
            for (uint32_t p = 0; p < n_tokens; ++p) {
                batch.add(tokens[p], p, 0, p == n_tokens - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("layer inputs on the device: decode failed");
            }
            if (llama_embeddings_layer_inp_on_dev(ctx) != want_dev) {
                throw std::runtime_error("layer inputs on the device: rows in the wrong memory");
            }
            std::vector<float> r;
            for (const int32_t lid : lids) {
                const float * rows = llama_get_embeddings_layer_inp(ctx, (uint32_t) lid);
                r.insert(r.end(), rows, rows + (size_t) n_tokens * n_embd);
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            r.insert(r.end(), logits, logits + n_vocab);
            return r;
        };

        const uint32_t sizes[] = { 1, 16, n_max, n_max + 20 };
        std::vector<std::vector<float>> want;
        for (const uint32_t n : sizes) {
            want.push_back(run(n, false));
        }
        if (!llama_set_embeddings_layer_inp_dev(ctx, lids, 2, (int32_t) n_max)) {
            std::printf("SKIP layer inputs on the device (%s) on %s: the device buffer is not available\n", llm_arch_name(arch), ggml_backend_dev_name(dev));
            continue;
        }
        for (size_t s = 0; s < want.size(); ++s) {
            const auto got = run(sizes[s], sizes[s] <= n_max);
            if (want[s].size() != got.size() || !(nmse(want[s], got) <= 1e-12)) {
                std::fprintf(stderr, "FAIL layer inputs on the device (%s) on %s: %u rows differ\n", llm_arch_name(arch), ggml_backend_dev_name(dev), sizes[s]);
                return 1;
            }
        }
        llama_set_embeddings_layer_inp_dev(ctx, nullptr, 0, 0);
        if (nmse(want[1], run(sizes[1], false)) > 1e-12) {
            std::fprintf(stderr, "FAIL layer inputs on the device (%s) on %s: turning it off\n", llm_arch_name(arch), ggml_backend_dev_name(dev));
            return 1;
        }
        std::printf("PASS layer inputs on the device (%s) on %s\n", llm_arch_name(arch), ggml_backend_dev_name(dev));
    }
    return 0;
}

// [TAG_LAYER_INP_DEV] a small DFlash draft on a target: injecting the target features from the target's device buffer must
// give the same drafts as gathering them in host memory
static int test_dflash_dev_rows(const llm_arch arch_tgt, const size_t seed, const float stdev) {
    const uint32_t n_vocab  = 128;
    const uint32_t n_embd   = 256;
    const uint32_t n_layer  = 2;
    const uint32_t n_block  = 8;
    const uint32_t n_prompt = 50; // more rows than the device buffer has
    const uint32_t n_check  = 9;
    const std::vector<int32_t> lids = { 1, 0 };

    const std::string name = std::string("DFlash device rows (") + llm_arch_name(arch_tgt) + ")";

    // the draft comes from a file: a model without one gets every optional tensor
    gguf_context_ptr gguf(gguf_init_empty());
    {
        gguf_set_kv(gguf.get(), get_gguf_ctx(LLM_ARCH_DFLASH, false).get());
        llama_model_saver ms(LLM_ARCH_DFLASH, gguf.get());
        ms.add_kv(LLM_KV_TARGET_LAYERS,           lids);
        ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,       n_block);
        ms.add_kv(LLM_KV_DFLASH_CONV_KERNEL_SIZE, uint32_t(2));
        ms.add_kv(LLM_KV_DFLASH_CONV_GROUP_SIZE,  uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{ 1, 0 });
    }
    ggml_init_params ip = { /*.mem_size =*/ 16u*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context_ptr ctx_w(ggml_init(ip));
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, stdev);
    const auto add = [&](const std::string & tname, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx_w.get(), GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, tname.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = dis(gen);
        }
        gguf_add_tensor(gguf.get(), t);
    };
    const int64_t n_ff = 384;
    add("token_embd.weight", n_embd, n_vocab);
    add("output.weight",     n_embd, n_vocab);
    add("output_norm.weight",     n_embd);
    add("enc.output_norm.weight", n_embd);
    add("fc.weight", lids.size()*n_embd, n_embd);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        for (const char * n : { "attn_norm.weight", "ffn_norm.weight" }) {
            add(blk + n, n_embd);
        }
        for (const char * n : { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight" }) {
            add(blk + n, n_embd, n_embd);
        }
        add(blk + "ffn_gate.weight", n_embd, n_ff);
        add(blk + "ffn_up.weight",   n_embd, n_ff);
        add(blk + "ffn_down.weight", n_ff, n_embd);
        for (const char * n : { "attn_conv", "ffn_conv" }) {
            add(blk + n + "_base", n_embd, 2, 2);
            add(blk + n + "_proj.weight", n_embd, 2*2*(n_embd/32));
        }
    }

    auto gguf_tgt = get_gguf_ctx(arch_tgt, false);
    const auto tokens = get_tokens(2*(n_prompt + 2*n_check), n_vocab, seed);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const char * dname = ggml_backend_dev_name(dev);

        auto target = get_model_and_ctx(gguf_tgt.get(), nullptr, seed, stdev, {dev});
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_seq_max       = 2;
        cparams.kv_unified      = true;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.n_ubatch        = 64;
        llama_context_ptr ctx_tgt(llama_init_from_model(target.first.get(), cparams));

        FILE * file = tmpfile();
        if (!file || !gguf_write_to_file_ptr(gguf.get(), file, false)) {
            std::printf("SKIP %s on %s: no temporary file\n", name.c_str(), dname);
            if (file) {
                fclose(file);
            }
            continue;
        }
        rewind(file);
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { dev, nullptr };
        mparams.devices           = devs;
        mparams.progress_callback = silent_model_load_progress;
        llama_model_ptr model_dft(llama_model_load_from_file_ptr(file, mparams));
        fclose(file);
        cparams.ctx_other = ctx_tgt.get();
        llama_context_ptr ctx_dft(model_dft ? llama_init_from_model(model_dft.get(), cparams) : nullptr);
        if (!ctx_tgt || !ctx_dft) {
            throw std::runtime_error(name + ": failed to create the contexts");
        }
        for (const int32_t lid : lids) {
            llama_set_embeddings_layer_inp(ctx_tgt.get(), (uint32_t) lid, true);
        }

        // a prompt and two check passes, each with both sequences in one batch, and a draft block per sequence after each
        const auto run = [&](bool dev_rows) {
            std::vector<float> r;
            llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);
            llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
            common_batch bt(ctx_tgt.get());
            common_batch bd(ctx_dft.get());
            size_t n_used = 0;
            llama_pos p0  = 0;
            for (const uint32_t n : { n_prompt, n_check, n_check }) {
                bt.clear();
                for (llama_seq_id s = 0; s < 2; ++s) {
                    for (uint32_t k = 0; k < n; ++k) {
                        bt.add(tokens[n_used++], p0 + k, s, k == n - 1);
                    }
                }
                if (llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) {
                    throw std::runtime_error(name + ": target decode failed");
                }
                const bool on_dev = llama_embeddings_layer_inp_on_dev(ctx_tgt.get());
                if (on_dev != (dev_rows && n == n_check)) {
                    throw std::runtime_error(name + ": rows in the wrong memory");
                }
                std::vector<float> feats;
                for (llama_seq_id s = 0; s < 2; ++s) {
                    bd.clear();
                    if (!on_dev) {
                        feats.resize((size_t) n * lids.size() * n_embd);
                        for (size_t l = 0; l < lids.size(); ++l) {
                            const float * rows = llama_get_embeddings_layer_inp(ctx_tgt.get(), (uint32_t) lids[l]);
                            for (uint32_t k = 0; k < n; ++k) {
                                std::memcpy(feats.data() + (k*lids.size() + l)*n_embd, rows + (size_t) (s*n + k)*n_embd, n_embd*sizeof(float));
                            }
                        }
                    }
                    for (uint32_t k = 0; k < n; ++k) {
                        const llama_pos pos[4] = { p0 + (llama_pos) k, p0 + (llama_pos) k, p0 + (llama_pos) k, 0 };
                        if (on_dev) {
                            bd.add_row(s*n + k, pos, s);
                        } else {
                            bd.add_embd({ feats.data() + (size_t) k*lids.size()*n_embd, 1, lids.size()*n_embd }, pos, s, false);
                        }
                    }
                    if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, bd.get()) != 0) {
                        throw std::runtime_error(name + ": inject decode failed");
                    }
                    bd.clear();
                    for (uint32_t k = 0; k < n_block; ++k) {
                        bd.add(k == 0 ? tokens[n_used - 1] : 1, p0 + n + k, s, true);
                    }
                    if (llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, bd.get()) != 0) {
                        throw std::runtime_error(name + ": draft decode failed");
                    }
                    for (uint32_t k = 0; k < n_block; ++k) {
                        const float * logits = llama_get_logits_ith(ctx_dft.get(), k);
                        r.insert(r.end(), logits, logits + n_vocab);
                    }
                    llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), s, p0 + n, -1);
                }
                p0 += n;
            }
            return r;
        };

        const auto want = run(false);
        if (!llama_set_embeddings_layer_inp_dev(ctx_tgt.get(), lids.data(), (int32_t) lids.size(), 2*(n_block + 1)) ||
            !llama_set_ctx_state_src(ctx_dft.get(), ctx_tgt.get())) {
            std::printf("SKIP %s on %s: the device buffer is not available\n", name.c_str(), dname);
            continue;
        }
        const auto got = run(true);
        const double err = nmse(want, got);
        // the drafts must depend on the target features at all
        const size_t n_round = want.size()/3;
        const double diff = nmse(std::vector<float>(want.begin(), want.begin() + n_round), std::vector<float>(want.begin() + n_round, want.begin() + 2*n_round));
        if (!(err <= 1e-10) || !(diff > 1e-6)) {
            std::fprintf(stderr, "FAIL %s on %s: NMSE=%g, between rounds %g\n", name.c_str(), dname, err, diff);
            return 1;
        }
        llama_set_ctx_state_src(ctx_dft.get(), nullptr);
        std::printf("PASS %s on %s (NMSE %g, between rounds %g)\n", name.c_str(), dname, err, diff);
    }
    return 0;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

// [TAG_DRAFT_TREE] Two sequences check a random tree of continuations each, in one batch, and go on from a random row of it.
// Every row has to give what its path gives as a plain continuation. The cells of the other rows are taken again by later trees,
// so the cells of a sequence are not in the order of their positions in the end.
// The logits of these models hardly depend on the context: the error is relative to what other tokens on a path change
static double check_draft_tree(llama_model * model, const std::vector<llama_token> & tokens, const size_t seed) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_prompt = 40;
    const uint32_t n_rounds = 6;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 512;
    ctx_params.n_seq_max       = 2;
    ctx_params.kv_unified      = true;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;

    llama_context_ptr ctx_ref (llama_init_from_model(model, ctx_params));
    ctx_params.swa_full        = false; // as in the server
    llama_context_ptr ctx_tree(llama_init_from_model(model, ctx_params));
    if (!ctx_tree || !ctx_ref) {
        throw std::runtime_error("failed to create llama context");
    }
    llama_memory_t mem_tree = llama_get_memory(ctx_tree.get());
    llama_memory_t mem_ref  = llama_get_memory(ctx_ref.get());
    if (!llama_memory_can_tree(mem_tree)) {
        return 0.0;
    }

    const auto decode = [](llama_context * ctx, common_batch & batch) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
    };
    const auto append = [&](std::vector<float> & dst, llama_context * ctx, int32_t i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        dst.insert(dst.end(), logits, logits + n_vocab);
    };

    common_batch bt(ctx_tree.get());
    common_batch br(ctx_ref.get());
    for (llama_seq_id s = 0; s < 2; ++s) {
        for (uint32_t pos = 0; pos < n_prompt; ++pos) {
            bt.add(tokens[(pos + s*17) % tokens.size()], pos, s, false);
            br.add(tokens[(pos + s*17) % tokens.size()], pos, s, false);
        }
    }
    decode(ctx_tree.get(), bt);
    decode(ctx_ref.get(),  br);

    std::mt19937 gen(seed);
    llama_pos p0[2] = { (llama_pos) n_prompt, (llama_pos) n_prompt };

    std::vector<float> res;
    std::vector<float> ref;
    std::vector<float> ref_leaf;
    std::vector<float> alt_leaf;
    for (uint32_t round = 0; round < n_rounds; ++round) {
        struct tree_row { llama_token id; int32_t parent; int32_t depth; uint32_t path; };
        std::vector<tree_row> trees[2];

        bt.clear();
        for (llama_seq_id s = 0; s < 2; ++s) {
            auto & rows = trees[s];
            // trees of one size share a pass, others do not; the last one has all the rows a path can hold
            const uint32_t n_rows = round + 1 == n_rounds ? 32 : 16 - (round % 2)*s*5;
            rows.push_back({ (llama_token) (gen() % n_vocab), -1, 0, 0 });
            while (rows.size() < n_rows) {
                const int32_t parent = (int32_t) (gen() % rows.size());
                rows.push_back({ (llama_token) (gen() % n_vocab), parent, rows[parent].depth + 1, 0 });
            }
            std::vector<int32_t> order(n_rows);
            std::vector<int32_t> rank(n_rows);
            for (uint32_t i = 0; i < n_rows; ++i) {
                order[i] = (int32_t) i;
            }
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return rows[a].depth < rows[b].depth; });
            std::vector<tree_row> sorted;
            for (uint32_t i = 0; i < n_rows; ++i) {
                tree_row r = rows[order[i]];
                rank[order[i]] = (int32_t) i;
                r.parent = r.parent < 0 ? -1 : rank[r.parent];
                r.path   = (r.parent < 0 ? 0u : sorted[r.parent].path) | (1u << i);
                sorted.push_back(r);
            }
            rows = sorted;
            for (const auto & r : rows) {
                bt.add(r.id, p0[s] + r.depth, s, true);
                bt.tokens.back().path = r.path;
            }
        }
        decode(ctx_tree.get(), bt);

        for (llama_seq_id s = 0; s < 2; ++s) {
            const auto & rows = trees[s];
            const int32_t i0 = s == 0 ? 0 : (int32_t) trees[0].size();
            const auto chain = [&](int32_t row, bool output, bool other = false) {
                br.clear();
                for (int32_t i = 0; i <= row; ++i) {
                    if (rows[row].path & (1u << i)) {
                        br.add(other && i < row ? (rows[i].id + 1) % n_vocab : rows[i].id, p0[s] + rows[i].depth, s, output);
                    }
                }
                decode(ctx_ref.get(), br);
            };
            const auto remove_chain = [&]() {
                if (!llama_memory_seq_rm(mem_ref, s, p0[s], -1)) {
                    throw std::runtime_error("failed to remove a continuation");
                }
            };
            for (int32_t row = 0; row < (int32_t) rows.size(); ++row) {
                if (std::any_of(rows.begin(), rows.end(), [&](const tree_row & r) { return r.parent == row; })) {
                    continue; // part of a longer path
                }
                chain(row, true);
                for (int32_t i = 0, k = 0; i <= row; ++i) {
                    if (rows[row].path & (1u << i)) {
                        append(res, ctx_tree.get(), i0 + i);
                        append(ref, ctx_ref.get(), k++);
                    }
                }
                append(ref_leaf, ctx_ref.get(), rows[row].depth);
                remove_chain();
                chain(row, true, true);
                append(alt_leaf, ctx_ref.get(), rows[row].depth);
                remove_chain();
            }

            const int32_t row = (int32_t) (gen() % rows.size());
            chain(row, false);
            llama_memory_seq_keep_path(mem_tree, s, rows[row].path);
            p0[s] += rows[row].depth + 1;
            if (llama_memory_seq_pos_max(mem_tree, s) != p0[s] - 1) {
                throw std::runtime_error("wrong last position after a tree");
            }
        }
    }

    // the first sequence goes on from its saved state
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx_tree.get(), 0));
    llama_state_seq_get_data(ctx_tree.get(), state.data(), state.size(), 0);
    llama_memory_seq_rm(mem_tree, 0, -1, -1);
    if (llama_state_seq_set_data(ctx_tree.get(), state.data(), state.size(), 0) == 0) {
        throw std::runtime_error("failed to restore the state of a sequence after its trees");
    }
    for (llama_seq_id s = 0; s < 2; ++s) {
        bt.clear();
        br.clear();
        bt.add(tokens[s], p0[s], s, true);
        br.add(tokens[s], p0[s], s, true);
        decode(ctx_tree.get(), bt);
        decode(ctx_ref.get(),  br);
        append(res, ctx_tree.get(), 0);
        append(ref, ctx_ref.get(),  0);
    }

    // A sliding window cache has the windows of both sequences and one ubatch, and the rows of a tree that share a position do not
    // move their window on: a ubatch of the other sequence in the same batch still has to fit
    const uint32_t n_swa = llama_model_n_swa(model);
    if (n_swa > 0 && 2*n_swa < 256) {
        ctx_params.n_ctx    = 1024;
        ctx_params.n_ubatch = 256 - 2*n_swa; // the size of the cache is a multiple of 256

        std::vector<float> * dst[2] = { &res, &ref };
        for (int plain = 0; plain < 2; ++plain) {
            llama_context_ptr ctx(llama_init_from_model(model, ctx_params));
            if (!ctx) {
                throw std::runtime_error("failed to create llama context");
            }
            common_batch b(ctx.get());
            for (llama_seq_id s = 0; s < 2; ++s) {
                b.clear();
                for (uint32_t pos = 0; pos < 2*n_swa; ++pos) {
                    b.add(tokens[(pos + s*17) % tokens.size()], pos, s, false);
                }
                decode(ctx.get(), b);
            }
            b.clear();
            const uint32_t n_rows = plain ? 2 : 16;
            for (uint32_t i = 0; i < n_rows; ++i) {
                b.add(tokens[i], 2*n_swa + (i > 0), 0, true);
                if (!plain) {
                    b.tokens.back().path = 1u | (1u << i);
                }
            }
            for (uint32_t i = 0; i < ctx_params.n_ubatch; ++i) {
                b.add(tokens[(i + 5) % tokens.size()], 2*n_swa + i, 1, i + 1 == ctx_params.n_ubatch);
            }
            decode(ctx.get(), b);
            for (const int32_t i : { 0, 1, b.size() - 1 }) {
                append(*dst[plain], ctx.get(), i);
            }
        }
    }

    return nmse(ref, res) / nmse(ref_leaf, alt_leaf);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_QWEN4EXP: // [TAG_QWEN4_DENSE] MoE (Flash-Next) and dense (Qwen4-27B)
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        return false; // FIXME @ngxson
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_model_saver_supports_arch(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llm_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: Saving %s model (%s) to %s...\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model_and_ctx.first.get(), path.c_str());
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, ggml_backend_dev_description(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llm_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llm_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llm_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                // The Meta backend keys its simple-tensor map by the original
                // GGUF tensor address. Adding the typed PLE table copies that
                // metadata, so this synthetic configuration cannot be mapped
                // there; real CPU/GPU backends and their round-trips remain the
                // PLE correctness gates.
                const bool ple_meta_incompatible =
                    arch == LLM_ARCH_QWEN4EXP && dc.split_mode == LLAMA_SPLIT_MODE_TENSOR;
                bool skip = !arch_supported(arch) || ple_meta_incompatible ||
                    (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                char mixed_str[12] = {0};
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        const bool nemochonk_webgpu = arch == LLM_ARCH_NEMOCHONK && dc.devs.size() == 1 &&
                            strcmp(ggml_backend_dev_name(dc.devs.front()), "WebGPU") == 0;
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT || nemochonk_webgpu ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llm_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }

                        if (!encode && llama_get_memory(lctx_dev) != nullptr && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double err_tree = check_draft_tree(model_and_ctx_dev.first.get(), tokens, seed);
                            if (!(err_tree <= 1e-2)) {
                                if (test_ok) {
                                    status_nmse = string_format("\033[1;31mFAIL\033[0m (tree %.2e)", err_tree);
                                }
                                test_ok = false;
                            }
                        }
                    }

                    FILE * file = tmpfile(); // Can be null on Windows without administrator privileges.
                    // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                    //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                    if (file != nullptr && llama_model_saver_supports_arch(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        llama_model_saver ms = llama_model_saver(model_and_ctx_dev.first.get());
                        ms.add_kv_from_model();
                        ms.add_tensors_from_model();
                        ms.save(file);
                        rewind(file);

                        auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        const std::vector<float> logits_roundtrip = get_logits(
                            model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                        status_roundtrip = "\033[1;32mOK\033[0m";
                        GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                        for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                            if (logits_roundtrip[i] != logits_dev[i]) {
                                test_ok = false;
                                status_roundtrip = "\033[1;31mFAIL\033[0m";
                                break;
                            }
                        }
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llm_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        int result = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (result == 0 && !arch_filter.empty() && arch_matches(arch_filter, LLM_ARCH_QWEN4EXP)) {
            result = test_qwen4exp_split_ple(seed, stdev);
        }
        // [TAG_MTP_DEV_ROWS]
        for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN4EXP }) {
            if (result == 0 && !arch_filter.empty() && arch_matches(arch_filter, arch)) {
                result = test_mtp_dev_rows(arch, seed, stdev);
            }
        }
        // [TAG_LAYER_INP_DEV]
        for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_MUSE_GLIMMER }) {
            if (result == 0 && !arch_filter.empty() && arch_matches(arch_filter, arch)) {
                result = test_layer_inp_dev(arch, seed, stdev);
                if (result == 0) {
                    result = test_dflash_dev_rows(arch, seed, stdev);
                }
            }
        }
        return result;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
