#pragma once

// ROCmFPX [TAG_EXPERT_HANDOFF] expert handoff: the routed experts of a MoE model stay in host memory, the most used of
// them are copied into a VRAM cache, and for small batches each layer is split between the two: the device computes
// the cached experts while a host thread pool computes the others in place from host memory (docs/expert-handoff.md).
//
// The graph side: build_moe_ffn reads the selected experts' cache slots from a slot map on the device (the experts
// not in the cache get the miss slot, which holds zeros), sends the selection to the host (ggml_expert_handoff_send),
// computes its experts from the cache banks, and joins the host's sum (ggml_expert_handoff_join). Large batches take
// the usual path: the scheduler uploads the experts they use, the cached ones are copied from the banks.

#include "llama.h"

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

struct llama_expert_handoff_params {
    int32_t     n_slots          = -1; // expert slots in VRAM in units of the largest expert, -1 = fill the free VRAM
    size_t      budget_bytes     =  0; // instead of n_slots: the VRAM cache size in bytes (--moe-cache-mib)
    int32_t     vram_reserve_mib = -1; // VRAM the automatic size leaves free beyond the compute buffers, -1 = default
    int32_t     n_workers        =  0; // host threads, 0 = one per physical core but one
    uint32_t    max_tokens       = 32; // largest batch the layers can be split for (the mailbox's capacity); batches
                                       // above 32 tokens are split only where the host computes their misses sooner
                                       // than the device could upload the experts it does not hold
    std::string profile;               // routing counts to fill the cache from
    std::string profile_save;          // where to write the routing counts at exit
    int32_t     adapt_every      =  4; // the adaptive cache: a round every N decode graphs, 0 = off
    int32_t     adapt_swaps      = 96; // most swaps per round
    float       adapt_decay      = 0.7f; // the usage counts are multiplied by this after each round
    // [TAG_EH_RESIDENT] the resident RAM copy: the experts the VRAM cache misses, hottest first by the profile, copied
    // into locked host memory (the host pool and the prompt uploads read them there, not from the mapped file)
    float       resident_budget_gib = -1.0f; // GiB, < 0 = what fits in the available RAM less ram_keep_gib, 0 = no copy
    float       ram_keep_gib        = 4.0f; // RAM left available
    // [TAG_EH_SHARED] a GPU's compute buffer above the bytes graphs of up to 32 tokens need (decode, drafts) holds the
    // banks of whole layers, cached there in full; a larger graph that reaches them overwrites them, and they serve
    // again once refilled from the resident copy
    struct shared_region {
        ggml_backend_t        backend = nullptr; // the context's backend of that GPU
        ggml_backend_buffer_t buf     = nullptr; // its compute buffer (the context's scheduler owns it)
        size_t                lo      = 0;       // the bytes below the banks
    };
    std::vector<shared_region> shared;
};

// how a layer's routed experts are computed, as build_moe_ffn does it (the host pool repeats it)
struct llama_expert_handoff_form {
    int32_t act           = -1;    // ggml_expert_handoff_act
    float   alpha         = 0.0f;
    float   limit         = 0.0f;
    float   beta          = 0.0f;
    float   lb            = 0.0f;
    bool    weight_before = false;
    int32_t n_used        = 0;     // only the first n_used selected experts count, 0 = all

    bool operator==(const llama_expert_handoff_form & o) const {
        return act == o.act && alpha == o.alpha && limit == o.limit && beta == o.beta && lb == o.lb &&
               weight_before == o.weight_before && n_used == o.n_used;
    }
};

class llama_expert_handoff {
public:
    llama_expert_handoff(const llama_model & model, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_expert_handoff_params & params);
    ~llama_expert_handoff();

    // true: layer il's routed experts are split for a batch of n_tokens, computed as form says; the first call per
    // layer registers its experts with the host pool
    bool use(int32_t il, int64_t n_tokens, const llama_expert_handoff_form & form) const;

    ggml_backend_dev_t device(int32_t il) const;            // the GPU that caches layer il's experts, NULL if none
    ggml_tensor *  slot_map(int32_t il) const;                // I32 [1, n_expert] on that GPU
    ggml_tensor *  get_experts(const ggml_tensor * w) const;  // the cache view used in place of the host experts w
                                                              // (also of their biases: [n, n_slots + 1], zeros at the miss slot)
    ggml_tensor *  get_resident(const ggml_tensor * w) const; // [TAG_EH_FULL] w's experts in expert order when the cache holds
                                                              // all of them, read in place of the host experts (NULL otherwise)

    // what the send and join ops of layer il need
    ggml_expert_handoff_params params(int32_t il) const;

    // large batches: copy the cached experts in [e, last] of w from the banks, returns how many consecutive ones
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) const;

    // [TAG_EH_RESIDENT] large batches: where to upload expert e of w from, its resident RAM copy or NULL (the tensor);
    // n gets how many consecutive experts in [e, last] come from the same kind of source, contiguous there
    const void * host_source(const ggml_tensor * w, int64_t e, int64_t last, int64_t & n) const;

    // [TAG_EH_COPY_ENGINE] large batches through the GPU's upload engine: before a graph, plan its scheduler's expert
    // uploads (a batch routed to nearly every expert queues them all at once); for each upload, true if the engine
    // filled dst (without used, the routing, only such a batch can be); after the graph, drop what was not used
    void uploads_begin(ggml_backend_sched_t sched, ggml_cgraph * gf) const;
    bool upload(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const std::vector<bool> * used) const;
    void uploads_end(ggml_backend_sched_t sched) const;

    void wake()  const; // a graph that may hand off experts is about to run
    void idle()  const; // the graphs are done: the host pool stops spinning
    void check() const; // before a graph: report joins that timed out, the periodic hit-rate line

    // before a graph of n_tokens: every adapt_every decode graphs, the most routed experts the cache misses replace
    // the least routed ones it holds; their copies run on a helper thread, and they serve once they have landed
    void adapt(int64_t n_tokens) const;

    // [TAG_EH_SHARED] after a reserve in sched: if the compute buffer moved, the shared banks move to the same offsets of
    // the new one and refill (true: reserve a graph of up to 32 tokens and verify again), or leave the cache for good if
    // it is too small; small: the reserve was of a graph of up to 32 tokens, and the banks its plan reaches leave it too
    bool shared_verify(ggml_backend_sched_t sched, bool small) const;
    // [TAG_EH_SHARED] before a reserve in sched (it may free the compute buffer): the refill copies into it stop
    void before_reserve() const;
    // [TAG_EH_SHARED] after a graph is allocated in sched, before it runs: the shared banks it reaches leave the cache
    // (their experts go to the host or the uploads), the others that were overwritten before are zeroed and refilled
    // on a thread, and serve again from the first graph after the refill
    void before_graph(ggml_backend_sched_t sched) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_expert_handoff_ptr = std::unique_ptr<llama_expert_handoff>;
