#pragma once

#include "ggml-kv-pager.h"

#include <cstdint>
#include <memory>
#include <string>

// ROCmFPX [TAG_KV_PAGER] the K/V rows of block-sparse attention layers in host memory and in a file, with a pool of pages
// per layer in VRAM (interface with the device: ggml-kv-pager.h).
//
// A page is 4 consecutive cells of one layer. Its rows are written to a host page as soon as a batch computed them, so a
// pool slot can be reused at any time. Host pages are written to the file only when host memory runs short; without a
// file, host memory holds every page.
//
// Not thread safe: the graph is submitted, and its inputs are set, on one thread.

struct llama_kv_pager_params {
    int32_t n_layer = 0;    // paged layers
    int32_t n_cells = 0;    // cells per layer, a multiple of 4
    int32_t n_slots = 0;    // pages of each layer's pool
    int32_t n_batch = 0;    // most tokens of one batch
    size_t  k_row   = 0;    // bytes of one cell's K row
    size_t  v_row   = 0;

    size_t      ram_bytes = 0;  // host pages; 0, or enough for every page: no file
    std::string dir;            // where the file goes (it is deleted when closed)

    int32_t * table = nullptr;  // device memory, [n_layer][n_cells/4]

    // memory the device accesses in place, zeroed
    void * (*host_alloc)(size_t size) = nullptr;
    void   (*host_free) (void * ptr)  = nullptr;
};

struct llama_kv_pager_stats {
    uint64_t n_rounds;      // rounds of attention
    uint64_t n_hits;        // pages a round needed and found in the pool
    uint64_t n_ram;         // pages copied from host memory
    uint64_t n_file;        // of these, read from the file first
    uint64_t n_reads;       // reads (runs of pages)
    uint64_t n_written;     // pages written to the file
    uint64_t wait_ns;       // rounds waiting for reads
};

class llama_kv_pager {
public:
    explicit llama_kv_pager(const llama_kv_pager_params & params); // throws std::runtime_error
    ~llama_kv_pager();

    // for the op
    ggml_kv_pager * device();

    // the batch about to run writes these cells, in every layer: gives them slots
    void begin(const uint32_t * cells, int32_t n);

    // where begin() put a cell: a cell of the layer's pool
    int64_t pool_cell(int32_t layer, uint32_t cell) const;

    // rows [cell, cell + n) of a layer, for saving and restoring state (no graph may be running)
    void read_rows (int32_t layer, uint32_t cell, uint32_t n, bool v, void * dst);
    void write_rows(int32_t layer, uint32_t cell, uint32_t n, bool v, const void * src);

    // forget every row
    void clear();

    size_t ram_bytes()  const;
    size_t file_bytes() const;

    // bytes of one page in host memory and in the file
    static size_t page_stride(size_t k_row, size_t v_row);

    // the fewest slots that work: any single query, and the pages of one batch
    static int32_t min_slots(int32_t n_batch, int32_t n_ids);

    llama_kv_pager_stats stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
