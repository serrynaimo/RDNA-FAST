#pragma once

// ROCmFPX [TAG_KV_PAGER] paged K/V for block-sparse attention: the interface between the host pager (llama-kv-pager)
// and the backend op (GGML_OP_KV_PAGED_ATTN).
//
// A sparse layer reads a few hundred blocks of 4 cells per query, however long the context is. So its K/V rows live in
// host memory (and in a file behind it), and VRAM holds a pool of pages per layer. The caller keeps addressing cells of
// the whole cache; a page is page_cells consecutive cells of one layer.
//
// The op runs on a layer after its new rows were written into pool slots the pager handed out:
//   1. stores: the new rows are copied from the pool to their host pages, so a slot can be dropped at any time
//   2. need:   a bitmap of the pages each group of queries reads goes to the host, which waits for it
//   3. rounds: the host makes the pages of as many groups as fit resident (reads from the file, evictions), the device
//              copies them into their slots, translates the selected cells to pool cells and runs the attention
//              kernels on those queries; repeat until all queries are done

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// one page copied between its host page and its pool slot
struct ggml_kv_page_copy {
    int32_t  page;  // page of the layer
    int32_t  slot;  // slot of the layer's pool
    int32_t  host;  // host page
    int32_t  prev;  // the page that held the slot before and is no longer resident, -1: none
    uint32_t rows;  // stores: bit i: copy row i; GGML_KV_PAGE_DROP: the page is not resident after the store
};

#define GGML_KV_PAGE_DROP (1u << 31)

struct ggml_kv_pager {
    // geometry, fixed. A host page is the K rows of its cells, then their V rows.
    int32_t page_cells;     // 4
    int32_t n_layer;        // paged layers
    int32_t n_pages;        // pages per layer (cells of the cache / page_cells)
    int32_t n_slots;        // slots per layer
    size_t  k_row, v_row;   // bytes of one cell's row
    size_t  host_stride;    // bytes from one host page to the next

    // memory both sides access in place (pinned, mapped, coherent)
    uint8_t *                  host;       // the host pages
    volatile uint64_t *        stamp;      // device: the last ticket whose kernels are done
    volatile uint32_t *        unmapped;   // device: set if a selected cell had no slot (a bug: the result is wrong)
    uint32_t *                 need;       // device: [max_groups + 16][need_words] bitmaps
    struct ggml_kv_page_copy * lists;      // host: [n_lists][list_len], n_lists <= 8
    int32_t                    max_groups;
    int32_t                    need_words; // (n_pages + 31)/32
    int32_t                    n_lists;
    int32_t                    list_len;

    int32_t * table;        // device memory [n_layer][n_pages]: slot of a page, valid for resident pages only

    uint64_t ticket;        // the last ticket handed out; kernels complete in ticket order
    uint32_t list_next;     // op: the lists are used in turn, each once the copies of its last use are done
    uint64_t list_ticket[8];

    // the host side, called by the op on the thread that submits the graph
    void * ctx;

    // the new rows of this layer: fills list, returns the number of entries. ticket: when the copies are done
    int32_t (*stores)(void * ctx, int32_t layer, struct ggml_kv_page_copy * list, uint64_t ticket);

    // makes the pages of groups [first, first + result) resident, 0 if the first group alone does not fit into the pool.
    // Fills list with the copies to do, *n of them. ticket: when they are done
    int32_t (*round)(void * ctx, int32_t layer, const uint32_t * need, int32_t n_groups, int32_t first,
                     struct ggml_kv_page_copy * list, int32_t * n, uint64_t ticket);

    // set by the op: makes the device work through what was submitted (some drivers hold work back until asked)
    void (*poke)(void * stream);
    void * stream;
};

// op params of GGML_OP_KV_PAGED_ATTN (int32 slots)
enum ggml_kv_pager_param {
    GGML_KV_PAGER_P_SCALE  = 0, // float
    GGML_KV_PAGER_P_PTR_LO = 1, // struct ggml_kv_pager
    GGML_KV_PAGER_P_PTR_HI = 2,
    GGML_KV_PAGER_P_LAYER  = 3, // index among the paged layers
};

#ifdef __cplusplus
}
#endif
