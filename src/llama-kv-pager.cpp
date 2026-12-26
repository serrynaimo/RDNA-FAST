#include "llama-kv-pager.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_pause() { _mm_pause(); }
#else
static inline void cpu_pause() { std::this_thread::yield(); }
#endif

static constexpr int      PAGE_CELLS = 4;
static constexpr uint32_t ALL_ROWS   = (1u << PAGE_CELLS) - 1;
static constexpr size_t   SECTOR     = 512;

// pages of a layer that are neighbours in the file. The layers take turns, so the file fills from the front as the
// context grows (a file system may have to zero everything before the first write at an offset)
static constexpr int32_t CHUNK = 256;

static constexpr int32_t RUN_MAX = 64;  // pages per read or write
static constexpr int32_t RUN_GAP = 3;   // unwanted pages read along rather than starting another read

//
// the file: unbuffered reads and writes of runs of pages by a few threads
//

struct kv_page_job {
    bool      write;
    int64_t   page;           // the first page (its id, not its place in the file)
    uint64_t  off;
    int32_t   n;
    bool      ok;
    uint8_t * mem[RUN_MAX];   // host pages, null: read along and dropped
};

class kv_page_file {
public:
    kv_page_file(const std::string & dir, uint64_t size, size_t stride) : stride(stride), size(size) {
#if defined(_WIN32)
        static std::atomic<int> serial{0};
        std::string path = dir;
        if (!path.empty() && path.back() != '/' && path.back() != '\\') {
            path += '\\';
        }
        path += "kv-pages-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(serial++) + ".tmp";
        const int len = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(len, 0);
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), len);
        h = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("cannot create " + path + " (error " + std::to_string(GetLastError()) + ")");
        }
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) size;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            throw std::runtime_error("no room for " + std::to_string(size >> 20) + " MiB in " + dir + " (error " + std::to_string(err) + ")");
        }
        const int n_threads = 3;
#else
        std::string path = dir + "/kv-pages-XXXXXX";
        std::vector<char> name(path.begin(), path.end());
        name.push_back(0);
        fd = mkstemp(name.data());
        if (fd < 0) {
            throw std::runtime_error("cannot create a file in " + dir + ": " + strerror(errno));
        }
        unlink(name.data());
#if defined(O_DIRECT)
        {
            // not every file system takes it (tmpfs)
            const int flags = fcntl(fd, F_GETFL);
            (void) !fcntl(fd, F_SETFL, flags | O_DIRECT);
        }
#endif
#if defined(__linux__)
        const int err = posix_fallocate(fd, 0, (off_t) size);
#else
        const int err = ftruncate(fd, (off_t) size) == 0 ? 0 : errno;
#endif
        if (err != 0) {
            close(fd);
            throw std::runtime_error("no room for " + std::to_string(size >> 20) + " MiB in " + dir + ": " + strerror(err));
        }
        const int n_threads = 16;
#endif
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([this] { work(); });
        }
    }

    ~kv_page_file() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
#if defined(_WIN32)
        CloseHandle(h);
#else
        close(fd);
#endif
    }

    void submit(std::vector<kv_page_job> & jobs) {
        if (jobs.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (auto & j : jobs) {
                queue.push_back(j);
            }
            n_queued.store(queue.size(), std::memory_order_release);
        }
        if (jobs.size() == 1) {
            cv.notify_one();
        } else {
            cv.notify_all();
        }
        jobs.clear();
    }

    // finished jobs since the last call
    bool drain(std::vector<kv_page_job> & out) {
        out.clear();
        if (n_done.load(std::memory_order_acquire) == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx_done);
        out.swap(done);
        n_done.store(0, std::memory_order_release);
        return true;
    }

    const size_t   stride;
    const uint64_t size;

private:
    struct flight {
        bool        busy   = false;
        uint8_t *   bounce = nullptr;
        kv_page_job job;
#if defined(_WIN32)
        OVERLAPPED  ov;
        bool        failed;
#endif
    };

    uint8_t * buffer(flight & f) {
        if (f.job.n == 1) {
            return f.job.mem[0];
        }
        if (!f.bounce) {
#if defined(_WIN32)
            f.bounce = (uint8_t *) VirtualAlloc(nullptr, RUN_MAX*stride, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
            void * p = nullptr;
            f.bounce = posix_memalign(&p, 4096, RUN_MAX*stride) == 0 ? (uint8_t *) p : nullptr;
#endif
            GGML_ASSERT(f.bounce);
        }
        return f.bounce;
    }

    void finish(flight & f, bool ok) {
        kv_page_job & j = f.job;
        if (ok && !j.write && j.n > 1) {
            for (int32_t i = 0; i < j.n; ++i) {
                if (j.mem[i]) {
                    memcpy(j.mem[i], f.bounce + i*stride, stride);
                }
            }
        }
        j.ok   = ok;
        f.busy = false;
        std::lock_guard<std::mutex> lk(mtx_done);
        done.push_back(j);
        n_done.store(done.size(), std::memory_order_release);
    }

    void start(flight & f) {
        const kv_page_job & j = f.job;
        uint8_t * buf = buffer(f);
        if (j.write && j.n > 1) {
            for (int32_t i = 0; i < j.n; ++i) {
                memcpy(buf + i*stride, j.mem[i], stride);
            }
        }
        const size_t bytes = j.n*stride;
#if defined(_WIN32)
        f.busy = true;
        f.ov = {};
        f.ov.Offset     = (DWORD) j.off;
        f.ov.OffsetHigh = (DWORD) (j.off >> 32);
        const BOOL ok = j.write ? WriteFile(h, buf, (DWORD) bytes, nullptr, &f.ov) : ReadFile(h, buf, (DWORD) bytes, nullptr, &f.ov);
        f.failed = !ok && GetLastError() != ERROR_IO_PENDING;
#else
        size_t at = 0;
        while (at < bytes) {
            const ssize_t r = j.write ? pwrite(fd, buf + at, bytes - at, (off_t) (j.off + at)) : pread(fd, buf + at, bytes - at, (off_t) (j.off + at));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                break;
            }
            at += (size_t) r;
        }
        finish(f, at == bytes);
#endif
    }

    bool take(kv_page_job & j) {
        std::lock_guard<std::mutex> lk(mtx);
        if (queue.empty()) {
            return false;
        }
        j = queue.front();
        queue.pop_front();
        n_queued.store(queue.size(), std::memory_order_release);
        return true;
    }

    void work() {
#if defined(_WIN32)
        constexpr int depth = 16;
#else
        constexpr int depth = 1;
#endif
        flight fl[depth];
        int open = 0;
        while (true) {
            if (open == 0) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return stop || !queue.empty(); });
                if (queue.empty()) {
                    break; // stop, and everything is done
                }
            }
            for (auto & f : fl) {
                if (f.busy || n_queued.load(std::memory_order_acquire) == 0) {
                    continue;
                }
                if (!take(f.job)) {
                    break;
                }
                start(f);
                open += f.busy ? 1 : 0;
            }
#if defined(_WIN32)
            for (auto & f : fl) {
                if (!f.busy) {
                    continue;
                }
                bool ok = false;
                if (!f.failed) {
                    if (*(volatile ULONG_PTR *) &f.ov.Internal == (ULONG_PTR) 0x103 /* STATUS_PENDING */) {
                        continue;
                    }
                    DWORD got = 0;
                    ok = GetOverlappedResult(h, &f.ov, &got, FALSE) && got == f.job.n*stride;
                }
                open--;
                finish(f, ok);
            }
#endif
            cpu_pause();
        }
        for (auto & f : fl) {
            if (f.bounce) {
#if defined(_WIN32)
                VirtualFree(f.bounce, 0, MEM_RELEASE);
#else
                free(f.bounce);
#endif
            }
        }
    }

#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    std::vector<std::thread> threads;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<kv_page_job> queue;
    std::atomic<size_t> n_queued{0};
    bool stop = false;

    std::mutex mtx_done;
    std::vector<kv_page_job> done;
    std::atomic<size_t> n_done{0};
};

//
// the pager
//

// doubly linked lists over the indices 0..n-1; an index is in one list at most
struct index_links {
    std::vector<int32_t> prev, next;
    explicit index_links(size_t n = 0) : prev(n, -1), next(n, -1) {}
};

struct index_list {
    int32_t head = -1, tail = -1;
    int32_t size = 0;

    void push_front(index_links & l, int32_t i) {
        l.prev[i] = -1;
        l.next[i] = head;
        (head >= 0 ? l.prev[head] : tail) = i;
        head = i;
        size++;
    }
    void push_back(index_links & l, int32_t i) {
        l.next[i] = -1;
        l.prev[i] = tail;
        (tail >= 0 ? l.next[tail] : head) = i;
        tail = i;
        size++;
    }
    void remove(index_links & l, int32_t i) {
        (l.prev[i] >= 0 ? l.next[l.prev[i]] : head) = l.next[i];
        (l.next[i] >= 0 ? l.prev[l.next[i]] : tail) = l.prev[i];
        size--;
    }
};

struct llama_kv_pager::impl {
    enum io_state  : uint8_t { IO_NONE, IO_READ, IO_WRITE };
    enum ram_state : uint8_t { RAM_FREE, RAM_HELD, RAM_CLEAN, RAM_DIRTY }; // HELD: in no list, in use or in flight

    struct page_info {
        int32_t  slot    = -1;
        int32_t  ram     = -1;      // host page
        uint32_t round   = 0;       // the last round that needed it
        uint16_t version = 0;       // bumped when its rows change
        uint8_t  rows    = 0;       // the rows that were written
        uint8_t  io      = IO_NONE;
        bool     on_file = false;   // the file has its rows
    };

    struct ram_info {
        int64_t   page  = -1;
        uint64_t  fence = 0;        // the device may access it until this ticket is done
        uint16_t  written_version = 0;
        ram_state state = RAM_FREE;
        bool      wanted = false;   // held by a round, a store or a state access: stays held when its I/O is done
    };

    struct layer_info {
        std::vector<int32_t> slot_page; // -1: free
        index_links          links;
        index_list           lru;       // most recent first
        std::vector<int32_t> free_slots;
        std::vector<ggml_kv_page_copy> stores; // of the batch begin() prepared, until the op took them
    };

    llama_kv_pager_params par;
    ggml_kv_pager dev = {};

    int32_t n_pages; // per layer
    size_t  stride;

    std::vector<page_info>  pages;
    std::vector<ram_info>   ram;
    index_links             ram_links;
    index_list              ram_clean, ram_dirty;
    std::vector<int32_t>    ram_free;
    int32_t                 n_writing = 0, n_reading = 0;
    std::vector<layer_info> layers;

    std::unique_ptr<kv_page_file> file;
    std::vector<kv_page_job> jobs, finished;

    uint32_t round_id = 0;
    std::vector<int32_t> fresh, misses, ahead;
    std::vector<std::pair<int32_t, uint32_t>> touched;

    // pages of later groups are read ahead of their round
    std::vector<uint32_t> ahead_mark;
    uint32_t ahead_id   = 0;
    int32_t  ahead_next = 0;

    llama_kv_pager_stats st = {};

    explicit impl(const llama_kv_pager_params & p) : par(p) {
        GGML_ASSERT(par.n_layer > 0 && par.n_cells > 0 && par.n_cells % PAGE_CELLS == 0 && par.n_slots > 0 && par.n_batch > 0);
        GGML_ASSERT(par.k_row > 0 && par.k_row % 16 == 0 && par.v_row > 0 && par.v_row % 16 == 0);
        GGML_ASSERT(par.table && par.host_alloc && par.host_free);

        n_pages = par.n_cells/PAGE_CELLS;
        stride  = page_stride(par.k_row, par.v_row);

        const int64_t n_all = (int64_t) par.n_layer*n_pages;
        int64_t n_ram = par.ram_bytes == 0 ? n_all : std::min<int64_t>(n_all, (int64_t) (par.ram_bytes/stride));
        if (n_ram < n_all) {
            // the pages of two batches, and what one round reads
            const int64_t least = (int64_t) 2*par.n_layer*(par.n_batch/PAGE_CELLS + 2) + 2*(int64_t) par.n_slots;
            n_ram = std::min(n_all, std::max(n_ram, least));
        }

        pages.resize(n_all);
        ahead_mark.resize(n_pages, 0);
        layers.resize(par.n_layer);
        for (auto & l : layers) {
            l.slot_page.resize(par.n_slots, -1);
            l.links = index_links(par.n_slots);
        }

        if (n_ram < n_all) {
            if (par.dir.empty()) {
                throw std::runtime_error("the paged K/V cache needs " + std::to_string(n_all*stride >> 20) + " MiB of host memory, or a directory for its file");
            }
            const int64_t n_chunks = (n_pages + CHUNK - 1)/CHUNK;
            file = std::make_unique<kv_page_file>(par.dir, (uint64_t) n_chunks*CHUNK*par.n_layer*stride, stride);
        }
        ram.resize(n_ram);
        ram_links = index_links(n_ram);

        dev.page_cells  = PAGE_CELLS;
        dev.n_layer     = par.n_layer;
        dev.n_pages     = n_pages;
        dev.n_slots     = par.n_slots;
        dev.k_row       = par.k_row;
        dev.v_row       = par.v_row;
        dev.host_stride = stride;
        dev.max_groups  = std::max(1, (par.n_batch + 15)/16);
        dev.need_words  = (n_pages + 31)/32;
        dev.n_lists     = 4;
        dev.list_len    = std::max(par.n_slots, par.n_batch);
        dev.table       = par.table;
        dev.ctx         = this;
        dev.stores = [](void * ctx, int32_t il, ggml_kv_page_copy * list, uint64_t ticket) {
            return ((impl *) ctx)->stores(il, list, ticket);
        };
        dev.round  = [](void * ctx, int32_t il, const uint32_t * need, int32_t n_groups, int32_t first, ggml_kv_page_copy * list, int32_t * n, uint64_t ticket) {
            return ((impl *) ctx)->round(il, need, n_groups, first, list, n, ticket);
        };

        dev.host  = (uint8_t *) par.host_alloc((size_t) n_ram*stride);
        dev.need  = (uint32_t *) par.host_alloc((size_t) (dev.max_groups + 16)*dev.need_words*sizeof(uint32_t));
        dev.lists = (ggml_kv_page_copy *) par.host_alloc((size_t) dev.n_lists*dev.list_len*sizeof(ggml_kv_page_copy));
        uint32_t * flags = (uint32_t *) par.host_alloc(256);
        dev.stamp = (uint64_t *) flags;
        if (!dev.host || !dev.need || !dev.lists || !flags) {
            free_memory();
            throw std::runtime_error("no host memory for " + std::to_string((size_t) n_ram*stride >> 20) + " MiB of K/V pages");
        }
        dev.unmapped = flags + 32;
        *dev.stamp    = 0; // the memory comes as it was left
        *dev.unmapped = 0;
        reset();
    }

    ~impl() {
        if (st.n_rounds > 0) {
            LLAMA_LOG_INFO("%s: paged K/V: %.1f %% of %llu page reads were in VRAM, %llu came from host memory; %llu pages were read from the file (%.0f ms waited)\n", __func__,
                    100.0*st.n_hits/std::max<double>(1.0, (double) (st.n_hits + st.n_ram)), (unsigned long long) (st.n_hits + st.n_ram),
                    (unsigned long long) st.n_ram, (unsigned long long) st.n_file, st.wait_ns/1e6);
        }
        file.reset(); // finishes what is in flight
        free_memory();
    }

    void free_memory() {
        for (void * p : { (void *) dev.host, (void *) dev.need, (void *) dev.lists, (void *) const_cast<uint64_t *>(dev.stamp) }) {
            if (p) {
                par.host_free(p);
            }
        }
    }

    // everything empty
    void reset() {
        std::fill(pages.begin(), pages.end(), page_info());
        ram_free.clear();
        ram_clean = ram_dirty = index_list();
        for (int32_t i = (int32_t) ram.size() - 1; i >= 0; --i) {
            ram[i].page   = -1;
            ram[i].state  = RAM_FREE;
            ram[i].wanted = false;
            if (file) {
                ram_free.push_back(i);
            }
        }
        for (auto & l : layers) {
            l.stores.clear();
            l.lru = index_list();
            l.free_slots.clear();
            for (int32_t s = par.n_slots - 1; s >= 0; --s) {
                l.slot_page[s] = -1;
                l.free_slots.push_back(s);
            }
        }
    }

    int64_t   id(int32_t il, int32_t page) const { return (int64_t) il*n_pages + page; }
    uint8_t * mem(int32_t r)               const { return dev.host + (size_t) r*stride; }

    uint64_t offset(int64_t pid) const {
        const int64_t il = pid/n_pages, page = pid % n_pages;
        return (uint64_t) ((page/CHUNK*par.n_layer + il)*CHUNK + page % CHUNK)*stride;
    }

    bool passed(uint64_t ticket) const { return *dev.stamp >= ticket; }

    void wait_ticket(uint64_t ticket) {
        if (passed(ticket)) {
            return;
        }
        GGML_ASSERT(dev.poke);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; !passed(ticket); ++i) {
            if (i % 4096 == 0) {
                dev.poke(dev.stream);
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                    GGML_ABORT("the paged K/V cache waited 60 s for the GPU");
                }
            }
            cpu_pause();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    //
    // host pages
    //

    // out of its list, so that it is not evicted
    void ram_hold(int32_t r, bool wanted) {
        if (ram[r].state == RAM_CLEAN) {
            ram_clean.remove(ram_links, r);
        } else if (ram[r].state == RAM_DIRTY) {
            ram_dirty.remove(ram_links, r);
        }
        ram[r].state  = RAM_HELD;
        ram[r].wanted = wanted;
    }

    // into the list its page belongs to, as the most recent one
    void ram_release(int32_t r, bool oldest = false) {
        ram[r].wanted = false;
        if (!file) {
            return;
        }
        const page_info & p = pages[ram[r].page];
        if (p.io != IO_NONE) {
            return; // when that is done
        }
        index_list & l = p.on_file ? ram_clean : ram_dirty;
        ram[r].state   = p.on_file ? RAM_CLEAN : RAM_DIRTY;
        if (oldest) {
            l.push_back(ram_links, r);
        } else {
            l.push_front(ram_links, r);
        }
    }

    void drain() {
        if (!file || !file->drain(finished)) {
            return;
        }
        for (const auto & j : finished) {
            if (!j.ok && !j.write) {
                GGML_ABORT("reading the paged K/V cache's file failed");
            }
            for (int32_t i = 0; i < j.n; ++i) {
                if (!j.mem[i]) {
                    continue;
                }
                page_info & p = pages[j.page + i];
                const int32_t r = p.ram;
                GGML_ASSERT(r >= 0 && mem(r) == j.mem[i] && p.io == (j.write ? IO_WRITE : IO_READ));
                p.io = IO_NONE;
                if (j.write) {
                    n_writing--;
                    p.on_file = j.ok && p.version == ram[r].written_version;
                    st.n_written += p.on_file;
                    n_failed = j.ok ? 0 : n_failed + 1;
                    if (n_failed == 1) {
                        LLAMA_LOG_ERROR("%s: writing the paged K/V cache's file failed (disk full?)\n", __func__);
                    }
                } else {
                    n_reading--;
                }
                if (ram[r].state == RAM_HELD && !ram[r].wanted) {
                    ram_release(r, /*oldest =*/ j.write);
                }
            }
        }
    }
    int32_t n_failed = 0;

    // consecutive pages of a sorted list as few jobs
    void add_jobs(const std::vector<int32_t> & list, int32_t il, bool write) {
        const int32_t gap = write ? 0 : RUN_GAP;
        for (size_t i = 0; i < list.size(); ) {
            kv_page_job j = {};
            j.write = write;
            j.page  = id(il, list[i]);
            j.off   = offset(j.page);
            const int32_t first = list[i];
            for (; i < list.size() && list[i] - first < RUN_MAX && list[i]/CHUNK == first/CHUNK && list[i] - (first + j.n) <= gap; ++i) {
                j.n = list[i] - first + 1;
                j.mem[j.n - 1] = mem(pages[id(il, list[i])].ram);
            }
            jobs.push_back(j);
            st.n_reads += !write;
        }
    }

    // starts writing about n of the oldest dirty pages, returns how many
    int32_t write_back(int32_t n) {
        std::vector<int64_t> list;
        for (int32_t r = ram_dirty.tail; r >= 0 && (int32_t) list.size() < n; ) {
            const int32_t before = ram_links.prev[r];
            if (passed(ram[r].fence)) {
                const int64_t pid = ram[r].page;
                ram_hold(r, false);
                pages[pid].io = IO_WRITE;
                ram[r].written_version = pages[pid].version;
                list.push_back(pid);
            }
            r = before;
        }
        std::sort(list.begin(), list.end());
        for (size_t i = 0; i < list.size(); ) {
            const int32_t il = (int32_t) (list[i]/n_pages);
            std::vector<int32_t> of_layer;
            for (; i < list.size() && list[i]/n_pages == il; ++i) {
                of_layer.push_back((int32_t) (list[i] % n_pages));
            }
            add_jobs(of_layer, il, true);
        }
        n_writing += (int32_t) list.size();
        file->submit(jobs);
        return (int32_t) list.size();
    }

    // a host page for pid, held
    int32_t ram_take(int64_t pid, bool wanted) {
        int32_t r = -1;
        if (!file) {
            r = (int32_t) pid;
        }
        for (int n_idle = 0; r < 0; ) {
            if (!ram_free.empty()) {
                r = ram_free.back();
                ram_free.pop_back();
                break;
            }
            if (ram_clean.tail >= 0) {
                r = ram_clean.tail;
                ram_clean.remove(ram_links, r);
                page_info & old = pages[ram[r].page];
                GGML_ASSERT(old.on_file && old.io == IO_NONE);
                old.ram = -1;
                break;
            }
            // everything left is dirty or in use
            drain();
            if (ram_clean.tail >= 0) {
                continue;
            }
            if (n_writing == 0 && write_back(std::max<int32_t>(64, (int32_t) ram.size()/8)) == 0 && n_reading == 0) {
                if (ram_dirty.tail >= 0) {
                    wait_ticket(ram[ram_dirty.tail].fence);
                } else {
                    GGML_ASSERT(++n_idle < 1000 && "the paged K/V cache has too few host pages");
                }
            }
            if (n_failed > 100) {
                GGML_ABORT("the paged K/V cache cannot write its file and host memory is full");
            }
            cpu_pause();
        }
        wait_ticket(ram[r].fence);
        ram[r].page   = pid;
        ram[r].state  = RAM_HELD;
        ram[r].wanted = wanted;
        pages[pid].ram = r;
        return r;
    }

    // starts reading the pages of a sorted list that are not in host memory. They are held until their read is done
    void fetch(const std::vector<int32_t> & list, int32_t il, bool wanted) {
        for (const int32_t page : list) {
            const int64_t pid = id(il, page);
            page_info & p = pages[pid];
            GGML_ASSERT(p.ram < 0 && p.on_file && "a K/V page that was never written");
            ram_take(pid, wanted);
            p.io = IO_READ;
            n_reading++;
        }
        st.n_file += list.size();
        add_jobs(list, il, false);
        file->submit(jobs);
    }

    // the pages of a sorted list in host memory, held; their reads may still be running (wait_reads)
    void load(const std::vector<int32_t> & list, int32_t il) {
        if (!file) {
            return;
        }
        std::vector<int32_t> & absent = absent_buf;
        absent.clear();
        for (const int32_t page : list) {
            const page_info & p = pages[id(il, page)];
            if (p.ram >= 0) {
                ram_hold(p.ram, true);
            } else {
                absent.push_back(page);
            }
        }
        if (!absent.empty()) {
            fetch(absent, il, true);
        }
    }
    std::vector<int32_t> absent_buf;

    void wait_reads(const std::vector<int32_t> & list, int32_t il) {
        if (!file) {
            return;
        }
        std::chrono::steady_clock::time_point t0;
        bool waited = false;
        for (const int32_t page : list) {
            const page_info & p = pages[id(il, page)];
            while (p.io == IO_READ) {
                if (!waited) {
                    waited = true;
                    t0 = std::chrono::steady_clock::now();
                }
                drain();
                cpu_pause();
            }
        }
        if (waited) {
            st.wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    //
    // slots
    //

    // a slot for a page: a free one, or the one whose page was not needed for the longest time
    int32_t slot_take(int32_t il, int32_t page, int32_t & prev) {
        layer_info & l = layers[il];
        int32_t s;
        prev = -1;
        if (!l.free_slots.empty()) {
            s = l.free_slots.back();
            l.free_slots.pop_back();
        } else {
            s = l.lru.tail;
            GGML_ASSERT(s >= 0 && "the K/V page pool is too small");
            l.lru.remove(l.links, s);
            prev = l.slot_page[s];
            pages[id(il, prev)].slot = -1;
        }
        l.slot_page[s] = page;
        pages[id(il, page)].slot = s;
        return s;
    }

    // for a slot that is in no list
    void slot_free(int32_t il, int32_t s) {
        layer_info & l = layers[il];
        pages[id(il, l.slot_page[s])].slot = -1;
        l.slot_page[s] = -1;
        l.free_slots.push_back(s);
    }

    // a batch that did not get to every layer leaves its stores behind: their rows never arrived
    void drop_stores() {
        for (int32_t il = 0; il < par.n_layer; ++il) {
            for (const auto & c : layers[il].stores) {
                slot_free(il, c.slot);
                ram_release(c.host);
            }
            layers[il].stores.clear();
        }
    }

    void begin(const uint32_t * cells, int32_t n) {
        GGML_ASSERT(n <= par.n_batch);
        GGML_ASSERT(*dev.unmapped == 0 && "the paged K/V attention read a page that was not resident");
        drain();
        drop_stores();

        touched.clear();
        for (int32_t i = 0; i < n; ++i) {
            GGML_ASSERT(cells[i] < (uint32_t) par.n_cells);
            const int32_t  page = (int32_t) (cells[i]/PAGE_CELLS);
            const uint32_t row  = 1u << (cells[i] % PAGE_CELLS);
            if (!touched.empty() && touched.back().first == page) {
                touched.back().second |= row;
            } else {
                touched.push_back({ page, row });
            }
        }
        std::sort(touched.begin(), touched.end());
        size_t m = 0;
        for (size_t i = 0; i < touched.size(); ++i) {
            if (m > 0 && touched[m - 1].first == touched[i].first) {
                touched[m - 1].second |= touched[i].second;
            } else {
                touched[m++] = touched[i];
            }
        }
        touched.resize(m);
        GGML_ASSERT((int32_t) m <= par.n_slots && "a batch writes more K/V pages than the pool holds");

        if (file) {
            // keep enough pages at hand that can be reused at once
            const int32_t want = std::max<int32_t>((int32_t) ram.size()/4, 2*par.n_layer*(int32_t) m);
            const int32_t have = (int32_t) ram_free.size() + ram_clean.size + n_writing;
            if (have < want) {
                write_back(std::max<int32_t>(want - have, RUN_MAX));
            }
        }

        for (int32_t il = 0; il < par.n_layer; ++il) {
            layer_info & l = layers[il];
            // out of the list first: a page of this batch must not lose its slot to another one, as the device goes
            // through the copies in no order
            for (const auto & t : touched) {
                const int32_t s = pages[id(il, t.first)].slot;
                if (s >= 0) {
                    l.lru.remove(l.links, s);
                }
            }
            for (const auto & [page, rows] : touched) {
                const int64_t pid = id(il, page);
                page_info & p = pages[pid];
                while (p.io == IO_READ) {
                    drain();
                    cpu_pause();
                }
                ggml_kv_page_copy c = { page, p.slot, p.ram, -1, rows };
                const bool keep = (p.rows & ~rows) != 0; // rows of other cells
                if (c.slot < 0) {
                    c.slot = slot_take(il, page, c.prev);
                    if (keep) {
                        c.rows |= GGML_KV_PAGE_DROP; // the slot gets the new rows only
                    }
                }
                if (c.host >= 0) {
                    ram_hold(c.host, true);
                } else if (keep && file) {
                    one.assign(1, page);
                    load(one, il);
                    wait_reads(one, il);
                    c.host = p.ram;
                } else {
                    c.host = ram_take(pid, true);
                }
                p.on_file = false;
                p.version++;
                p.rows |= (uint8_t) rows;
                l.stores.push_back(c);
            }
        }
    }
    std::vector<int32_t> one;

    int32_t stores(int32_t il, ggml_kv_page_copy * list, uint64_t ticket) {
        layer_info & l = layers[il];
        const int32_t n = (int32_t) l.stores.size();
        for (int32_t i = 0; i < n; ++i) {
            const ggml_kv_page_copy & c = l.stores[i];
            list[i] = c;
            ram[c.host].fence = ticket;
            ram_release(c.host);
            if (c.rows & GGML_KV_PAGE_DROP) {
                slot_free(il, c.slot);
            } else {
                l.lru.push_front(l.links, c.slot);
            }
        }
        l.stores.clear();
        return n;
    }

    template <typename F>
    void for_each_page(const uint32_t * bits, F && f) const {
        for (int32_t w = 0; w < dev.need_words; ++w) {
            uint32_t b = bits[w];
            while (b) {
#if defined(_MSC_VER) && !defined(__clang__)
                unsigned long i;
                _BitScanForward(&i, b);
#else
                const int i = __builtin_ctz(b);
#endif
                f(32*w + (int32_t) i);
                b &= b - 1;
            }
        }
    }

    int32_t round(int32_t il, const uint32_t * need, int32_t n_groups, int32_t first, ggml_kv_page_copy * list, int32_t * n, uint64_t ticket) {
        layer_info & l = layers[il];
        drain();
        ++round_id;
        ++st.n_rounds;
        misses.clear();

        int32_t used = 0;
        int32_t g = first;
        for (; g < n_groups; ++g) {
            fresh.clear();
            for_each_page(need + (size_t) g*dev.need_words, [&](int32_t page) {
                if (pages[id(il, page)].round != round_id) {
                    fresh.push_back(page);
                }
            });
            if (used + (int32_t) fresh.size() > par.n_slots) {
                break;
            }
            used += (int32_t) fresh.size();
            for (const int32_t page : fresh) {
                page_info & p = pages[id(il, page)];
                p.round = round_id;
                if (p.slot >= 0) {
                    l.lru.remove(l.links, p.slot);
                    l.lru.push_front(l.links, p.slot);
                } else {
                    misses.push_back(page);
                }
            }
        }
        *n = 0;
        if (g == first) {
            return 0;
        }
        st.n_hits += used - misses.size();
        st.n_ram  += misses.size();

        std::sort(misses.begin(), misses.end());
        load(misses, il);
        if (file && n_groups > 1) {
            read_ahead(il, need, n_groups, first, g);
        }
        wait_reads(misses, il);

        for (const int32_t page : misses) {
            ggml_kv_page_copy c = { page, -1, pages[id(il, page)].ram, -1, ALL_ROWS };
            if (!file) {
                c.host = (int32_t) id(il, page);
                GGML_ASSERT(pages[id(il, page)].rows != 0 && "a K/V page that was never written");
            }
            c.slot = slot_take(il, page, c.prev);
            l.lru.push_front(l.links, c.slot);
            ram[c.host].fence = ticket;
            ram_release(c.host);
            list[(*n)++] = c;
        }
        return g - first;
    }

    // starts the reads of the groups after this round, in the order of the file, as far as host memory has room
    void read_ahead(int32_t il, const uint32_t * need, int32_t n_groups, int32_t first, int32_t next) {
        if (first == 0) {
            ++ahead_id;
            ahead_next = 0;
        }
        ahead_next = std::max(ahead_next, next);
        const int32_t room = std::min<int32_t>((int32_t) ram_free.size() + ram_clean.size, (int32_t) ram.size()/2) - n_reading;
        ahead.clear();
        for (; ahead_next < n_groups && (int32_t) ahead.size() < room; ++ahead_next) {
            for_each_page(need + (size_t) ahead_next*dev.need_words, [&](int32_t page) {
                if (ahead_mark[page] == ahead_id) {
                    return;
                }
                ahead_mark[page] = ahead_id;
                const page_info & p = pages[id(il, page)];
                if (p.slot < 0 && p.ram < 0) {
                    ahead.push_back(page);
                }
            });
        }
        if ((int32_t) ahead.size() > room) {
            ahead.resize(std::max(room, 0)); // the rest when its round comes
        }
        if (!ahead.empty()) {
            std::sort(ahead.begin(), ahead.end());
            fetch(ahead, il, false);
        }
    }

    // state access: calls f(host page memory, first row, rows, index of the first row) for the cells
    template <bool WRITE, typename F>
    void access(int32_t il, uint32_t cell, uint32_t n, F && f) {
        GGML_ASSERT(il < par.n_layer && (uint64_t) cell + n <= (uint64_t) par.n_cells);
        drain();
        drop_stores();
        const uint32_t end = cell + n;
        const int32_t  step = std::max<int32_t>(1, std::min<int32_t>(4096, (int32_t) ram.size()/4));
        std::vector<int32_t> list, old;
        for (int32_t p0 = (int32_t) (cell/PAGE_CELLS), last = (int32_t) ((end - 1)/PAGE_CELLS); n > 0 && p0 <= last; p0 += step) {
            const int32_t p1 = std::min(last + 1, p0 + step);
            list.clear();
            old.clear();
            const auto rows_of = [&](int32_t page) {
                uint32_t rows = 0;
                for (uint32_t c = std::max<uint32_t>(cell, page*PAGE_CELLS); c < std::min<uint32_t>(end, (page + 1)*PAGE_CELLS); ++c) {
                    rows |= 1u << (c % PAGE_CELLS);
                }
                return rows;
            };
            for (int32_t page = p0; page < p1; ++page) {
                page_info & p = pages[id(il, page)];
                list.push_back(page);
                if (p.ram >= 0 || p.rows != 0) {
                    old.push_back(page); // has rows to read or to keep: a write covers either K or V, never both
                }
            }
            load(old, il);
            wait_reads(old, il);
            for (const int32_t page : list) {
                const int64_t pid = id(il, page);
                page_info & p = pages[pid];
                if (p.ram < 0) {
                    if (!WRITE) {
                        f(nullptr, page, rows_of(page)); // never written
                        continue;
                    }
                    ram_take(pid, true);
                }
                wait_ticket(ram[p.ram].fence);
                if (WRITE) {
                    if (p.slot >= 0) {
                        layers[il].lru.remove(layers[il].links, p.slot);
                        slot_free(il, p.slot);
                    }
                    p.on_file = false;
                    p.version++;
                    p.rows |= (uint8_t) rows_of(page);
                }
                f(mem(p.ram), page, rows_of(page));
            }
            for (const int32_t page : list) {
                const int32_t r = pages[id(il, page)].ram;
                if (r >= 0) {
                    ram_release(r);
                }
            }
        }
    }
};

llama_kv_pager::llama_kv_pager(const llama_kv_pager_params & params) : pimpl(std::make_unique<impl>(params)) {}
llama_kv_pager::~llama_kv_pager() = default;

ggml_kv_pager * llama_kv_pager::device() {
    return &pimpl->dev;
}

void llama_kv_pager::begin(const uint32_t * cells, int32_t n) {
    pimpl->begin(cells, n);
}

int64_t llama_kv_pager::pool_cell(int32_t layer, uint32_t cell) const {
    const int32_t slot = pimpl->pages[pimpl->id(layer, (int32_t) (cell/PAGE_CELLS))].slot;
    GGML_ASSERT(slot >= 0);
    return (int64_t) slot*PAGE_CELLS + cell % PAGE_CELLS;
}

void llama_kv_pager::read_rows(int32_t layer, uint32_t cell, uint32_t n, bool v, void * dst) {
    const size_t row = v ? pimpl->par.v_row : pimpl->par.k_row;
    const size_t off = v ? PAGE_CELLS*pimpl->par.k_row : 0;
    pimpl->access<false>(layer, cell, n, [&](const uint8_t * page_mem, int32_t page, uint32_t rows) {
        for (int i = 0; i < PAGE_CELLS; ++i) {
            if (rows & (1u << i)) {
                uint8_t * to = (uint8_t *) dst + ((size_t) page*PAGE_CELLS + i - cell)*row;
                if (page_mem) {
                    memcpy(to, page_mem + off + i*row, row);
                } else {
                    memset(to, 0, row);
                }
            }
        }
    });
}

void llama_kv_pager::write_rows(int32_t layer, uint32_t cell, uint32_t n, bool v, const void * src) {
    const size_t row = v ? pimpl->par.v_row : pimpl->par.k_row;
    const size_t off = v ? PAGE_CELLS*pimpl->par.k_row : 0;
    pimpl->access<true>(layer, cell, n, [&](uint8_t * page_mem, int32_t page, uint32_t rows) {
        for (int i = 0; i < PAGE_CELLS; ++i) {
            if (rows & (1u << i)) {
                memcpy(page_mem + off + i*row, (const uint8_t *) src + ((size_t) page*PAGE_CELLS + i - cell)*row, row);
            }
        }
    });
}

void llama_kv_pager::clear() {
    while (pimpl->n_reading > 0 || pimpl->n_writing > 0) {
        pimpl->drain();
        cpu_pause();
    }
    pimpl->reset();
}

size_t llama_kv_pager::ram_bytes()  const { return pimpl->ram.size()*pimpl->stride; }
size_t llama_kv_pager::file_bytes() const { return pimpl->file ? pimpl->file->size : 0; }

size_t llama_kv_pager::page_stride(size_t k_row, size_t v_row) {
    return (PAGE_CELLS*(k_row + v_row) + SECTOR - 1)/SECTOR*SECTOR;
}

int32_t llama_kv_pager::min_slots(int32_t n_batch, int32_t n_ids) {
    // in a fragmented cache every cell may lie in a page of its own
    return std::max(n_batch, n_ids);
}

llama_kv_pager_stats llama_kv_pager::stats() const { return pimpl->st; }
