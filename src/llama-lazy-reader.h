#pragma once

#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef _WIN32
// ROCmFPX [TAG_PLE_DIRECT_WIN] the file access on Windows (llama-mmap.cpp): no pread()/open() there
intptr_t llama_lazy_open(const char * path);                                // -1 on failure
int64_t  llama_lazy_pread(intptr_t fd, void * buf, size_t n, size_t off);   // bytes read, 0 at EOF, -1 on error
// ROCmFPX [TAG_PLE_OVERLAPPED] n reads of `size` bytes, all in flight together; false if any failed or came back short
bool     llama_lazy_pread_batch(intptr_t fd, int n, void * const * bufs, size_t size, const size_t * offs);
void     llama_lazy_close(intptr_t fd);
#else
static inline intptr_t llama_lazy_open(const char * path) {
    return ::open(path, O_RDONLY | O_CLOEXEC);
}
static inline int64_t llama_lazy_pread(intptr_t fd, void * buf, size_t n, size_t off) {
    return ::pread((int) fd, buf, n, (off_t) off);
}
static inline bool llama_lazy_pread_batch(intptr_t fd, int n, void * const * bufs, size_t size, const size_t * offs) {
    for (int i = 0; i < n; ++i) {
        if (::pread((int) fd, bufs[i], size, (off_t) offs[i]) != (ssize_t) size) {
            return false;
        }
    }
    return true;
}
static inline void llama_lazy_close(intptr_t fd) {
    ::close((int) fd);
}
#endif

struct llama_lazy_reader {
    struct segment {
        size_t  file_offs;
        int64_t row_start;
        int64_t n_rows;
    };

    llama_lazy_reader(intptr_t fd, size_t base, size_t row_size, int64_t n_rows, int n_threads,
                      enum ggml_type type, int64_t head_dim)
        : fd(fd), base(base), row_size(row_size), n_rows(n_rows), n_threads(n_threads),
          head_dim(head_dim), to_float(type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(type)->to_float) {
        GGML_ASSERT((type == GGML_TYPE_F32 || to_float != nullptr) && head_dim > 0);
    }

    llama_lazy_reader(intptr_t fd, std::vector<segment> segs, size_t row_size, int64_t n_rows, int n_threads,
                      enum ggml_type type, int64_t head_dim)
        : fd(fd), base(0), row_size(row_size), n_rows(n_rows), n_threads(n_threads),
          head_dim(head_dim), segments(std::move(segs)),
          to_float(type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(type)->to_float) {
        GGML_ASSERT((type == GGML_TYPE_F32 || to_float != nullptr) && head_dim > 0);
    }

    llama_lazy_reader(const llama_lazy_reader &) = delete;
    llama_lazy_reader & operator=(const llama_lazy_reader &) = delete;

    ~llama_lazy_reader() {
        if (fd >= 0) {
            llama_lazy_close(fd);
        }
    }

    const intptr_t       fd;
    const size_t         base;       // file offset of row 0
    const size_t         row_size;   // bytes per quantized row
    const int64_t        n_rows;
    const int            n_threads;  // in-flight read workers
    const int64_t        head_dim;
    std::vector<segment> segments;
    ggml_to_float_t      to_float;   // same dequantizer the ggml_get_rows CPU kernel uses

    // ROCmFPX [TAG_PLE_OVERLAPPED] reads each worker keeps in flight (llama_lazy_pread_batch). Windows, 72-byte rows
    // of Qwen4's 11.5 GB n-gram table, 12-48 workers: 1 in flight 91k reads/s from the SSD, 4 135k, 16 150-160k
    // (pread_par, 2026-12-04); one worker (a decode step) 16: 69k instead of 10k
    static constexpr int read_batch = 16;

    size_t get_row_offset(int64_t r) const {
        if (segments.empty()) {
            return base + (size_t) r * row_size;
        }
        for (const auto & s : segments) {
            if (r >= s.row_start && r < s.row_start + s.n_rows) {
                return s.file_offs + (size_t)(r - s.row_start) * row_size;
            }
        }
        return base + (size_t) r * row_size;
    }

    // fill dst with the n gathered rows, dequantized to F32:
    // dst[slot * head_dim, ...) = to_float(table[rows[slot]])
    // thread-safe; never lets an exception escape a worker thread
    void gather(const int32_t * rows, int64_t n, float * dst) const {
        std::vector<std::pair<int32_t, int32_t>> pairs;
        pairs.reserve(n);
        for (int64_t i = 0; i < n; ++i) {
            GGML_ASSERT(rows[i] >= 0 && (int64_t) rows[i] < n_rows);
            pairs.emplace_back(rows[i], (int32_t) i);
        }

        std::sort(pairs.begin(), pairs.end()); // equal rows adjacent, file order

        // small gathers are not worth a thread per row
        const int n_workers = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, n / 32));

        auto run_chunk = [&](int w, std::exception_ptr & err) {
            try {
                run_range(pairs, n * w / n_workers, n * (w + 1) / n_workers, dst);
            } catch (...) {
                err = std::current_exception();
            }
        };

        std::vector<std::exception_ptr> errs(n_workers);
        std::vector<std::thread> workers;
        try {
            for (int w = 1; w < n_workers; ++w) {
                workers.emplace_back([&run_chunk, &errs, w]() {
                    run_chunk(w, errs[w]);
                });
            }
        } catch (...) {
            for (auto & t : workers) {
                t.join();
            }
            throw;
        }

        run_chunk(0, errs[0]);
        for (auto & t : workers) {
            t.join();
        }

        for (const auto & err : errs) {
            if (err) {
                std::rethrow_exception(err);
            }
        }
    }

    // populate the page cache for the rows a later gather() will read; never writes any output, so a wrong
    // prediction only wastes readahead. Safe to call concurrently with gather().
    void prefetch(const int32_t * rows, int64_t n) const {
        std::vector<int32_t> uniq;
        uniq.reserve(n);
        for (int64_t i = 0; i < n; ++i) {
            if (rows[i] >= 0 && (int64_t) rows[i] < n_rows) { uniq.push_back(rows[i]); }
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        const int n_workers = (int) std::min<int64_t>(n_threads, std::max<int64_t>(1, (int64_t) uniq.size() / 32));
        auto run = [&](int w) {
            const int64_t b = (int64_t) uniq.size() * w / n_workers, e = (int64_t) uniq.size() * (w + 1) / n_workers;
#ifdef _WIN32
            // no fadvise: reading the rows puts their pages in the cache, read_batch of them in flight at a time
            std::vector<uint8_t> scratch(read_batch * row_size);
            void * bufs[read_batch];
            size_t offs[read_batch];
            for (int k = 0; k < read_batch; ++k) {
                bufs[k] = scratch.data() + (size_t) k * row_size;
            }
            for (int64_t i = b; i < e; i += read_batch) {
                const int nb = (int) std::min<int64_t>(read_batch, e - i);
                for (int k = 0; k < nb; ++k) {
                    offs[k] = get_row_offset(uniq[i + k]);
                }
                (void) llama_lazy_pread_batch(fd, nb, bufs, row_size, offs);
            }
#else
            for (int64_t i = b; i < e; ++i) {
                ::posix_fadvise((int) fd, (off_t) get_row_offset(uniq[i]), (off_t) row_size, POSIX_FADV_WILLNEED);
            }
#endif
        };
        std::vector<std::thread> workers;
        try {
            for (int w = 1; w < n_workers; ++w) { workers.emplace_back([&run, w]() { run(w); }); }
        } catch (...) {
            for (auto & t : workers) { t.join(); }
            return;
        }
        run(0);
        for (auto & t : workers) { t.join(); }
    }

private:
    // one row, retried until complete; throws on error or EOF
    void read_row(uint8_t * buf, size_t off) const {
        for (size_t done = 0; done < row_size; ) {
            const int64_t n_read = llama_lazy_pread(fd, buf + done, row_size - done, off + done);
            if (n_read < 0 && errno == EINTR) {
                continue;
            }
            if (n_read <= 0) {
                throw std::runtime_error(format("lazy direct read of %zu bytes at file offset %zu failed: %s",
                        row_size, off, n_read == 0 ? "unexpected EOF" : strerror(errno)));
            }
            done += n_read;
        }
    }

    // ROCmFPX [TAG_PLE_OVERLAPPED] up to read_batch distinct rows per llama_lazy_pread_batch: a decode step's few rows
    // (one worker) reach the SSD together instead of one after the other
    void run_range(const std::vector<std::pair<int32_t, int32_t>> & pairs,
                   int64_t begin, int64_t end, float * dst) const {
        std::vector<uint8_t> bounce(read_batch * row_size);
        int64_t first_pair[read_batch];
        int64_t last_pair[read_batch];
        void *  bufs[read_batch];
        size_t  offs[read_batch];
        for (int64_t i = begin; i < end; ) {
            int nb = 0;
            for (; nb < read_batch && i < end; ++nb) {
                int64_t j = i;
                while (j + 1 < end && pairs[j + 1].first == pairs[i].first) {
                    ++j;
                }
                first_pair[nb] = i;
                last_pair[nb]  = j;
                bufs[nb]       = bounce.data() + (size_t) nb * row_size;
                offs[nb]       = get_row_offset(pairs[i].first);
                i = j + 1;
            }
            if (!llama_lazy_pread_batch(fd, nb, bufs, row_size, offs)) {
                for (int b = 0; b < nb; ++b) {
                    read_row((uint8_t *) bufs[b], offs[b]);   // the reason, or a short read finished
                }
            }
            for (int b = 0; b < nb; ++b) {
                float * first = dst + (size_t) pairs[first_pair[b]].second * head_dim;
                if (to_float) {
                    to_float(bufs[b], first, head_dim);
                } else {
                    memcpy(first, bufs[b], (size_t) head_dim * sizeof(float));
                }
                for (int64_t k = first_pair[b] + 1; k <= last_pair[b]; ++k) {
                    memcpy(dst + (size_t) pairs[k].second * head_dim, first, (size_t) head_dim * sizeof(float));
                }
            }
        }
    }
};
