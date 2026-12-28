// src/train/experts.hpp - what the parts of libbasalt_train.so share: the pack's expert layout, a call's rows, a thread pool.
#pragma once

#include "basalt/core/shared_experts.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::train {

/// One layer's experts: [gate rows | up rows | down rows] as GGUF blocks, `bytes` apart from `offset` of the file. An NVFP4 expert ends in
/// FP32 {gate, up, down, 0}: what each matrix's blocks are to be multiplied by.
struct LayerFormat {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, bytes = 0;
    size_t gu_row = 0, d_row = 0, down_off = 0;
    size_t tail_off = 0;                 ///< of those factors in the blob, 0: the format has none
    /// The factor of matrix m (0 gate, 1 up, 2 down) of an expert.
    float scale(const uint8_t* blob, int m) const {
        float s = 1.0f;
        if (tail_off != 0) std::memcpy(&s, blob + tail_off + 4 * m, 4);
        return s;
    }
};

class ThreadPool;

/// The engine's RAM copy of the pack's experts (basalt/core/shared_experts.hpp), mapped read-only.
struct RamCopy {
    const uint8_t* base = nullptr;
    uint64_t bytes = 0;                  ///< of the mapping
    const core::SharedExperts* table = nullptr;
    std::vector<uint64_t> at;            ///< [layer * n_expert + expert]
    ~RamCopy();
};

struct Pack {
    std::string path;
    int64_t n_layers = 0, n_expert = 0, n_embd = 0, n_ff = 0;
    std::vector<LayerFormat> layers;
    platform::MappedFile map;   ///< the whole file
    int fd = -1;                ///< the same file, for reads into pinned memory

    ~Pack();
    /// Throws std::runtime_error with the reason.
    void open(const std::string& p);
    uint64_t at(int64_t layer, int64_t expert) const {
        return layers[(size_t) layer].offset + (uint64_t) expert * layers[(size_t) layer].bytes;
    }
    /// Where an expert's bytes are read: the engine's copy during a call that began with it whole, else the file's mapping.
    const uint8_t* blob(int64_t layer, int64_t expert) const {
        return epoch != 0 ? ram->base + ram->at[(size_t) (layer * n_expert + expert)] : map.data() + at(layer, expert);
    }
    std::unique_ptr<RamCopy> ram;
    uint64_t epoch = 0;                  ///< of the copy this call reads; 0: it reads the file

    /// experts_ram.cpp: takes the copy at `file` (/proc/<engine>/fd/<n>) once each expert's checksum is right and one of every
    /// layer equals the file. Throws with the reason and leaves the pack on the file.
    void take_ram(const std::string& file, ThreadPool& pool);
    void begin_call();
    /// Throws when the engine took its copy away during the call: the results are not to be used.
    void end_call();
};

/// The rows of a call that go through one expert: positions [begin, begin + count) of the call's row arrays.
struct ExpertRows {
    int32_t expert = 0;
    int64_t begin = 0, count = 0;
};

/// One forward or backward call, its (token, pick) pairs sorted by expert.  A pick with weight 0 still has a row (its g_w is asked for).
struct Call {
    int64_t layer = 0, T = 0, k = 0;
    bool backward = false;
    std::vector<int32_t> token;    ///< [row]
    std::vector<int32_t> pick;     ///< [row] t * k + j: where the row's g_w goes
    std::vector<float> weight;     ///< [row]
    std::vector<ExpertRows> experts;
    float* g_w = nullptr;
    int64_t then = -1;             ///< the layer of the call after this one, -1: not known
};

/// Rows of n_embd floats, or the same as FP16 of each row over its largest magnitude `scale[t]`.
struct RowView {
    const float* f32 = nullptr;
    const uint16_t* f16 = nullptr;
    const float* scale = nullptr;
};

/// Keeps the calling thread on these CPUs (none given: as it is).
void run_on(const std::vector<int>& cpus);

/// Workers that run one parallel loop at a time; the caller's thread takes part.
class ThreadPool {
public:
    explicit ThreadPool(int threads, const std::vector<int>& cpus = {});
    ~ThreadPool();
    int size() const { return (int) workers_.size() + 1; }
    /// fn(i, worker) for i in [0, n), each i once; returns when all are done.
    void run(int64_t n, const std::function<void(int64_t, int)>& fn);

private:
    void drain(int worker);
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable wake_, idle_;
    const std::function<void(int64_t, int)>* fn_ = nullptr;
    int64_t n_ = 0, next_ = 0, left_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

/// The rows of token t, for t in [0, T): positions row[start[t] .. start[t + 1]), ascending.  Fixes the order a token's experts are added in.
void rows_by_token(const int32_t* token, int64_t rows, int64_t T, std::vector<int32_t>& start, std::vector<int32_t>& row);

// ---- experts_cpu.cpp
bool cpu_supported(int gu_type, int d_type);
/// w rows [r0, r0 + rows) x columns [c0, c0 + cols) of a matrix of GGUF rows, times `scale`, as FP32 (c0 and cols multiples of the block size).
void dequant_tile(int type, const uint8_t* w, size_t row_bytes, int64_t r0, int64_t rows, int64_t c0, int64_t cols, float scale, float* out);
/// Runs `experts` of the call.  Forward: adds the weighted outputs to out [T][n_embd].  Backward: adds the gradients to out, writes c.g_w.
/// The bits do not depend on the number of threads.
void cpu_run(const Pack& pack, const Call& c, const std::vector<ExpertRows>& experts, const RowView& x, const RowView& g_y, float* out,
             ThreadPool& pool);
/// T rows of `width` floats as FP16 over each row's largest magnitude, and back (added to dst).
void pack_rows(const float* src, int64_t T, int64_t width, uint16_t* dst, float* scale, ThreadPool& pool);
void add_rows(const uint16_t* src, const float* scale, int64_t T, int64_t width, float* dst, ThreadPool& pool);

}  // namespace basalt::train
