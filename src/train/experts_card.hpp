// src/train/experts_card.hpp - the experts on one card.
#pragma once

#include "experts.hpp"

#include <memory>

namespace basalt::train {

struct CardStats {
    double run_s = 0, stream_s = 0;
    int64_t rows = 0, bytes = 0;
};

/// What moves between cards and the CPU: FP16 rows over their largest magnitude, in pinned memory.  One part writes them in order and says
/// how far it is, others read behind it, so a card's upload overlaps the other card's download.
class HostRows {
public:
    HostRows(int64_t rows, int64_t width);
    ~HostRows();
    HostRows(const HostRows&) = delete;
    HostRows& operator=(const HostRows&) = delete;

    uint16_t* v = nullptr;
    float* scale = nullptr;

    void restart();                 ///< before a call: nothing is written
    void written(int64_t rows);     ///< rows [0, rows) are
    void fail();                    ///< the writer gave up: every wait throws
    void wait(int64_t rows);

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int64_t rows_ = 0;
    bool failed_ = false;
};

/// One card: the resident experts' blobs, room to stream others, and the buffers of a call.  Every function selects its device, so any
/// thread may call it, one at a time.  Failures throw std::runtime_error.
class Card {
public:
    enum Input { X = 0, G = 1 };
    /// `resident`: layer * n_expert + expert of every expert to load.
    Card(int device, const Pack& pack, const std::vector<int32_t>& resident, int64_t max_tokens, int64_t max_k);
    ~Card();
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;

    int device() const { return device_; }
    bool resident(int64_t layer, int64_t expert) const;
    /// Experts of one layer a card takes ahead of the layer's call: about what comes in while the dense part before it computes.
    static constexpr int64_t kAhead = 96;
    /// After a call and `arrive(-1)`: starts to stream `experts` of `layer` (at most kAhead) for the call that comes next.
    void ahead(int64_t layer, const std::vector<int32_t>& experts);
    /// Before a call on `layer`: with these experts on their way they are resident for it, whether they have come or not - so the call's path
    /// does not depend on the time - and those without rows (`start` as in rows_by_token) are left out.  Else ends that streaming.
    void arrive(int64_t layer, const std::vector<int32_t>& start);
    /// Bytes a second its resident experts came in at, by the path streamed experts take; 0 when they were too few to tell.
    double load_rate() const { return load_rate_; }

    /// The call's x or g_y from this card's memory; `out` (optional) receives the rows for the other parts, while the card goes on.
    void input(Input which, const float* src, int64_t T, HostRows* out);
    /// The same from another part's rows.
    void input(Input which, HostRows& in, int64_t T);
    /// Computes `experts` of the call and adds them to the card's sum of the call, which `input(X)` zeroed.  `inputs` makes the `input`
    /// calls: it runs when the first streamed experts are on their way.
    void run(const Call& c, const std::vector<ExpertRows>& experts, const std::function<void()>& inputs);
    /// The sum: to rows for the card that owns the result, or - there - with the others' rows added, to device memory.
    void result(int64_t T, HostRows& out);
    void result(int64_t T, const std::vector<HostRows*>& others, float* dst);

    const CardStats& stats() const { return stats_; }

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    int device_;
    double load_rate_ = 0;
    CardStats stats_;
};

}  // namespace basalt::train
