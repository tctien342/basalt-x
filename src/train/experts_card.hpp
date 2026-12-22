// src/train/experts_card.hpp - the experts on one card.
#pragma once

#include "experts.hpp"

#include <memory>

namespace basalt::train {

struct CardStats {
    double run_s = 0, stream_s = 0;
    int64_t rows = 0, bytes = 0;
};

/// What moves between cards and the CPU: FP16 rows over their largest magnitude, in pinned memory.
struct HostRows {
    uint16_t* v = nullptr;
    float* scale = nullptr;
};
HostRows host_rows_alloc(int64_t rows, int64_t width);
void host_rows_free(HostRows& h);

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

    /// The call's x or g_y from this card's memory; `out` (optional) receives the rows for the other parts.
    void input(Input which, const float* src, int64_t T, const HostRows* out);
    /// The same from another part's rows.
    void input(Input which, const HostRows& in, int64_t T);
    /// Computes `experts` of the call and adds them to the card's sum of the call, which `input(X)` zeroed.
    void run(const Call& c, const std::vector<ExpertRows>& experts);
    /// The sum: to rows for the card that owns the result, or - there - with the others' rows added, to device memory.
    void result(int64_t T, const HostRows& out);
    void result(int64_t T, const std::vector<HostRows>& others, float* dst);

    const CardStats& stats() const { return stats_; }

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    int device_;
    CardStats stats_;
};

}  // namespace basalt::train
