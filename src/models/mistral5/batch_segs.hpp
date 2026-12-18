// src/models/mistral5/batch_segs.hpp - a batch window's segments as the forward launches them (pure: CPU-tested by state_test.cpp).
//
// A batch window (model::BatchWindow) is one session's window after another; every launch whose result a row alone decides runs
// once over all the rows, and the launches that read or write one session's state (its attention cache, its DeltaProduct
// state) run once a segment with the pointers moved to the segment's first row.
#pragma once

#include "basalt/model/batch_window.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// The keys an attention row of position `last` reads at most: a power of two from 1,024 above it, within `context`
/// (Session::keys_of). A row's result does not depend on the bound, only the grid does.
inline int64_t keys_bound(int64_t last, int64_t context) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, context);
}

/// One segment of a batch window: its rows (row0 ..), the rows of it that take the head (its last `head`), and the keys its
/// attention bounds at (the last position of its window).
struct SegPlan {
    int row0 = 0, rows = 0, head = 0;
    int64_t keys = 0;
};

/// The segments of `w` (head[i] rows of segment i take the head) bounded for `context`.
inline std::vector<SegPlan> plan_segs(const model::BatchWindow& w, const int* head, int64_t context) {
    std::vector<SegPlan> out;
    for (size_t i = 0; i < w.segs.size(); ++i) {
        const model::BatchWindow::Seg& s = w.segs[i];
        out.push_back({s.row0, s.rows, head[i], keys_bound(s.pos0 + s.rows - 1, context)});
    }
    return out;
}

/// The rows from the first one that takes the head to the end (the head runs over them once for every segment: the products
/// are row-invariant, so a row's logits are the same whatever else is in the call); 0 when no segment takes it.
inline int head_rows(const std::vector<SegPlan>& segs, int rows) {
    int first = rows;
    for (const SegPlan& s : segs)
        if (s.head > 0) first = std::min(first, s.row0 + s.rows - s.head);
    return rows - first;
}

}  // namespace basalt::models::mistral5
