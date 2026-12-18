// src/models/mistral5/kvtier_sim.hpp - the host KV tier's hit-cache policy as plain C++ (no GPU): the exact algorithm of
// kernels/kvtier.cu (kvt_commit, kvt_select, kvt_truncate), over positions only (no row bytes). It is the reference the unit
// tests replay real selections through, and the GPU test compares the kernels' index lists and cache tags against it bit for bit.
#pragma once

#include "basalt/models/mistral5/kvtier_kernels.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

struct SimStats {
    uint64_t calls = 0, entries = 0, sink_hits = 0, ring_hits = 0, lru_hits = 0, miss_entries = 0, fetched = 0, errors = 0;
    uint64_t hits() const { return sink_hits + ring_hits + lru_hits; }
    double hit_rate() const { return entries ? (double) hits() / (double) entries : 0.0; }
    SimStats& operator+=(const SimStats& o) {
        calls += o.calls, entries += o.entries, sink_hits += o.sink_hits, ring_hits += o.ring_hits, lru_hits += o.lru_hits;
        miss_entries += o.miss_entries, fetched += o.fetched, errors += o.errors;
        return *this;
    }
};

/// One (slot, layer)'s hit cache.
class HitCacheSim {
public:
    HitCacheSim(const TierShape& s, int64_t map_positions)
        : s_(s), tag_((size_t) s.rows(), -1), stamp_((size_t) s.lru, 0), map_((size_t) map_positions, 0), clock_(0) {}

    const TierShape& shape() const { return s_; }
    int32_t tag(int row) const { return tag_[(size_t) row]; }
    uint32_t stamp(int lru_row) const { return stamp_[(size_t) lru_row]; }
    int32_t map(int64_t p) const { return map_[(size_t) p]; }
    uint32_t clock() const { return clock_; }
    const std::vector<int32_t>& tags() const { return tag_; }
    const std::vector<uint32_t>& stamps() const { return stamp_; }

    void reset() {
        std::fill(tag_.begin(), tag_.end(), -1);
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        clock_ = 0;
    }

    int ring_row(int64_t p) const { return s_.sinks + (int) ((p - s_.sinks) % s_.ring); }

    /// kvt_commit's card side: rows of consecutive ascending positions into the sinks / ring (the last of rows that share a
    /// ring row wins); an LRU copy of a rewritten position is dropped.
    void commit(const int32_t* pos, int rows) {
        const int lru0 = s_.sinks + s_.ring;
        for (int r = 0; r < rows; ++r) {
            const int32_t p = pos[r];
            if (p < 0) continue;
            const bool superseded = p >= s_.sinks && r + s_.ring < rows;
            if (!superseded) tag_[(size_t) (p < s_.sinks ? p : ring_row(p))] = p;
            if (p < (int64_t) map_.size()) {
                const int32_t m = map_[(size_t) p];
                if (m >= lru0 && m < s_.rows() && tag_[(size_t) m] == p) {
                    tag_[(size_t) m] = -1;
                    stamp_[(size_t) (m - lru0)] = 0;
                }
            }
        }
    }

    /// kvt_select: out_idx[r * top_k + i] for the call's rows; the same classification, claims, owner order, victims (the n
    /// least recently used rows by (stamp, row), assigned in row order) and refresh as the kernel.
    void select(const int32_t* pos, const int32_t* sel, int rows, std::vector<int32_t>& out_idx, SimStats* stats = nullptr) {
        const int K = s_.top_k, N = rows * K, lru0 = s_.sinks + s_.ring, total = s_.rows();
        const uint32_t now = clock_ + 1u;
        out_idx.assign((size_t) N, 0);
        SimStats st;
        const auto entry_pos = [&](int e) -> int32_t {
            const int r = e / K, i = e - r * K;
            const int64_t n = (int64_t) pos[r] + 1, nk = n > K ? K : n;
            if (i >= nk) return -1;
            return n > K ? sel[e] : i;
        };
        // 1. classify
        std::vector<int32_t> claim_min;   // map markers: the smallest claiming entry per position, applied after the loop (min is order free)
        for (int e = 0; e < N; ++e) {
            const int32_t p = entry_pos(e);
            if (p < 0) continue;
            int row = -1;
            if (p < s_.sinks) {
                if (tag_[(size_t) p] == p) row = p, ++st.sink_hits;
            } else {
                const int rr = ring_row(p);
                if (tag_[(size_t) rr] == p) row = rr, ++st.ring_hits;
            }
            if (row < 0) {
                if (p >= (int64_t) map_.size()) {
                    ++st.errors;
                    continue;
                }
                const int32_t m = map_[(size_t) p];
                if (m >= lru0 && m < total && tag_[(size_t) m] == p) {
                    row = m;
                    ++st.lru_hits;
                    stamp_[(size_t) (m - lru0)] = now;
                }
            }
            if (row >= 0) {
                out_idx[(size_t) e] = row;
            } else {
                out_idx[(size_t) e] = -1;
                ++st.miss_entries;
                if (map_[(size_t) p] > INT_MIN + e) map_[(size_t) p] = INT_MIN + e;   // atomicMin
            }
        }
        // 2. owners in entry order
        std::vector<int32_t> owners;
        for (int e = 0; e < N; ++e)
            if (out_idx[(size_t) e] == -1 && map_[(size_t) entry_pos(e)] == INT_MIN + e) owners.push_back(e);
        const int n_u = (int) owners.size();
        if (n_u > 0) {
            // 3. victims: the n_u smallest (stamp, row) of the rows this call did not use, listed by row
            std::vector<int32_t> cand;
            for (int j = 0; j < s_.lru; ++j)
                if (stamp_[(size_t) j] != now) cand.push_back(j);
            std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
                return stamp_[(size_t) a] != stamp_[(size_t) b] ? stamp_[(size_t) a] < stamp_[(size_t) b] : a < b;
            });
            if ((int) cand.size() > n_u) cand.resize((size_t) n_u);
            std::sort(cand.begin(), cand.end());
            // 4. owner i takes victim i
            for (int i = 0; i < n_u && i < (int) cand.size(); ++i) {
                const int32_t p = entry_pos(owners[(size_t) i]);
                const int row = lru0 + cand[(size_t) i];
                tag_[(size_t) row] = p;
                stamp_[(size_t) (row - lru0)] = now;
                map_[(size_t) p] = row;
            }
            // 5. every miss entry takes its position's row
            for (int e = 0; e < N; ++e)
                if (out_idx[(size_t) e] == -1) out_idx[(size_t) e] = map_[(size_t) entry_pos(e)];
        }
        clock_ = now;
        st.calls = 1;
        st.entries = st.sink_hits + st.ring_hits + st.lru_hits + st.miss_entries;
        st.fetched = (uint64_t) n_u;
        if (stats) *stats += st;
    }

    void truncate(int32_t from_pos) {
        const int lru0 = s_.sinks + s_.ring;
        for (int j = 0; j < s_.rows(); ++j)
            if (tag_[(size_t) j] >= from_pos) {
                tag_[(size_t) j] = -1;
                if (j >= lru0) stamp_[(size_t) (j - lru0)] = 0;
            }
    }

    /// kvt_refill: the sinks and the ring's window of a context of `positions`.
    void refill(int64_t positions) {
        const int n_sink = (int) std::min<int64_t>(positions, s_.sinks);
        for (int p = 0; p < n_sink; ++p) tag_[(size_t) p] = p;
        const int64_t from = positions > s_.sinks + s_.ring ? positions - s_.ring : s_.sinks;
        for (int64_t p = from; p < positions; ++p) tag_[(size_t) ring_row(p)] = (int32_t) p;
    }

private:
    TierShape s_;
    std::vector<int32_t> tag_;
    std::vector<uint32_t> stamp_;
    std::vector<int32_t> map_;
    uint32_t clock_;
};

}  // namespace basalt::models::mistral5
