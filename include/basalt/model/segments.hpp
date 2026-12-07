// include/basalt/model/segments.hpp - the rows of several sequences read in one prompt pass (a decision batch), header-only.
//
// A multi-sequence read lays the sequences' rows one after the other.  What makes a row's value depend on its own sequence
// and not on its neighbour in the run is only position and history: the position (a sequence may resume at pos > 0 from its
// own state) and, for the per-token table (PLE), the two tokens before the row.  A segment's first rows take those two from
// the sequence's own history (`prev`), never from the previous sequence's last rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::model {

struct RowSegment {
    int64_t row0 = 0;             ///< its first row in the run's rows
    int64_t n = 0;                ///< its rows
    int64_t pos = 0;              ///< the position of its first row (> 0: it resumes from its own state)
    int32_t prev[2] = {-1, -1};   ///< the two tokens before its first row, oldest first (-1: none): the n-gram hash's start
};

/// The segments tile [0, total) in order, each with rows and a position.
inline bool segments_valid(const std::vector<RowSegment>& s, int64_t total) {
    int64_t at = 0;
    for (const RowSegment& g : s) {
        if (g.row0 != at || g.n <= 0 || g.pos < 0) return false;
        at += g.n;
    }
    return !s.empty() && at == total;
}

/// The segment holding `row` (s.size() when none).
inline size_t segment_at(const std::vector<RowSegment>& s, int64_t row) {
    size_t lo = 0, hi = s.size();
    while (lo < hi) {   // the last segment whose row0 <= row
        const size_t mid = (lo + hi) / 2;
        if (s[mid].row0 <= row) lo = mid + 1; else hi = mid;
    }
    return lo > 0 && row < s[lo - 1].row0 + s[lo - 1].n ? lo - 1 : s.size();
}

/// out[row] = the position of every row.
inline void row_positions(const std::vector<RowSegment>& s, int64_t* out) {
    for (const RowSegment& g : s)
        for (int64_t t = 0; t < g.n; ++t) out[g.row0 + t] = g.pos + t;
}

/// The two tokens before `row`, oldest first, as its n-gram hash reads them: its own sequence's tokens, and the sequence's
/// history (`prev`) where the sequence has not that many yet.  `tokens` holds the run's rows' tokens.
template <class Tok>
inline void ple_prev_at(const RowSegment& g, const Tok* tokens, int64_t row, int32_t out[2]) {
    const int64_t k = row - g.row0;
    const Tok* const at = tokens + row;   // (the compiler cannot see that k < 2 never reaches below the run's first token)
    if (k >= 2) {
        out[0] = (int32_t) at[-2];
        out[1] = (int32_t) at[-1];
    } else if (k == 1) {
        out[0] = g.prev[1];
        out[1] = (int32_t) at[-1];
    } else {
        out[0] = g.prev[0];
        out[1] = g.prev[1];
    }
}

/// The sequence's history after its rows: the last two tokens it has read, oldest first.
template <class Tok>
inline void ple_prev_after(const RowSegment& g, const Tok* tokens, int32_t out[2]) {
    const int64_t e = g.row0 + g.n;
    out[0] = g.n >= 2 ? (int32_t) tokens[e - 2] : g.prev[1];
    out[1] = (int32_t) tokens[e - 1];
}

/// For each segment, the first earlier segment that must compute the same rows bit for bit - the same root (`root[i]`: any
/// identity of the state it starts from), position, history, length and tokens - or -1.  The reference of the pass's self-check
/// (`--exp seg_check=1`, Prefill::Run::Chunk::seg_check): twins that end up with different rows are a leak between sequences.
template <class Tok>
inline std::vector<int> segment_twins(const std::vector<RowSegment>& s, const Tok* tokens, const std::vector<const void*>& root) {
    std::vector<int> twin(s.size(), -1);
    for (size_t i = 1; i < s.size(); ++i)
        for (size_t j = 0; j < i && twin[i] < 0; ++j) {
            const RowSegment &a = s[i], &b = s[j];
            if (a.n != b.n || a.pos != b.pos || a.prev[0] != b.prev[0] || a.prev[1] != b.prev[1] ||
                (i < root.size() ? root[i] : nullptr) != (j < root.size() ? root[j] : nullptr))
                continue;
            bool same = true;
            for (int64_t t = 0; same && t < a.n; ++t) same = tokens[a.row0 + t] == tokens[b.row0 + t];
            if (same) twin[i] = (int) j;
        }
    return twin;
}

}  // namespace basalt::model
