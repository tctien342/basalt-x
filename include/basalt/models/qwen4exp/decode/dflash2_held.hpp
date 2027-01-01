// include/basalt/models/qwen4exp/decode/dflash2_held.hpp - which positions of its conversation a session's drafter ring
// holds (host only).
//
// Position p lives in cell p % cap, so a cell holds the last position written to it.  The ring is right for one run of
// positions [lo, hi): a restored conversation starts with none, a rewind keeps what the rows past it did not overwrite,
// and a commit that does not join the run starts a new one.  A draft reads no position below `floor(pos)`.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::core {

struct Dflash2Held {
    int64_t lo = 0, hi = 0;
    int64_t top = 0;   ///< past the highest position written since the run began: its cells no longer hold top - cap and below

    /// The conversation continues at `pos` with nothing of it in the ring.
    void reset(int64_t pos) { lo = hi = top = std::max<int64_t>(pos, 0); }
    /// The conversation continues at `pos`: the rows from there on are no longer its own.
    void rewind(int64_t pos) {
        if (pos <= lo) reset(pos);
        else hi = std::min(hi, pos);
    }
    /// Rows pos .. pos + rows - 1 are written, the first `kept` of them the conversation's.
    void commit(int64_t pos, int64_t kept, int64_t rows, int64_t cap) {
        if (pos < lo || pos > hi) reset(pos);
        hi = pos + kept;
        wrote(pos + rows, cap);
    }
    /// Cells up to position `end` are written (a draft's own block).
    void wrote(int64_t end, int64_t cap) {
        top = std::max(top, end);
        lo = std::min(std::max(lo, top - cap), hi);
    }
    /// The lowest position a block at `pos` may read: `pos` itself when the run does not reach it.
    int64_t floor(int64_t pos) const { return pos < lo || pos > hi ? pos : lo; }
};

}  // namespace basalt::core
