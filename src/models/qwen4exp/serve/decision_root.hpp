// src/models/qwen4exp/serve/decision_root.hpp - the pure parts of the slotless decision pass's stored roots (host only).
//
// A decision's prompt begins with the system prompt every decision of its arm shares (its `mark`).  The engine keeps that
// prefix's state once, in host memory, as a root: the running state `slot_running_state` lists (a head, then each stage's
// regions in a fixed order) and the K/V cells of the QSA layers.  A decision resumes from it on a temporary pocket: its GDN rows are
// read from the root's bytes layer by layer, its KV and indexer state restored into the pocket.  This file knows only where
// each piece sits in those bytes and when a prompt may take a root.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// What one stage of a slot's running state holds (conversation_session_sizes): the GDN rows (all of the stage's), the PLE history
/// (the stage that runs layer 1 only: `ple` is 0 elsewhere) and, per QSA layer of the stage, the indexer's tail, dead key and block
/// positions.
struct RootStageSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
    int64_t qsa_layers = 0;
    size_t bytes() const { return gdn + ple + (size_t) qsa_layers * (tail + dead + block_pos); }
};

/// Where each stage's regions start in the running-state bytes, and where each piece of a stage sits relative to it.
struct RootLayout {
    std::vector<size_t> stage_at;   ///< per stage: the offset of its first region (after the head)
    size_t total = 0;               ///< head + every stage
    size_t gdn_at(size_t stage) const { return stage_at[stage]; }
    size_t ple_at(size_t stage, const std::vector<RootStageSizes>& z) const { return stage_at[stage] + z[stage].gdn; }
    /// Layer j of the stage: its tail, dead key and block positions follow each other, layer after layer.
    size_t tail_at(size_t stage, int64_t j, const std::vector<RootStageSizes>& z) const {
        return stage_at[stage] + z[stage].gdn + z[stage].ple + (size_t) j * layer_bytes(z[stage]);
    }
    size_t dead_at(size_t stage, int64_t j, const std::vector<RootStageSizes>& z) const { return tail_at(stage, j, z) + z[stage].tail; }
    size_t pos_at(size_t stage, int64_t j, const std::vector<RootStageSizes>& z) const { return dead_at(stage, j, z) + z[stage].dead; }
    static size_t layer_bytes(const RootStageSizes& s) { return s.tail + s.dead + s.block_pos; }
};

inline RootLayout root_layout(size_t head_bytes, const std::vector<RootStageSizes>& stages) {
    RootLayout l;
    size_t at = head_bytes;
    for (const RootStageSizes& s : stages) {
        l.stage_at.push_back(at);
        at += s.bytes();
    }
    l.total = at;
    return l;
}

/// Where `running_copy_out(rs, host)` stops writing: it puts the head's size of bytes in front of the regions itself, so `host` is the START
/// of the whole state's buffer.  A buffer of `layout.total` bytes holds the copy exactly when `host` is its start (offset 0); passing the
/// regions' start (offset `head`) writes `head` bytes past its end (the first root capture did, and the copy-out failed with `invalid argument`).
inline size_t copy_out_end(size_t host_offset, size_t head_bytes, const std::vector<RootStageSizes>& stages) {
    size_t end = host_offset + head_bytes;
    for (const RootStageSizes& s : stages) end += s.bytes();
    return end;
}

/// The root of a prompt of `n` tokens whose shared prefix is `mark` tokens: the stored ids `root` must be that prefix exactly, and
/// the prompt must have at least the last token left after it (a decision reads that token too).
inline bool root_fits(const std::vector<int32_t>& root, const int32_t* ids, int64_t n, int64_t mark) {
    if (mark < 2 || (int64_t) root.size() != mark || mark >= n) return false;
    for (int64_t i = 0; i < mark; ++i)
        if (root[(size_t) i] != ids[i]) return false;
    return true;
}

/// Whether a decision of `n` tokens after a root of `root_len` fits a pocket of `cap` cells (it appends n - root_len rows).
inline bool pocket_fits(int64_t root_len, int64_t n, int64_t cap) { return n > root_len && n <= cap; }

}  // namespace basalt::models::qwen4exp::serve
