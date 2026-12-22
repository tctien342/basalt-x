// src/models/qwen4exp/serve/lora_borrow.hpp - the LoRA arena borrowing the expert cache's tail: the budget and the give-back rule.  Host only
// (tested by qwen4exp_lora_pool_test); lora_borrow.cpp moves the memory.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The budget.  `card[i]` / `peer[i]`: expert i's slot in the card's cache / in the peer's (< 0: not held); `keep`: the card's slots that stay.
/// Every expert in a slot from `keep` on leaves the card and must stay on a GPU: the peer holds it already, or takes the slot of a peer copy of an
/// expert the card keeps (Engine::peer_take gives those up first).  Either way one expert fewer is held twice, so per `pool` (consecutive entries
/// whose peer slots are interchangeable: a layer, or all of them) no more may leave than are held twice.  Returns the experts still held twice
/// afterwards, or -1 when some pool would lose one.
inline int64_t copies_left(const std::vector<int32_t>& card, const std::vector<int32_t>& peer, int64_t keep, size_t pool) {
    int64_t left = 0;
    for (size_t at = 0; at < card.size(); at += pool) {
        int64_t twice = 0, leaving = 0;
        for (size_t i = at; i < std::min(at + pool, card.size()); ++i) {
            if (card[i] < 0) continue;
            if (peer[i] >= 0) ++twice;
            if (card[i] >= keep) ++leaving;
        }
        if (leaving > twice) return -1;
        left += twice - leaving;
    }
    return left;
}

/// The cache bytes the KV may still take: `lent` is what the lent slots map when they wake, `room` the free VRAM above what the start left
/// (signed: a regrow takes positive room back into the cache, and what something else took since comes out of the cache at a wake), `margin` for
/// what is taken later.
inline int64_t wake_reserve(int64_t lent, int64_t room, int64_t margin) { return std::max<int64_t>(0, lent + margin - room); }

/// Whether the arena needs its borrowed part: what stays without the idle adapters (`idle` bytes) and, with no slot running an adapter, without
/// the window graphs, does not fit what it had of its own.
inline bool borrow_needed(uint64_t borrowed, uint64_t free, uint64_t idle, uint64_t graphs, bool busy) {
    return free + idle + (busy ? 0 : graphs) < borrowed;
}

/// Borrowed memory goes back once nothing needed it for kHoldS seconds.
struct BorrowHold {
    static constexpr double kHoldS = 30.0;
    double needed_at = 0;
    bool due(bool needed, double now) {
        if (needed) needed_at = now;
        return now - needed_at >= kHoldS;
    }
};

}  // namespace basalt::models::qwen4exp::serve
