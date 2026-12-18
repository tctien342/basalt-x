// src/models/mistral5/kv_budget.hpp - the model-wide KV budget of the slots (pure arithmetic, no GPU): the bytes of backed
// cells all sessions may hold together, and what each one holds now. The sessions' elastic caches take their pages from a
// floor of that size held at load (core::KvReservoir), so growth inside the budget never asks the card for memory; this
// object is the admission: a session's kv_back is Refused, with nothing changed, when its growth would pass the budget.
//
// One thread asks (the engine thread, between windows), so there is no lock.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class KvBudget {
public:
    /// `bytes` the slots may back together (0: no budget, every ask fits); `slots` sessions.
    void open(uint64_t bytes, int slots) {
        budget_ = bytes;
        held_.assign((size_t) std::max(slots, 1), 0);
    }
    bool limited() const { return budget_ > 0; }
    uint64_t budget() const { return budget_; }
    int slots() const { return (int) held_.size(); }
    uint64_t used() const {
        uint64_t n = 0;
        for (uint64_t h : held_) n += h;
        return n;
    }
    /// What the budget has left (the whole of it for a start without one).
    uint64_t free() const { return limited() ? (budget_ > used() ? budget_ - used() : 0) : UINT64_MAX; }
    uint64_t held(int slot) const { return held_[(size_t) slot]; }
    /// Whether slot `slot` can hold `total` bytes (its own now counted out).
    bool fits(int slot, uint64_t total) const {
        if (!limited()) return true;
        const uint64_t others = used() - held_[(size_t) slot];
        return total <= budget_ && others <= budget_ - total;
    }
    /// Slot `slot` now backs `total` bytes.
    void set(int slot, uint64_t total) { held_[(size_t) slot] = total; }
    /// The bytes slot `slot` may still add: what is free beside what it holds.
    uint64_t room(int slot) const { return limited() ? budget_ - used() + held_[(size_t) slot] : UINT64_MAX; }

private:
    uint64_t budget_ = 0;
    std::vector<uint64_t> held_;
};

/// The positions a session backs for `positions` wanted: a power of two from `base` (an attention row reads every key below
/// the bound the next power of two gives, Session::keys_of), at most `context`; 0 for none (a pooled slot that left).
inline int64_t backed_target(int64_t positions, int64_t base, int64_t context) {
    if (positions <= 0) return 0;
    int64_t t = base;
    while (t < positions && t < context) t <<= 1;
    return std::min(t, context);
}

/// The most positions one session can back inside `bytes` when each position costs `per_position` bytes and its backing steps
/// are the powers of two from `base`: the largest step that fits, at most `context` (0: not even the first).
inline int64_t pool_ceiling(uint64_t bytes, uint64_t per_position, int64_t base, int64_t context) {
    int64_t best = 0;
    for (int64_t t = base;; t <<= 1) {
        const int64_t step = std::min(t, context);
        if ((uint64_t) step * per_position > bytes) break;
        best = step;
        if (step >= context) break;
    }
    return best;
}

}  // namespace basalt::models::mistral5
