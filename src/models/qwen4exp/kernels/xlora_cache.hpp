// src/models/qwen4exp/kernels/xlora_cache.hpp - the host-side state of one VRAM slice cache of the routed-expert LoRA (lora.cu): which slice sits in
// which slot, and the promotion / eviction decision from the hit counts of the rounds.  Pure host logic (no CUDA), unit-tested by
// tests/models/qwen4exp/xlora_cache_test.cpp.
//
// A slice index is layer * n_expert + e.  Every slice has a heat: heat = heat / 2 + (flagged entries since the last plan), so it follows the
// recent rounds and fades when a slice is no longer hit.  The heat outlives an unload (`unload`), so a reload starts warm.
// `plan(counts, max_replace)`: counts[i] = flagged entries the tiers computed on slice i since the last plan.  Cached slices with counts are
// hits, uncached ones misses.  The uncached slices with heat, hottest first (ties: lower index), go into the free slots (as many as there are:
// a cold cache fills in one round), then replace the coldest cached slices (at most `max_replace` per plan), but only while the candidate is
// hotter than the victim by a margin (a quarter of the victim's heat, at least 2), so two slices of equal heat never swap.  The state is
// updated as the moves are returned.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::kernels {

struct XlMove {
    int slice = -1;   // the slice to bring into `slot`
    int slot = -1;
    int evict = -1;   // the slice that held the slot, -1 when it was free
};

class XlCache {
public:
    /// A cache of n_slices slices and n_slots empty slots; the heat is kept when the slice count is the same as before.
    void reset(int n_slices, int n_slots) {
        slot_of_.assign((size_t) std::max(n_slices, 0), -1);
        owner_.assign((size_t) std::max(n_slots, 0), -1);
        if (heat_.size() != slot_of_.size()) heat_.assign(slot_of_.size(), 0u);
    }
    /// Every slot gone (the adapter unloaded), the heat kept.
    void unload() {
        std::fill(slot_of_.begin(), slot_of_.end(), -1);
        owner_.clear();
    }
    /// More slots (the pool grew): the new ones are free.
    void grow(int n_slots) {
        if (n_slots > (int) owner_.size()) owner_.resize((size_t) n_slots, -1);
    }
    /// Fewer slots (the pool shrank): the slices of the slots above are dropped and returned (their table entries go back to the host).
    std::vector<int> shrink(int n_slots) {
        std::vector<int> dropped;
        for (size_t k = (size_t) std::max(n_slots, 0); k < owner_.size(); ++k)
            if (owner_[k] >= 0) {
                slot_of_[(size_t) owner_[k]] = -1;
                dropped.push_back(owner_[k]);
                ++evictions;
            }
        if (n_slots < (int) owner_.size()) owner_.resize((size_t) std::max(n_slots, 0));
        return dropped;
    }
    int n_slots() const { return (int) owner_.size(); }
    int slot_of(int slice) const { return slice >= 0 && (size_t) slice < slot_of_.size() ? slot_of_[(size_t) slice] : -1; }
    int owner(int slot) const { return owner_[(size_t) slot]; }
    uint32_t heat(int slice) const { return heat_[(size_t) slice]; }
    int used() const {
        int n = 0;
        for (int o : owner_) n += o >= 0;
        return n;
    }
    /// Whether a plan without any counts would still move something: a free slot and an uncached slice with heat (a reload's preload).
    bool wants_fill() const {
        if (used() == n_slots()) return false;
        for (size_t i = 0; i < slot_of_.size(); ++i)
            if (slot_of_[i] < 0 && heat_[i] != 0) return true;
        return false;
    }
    std::vector<XlMove> plan(const uint32_t* counts, int max_replace) {
        std::vector<int> cand;
        for (size_t i = 0; i < slot_of_.size(); ++i) {
            const uint32_t c = counts[i];
            heat_[i] = (heat_[i] >> 1) + c;
            if (slot_of_[i] >= 0) hits += c;
            else {
                misses += c;
                if (heat_[i] != 0) cand.push_back((int) i);
            }
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return heat_[(size_t) a] > heat_[(size_t) b]; });
        std::vector<int> free_slots, victims;   // victims: the cached slots, coldest first
        for (size_t k = 0; k < owner_.size(); ++k) (owner_[k] < 0 ? free_slots : victims).push_back((int) k);
        std::stable_sort(victims.begin(), victims.end(), [&](int a, int b) { return heat_[(size_t) owner_[(size_t) a]] < heat_[(size_t) owner_[(size_t) b]]; });
        std::vector<XlMove> moves;
        size_t fi = 0, vi = 0;
        int replaced = 0;
        for (const int s : cand) {
            XlMove m;
            m.slice = s;
            if (fi < free_slots.size()) m.slot = free_slots[fi++];
            else {
                if (replaced >= max_replace || vi >= victims.size()) break;
                const uint32_t hv = heat_[(size_t) owner_[(size_t) victims[vi]]];
                if (heat_[(size_t) s] < hv + std::max<uint32_t>(hv / 4, 2)) break;   // (the candidates only get colder, the victims hotter)
                m.slot = victims[vi++];
                m.evict = owner_[(size_t) m.slot];
                slot_of_[(size_t) m.evict] = -1;
                ++evictions;
                ++replaced;
            }
            owner_[(size_t) m.slot] = s;
            slot_of_[(size_t) s] = m.slot;
            ++promotions;
            moves.push_back(m);
        }
        return moves;
    }
    uint64_t hits = 0, misses = 0, promotions = 0, evictions = 0;

private:
    std::vector<int32_t> slot_of_, owner_;
    std::vector<uint32_t> heat_;
};

// ---- the pool's size (lora.cu): a loaded adapter has a minimum pool, grows toward --xlora-cache-mib from the arena's free granules and gives
// granules back down to the minimum when a load needs room.  Granule counts (gran bytes each); the slots are the first floor(bytes / sb) of the range.
constexpr uint64_t kXlMinPoolBytes = 16ull << 20;   // a loaded expert adapter's smallest slice pool
inline int xl_sz_slots(uint64_t pool_bytes, uint64_t sb, int max_slots) {
    return sb == 0 ? 0 : (int) std::min<uint64_t>(pool_bytes / sb, (uint64_t) std::max(max_slots, 0));
}
inline uint64_t xl_sz_min_granules(uint64_t max_granules, uint64_t gran) {
    return std::min(max_granules, (kXlMinPoolBytes + gran - 1) / gran);
}
/// Granules to add: up to the maximum, from the free ones above `keep_g` (left for adapter window graphs).
inline uint64_t xl_sz_grow(uint64_t have_g, uint64_t max_g, uint64_t free_g, uint64_t keep_g) {
    return have_g >= max_g || free_g <= keep_g ? 0 : std::min(max_g - have_g, free_g - keep_g);
}
/// Granules to give back toward `need_g`: down to the minimum.
inline uint64_t xl_sz_shrink(uint64_t have_g, uint64_t min_g, uint64_t need_g) {
    return have_g <= min_g ? 0 : std::min(have_g - min_g, need_g);
}

}  // namespace basalt::kernels
