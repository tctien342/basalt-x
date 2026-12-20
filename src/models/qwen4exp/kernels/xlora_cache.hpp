// src/models/qwen4exp/kernels/xlora_cache.hpp - the host-side state of one VRAM slice cache of the routed-expert LoRA (lora.cu): which slice sits in
// which slot, and the promotion / eviction decision from the hit counts of a window span.  Pure host logic (no CUDA), unit-tested by
// tests/models/qwen4exp/xlora_cache_test.cpp.
//
// A slice index is layer * n_expert + e.  `plan(counts, max_n)`: counts[i] = flagged entries the tiers computed on slice i since the last plan.
// Cached slices with counts refresh their last-hit stamp (hits); uncached ones with counts are misses; the hottest `max_n` uncached slices
// (by count, then index) are promoted into a free slot, else into the least recently hit slot that was NOT hit in this span (ties: lower slot);
// when every slot was hit in this span nothing is evicted.  The state is updated as the moves are returned.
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
    void reset(int n_slices, int n_slots) {
        slot_of_.assign((size_t) std::max(n_slices, 0), -1);
        owner_.assign((size_t) std::max(n_slots, 0), -1);
        last_.assign(owner_.size(), 0);
    }
    int n_slots() const { return (int) owner_.size(); }
    int slot_of(int slice) const { return slice >= 0 && (size_t) slice < slot_of_.size() ? slot_of_[(size_t) slice] : -1; }
    int owner(int slot) const { return owner_[(size_t) slot]; }
    int used() const {
        int n = 0;
        for (int o : owner_) n += o >= 0;
        return n;
    }
    std::vector<XlMove> plan(const uint32_t* counts, int max_n) {
        ++epoch_;
        std::vector<int> cand;
        for (size_t i = 0; i < slot_of_.size(); ++i) {
            if (counts[i] == 0) continue;
            if (slot_of_[i] >= 0) {
                last_[(size_t) slot_of_[i]] = epoch_;
                hits += counts[i];
            } else {
                misses += counts[i];
                cand.push_back((int) i);
            }
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        std::vector<XlMove> moves;
        for (const int s : cand) {
            if ((int) moves.size() >= max_n) break;
            int slot = -1;
            for (size_t k = 0; k < owner_.size(); ++k) {
                if (owner_[k] < 0) { slot = (int) k; break; }
                if (last_[k] < epoch_ && (slot < 0 || last_[k] < last_[(size_t) slot])) slot = (int) k;
            }
            if (slot < 0) break;   // every slot was hit in this span
            XlMove m;
            m.slice = s;
            m.slot = slot;
            m.evict = owner_[(size_t) slot];
            if (m.evict >= 0) { slot_of_[(size_t) m.evict] = -1; ++evictions; }
            owner_[(size_t) slot] = s;
            slot_of_[(size_t) s] = slot;
            last_[(size_t) slot] = epoch_;
            ++promotions;
            moves.push_back(m);
        }
        return moves;
    }
    uint64_t hits = 0, misses = 0, promotions = 0, evictions = 0;

private:
    std::vector<int32_t> slot_of_, owner_;
    std::vector<uint32_t> last_;
    uint32_t epoch_ = 0;
};

}  // namespace basalt::kernels
