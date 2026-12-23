// include/basalt/core/shared_experts.hpp - the table behind an expert copy that another process may read: which file's
// experts lie there, where, and what their bytes add up to.
//
// The engine (core/expert_source_share.cpp) writes it, the trainer (src/train/experts_ram.cpp) reads it. It fills the last
// `tail_bytes` of the shared memory; the copy starts at 0.
#pragma once

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>

namespace basalt::core {

struct SharedExperts {
    static constexpr uint64_t kMagic = 0x3130545850585342ull;   ///< "BSXPXT01": another layout gets another number
    struct Place {
        uint64_t offset, bytes, sum;
    };
    uint64_t magic;
    int64_t n_layers, n_expert;
    uint64_t copy_bytes;                         ///< the places lie in [0, copy_bytes)
    uint64_t file_dev, file_ino, file_bytes;     ///< the pack they were read from
    int64_t file_mtime_ns;
    /// 0: the engine still adds up. Odd: every place holds its expert. The engine makes it even before it gives the pages back, and the next odd number
    /// once they are filled again. A reader takes what it read for good only when the number is the same odd one after it.
    std::atomic<uint64_t> epoch;

    Place* places() { return reinterpret_cast<Place*>(this + 1); }   ///< [layer * n_expert + expert]
    const Place* places() const { return reinterpret_cast<const Place*>(this + 1); }
    static uint64_t tail_bytes(int64_t experts) {
        constexpr uint64_t kPage = 4096;
        return (sizeof(SharedExperts) + (uint64_t) experts * sizeof(Place) + kPage - 1) / kPage * kPage;
    }
};
static_assert(sizeof(SharedExperts) == 72 && std::atomic<uint64_t>::is_always_lock_free);

/// The checksum of an expert's bytes, never 0. Not against an attacker: a changed word always changes it.
inline uint64_t expert_sum(const uint8_t* p, uint64_t n) {
    constexpr uint64_t kOdd = 0x9E3779B97F4A7C15ull;
    uint64_t h[4] = {n, 1, 2, 3};
    const auto mix = [](uint64_t at, uint64_t word) { return std::rotl((at ^ word) * kOdd, 29); };
    for (; n >= 32; p += 32, n -= 32) {
        uint64_t w[4];
        std::memcpy(w, p, 32);
        for (int i = 0; i < 4; ++i) h[i] = mix(h[i], w[i]);
    }
    for (; n > 0; ++p, --n) h[0] = mix(h[0], *p);
    uint64_t sum = h[0];
    for (int i = 1; i < 4; ++i) sum = mix(sum, h[i]);
    return sum != 0 ? sum : 1;
}

}  // namespace basalt::core
