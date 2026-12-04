// Bounded application write admission for shared NVMe cache writers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace basalt::core {

// The writer serializes reservations across namespaces. Each bucket counts
// bytes reserved before I/O, then refunds only the bytes not attempted.
// A caller persisting the state must durably record a reservation before I/O.
struct ConversationWriteBudget {
    struct Bucket {
        uint64_t start = 0;
        uint64_t bytes = 0;
    };

    struct Limits {
        uint64_t daily = 0;
        uint64_t burst = 0;
    };

    uint64_t observed_at = 0;
    // A trailing day intersects at most 25 hourly buckets. A minute
    // intersects at most 61 one-second buckets. Count partial buckets whole.
    std::array<Bucket, 25> hours{};
    std::array<Bucket, 61> seconds{};

    bool reserve(Limits limit, uint64_t now, uint64_t bytes) {
        if (now < observed_at || !fits(hours, now / 3600, limit.daily, bytes) ||
            !fits(seconds, now, limit.burst, bytes)) return false;
        observed_at = now;
        charge(hours, now / 3600, bytes, limit.daily != 0);
        charge(seconds, now, bytes, limit.burst != 0);
        return true;
    }

    void refund(Limits limit, uint64_t reserved_at, uint64_t bytes) {
        if (limit.daily) subtract(hours, reserved_at / 3600, bytes);
        if (limit.burst) subtract(seconds, reserved_at, bytes);
    }

    // Charge to the latest possible write time. A long job cannot free its
    // trailing-minute allowance just because its reservation is older.
    void settle(Limits limit, uint64_t reserved_at, uint64_t now, uint64_t reserved, uint64_t attempted) {
        refund(limit, reserved_at, reserved);
        if (now < observed_at) now = observed_at;
        observed_at = now;
        charge(hours, now / 3600, attempted, limit.daily != 0);
        charge(seconds, now, attempted, limit.burst != 0);
    }

private:
    template<size_t N>
    static bool fits(const std::array<Bucket, N>& items, uint64_t slot, uint64_t limit, uint64_t bytes) {
        if (!limit) return true;
        if (bytes > limit) return false;
        uint64_t remaining = limit - bytes;
        for (const auto& item : items) {
            if (item.start > slot || slot - item.start >= N) continue;
            if (item.bytes > remaining) return false;
            remaining -= item.bytes;
        }
        return true;
    }

    template<size_t N>
    static void charge(std::array<Bucket, N>& items, uint64_t slot, uint64_t bytes, bool enabled) {
        if (!enabled) return;
        auto& item = items[slot % N];
        if (item.start != slot) item = {slot, 0};
        item.bytes += bytes;
    }

    template<size_t N>
    static void subtract(std::array<Bucket, N>& items, uint64_t slot, uint64_t bytes) {
        auto& item = items[slot % N];
        if (item.start == slot && bytes <= item.bytes) item.bytes -= bytes;
    }
};

}  // namespace basalt::core
