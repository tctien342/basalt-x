#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::core {

// Exclusive free list from basalt-x's SharedKvPages, without reservations, pins or COW.
// Single scheduler owner. A CPU lease accounts for pages; it does not publish them to CUDA.
class SharedKvPages {
public:
    static constexpr uint32_t cells_per_page = 4;
    static constexpr uint32_t pool_cells = 1u << 20;
    static constexpr uint32_t pages_for(uint32_t cells) {
        return cells / cells_per_page + (cells % cells_per_page != 0);
    }

    explicit SharedKvPages(int32_t pages) : capacity_(pages > 0 ? pages : 0) {
        free_.reserve(capacity_);
        for (int32_t i = capacity_; i > 0; --i) free_.push_back(i - 1);
    }
    SharedKvPages(const SharedKvPages&) = delete;
    SharedKvPages& operator=(const SharedKvPages&) = delete;

    struct Lease {
        explicit Lease(SharedKvPages& pool) : pool(pool) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        std::span<const int32_t> pages() const { return ids_; }
        SharedKvPages& pool;
    private:
        friend class SharedKvPages;
        std::vector<int32_t> ids_;
    };

    uint32_t capacity() const { return capacity_; }
    std::size_t available() const { return free_.size(); }

    // Shrink only after all readers/writers drain, private residency resets and
    // the device suffix is invalidated. On failed CUDA publication keep the IDs.
    // Growing is all-or-nothing on exhaustion, never moving a live prefix.
    bool resize(Lease& lease, std::size_t wanted) {
        if (&lease.pool != this) return false;
        auto& ids = lease.ids_;
        if (wanted > ids.size()) {
            const auto delta = wanted - ids.size();
            if (delta > free_.size()) return false;
            ids.insert(ids.end(), free_.rbegin(), free_.rbegin() + delta);
            free_.resize(free_.size() - delta);
        } else if (wanted < ids.size()) {
            free_.insert(free_.end(), ids.rbegin(), ids.rbegin() + (ids.size() - wanted));
            ids.resize(wanted);
        }
        return true;
    }

private:
    const int32_t capacity_;
    std::vector<int32_t> free_;
};

}  // namespace basalt::core
