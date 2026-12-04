#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::core {

// Single scheduler owner. Release only after all GPU readers and writers drain.
class SharedKvPages {
public:
    explicit SharedKvPages(uint32_t pages) : capacity_(pages), available_(pages), refs_(pages) {
        free_.reserve(pages);
        for (uint32_t i = pages; i > 0; --i) free_.push_back(i - 1);
    }

    SharedKvPages(const SharedKvPages&) = delete;
    SharedKvPages& operator=(const SharedKvPages&) = delete;

    struct Lease {
        Lease() = default;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        std::span<const uint32_t> pages() const { return pages_; }
    private:
        friend class SharedKvPages;
        SharedKvPages* owner_ = nullptr;
        uint32_t reserved_ = 0;
        std::vector<uint32_t> pages_;
    };

    uint32_t available() const { return available_; }
    uint32_t capacity() const { return capacity_; }

    bool reserve(Lease& lease, uint32_t count) {
        if (lease.owner_ || !count || count > available_) return false;
        lease.pages_.reserve(count);
        lease.owner_ = this;
        lease.reserved_ = count;
        available_ -= count;
        return true;
    }

    // Return unused reservations while keeping every materialized prefix page.
    // A larger continuation may reclaim capacity without moving its pages.
    bool resize_reservation(Lease& lease, uint32_t count) {
        if (lease.owner_ != this || !count || count < lease.pages_.size()) return false;
        if (count > lease.reserved_ && count - lease.reserved_ > available_) return false;
        lease.pages_.reserve(count);
        available_ = available_ + lease.reserved_ - count;
        lease.reserved_ = count;
        return true;
    }

    bool materialize(Lease& lease, uint32_t target) {
        if (lease.owner_ != this || target > lease.reserved_) return false;
        while (lease.pages_.size() < target) {
            lease.pages_.push_back(take_page());
        }
        return true;
    }

    uint32_t refs(uint32_t page) const { return refs_[page]; }

    uint32_t take_page() {
        // A lease still charges each logical page even when its physical page
        // is shared. Replacing any shared mapping therefore has room.
        assert(!free_.empty());
        const auto page = free_.back();
        free_.pop_back();
        assert(!refs_[page]);
        refs_[page] = 1;
        return page;
    }

    void pin_page(uint32_t page) {
        assert(refs_[page]);
        ++refs_[page];
    }

    void unpin_page(uint32_t page) {
        assert(refs_[page]);
        if (--refs_[page] == 0) free_.push_back(page);
    }

    // Consume a pin on the replacement after the device mapping is published.
    void remap_page(Lease& lease, uint32_t offset, uint32_t page) {
        assert(lease.owner_ == this && offset < lease.pages_.size() && refs_[page]);
        unpin_page(lease.pages_[offset]);
        lease.pages_[offset] = page;
    }

    // The caller invalidates last-owner discarded pages before trimming.
    bool trim(Lease& lease, uint32_t keep) {
        if (lease.owner_ != this || !keep || keep > lease.pages_.size()) return false;
        for (size_t i = lease.pages_.size(); i > keep; --i) unpin_page(lease.pages_[i - 1]);
        lease.pages_.resize(keep);
        available_ += lease.reserved_ - keep;
        lease.reserved_ = keep;
        return true;
    }

    void release(Lease& lease) {
        if (lease.owner_ != this) return;
        for (auto page = lease.pages_.rbegin(); page != lease.pages_.rend(); ++page) unpin_page(*page);
        available_ += lease.reserved_;
        lease.pages_.clear();
        lease.reserved_ = 0;
        lease.owner_ = nullptr;
    }

private:
    const uint32_t capacity_;
    uint32_t available_;
    std::vector<uint32_t> free_, refs_;
};

}  // namespace basalt::core
