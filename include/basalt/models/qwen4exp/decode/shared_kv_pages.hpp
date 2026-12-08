#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace basalt::core {

enum class SharedKvPublish { Ready, Full, RolledBack, Uncertain, Invalid };

// Single scheduler owner. Each lease charges its full logical extent, even for shared IDs.
// The CPU allocator tracks physical references; it does not publish page tables to CUDA.
class SharedKvPages {
public:
    static constexpr uint32_t cells_per_page = 4;
    static constexpr uint32_t max_slot_cells = 1u << 20;
    static constexpr uint32_t pool_cells = 1u << 21;
    static constexpr uint32_t pages_for(uint32_t cells) {
        return cells / cells_per_page + (cells % cells_per_page != 0);
    }

    explicit SharedKvPages(int32_t pages)
        : capacity_(pages > 0 ? pages : 0), available_(capacity_), refs_(capacity_) {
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
    std::size_t available() const { return available_; }
    std::size_t physical_available() const { return free_.size(); }
    uint32_t refs(int32_t page) const { return valid(page) ? refs_[page].total : 0; }

    // Reserve and materialize an extent in one operation. Grow never moves the prefix.
    // Shrink only after all readers/writers drain, private residency resets and the
    // device suffix is invalidated. Extent changes are barred during a remap so a
    // provisional pin cannot outlive a released logical charge.
    bool resize(Lease& lease, std::size_t wanted) {
        if (&lease.pool != this) return false;
        auto& ids = lease.ids_;
        const auto old = ids.size();
        if (wanted == old) return true;
        if (pending_pins_) return false;
        if (wanted > old) {
            const auto delta = wanted - old;
            if (delta > available_) return false;
            ids.resize(wanted);
            for (auto i = old; i < wanted; ++i) ids[i] = take_free();
            available_ -= delta;
        } else {
            for (auto i = old; i > wanted; --i) drop_ref(ids[i - 1]);
            ids.resize(wanted);
            available_ += old - wanted;
        }
        return true;
    }

    // Pin a live donor page before touching a recipient device table.
    bool pin_page(int32_t page) {
        if (!valid(page)) return false;
        auto& r = refs_[page];
        if (r.total == r.pins) return false;  // free or merely provisional
        ++r.total;
        ++r.pins;
        ++pending_pins_;
        return true;
    }

    // A shared mapping frees physical space without changing admission. COW can
    // borrow this spare even at full logical admission, but not from logical headroom.
    int32_t take_spare_page() {
        if (free_.size() <= available_) return -1;
        const int32_t page = take_free();
        refs_[page].pins = 1;
        ++pending_pins_;
        return page;
    }

    // Only drop an unpublished replacement or one certainly undone on all stages.
    bool unpin_page(int32_t page) {
        if (!valid(page) || refs_[page].pins == 0) return false;
        consume_pin(page);
        drop_ref(page);
        return true;
    }

    // Commit after all device tables acknowledge the replacement. An uncertain
    // publication keeps both the old lease ref and the pin, and must fail closed.
    bool remap_page(Lease& lease, std::size_t offset, int32_t page) {
        if (&lease.pool != this || offset >= lease.ids_.size() ||
            !valid(page) || refs_[page].pins == 0) return false;
        commit_remap(lease, offset, page);
        return true;
    }

    // One scheduler transaction owns all pending pins. Invalid leaves them with
    // the caller and does no device work. Uncertain forbids reuse of either map.
    // The caller drains device users first; update acknowledges completed writes
    // and must not re-enter the allocator.
    template<class Update>
    SharedKvPublish publish_remap(Lease& lease, size_t first, std::span<const int32_t> replacement,
                                  size_t stages, Update update) {
        if (&lease.pool != this || first > lease.ids_.size() || replacement.size() > lease.ids_.size() - first ||
            stages == 0 || replacement.size() != pending_pins_)
            return SharedKvPublish::Invalid;
        if (replacement.empty()) return SharedKvPublish::Ready;
        std::vector<int32_t> distinct(replacement.begin(), replacement.end());
        std::sort(distinct.begin(), distinct.end());
        if (std::adjacent_find(distinct.begin(), distinct.end()) != distinct.end())
            return SharedKvPublish::Invalid;
        for (const auto id : distinct)
            if (!valid(id) || refs_[id].pins != 1) return SharedKvPublish::Invalid;
        const auto old = lease.pages().subspan(first, replacement.size());
        for (size_t k = 0; k < stages; ++k) {
            if (update(k, first, replacement)) continue;
            bool restored = true;
            // A callback may have written part of the range before failing.
            for (size_t i = 0; i <= k; ++i)
                if (!update(i, first, old)) restored = false;
            if (!restored) return SharedKvPublish::Uncertain;
            for (const auto id : replacement) {
                consume_pin(id);
                drop_ref(id);
            }
            return SharedKvPublish::RolledBack;
        }
        for (size_t i = 0; i < replacement.size(); ++i)
            commit_remap(lease, first + i, replacement[i]);
        return SharedKvPublish::Ready;
    }

private:
    struct PageRefs {
        uint32_t total = 0;
        uint32_t pins = 0;
    };

    bool valid(int32_t page) const { return page >= 0 && page < capacity_; }
    int32_t take_free() {
        const int32_t page = free_.back();
        free_.pop_back();
        refs_[page].total = 1;
        return page;
    }
    void drop_ref(int32_t page) {
        if (--refs_[page].total == 0) free_.push_back(page);
    }
    void commit_remap(Lease& lease, size_t offset, int32_t page) {
        consume_pin(page);
        drop_ref(lease.ids_[offset]);
        lease.ids_[offset] = page;
    }
    void consume_pin(int32_t page) {
        --refs_[page].pins;
        --pending_pins_;
    }

    const int32_t capacity_;
    std::size_t available_;
    std::size_t pending_pins_ = 0;
    std::vector<int32_t> free_;
    std::vector<PageRefs> refs_;
};

// What one start asks of the shared host KV pool. The pool needs the kernels' KV shape (`shape_ok`: qsa_real_shapes' KV heads,
// head_dim and page), an FP16 or INT8 streamed cache and several slots. INT8 runs one stage: the split's selected-page staging
// copies FP16 pages only.
struct SharedHostRequest {
    bool kv_pool = false, serve = false, split_same = false, multi_gpu = false, shape_ok = false;
    int64_t batch = 0, kv_resident = 0, resident_min = 0, max_context = 0, n_qsa_layers = 0;
    std::string_view kv;
};
inline bool shared_host_kv(const SharedHostRequest& r) {
    using P = SharedKvPages;
    const bool format = r.kv == "fp16" || (r.kv == "int8" && !r.multi_gpu);
    return r.kv_pool && r.serve && r.batch > 1 && r.kv_resident > 0 && !r.split_same && r.shape_ok && format &&
        r.n_qsa_layers > 0 && r.max_context > 0 && r.max_context <= P::max_slot_cells &&
        P::pages_for((uint32_t) r.max_context) >
            P::pages_for((uint32_t) std::min(r.max_context, std::max(r.kv_resident, r.resident_min)));
}

// Single scheduler owner: the slot may consume the new extent only after Ready.
// Both callbacks must report completion, not just enqueue. Uncertain keeps the IDs reserved; the caller must stop.
template<class Publish, class Clear>
SharedKvPublish publish_shared_kv_suffix(SharedKvPages::Lease& lease, size_t want, size_t stages,
                                       Publish publish, Clear clear) {
    const size_t old = lease.pages().size();
    if (want <= old) return SharedKvPublish::Ready;
    if (!lease.pool.resize(lease, want)) return SharedKvPublish::Full;
    for (size_t k = 0; k < stages; ++k) {
        if (publish(k, old, lease.pages().subspan(old))) continue;
        bool cleared = true;
        for (size_t i = 0; i <= k; ++i)
            if (!clear(i, old, want - old)) cleared = false;
        return cleared && lease.pool.resize(lease, old) ? SharedKvPublish::RolledBack : SharedKvPublish::Uncertain;
    }
    return SharedKvPublish::Ready;
}

// Prepare [first, end) for mutation, preserving only the retained rows in the
// first partial page. A successful publish consumes every pin; on failure it
// owns rollback and must not return to the caller with an uncertain mapping.
template<class Drain, class CopyEdge, class Publish>
std::optional<size_t> prepare_shared_kv_write(SharedKvPages::Lease& lease, uint32_t first, uint32_t end,
                                               Drain drain, CopyEdge copy_edge, Publish publish) {
    if (first >= end) return 0;
    constexpr auto ps = SharedKvPages::cells_per_page;
    const auto ids = lease.pages();
    auto& pool = lease.pool;
    const size_t first_page = first / ps;
    size_t lo = first_page, hi = std::min<size_t>(ids.size(), SharedKvPages::pages_for(end));
    while (lo < hi && pool.refs(ids[lo]) <= 1) ++lo;
    if (lo >= hi) return 0;
    while (hi > lo && pool.refs(ids[hi - 1]) <= 1) --hi;
    if (!drain()) return std::nullopt;
    std::vector<int32_t> replacement;
    replacement.reserve(hi - lo);
    const auto abort = [&] {
        for (const auto id : replacement) if (!pool.unpin_page(id)) std::abort();
        return std::nullopt;
    };
    size_t copied = 0;
    for (size_t i = lo; i < hi; ++i) {
        if (pool.refs(ids[i]) == 1) {
            if (!pool.pin_page(ids[i])) std::abort();
            replacement.push_back(ids[i]);
            continue;
        }
        const auto spare = pool.take_spare_page();
        if (spare < 0) return abort();
        replacement.push_back(spare);
        if (i == first_page && first % ps && !copy_edge(ids[i], spare, (int) (first % ps))) return abort();
        ++copied;
    }
    if (!publish(lo, replacement)) return std::nullopt;
    return copied;
}

}  // namespace basalt::core
