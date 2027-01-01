// src/core/expert_source_refill.cpp - the resident expert copy across a deep SLEEP: its pages given back to the OS, and
// read again from the model file at the WAKE - or, where the job beside it has RAM enough, kept and only locked.
//
// Every expert of the copy is in the file as it is in RAM, so nothing is saved. What the file cache still holds (a
// training job that ran meanwhile read the same experts through it) is copied from there; the rest comes from the drive
// around the cache, by the loader a start uses.
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/shared_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

bool detail::read_cached_first(int fd, std::vector<LoadItem> items, uint64_t& cached, uint64_t& read, std::string& err) {
    std::sort(items.begin(), items.end(), [](const LoadItem& a, const LoadItem& b) { return a.off < b.off; });
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> copied{0};
    std::vector<std::thread> copy;
    for (unsigned t = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 24u); t > 0; --t)
        copy.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < items.size();) {   // an item keeps what is left of it
                LoadItem& it = items[i];
                const uint64_t got = platform::pread_cached(fd, it.host, it.bytes, it.off);
                it.host += got;
                it.off += got;
                it.bytes -= got;
                copied += got;
            }
        });
    for (std::thread& t : copy) t.join();
    cached = copied;
    read = 0;
    LoadPlan rest;
    const int file = rest.file_fd(fd);
    for (LoadItem& it : items) {
        if (it.bytes == 0) continue;
        it.file = file;
        read += it.bytes;
        rest.add(it);
    }
    return read == 0 || Loader(8, Loader::kHostReaders).run(rest, err);
}

std::vector<uint64_t> FileExpertSource::complement_sums() const {
    std::vector<uint64_t> sums(complement_offsets_.size(), 0);
    std::atomic<size_t> next{0};
    std::vector<std::thread> work;
    for (unsigned t = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 24u); t > 0; --t)
        work.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < sums.size();)
                if (complement_offsets_[i] != kNoComplement && complement_offsets_[i] < complement_bytes_)
                    sums[i] = expert_sum((const uint8_t*) complement_arena_ + complement_offsets_[i],
                                         blob_bytes_at((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_)));
        });
    for (std::thread& t : work) t.join();
    return sums;
}

uint64_t FileExpertSource::release_complement_pages(std::string& why) {
    why.clear();
    if (released_) return 0;
    const bool registered = complement_allocation_.allocation_pinned() || (complement_pin_limit_ > 0 && !unpinned_);
    const auto in_copy = [&](uint64_t off) { return off != kNoComplement && off < complement_bytes_; };
    // a place taken for a copy still on its way holds bytes no offset names yet
    const bool moving = !staged_.empty() || exchange_live() || !homes_pending_.empty() ||
        std::any_of(spare_cap_.begin(), spare_cap_.end(), [&](const auto& place) {
            return in_copy(place.first) &&
                   std::find(complement_offsets_.begin(), complement_offsets_.end(), place.first) == complement_offsets_.end();
        });
    if (!complement_ready_ || complement_allocation_.data() == nullptr) why = "there is no RAM copy of its own";
    else if (registered || complement_locked_ > 0) why = "its pages are held by the driver or a lock";
    else if (fd_ < 0) why = "the model file is not open";
    else if (moving) why = "experts are moving between RAM and VRAM";
    if (!why.empty()) return 0;
    if (exp_flag("refill_check") != 0) released_sums_ = complement_sums();
    share_ready(false);
    const uint64_t bytes = complement_allocation_.drop_pages();
    released_ = bytes > 0;
    if (!released_) share_ready(true);
    if (!released_) why = "the OS kept its pages";
    return bytes;
}

bool FileExpertSource::keep_complement_pages() {
    if (!complement_ready_ || complement_allocation_.data() == nullptr || !unpinned_ || complement_locked_ > 0) return false;
    if (exp_flag("refill_check") != 0) released_sums_ = complement_sums();
    const platform::LockResult lock = platform::lock_resident(complement_arena_, complement_bytes_);
    if (!lock.ok) basalt::log::warn("basalt", "FileExpertSource: the kept RAM copy may be swapped out: %s", lock.note.c_str());
    complement_lock_off_ = 0;
    complement_locked_ = lock.locked_bytes;
    kept_ = true;
    return true;
}

bool FileExpertSource::same_as_released(std::string& err) {
    if (released_sums_.empty()) return true;
    const std::vector<uint64_t> now = complement_sums();
    size_t experts = 0, differ = 0;
    for (size_t i = 0; i < now.size(); ++i) {
        experts += now[i] != 0;
        differ += now[i] != released_sums_[i];
    }
    released_sums_.clear();
    basalt::log::info("basalt", "FileExpertSource: refill check: %zu experts, %zu differ from before the SLEEP", experts, differ);
    if (differ > 0) err = std::to_string(differ) + " experts of the RAM copy differ from before the SLEEP";
    return differ == 0;
}

bool FileExpertSource::refill_complement(std::string& err) {
    using Clock = std::chrono::steady_clock;
    if (kept_) {
        if (complement_locked_ > 0) platform::unlock_resident(complement_arena_, complement_locked_);
        complement_locked_ = 0;
        kept_ = false;
        return same_as_released(err);
    }
    if (!released_) return true;
    const auto t0 = Clock::now();
    if (const uint64_t room = platform::available_memory(); room < complement_bytes_) {
        err = "the experts' RAM copy needs " + std::to_string(complement_bytes_ >> 20) + " MiB, " +
              std::to_string(room >> 20) + " MiB are free";
        return false;
    }
    if (!row_nodes_.empty()) {
        const std::vector<platform::MemoryNode> nodes = platform::memory_nodes();
        if (nodes.size() == 2) place_rows(nodes);
    }
    const auto t1 = Clock::now();
    std::vector<LoadItem> items;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        if (complement_offsets_[i] == kNoComplement || complement_offsets_[i] >= complement_bytes_) continue;
        const int64_t layer = (int64_t) (i / (size_t) n_expert_), expert = (int64_t) (i % (size_t) n_expert_);
        if (basalt::kernels::cpu::expert_layout().row(layer) != layer) continue;   // (read with its row)
        LoadItem it;
        it.off = file_off_ + blob_off_at(layer, expert);
        it.bytes = blob_bytes_at(layer, expert);
        it.host = (uint8_t*) complement_arena_ + complement_offsets_[i];
        it.count = 0;
        items.push_back(it);
    }
    uint64_t cached = 0, read = 0;
    if (!detail::read_cached_first(fd_, std::move(items), cached, read, err)) {
        err = "the experts' RAM copy could not be read again: " + err;
        return false;
    }
    if (!same_as_released(err)) return false;
    released_ = false;
    share_ready(true);
    const auto s = [](Clock::time_point from, Clock::time_point to) { return std::chrono::duration<double>(to - from).count(); };
    basalt::log::info("basalt", "FileExpertSource: the RAM copy is filled again: pages placed in %.1f s, %.2f GiB from the file "
                      "cache and %.2f GiB from the drive in %.1f s", s(t0, t1), (double) cached / 1073741824.0,
                      (double) read / 1073741824.0, s(t1, Clock::now()));
    return true;
}

}  // namespace basalt::core
