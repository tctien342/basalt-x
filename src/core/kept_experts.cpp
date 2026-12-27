// src/core/kept_experts.cpp - see kept_experts.hpp.
#include "basalt/core/kept_experts.hpp"

#include "basalt/core/shared_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>

namespace basalt::core {

void KeptExperts::open(const std::string& file, int64_t experts) {
    drop();
    file_ = file;
    experts_ = (size_t) experts;
    if (file.empty() || !ram_.open_shared(file, SharedExperts::tail_bytes(experts))) return;
    const auto* s = (const SharedExperts*) ram_.tail();
    if (s->magic != SharedExperts::kMagic || (s->epoch.load() & 1) == 0 || (size_t) (s->n_layers * s->n_expert) != experts_ ||
        s->copy_bytes > ram_.capacity()) {
        basalt::log::info("basalt", "the experts in %s are not whole: read from the model file", file.c_str());
        drop();
        return;
    }
    platform::set_claimed_ram(ram_.capacity());
    check_ = std::thread([this, s] {
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<size_t> next{0};
        std::atomic<bool> same{true};
        std::vector<std::thread> work;
        for (unsigned t = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 24u); t > 0; --t)
            work.emplace_back([&] {
                for (size_t i; same.load() && (i = next.fetch_add(1)) < experts_;) {
                    const SharedExperts::Place at = s->places()[i];
                    if (at.bytes > s->copy_bytes || at.offset > s->copy_bytes - at.bytes || expert_sum(ram_.data() + at.offset, at.bytes) != at.sum)
                        same.store(false);
                }
            });
        for (std::thread& t : work) t.join();
        check_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        same_.store(same.load());
    });
}

bool KeptExperts::take(const platform::FileIdentity& pack, const std::vector<uint64_t>& offsets, uint64_t bytes,
                       const std::function<uint64_t(size_t)>& expert_bytes, RamAllocation& into) {
    if (ram_.data() == nullptr) return false;
    if (check_.joinable()) check_.join();
    const auto* s = (const SharedExperts*) ram_.tail();
    const char* why = nullptr;
    if (!same_.load()) why = "an expert's bytes changed";
    else if (s->file_dev != pack.dev || s->file_ino != pack.ino || s->file_bytes != pack.bytes || s->file_mtime_ns != pack.mtime_ns)
        why = "they are another model file's";
    else if (s->copy_bytes != bytes || offsets.size() != experts_ || ram_.capacity() != ram_padded(bytes)) why = "they are laid out otherwise";
    for (size_t i = 0; why == nullptr && i < experts_; ++i)
        if (s->places()[i].offset != offsets[i] || s->places()[i].bytes != expert_bytes(i)) why = "they are laid out otherwise";
    if (why != nullptr) {
        basalt::log::info("basalt", "the experts in %s are not used (%s): read from the model file", file_.c_str(), why);
        drop();
        return false;
    }
    basalt::log::info("basalt", "the experts are still in RAM from the engine before (%s, %.2f GiB, checked in %.1f s)", file_.c_str(),
                      (double) bytes / 1073741824.0, check_s_);
    platform::set_claimed_ram(0);
    into = std::move(ram_);
    holds = true;
    return true;
}

void KeptExperts::at_exit() {
    if (!holds || stays) return;
    std::error_code ec;
    std::filesystem::remove(file_, ec);
    basalt::log::info("basalt", "the experts do not stay in RAM (fast-start 0)%s%s", ec ? ": " : "", ec ? ec.message().c_str() : "");
}

void KeptExperts::drop() {
    if (check_.joinable()) check_.join();
    if (ram_.data() == nullptr) return;
    (void) platform::drop_shared_pages(ram_.shared_fd(), ram_.capacity() + SharedExperts::tail_bytes((int64_t) experts_));
    ram_.reset();
    platform::set_claimed_ram(0);
}

}  // namespace basalt::core
