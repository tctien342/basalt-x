// src/core/expert_source_share.cpp - the resident expert copy as the trainer reads it: the table behind a copy in shared
// memory (basalt/core/shared_experts.hpp). The trainer opens it read-only through /proc (INFO `experts_fd`).
#include "basalt/core/expert_source.hpp"
#include "basalt/core/shared_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <chrono>
#include <new>

namespace basalt::core {

void FileExpertSource::share_start() {
    if (complement_allocation_.tail() == nullptr || from_kept_) return;   // (a kept copy has its table)
    platform::FileIdentity file;
    if (!platform::file_identity(fd_, file)) return;   // the table stays empty: no reader takes it
    auto* s = new (complement_allocation_.tail()) SharedExperts{};
    s->n_layers = n_layers_;
    s->n_expert = n_expert_;
    s->copy_bytes = complement_bytes_;
    s->file_dev = file.dev;
    s->file_ino = file.ino;
    s->file_bytes = file.bytes;
    s->file_mtime_ns = file.mtime_ns;
    s->magic = SharedExperts::kMagic;
    share_thread_ = std::thread([this, s] {   // beside the rest of the start: the copy is only read from now on
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<uint64_t> sums = complement_sums();
        for (size_t i = 0; i < sums.size(); ++i)
            s->places()[i] = {complement_offsets_[i],
                              blob_bytes_at((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_)), sums[i]};
        s->epoch.store(1, std::memory_order_release);
        basalt::log::info("basalt", "FileExpertSource: the RAM copy can be read by a trainer too: %zu checksums in %.1f s", sums.size(),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    });
}

void FileExpertSource::share_ready(bool there) {
    if (share_thread_.joinable()) share_thread_.join();
    auto* s = (SharedExperts*) complement_allocation_.tail();
    if (s == nullptr || s->magic != SharedExperts::kMagic) return;
    const uint64_t now = s->epoch.load(std::memory_order_relaxed);
    if ((now & 1) != (there ? 1u : 0u)) s->epoch.store(now + 1, std::memory_order_seq_cst);
}

}  // namespace basalt::core
