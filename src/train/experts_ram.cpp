// src/train/experts_ram.cpp - the experts out of the engine's RAM copy instead of the pack's file (experts.hpp, RamCopy).
#include "experts.hpp"

#include "basalt/platform/file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace basalt::train {

RamCopy::~RamCopy() {
    if (base != nullptr) (void) ::munmap(const_cast<uint8_t*>(base), (size_t) bytes);
}

void Pack::take_ram(const std::string& file, ThreadPool& pool) {
    ram.reset();
    auto fail = [](const std::string& why) { throw std::runtime_error("the engine's RAM copy: " + why); };
    const int64_t n = n_layers * n_expert;
    const uint64_t tail = core::SharedExperts::tail_bytes(n);
    auto c = std::make_unique<RamCopy>();
    platform::FileIdentity pack;
    struct stat st {};
    const int f = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (f < 0) fail(std::string("cannot open it: ") + std::strerror(errno));
    void* p = MAP_FAILED;
    if (::fstat(f, &st) == 0 && (uint64_t) st.st_size > tail)
        p = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, f, 0);
    ::close(f);
    if (p == MAP_FAILED) fail("it cannot be mapped");
    c->base = (const uint8_t*) p;
    c->bytes = (uint64_t) st.st_size;
    const core::SharedExperts& t = *(c->table = (const core::SharedExperts*) (c->base + c->bytes - tail));
    if (t.magic != core::SharedExperts::kMagic || t.n_layers != n_layers || t.n_expert != n_expert || t.copy_bytes > c->bytes - tail)
        fail("not of this model");
    if (!platform::file_identity(fd, pack) || t.file_dev != pack.dev || t.file_ino != pack.ino || t.file_bytes != pack.bytes ||
        t.file_mtime_ns != pack.mtime_ns)
        fail("read from another file");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);   // an engine that has just started adds up still
    uint64_t now;
    while (((now = t.epoch.load(std::memory_order_acquire)) & 1) == 0) {
        if (now != 0 || std::chrono::steady_clock::now() > until) fail("the engine has not filled it");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    c->at.resize((size_t) n);
    std::atomic<int64_t> bad{0};
    pool.run(n, [&](int64_t i, int) {
        const core::SharedExperts::Place at = t.places()[i];
        const uint64_t bytes = layers[(size_t) (i / n_expert)].bytes;
        c->at[(size_t) i] = at.offset;
        if (at.bytes != bytes || bytes > t.copy_bytes || at.offset > t.copy_bytes - bytes ||
            core::expert_sum(c->base + at.offset, bytes) != at.sum)
            bad++;
    });
    if (bad > 0) fail(std::to_string(bad) + " experts have a wrong checksum");
    std::vector<uint8_t> disk;
    for (int64_t l = 0; l < n_layers; ++l) {   // the checksums say what the engine read; these, that it is this expert
        const int64_t e = (l * 37 + 1) % n_expert;
        disk.resize((size_t) layers[(size_t) l].bytes);
        if (::pread(fd, disk.data(), disk.size(), (off_t) at(l, e)) != (ssize_t) disk.size() ||
            std::memcmp(disk.data(), c->base + c->at[(size_t) (l * n_expert + e)], disk.size()) != 0)
            fail("layer " + std::to_string(l) + " expert " + std::to_string(e) + " is not the file's");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (t.epoch.load(std::memory_order_relaxed) != now) fail("the engine took it away");
    ram = std::move(c);
}

void Pack::begin_call() {
    const uint64_t now = ram != nullptr ? ram->table->epoch.load(std::memory_order_acquire) : 0;
    epoch = (now & 1) != 0 ? now : 0;
}

void Pack::end_call() {
    if (epoch == 0) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    const bool same = ram->table->epoch.load(std::memory_order_relaxed) == epoch;
    epoch = 0;
    if (!same) throw std::runtime_error("the engine gave its RAM copy of the experts back during a call");
}

}  // namespace basalt::train
