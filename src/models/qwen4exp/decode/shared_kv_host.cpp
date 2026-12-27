// src/models/qwen4exp/decode/shared_kv_host.cpp - see include/basalt/models/qwen4exp/decode/shared_kv_host.hpp.
#include "basalt/models/qwen4exp/decode/shared_kv_host.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <thread>

namespace basalt::core {

namespace {

bool lock_mapped(void* p, size_t bytes) {
    if (cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void* device = nullptr;
    if (cudaHostGetDevicePointer(&device, p, 0) == cudaSuccess && device == p) return true;
    (void) cudaGetLastError();
    (void) cudaHostUnregister(p);
    return false;
}

void unlock_mapped(void* p) {
    if (cudaHostUnregister(p) != cudaSuccess) (void) cudaGetLastError();
}

void touch(uint8_t* p, uint64_t bytes) {
    const uint64_t page = platform::system_page_size();
    for (uint64_t at = 0; at < bytes; at += page) *(volatile uint8_t*) (p + at) = 0;
}

}  // namespace

const HostPin kMappedPin = {lock_mapped, unlock_mapped};

SharedKvHost::~SharedKvHost() {
    for (std::thread& t : making_) t.join();
    for (Block& b : blocks_) {
        if (b.locked) pin_.unpin(b.base);
        platform::free_aligned(b.base);
    }
}

uint8_t* SharedKvHost::add(uint32_t pages, std::vector<uint64_t> page_bytes, std::string& err) {
    Block b;
    b.bytes = pages * std::accumulate(page_bytes.begin(), page_bytes.end(), uint64_t{0});
    b.page_bytes = std::move(page_bytes);
    b.base = alloc_ram(b.bytes, /*huge=*/!pin_reaches_cma(b.bytes));
    if (b.base == nullptr) {
        err = "no memory";
        return nullptr;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) (void) cudaGetLastError();
    making_.emplace_back([device, p = b.base, bytes = b.bytes, &pin = pin_, locked = b.made.get()] {
        if (cudaSetDevice(device) != cudaSuccess) (void) cudaGetLastError();
        touch(p, bytes);
        *locked = pin.pin(p, (size_t) bytes);
    });
    return blocks_.emplace_back(std::move(b)).base;
}

bool SharedKvHost::finish(std::string& err) {
    if (making_.empty()) return true;
    for (std::thread& t : making_) t.join();
    making_.clear();
    bool all = true;
    for (Block& b : blocks_) all = (b.locked = *b.made) && all;
    if (!all) err = "the driver did not page-lock it at its address";
    return all;
}

uint64_t SharedKvHost::release(const SharedKvPages& pages) {
    // the free pages in runs: a slot's are taken from the pool's low end up, so there are few
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    for (uint32_t p = 0; p < pages.capacity(); ++p) {
        if (pages.refs((int32_t) p) != 0) continue;
        if (runs.empty() || runs.back().second != p) runs.emplace_back(p, p);
        runs.back().second = p + 1;
    }
    constexpr uint64_t kLeast = 1ull << 20;   // a shorter range is not worth the call
    const uint64_t page = platform::system_page_size();
    uint64_t n = 0;
    for (Block& b : blocks_) {
        if (!b.locked) continue;
        b.node = platform::page_nodes({b.base})[0];
        pin_.unpin(b.base);
        b.locked = false;
        uint8_t* plane = b.base;
        for (const uint64_t unit : b.page_bytes) {
            for (const auto& [first, end] : runs) {
                const uintptr_t lo = ((uintptr_t) (plane + first * unit) + page - 1) / page * page;
                const uintptr_t hi = (uintptr_t) (plane + end * unit) / page * page;
                if (hi < lo + kLeast || platform::drop_pages((void*) lo, hi - lo) == 0) continue;
                b.dropped.emplace_back((uint8_t*) lo, hi - lo);
                n += hi - lo;
            }
            plane += pages.capacity() * unit;
        }
    }
    return n;
}

bool SharedKvHost::restore(std::string& err) {
    std::vector<std::thread> work;
    for (Block& b : blocks_)
        if (!b.locked)
            work.emplace_back([this, &b] {
                if (b.node >= 0) (void) platform::prefer_memory_node(b.node);
                for (const auto& [p, bytes] : b.dropped) touch(p, bytes);
                b.dropped.clear();
                b.locked = pin_.pin(b.base, (size_t) b.bytes);
            });
    for (std::thread& t : work) t.join();
    if (std::all_of(blocks_.begin(), blocks_.end(), [](const Block& b) { return b.locked; })) return true;
    err = "the driver refused to page-lock the shared KV pool again";
    return false;
}

}  // namespace basalt::core
