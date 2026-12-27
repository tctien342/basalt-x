// src/core/host_plan.cpp - see include/basalt/core/host_plan.hpp.
#include "basalt/core/host_plan.hpp"

#include "basalt/platform/memory.hpp"

#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {
std::mutex g_mu;
std::vector<size_t> g_held;

uint64_t held() { return std::accumulate(g_held.begin(), g_held.end(), uint64_t{0}); }
}  // namespace

bool host_plan(size_t bytes) {
    if (bytes == 0) return true;
    const std::lock_guard<std::mutex> lk(g_mu);
    platform::HostMemory m;
    if (platform::host_available_memory(m) && m.available < bytes) return false;
    g_held.push_back(bytes);
    platform::set_planned_ram(held());
    return true;
}

cudaError_t host_alloc(void** p, size_t bytes, unsigned flags) {
    {
        const std::lock_guard<std::mutex> lk(g_mu);
        size_t pick = g_held.size();
        for (size_t i = 0; i < g_held.size(); ++i) {
            const size_t b = g_held[i];
            if (pick == g_held.size()) { pick = i; continue; }
            const size_t c = g_held[pick];
            if ((b >= bytes && (c < bytes || b < c)) || (c < bytes && b > c)) pick = i;
        }
        if (pick < g_held.size()) {
            g_held.erase(g_held.begin() + (std::ptrdiff_t) pick);
            platform::set_planned_ram(held());
        }
    }
    return cudaHostAlloc(p, bytes, flags);
}

uint64_t host_plan_bytes() {
    const std::lock_guard<std::mutex> lk(g_mu);
    return held();
}

uint64_t host_plan_release() {
    const std::lock_guard<std::mutex> lk(g_mu);
    platform::set_planned_ram(0);
    const uint64_t n = held();
    g_held.clear();
    return n;
}

}  // namespace basalt::core
