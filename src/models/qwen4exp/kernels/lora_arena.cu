// src/models/qwen4exp/kernels/lora_arena.cu - the LoRA arena: physical granules a card holds once (`--lora-arena-mib`), from which the adapters'
// tables (lora.cu, through lora_arena_internal.hpp), adapter window graphs and other owners (include/basalt/models/qwen4exp/arena.hpp) take
// their memory, so none of them takes room from the expert cache.  Own mutex `g_amu` (lock order: lora.cu's g_mu, then g_amu; hooks and
// reclaim callbacks run with neither held).
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "lora_arena_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kDevices = 64;
std::mutex g_amu;
uint64_t round_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
struct DevGuard {   // the current device, put back
    int prev = -1;
    explicit DevGuard(int d) {
        if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
        if (d != prev) (void) cudaSetDevice(d);
    }
    ~DevGuard() {
        if (prev >= 0) (void) cudaSetDevice(prev);
    }
    DevGuard(const DevGuard&) = delete;
    DevGuard& operator=(const DevGuard&) = delete;
};

// The arena (`--lora-arena-mib`): physical granules a device holds from the moment lora_arena_carve ran, so tables and adapter-window graphs
// take their memory from pages the expert cache's accounting already counts as taken, never from the cache.  A table maps granules out of
// `freeh` and gives them back on unmap; a graph's charge releases granules to the driver (its capture then allocates them) until it ends.
struct Arena {
    bool on = false;
    uint64_t gran = 0, total = 0;               // total = every granule the arena covers: free + mapped in tables + charged to graphs + the pinned's own
    uint64_t graphs = 0;                        // bytes released to the driver for adapter-window graphs
    uint64_t xgraphs = 0;                       // the same for other owners' graphs (lora_arena_graph_room)
    std::vector<unsigned long long> freeh;      // free granules (handles of one granule each)
    uint64_t borrowed = 0;                      // of total: from the expert cache
};
Arena g_arena[kDevices];
struct Ext { uint8_t* va = nullptr; uint64_t span = 0; std::string owner; std::vector<unsigned long long> handles; };   // one lora_arena_alloc
std::map<uint8_t*, Ext> g_ext[kDevices];
std::map<std::string, uint64_t> g_xgraph[kDevices];                   // owner -> bytes released to the driver for its graphs
std::vector<std::pair<std::string, basalt::kernels::ArenaReclaim>> g_reclaims;
basalt::kernels::LoraArenaHooks g_hooks;
bool g_reclaiming = false;                                            // a reclaim callback is running (engine thread)

}  // namespace

// ---- what the adapters' tables use (lora_arena_internal.hpp)
namespace arena_detail {
bool on(int dev) {
    if (dev < 0 || dev >= kDevices) return false;
    std::lock_guard<std::mutex> lk(g_amu);
    return g_arena[dev].on;
}
uint64_t free_bytes(int dev) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_amu);
    return g_arena[dev].freeh.size() * g_arena[dev].gran;
}
bool take_map(int dev, uint8_t* va, unsigned long long& h) {
    if (dev < 0 || dev >= kDevices) return false;
    std::lock_guard<std::mutex> lk(g_amu);
    Arena& ar = g_arena[dev];
    if (!ar.on || ar.freeh.empty()) return false;
    h = ar.freeh.back();
    if (!basalt::core::vmm::map_handle(va, ar.gran, h)) return false;
    ar.freeh.pop_back();
    return true;
}
void give(int dev, unsigned long long h) {
    if (dev < 0 || dev >= kDevices) return;
    std::lock_guard<std::mutex> lk(g_amu);
    g_arena[dev].freeh.push_back(h);
}
void regrow(int dev, uint64_t bytes) {
    if (dev < 0 || dev >= kDevices) return;
    std::lock_guard<std::mutex> lk(g_amu);
    Arena& ar = g_arena[dev];
    for (uint64_t k = 0; ar.on && k < bytes / ar.gran; ++k) {
        const unsigned long long h = basalt::core::vmm::create(ar.gran);
        if (h == 0) { ar.total -= bytes - k * ar.gran; break; }   // (the driver gave the pages to someone else: the arena is smaller)
        ar.freeh.push_back(h);
    }
}
uint64_t carve(int dev, uint64_t held, uint64_t want, std::string& err) {
    if (dev < 0 || dev >= kDevices) { err = "lora: no such device"; return 0; }
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    if (ar.on) return ar.total;
    ar.gran = basalt::core::vmm::granularity();
    if (ar.gran == 0 || !basalt::core::vmm::supported()) { err = "lora: virtual memory management is not available"; return 0; }
    const uint64_t want_r = round_up(want, ar.gran);
    for (uint64_t have = held; have < want_r; have += ar.gran) {
        const unsigned long long h = basalt::core::vmm::create(ar.gran);
        if (h == 0) { err = "lora: the arena could not take its granules on CUDA" + std::to_string(dev); break; }
        ar.freeh.push_back(h);
    }
    ar.total = held + ar.freeh.size() * ar.gran;
    ar.on = true;
    return ar.total;
}
}  // namespace arena_detail

LoraArena lora_arena_state(int dev) {
    LoraArena a;
    if (dev < 0 || dev >= kDevices) return a;
    std::lock_guard<std::mutex> lk(g_amu);
    const Arena& ar = g_arena[dev];
    a.on = ar.on;
    a.total = ar.total;
    a.free = ar.freeh.size() * ar.gran;
    a.graphs = ar.graphs;
    a.borrowed = ar.borrowed;
    a.external = ar.xgraphs;
    for (const auto& kv : g_ext[dev]) a.external += kv.second.span;
    return a;
}

uint64_t lora_arena_grow(int dev, uint64_t bytes) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    uint64_t got = 0;
    for (; ar.on && got + ar.gran <= bytes; got += ar.gran) {
        const unsigned long long h = basalt::core::vmm::create(ar.gran);
        if (h == 0) break;
        ar.freeh.push_back(h);
    }
    ar.total += got;
    ar.borrowed += got;
    return got;
}

uint64_t lora_arena_give_back(int dev, uint64_t bytes) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    uint64_t gave = 0;
    for (; ar.on && gave + ar.gran <= std::min(bytes, ar.borrowed) && !ar.freeh.empty(); gave += ar.gran) {
        (void) basalt::core::vmm::release(ar.freeh.back());
        ar.freeh.pop_back();
    }
    ar.total -= gave;
    ar.borrowed -= gave;
    return gave;
}

bool lora_arena_fits_graphs(int dev, uint64_t bytes) {
    if (dev < 0 || dev >= kDevices) return false;
    std::lock_guard<std::mutex> lk(g_amu);
    const Arena& ar = g_arena[dev];
    return !ar.on || bytes <= ar.graphs + ar.freeh.size() * ar.gran;
}

bool lora_arena_graphs(int dev, uint64_t bytes) {
    if (dev < 0 || dev >= kDevices) return false;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    if (!ar.on) return true;   // (no arena: nothing to charge)
    const uint64_t want = round_up(bytes, ar.gran);
    while (ar.graphs > want) {   // graphs ended: their pages come back as granules
        const unsigned long long h = basalt::core::vmm::create(ar.gran);
        if (h == 0) break;
        ar.freeh.push_back(h);
        ar.graphs -= ar.gran;
    }
    if (ar.graphs < want && ar.freeh.size() * ar.gran < want - ar.graphs) return false;
    while (ar.graphs < want) {   // a graph about to be captured: its pages go to the driver, the capture takes them
        (void) basalt::core::vmm::release(ar.freeh.back());
        ar.freeh.pop_back();
        ar.graphs += ar.gran;
    }
    return true;
}

// ---- the arena for other owners (arena.hpp)
namespace {
// room for `need` bytes of free granules on `dev` (engine thread): idle adapters, adapter window graphs, then the owners' reclaims; `who` names the asker
bool arena_room(int dev, uint64_t need, const std::string& who, std::string& err) {
    if (g_reclaiming) { err = "the arena: " + who + " asked for memory from inside a reclaim callback"; return false; }
    if (g_hooks.ensure) (void) g_hooks.ensure(dev);
    const auto free_now = [dev]() -> uint64_t {
        std::lock_guard<std::mutex> lk(g_amu);
        return g_arena[dev].on ? g_arena[dev].freeh.size() * g_arena[dev].gran : 0;
    };
    {
        std::lock_guard<std::mutex> lk(g_amu);
        if (!g_arena[dev].on) { err = "the arena on CUDA" + std::to_string(dev) + " is not held (--lora-lazy off or no adapter runs there)"; return false; }
    }
    std::function<bool(uint64_t)> ev, bw, gg;
    if (g_hooks.evict_idle) ev = [dev](uint64_t b) { return g_hooks.evict_idle(dev, b); };
    if (g_hooks.borrow) bw = [dev](uint64_t b) { return g_hooks.borrow(dev, b); };
    if (g_hooks.give_graph) gg = [dev](uint64_t b) { return g_hooks.give_graph(dev, b); };
    if (basalt::kernels::arena_make_room(dev, need, free_now, ev, bw, gg, [dev](uint64_t b) { return basalt::kernels::lora_arena_reclaim(dev, b); }, err)) return true;
    err = "model_busy: " + err;
    err += "; held by";
    for (const auto& o : basalt::kernels::lora_arena_owners(dev)) err += " " + o.name + " (" + o.kind + ") " + std::to_string(o.bytes >> 20) + " MiB,";
    const basalt::kernels::LoraArena a = basalt::kernels::lora_arena_state(dev);
    err += " adapters in use and pinned: " + std::to_string((a.total - a.free - a.graphs - a.external) >> 20) + " MiB of " + std::to_string(a.total >> 20) + " MiB";
    return false;
}
uint64_t arena_gran(int dev) {
    std::lock_guard<std::mutex> lk(g_amu);
    return g_arena[dev].gran;
}
}  // namespace

void* lora_arena_alloc(int dev, uint64_t bytes, const char* owner, std::string* err, ArenaReclaim reclaim) {
    std::string local;
    std::string& e = err != nullptr ? *err : local;
    e.clear();
    const std::string who = owner != nullptr ? owner : "?";
    if (dev < 0 || dev >= kDevices || bytes == 0) { e = "the arena: bad device or size"; return nullptr; }
    if (reclaim) {
        std::lock_guard<std::mutex> lk(g_amu);
        bool found = false;
        for (auto& r : g_reclaims)
            if (r.first == who) { r.second = reclaim; found = true; }
        if (!found) g_reclaims.emplace_back(who, reclaim);
    }
    if (g_hooks.ensure) (void) g_hooks.ensure(dev);
    const uint64_t gran = arena_gran(dev);
    if (gran == 0) { e = "the arena on CUDA" + std::to_string(dev) + " is not held (--lora-lazy off or no adapter runs there)"; return nullptr; }
    const uint64_t need = round_up(bytes, gran);
    if (!arena_room(dev, need, who, e)) return nullptr;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    const uint64_t n = need / gran;
    if (ar.freeh.size() < n) { e = "model_busy: the arena on CUDA" + std::to_string(dev) + " changed while making room"; return nullptr; }
    Ext x;
    x.span = need;
    x.owner = who;
    x.va = basalt::core::vmm::reserve(need);
    if (x.va == nullptr) { e = "the arena: no address space for " + std::to_string(need >> 20) + " MiB"; return nullptr; }
    for (uint64_t k = 0; k < n; ++k) {
        const unsigned long long h = ar.freeh.back();
        if (!basalt::core::vmm::map_handle(x.va + k * gran, gran, h)) {
            for (uint64_t j = 0; j < k; ++j) (void) basalt::core::vmm::unmap_only(x.va + j * gran, gran);
            (void) basalt::core::vmm::release_range(x.va, need);
            ar.freeh.insert(ar.freeh.end(), x.handles.begin(), x.handles.end());
            e = "the arena: mapping a granule on CUDA" + std::to_string(dev) + " failed";
            return nullptr;
        }
        ar.freeh.pop_back();
        x.handles.push_back(h);
    }
    uint8_t* p = x.va;
    g_ext[dev].emplace(p, std::move(x));
    return p;
}

void lora_arena_free(int dev, void* p) {
    if (dev < 0 || dev >= kDevices || p == nullptr) return;
    std::lock_guard<std::mutex> lk(g_amu);
    const auto it = g_ext[dev].find(static_cast<uint8_t*>(p));
    if (it == g_ext[dev].end()) return;
    const DevGuard on(dev);
    Ext& x = it->second;
    if (basalt::core::vmm::unmap_only(x.va, x.span)) g_arena[dev].freeh.insert(g_arena[dev].freeh.end(), x.handles.begin(), x.handles.end());
    (void) basalt::core::vmm::release_range(x.va, x.span);
    g_ext[dev].erase(it);
}

bool lora_arena_graph_room(int dev, uint64_t bytes, const char* owner, std::string* err) {
    std::string local;
    std::string& e = err != nullptr ? *err : local;
    e.clear();
    const std::string who = owner != nullptr ? owner : "?";
    if (dev < 0 || dev >= kDevices || bytes == 0) { e = "the arena: bad device or size"; return false; }
    if (g_hooks.ensure) (void) g_hooks.ensure(dev);
    const uint64_t gran = arena_gran(dev);
    if (gran == 0) { e = "the arena on CUDA" + std::to_string(dev) + " is not held"; return false; }
    const uint64_t need = round_up(bytes, gran);
    if (!arena_room(dev, need, who, e)) return false;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    if (ar.freeh.size() * gran < need) { e = "model_busy: the arena on CUDA" + std::to_string(dev) + " changed while making room"; return false; }
    for (uint64_t k = 0; k < need / gran; ++k) {
        (void) basalt::core::vmm::release(ar.freeh.back());
        ar.freeh.pop_back();
    }
    ar.xgraphs += need;
    g_xgraph[dev][who] += need;
    return true;
}

void lora_arena_graph_release(int dev, uint64_t bytes, const char* owner) {
    if (dev < 0 || dev >= kDevices) return;
    std::lock_guard<std::mutex> lk(g_amu);
    const DevGuard on(dev);
    Arena& ar = g_arena[dev];
    const auto it = g_xgraph[dev].find(owner != nullptr ? owner : "?");
    if (!ar.on || it == g_xgraph[dev].end()) return;
    const uint64_t give = std::min(round_up(bytes, ar.gran), it->second);
    for (uint64_t k = 0; k < give / ar.gran; ++k) {
        const unsigned long long h = basalt::core::vmm::create(ar.gran);
        if (h == 0) { ar.total -= ar.gran; continue; }   // (the driver gave the page away: the arena is smaller)
        ar.freeh.push_back(h);
    }
    ar.xgraphs -= give;
    it->second -= give;
    if (it->second == 0) g_xgraph[dev].erase(it);
}

std::vector<LoraArenaOwner> lora_arena_owners(int dev) {
    std::vector<LoraArenaOwner> out;
    if (dev < 0 || dev >= kDevices) return out;
    std::lock_guard<std::mutex> lk(g_amu);
    std::map<std::string, uint64_t> by;
    for (const auto& kv : g_ext[dev]) by[kv.second.owner] += kv.second.span;
    for (const auto& kv : by) out.push_back({kv.first, "alloc", kv.second});
    for (const auto& kv : g_xgraph[dev]) out.push_back({kv.first, "graph", kv.second});
    return out;
}

uint64_t lora_arena_reclaim(int dev, uint64_t bytes_wanted) {
    std::vector<std::pair<std::string, ArenaReclaim>> rc;
    {
        std::lock_guard<std::mutex> lk(g_amu);
        rc = g_reclaims;
    }
    struct Guard { Guard() { g_reclaiming = true; } ~Guard() { g_reclaiming = false; } };
    uint64_t got = 0;
    for (const auto& r : rc) {
        if (got >= bytes_wanted) break;
        if (!r.second) continue;
        const Guard in_callback;
        got += r.second(dev, bytes_wanted - got);
    }
    return got;
}

void lora_arena_set_hooks(LoraArenaHooks hooks) {
    std::lock_guard<std::mutex> lk(g_amu);
    g_hooks = std::move(hooks);
}

}  // namespace basalt::kernels
