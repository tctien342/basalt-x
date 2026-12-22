// include/basalt/models/qwen4exp/arena.hpp - the LoRA arena as a memory pool for other owners (looped buffers and graphs, expert-slice
// LoRA).  The arena is a fixed set of physical 2 MiB granules a card holds from the first slot wake on (--lora-arena-mib, kernels/lora.hpp,
// serve/README.md "The LoRA adapter pool"); adapters' tables, adapter window graphs and the calls below all draw from it.  Short, it borrows
// granules from the expert cache's tail where every expert then stays on a GPU (serve/lora_borrow.cpp).  Nothing here exposes the adapters' internals.
//
// Threads: every call below runs on the engine thread between windows (the thread that calls lora_pool_map / lora_admit), because a
// short arena unloads idle adapters (drains the pipeline) and runs the owners' reclaim callbacks.  They are not safe from other threads.
// A reclaim callback runs on that same thread, may call lora_arena_free / lora_arena_graph_release, and must not call
// lora_arena_alloc / lora_arena_graph_room (refused with a reason).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::kernels {

/// An owner's reclaim: asked to free about `bytes_wanted` on card `dev` (lora_arena_free of chunks it can give up at a drained boundary);
/// returns the bytes it freed (0: nothing).
using ArenaReclaim = std::function<uint64_t(int dev, uint64_t bytes_wanted)>;

/// `bytes` (rounded up to the arena granule, ~2 MiB: chunks) of device memory on card `dev` at a fixed virtual address that stays valid until
/// lora_arena_free: one reserved VMM range mapped from arena granules (one call's range is contiguous; different calls need not be).
/// Short of free granules the arena first unloads idle unpinned adapters, least recently used first (never a pinned one or one a running
/// slot uses), then borrows from the expert cache, then destroys adapter window graphs (LRU), then calls the owners' reclaim callbacks (the registering owner's included), then refuses: null with `*err` set to a
/// "model_busy: ..." reason that lists the holders.  `reclaim` (optional) is stored for `owner` (a name; replaces an earlier one).
void* lora_arena_alloc(int dev, uint64_t bytes, const char* owner, std::string* err, ArenaReclaim reclaim = nullptr);
/// Unmaps and returns the granules of a pointer lora_arena_alloc gave for `dev`; no-op for an unknown pointer.  The caller has made sure no
/// stream reads the range.
void lora_arena_free(int dev, void* p);

/// Room for a non-adapter graph about to be captured on `dev`: the arena must hold `bytes` (rounded up) free granules (same eviction and
/// reclaim order as alloc); they are handed to the driver now, so the capture's own allocation takes them and the card's free memory ends
/// where it began.  False with `*err` when the arena cannot.
bool lora_arena_graph_room(int dev, uint64_t bytes, const char* owner, std::string* err);
/// The graph (or part of it, `bytes`) is destroyed: its pages come back to the arena as granules.
void lora_arena_graph_release(int dev, uint64_t bytes, const char* owner);

/// Who holds the arena of `dev` besides the adapters' tables and adapter graphs: allocations ("alloc") and graph charges ("graph") by owner.
struct LoraArenaOwner {
    std::string name, kind;
    uint64_t bytes = 0;
};
std::vector<LoraArenaOwner> lora_arena_owners(int dev);

/// The engine's hooks (set once at the start of the pool): `ensure` makes the arena of `dev` exist (carve) and says whether it does;
/// `evict_idle(dev, bytes_wanted)` unloads one idle unpinned adapter that holds tables on `dev` (LRU) and says whether it did;
/// `borrow(dev, bytes_wanted)` adds that many free bytes to the arena from the expert cache, or nothing, and says which;
/// `give_graph(dev, bytes_wanted)` destroys adapter window graphs (LRU, the pipeline drained) until about `bytes_wanted` came back and says whether
/// any did (they capture again on their next use).
struct LoraArenaHooks {
    std::function<bool(int dev)> ensure;
    std::function<bool(int dev, uint64_t bytes_wanted)> evict_idle;
    std::function<bool(int dev, uint64_t bytes_wanted)> borrow;
    std::function<bool(int dev, uint64_t bytes_wanted)> give_graph;
};
void lora_arena_set_hooks(LoraArenaHooks hooks);

/// Runs the owners' reclaim callbacks (registration order) until `bytes_wanted` came back; returns what they report.  Engine thread; a callback
/// that calls lora_arena_alloc / lora_arena_graph_room meanwhile is refused.
uint64_t lora_arena_reclaim(int dev, uint64_t bytes_wanted);

/// The room-making order (host only; also the engine's table load and the alloc path use it; the tests too): true when `free_bytes()` reaches
/// `need`.  1. idle adapters (`evict_idle(wanted)` until it says no), 2. the expert cache (`borrow(wanted)` once), 3. adapter window graphs
/// (`give_graph(wanted)` until it says no), 4. the owners' reclaim (`reclaim(wanted)` once).  Otherwise false with `why` (the numbers).  Pinned and in-use adapters are the callbacks' to spare.
inline bool arena_make_room(int dev, uint64_t need, const std::function<uint64_t()>& free_bytes, const std::function<bool(uint64_t)>& evict_idle,
                            const std::function<bool(uint64_t)>& borrow, const std::function<bool(uint64_t)>& give_graph,
                            const std::function<uint64_t(uint64_t)>& reclaim, std::string& why) {
    while (free_bytes() < need && evict_idle && evict_idle(need - free_bytes())) {}
    if (free_bytes() < need && borrow) (void) borrow(need - free_bytes());
    while (free_bytes() < need && give_graph && give_graph(need - free_bytes())) {}
    if (free_bytes() < need && reclaim) (void) reclaim(need - free_bytes());
    if (free_bytes() >= need) return true;
    why = "the arena on CUDA" + std::to_string(dev) + " has " + std::to_string(free_bytes() >> 20) + " MiB free, " + std::to_string((need + 1048575) >> 20) +
          " MiB wanted";
    return false;
}

}  // namespace basalt::kernels
