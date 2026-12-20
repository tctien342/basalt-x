// include/basalt/models/qwen4exp/arena.hpp - the LoRA arena as a memory pool for other owners (looped buffers and graphs, expert-slice
// LoRA).  The arena is a fixed set of physical 2 MiB granules a card holds from the first slot wake on (--lora-arena-mib, kernels/lora.hpp,
// serve/README.md "The LoRA adapter pool"); adapters' tables, adapter window graphs and the calls below all draw from it, so none of them
// takes room from the expert cache.  Nothing here exposes the adapters' internals.
//
// Threads: every call below runs on the engine thread between windows (the thread that calls lora_pool_map / lora_admit), because a
// short arena unloads idle adapters (drains the pipeline) and runs the owners' reclaim callbacks.  They are not safe from other threads.
// A reclaim callback runs on that same thread, may call lora_arena_free / lora_arena_graph_release, and must not call
// lora_arena_alloc / lora_arena_graph_room (refused with a reason).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::kernels {

/// An owner's reclaim: asked to free about `bytes_wanted` on card `dev` (lora_arena_free of chunks it can give up at a drained boundary);
/// returns the bytes it freed (0: nothing).
using ArenaReclaim = std::function<uint64_t(int dev, uint64_t bytes_wanted)>;

/// `bytes` (rounded up to the arena granule, ~2 MiB: chunks) of device memory on card `dev` at a fixed virtual address that stays valid until
/// lora_arena_free: one reserved VMM range mapped from arena granules (one call's range is contiguous; different calls need not be).
/// Short of free granules the arena first unloads idle unpinned adapters, least recently used first (never a pinned one or one a running
/// slot uses), then calls the owners' reclaim callbacks (the registering owner's included), then refuses: null with `*err` set to a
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

/// The engine's two hooks (set once at the start of the pool): `ensure` makes the arena of `dev` exist (carve) and says whether it does;
/// `evict_idle(dev, bytes_wanted)` unloads one idle unpinned adapter that holds tables on `dev` (LRU) and says whether it did.
struct LoraArenaHooks {
    std::function<bool(int dev)> ensure;
    std::function<bool(int dev, uint64_t bytes_wanted)> evict_idle;
};
void lora_arena_set_hooks(LoraArenaHooks hooks);

/// The room-making sequence (host only; also used by the tests): true when `free_bytes()` reaches `need`.  Idle adapters first (`evict_idle`
/// is called until it says no or the room is there), then each owner's reclaim once in order.  Otherwise false with `why` (the numbers).
inline bool arena_make_room(int dev, uint64_t need, const std::function<uint64_t()>& free_bytes,
                            const std::function<bool(uint64_t)>& evict_idle,
                            const std::vector<std::pair<std::string, ArenaReclaim>>& reclaims, std::string& why) {
    while (free_bytes() < need && evict_idle && evict_idle(need - free_bytes())) {}
    for (const auto& r : reclaims) {
        if (free_bytes() >= need) break;
        if (r.second) (void) r.second(dev, need - free_bytes());
    }
    if (free_bytes() >= need) return true;
    why = "model_busy: the arena on CUDA" + std::to_string(dev) + " has " + std::to_string(free_bytes() >> 20) + " MiB free, " +
          std::to_string((need + 1048575) >> 20) + " MiB wanted";
    return false;
}

}  // namespace basalt::kernels
