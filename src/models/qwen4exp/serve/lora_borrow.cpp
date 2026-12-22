// src/models/qwen4exp/serve/lora_borrow.cpp - a short LoRA arena borrows the expert cache's tail and gives it back (--exp lora_borrow=0: never).
// Only CUDA0 beside one peer that holds copies: every expert keeps a GPU copy, also once the lent KV slots have woken (lora_borrow.hpp).  Cache
// segments become arena granules, so the card's free memory and with it the KV's room figures do not move.  Engine thread, between windows.
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "engine.hpp"
#include "session.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::serve {
namespace {
namespace K = basalt::kernels;
constexpr int64_t kBorrowMarginMib = 64;   // cache left for what takes free VRAM later (graphs outside the arena), which a slot's wake pays
}  // namespace

// the arena of `dev` grows by `bytes` (rounded up to granules) from the cache's tail; false (nothing changed) when the budget or the driver says no
bool Engine::lora_borrow(int dev, uint64_t bytes) {
    static const bool on = basalt::core::exp_flag("lora_borrow", 1) != 0;
    const K::LoraArena a = K::lora_arena_state(dev);
    if (!on || !a.on || bytes == 0 || dev != home_dev() || !slot_lend_on || !stages.empty() || !xcache.segmented() || !peer.valid() ||
        peer.exclusive() || peer.asleep() || !xpeers.empty())
        return false;
    const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    const int64_t want = ((int64_t) bytes + gran - 1) / gran * gran;
    const auto no = [&](const std::string& why) {
        basalt::log::info("basalt serve", "lora arena: CUDA%d borrows nothing of %lld MiB: %s", dev, (long long) (want >> 20), why.c_str());
        return false;
    };
    const basalt::core::OnDevice on0(dev);   // (the free memory read and the shrink are CUDA0's, whatever card the caller was on)
    std::string e;
    if (!kv_drain(e)) return no(e);
    const KvSide sd = kv_side(0);
    // (a borrow may come from inside a graph capture: graphs that read every expert from VRAM must not lose one there)
    if (side_all_resident(sd)) return no("the card still holds every expert");
    peer.apply_pending(true);   // (the budget counts what the peer holds once its swaps have landed)
    int64_t lent = 0;   // what the slots' KV may still map
    for (const auto& u : bslot_ss[0]) lent += (int64_t) basalt::core::session_kv_grow_bytes(*u, u->max_cells);
    const int64_t room = lend_free_ >= 0 ? read_kv_vram_room(0, lend_free_) : 0;
    const int64_t mapped = xcache.mapped_bytes(), before = xcache.slots();
    const auto kept = [&](int64_t bytes) { return std::max<int64_t>(0, bytes) / gran * gran; };
    const int64_t keep = kept(mapped - want);
    // the cache once every slot has woken: that is what must hold the floor and keep every expert on a GPU
    const int64_t worst = xcache.slots_after_shrink(kept(mapped - want - wake_reserve(lent, room, kBorrowMarginMib << 20)));
    if (worst < std::max(cache_floor_slots_side(sd), split_floor_slots())) return no("the expert cache would go below its floor");
    const size_t pool = xq_across ? host_res.size() : (size_t) g.n_expert;
    if (copies_left(host_res, peer.residency(), worst, pool) < 0) return no("too few experts are held on both cards");
    if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), "lora arena", e)) return no(e);
    const bool shrunk = xcache.shrink(keep, e);
    // what the shrink took is followed from the cache itself, also after a refused one
    std::string te;
    const bool gone = cache_tail_gone(sd, te);
    const int64_t got = (int64_t) K::lora_arena_grow(dev, (uint64_t) (mapped - xcache.mapped_bytes()));
    if (!shrunk || !gone || got < want) {
        (void) K::lora_arena_give_back(dev, (uint64_t) got);
        regrow_due_ = true;
        std::string re;
        if (!cache_regrow_side(sd, re)) basalt::log::warn("basalt serve", "%s", re.c_str());
        return no(!shrunk ? e : !gone ? te : "the cache or the driver gave less than asked");
    }
    lora_borrow_hold_.needed_at = lora_now();
    res_audit("lora-borrow");
    kv_ceiling_note();
    basalt::log::info("basalt serve", "lora arena: CUDA%d borrows %lld MiB (cache %lld -> %lld slots, %lld copies left)", dev, (long long) (got >> 20),
                      (long long) before, (long long) xcache.slots(), (long long) copies_left(host_res, peer.residency(), xcache.slots(), pool));
    return true;
}

// at a tick: what was borrowed goes back to the cache once no running slot needed it for a while; idle adapters give it up (and, with no slot
// running an adapter, window graphs)
void Engine::lora_give_back(uint32_t busy) {
    const int dev = home_dev();
    const K::LoraArena a = K::lora_arena_state(dev);
    if (a.borrowed == 0) return;
    uint64_t idle = 0;
    for (int bit = 0; bit < LoraPool::kBits; ++bit) {
        if (!lora_pool_.live(bit) || lora_pool_.at(bit).pinned || lora_pool_.at(bit).hidden || ((busy >> bit) & 1u)) continue;
        for (const K::LoraDevBytes& d : K::lora_pool_devices(bit))
            if (d.dev == dev) idle += d.mapped;
    }
    if (!lora_borrow_hold_.due(borrow_needed(a.borrowed, a.free, idle, a.graphs, busy != 0), lora_now())) return;
    const auto fb = [&]() -> uint64_t { return K::lora_arena_state(dev).free; };
    const auto ev = [&](uint64_t) {
        const int v = lora_victim_on(dev, busy, 0);
        std::string ue;
        return v >= 0 && lora_unload_bit(v, "borrowed memory goes back", ue);
    };
    std::function<bool(uint64_t)> gg;
    if (busy == 0) gg = [&](uint64_t bytes) { std::string ge; return lora_graph_give(dev, fb() + bytes, ge); };
    std::string why;
    (void) K::arena_make_room(dev, a.borrowed, fb, ev, nullptr, gg, [&](uint64_t bytes) { return K::lora_arena_reclaim(dev, bytes); }, why);
    std::string e;
    const basalt::core::OnDevice on0(dev);
    if (!kv_drain(e)) return;   // (the next tick tries again)
    const int64_t before = xcache.slots();
    const uint64_t gave = K::lora_arena_give_back(dev, a.borrowed);
    if (gave == 0) return;
    regrow_due_ = true;
    room_take();
    kv_ceiling_note();
    basalt::log::info("basalt serve", "lora arena: CUDA%d gives back %llu MiB (cache %lld -> %lld slots, %llu MiB still borrowed)", dev,
                      (unsigned long long) (gave >> 20), (long long) before, (long long) xcache.slots(),
                      (unsigned long long) (K::lora_arena_state(dev).borrowed >> 20));
}

}  // namespace basalt::models::qwen4exp::serve
