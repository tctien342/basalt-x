// src/models/qwen4exp/serve/lora_pool.cpp - the engine's side of the LoRA adapter pool (`--lora-lazy`): load on the first request that
// names an adapter, unload when idle or when a load needs the room, `LORA` commands, hot ADD and RETIRE.  The decisions are
// lora_pool.hpp's; the tables' memory is kernels/lora.hpp's (one reserved address range per adapter and device, so the
// captured graphs' kernel parameters never change); the room comes from graph_room_side like the KV's and the graphs'.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/lora_read.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"
#include "session.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <sstream>

namespace basalt::models::qwen4exp::serve {
namespace {
using basalt::model::Result;
using basalt::model::Status;
namespace K = basalt::kernels;

Result refuse(const std::string& why) { return {Status::Refused, why}; }
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
constexpr int64_t kArenaKeepFreeMib = 128;   // the carve leaves at least this free on its card
constexpr int64_t kArenaDefaultMib[2] = {256, 112};   // CUDA0, CUDA1 (further cards: the last)
// the free MiB of a card, read on that card
int64_t free_mib(int dev) {
    const basalt::core::OnDevice on(dev);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return (int64_t) (free_b >> 20);
}
uint64_t need_mib(uint64_t b) { return b >> 20; }
// --lora-arena-mib "A" (every card) or "A,B" (CUDA0, CUDA1): MiB; empty = the defaults.  False on a bad value.
bool parse_arena(const std::string& s, std::vector<uint64_t>& out) {
    out.clear();
    if (s.empty()) {
        out = {(uint64_t) kArenaDefaultMib[0] << 20, (uint64_t) kArenaDefaultMib[1] << 20};
        return true;
    }
    std::istringstream in(s);
    std::string part;
    while (std::getline(in, part, ',')) {
        if (part.empty() || part.size() > 6 || part.find_first_not_of("0123456789") != std::string::npos) return false;
        out.push_back((uint64_t) std::stoull(part) << 20);
    }
    if (out.empty() || out.size() > 2) return false;
    if (out.size() == 1) out.push_back(out[0]);
    return true;
}
uint64_t total_bytes(const std::vector<K::LoraDevBytes>& v) {
    uint64_t n = 0;
    for (const auto& d : v) n += d.bytes;
    return n;
}
}  // namespace

int Engine::init_lora_pool() {
    if (!K::lora_pool_enabled()) return 0;
    lora_t0_ = lora_tick_at_ = Clock::now();
    const std::vector<std::string> names = K::lora_names();
    const uint32_t runnable = K::lora_runnable_mask();
    const uint32_t hidden = o.loop_hidden_bits();
    uint64_t loaded_b = 0, unloaded_b = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        const std::vector<K::LoraDevBytes> devs = K::lora_pool_devices((int) i);
        uint64_t bytes = 0, mapped = 0;
        for (const auto& d : devs) { bytes += d.bytes; mapped += d.mapped; }
        const bool runs = (((runnable | hidden) >> i) & 1u) != 0, hid = ((hidden >> i) & 1u) != 0;
        const bool pin = hid || std::find(o.lora_pin.begin(), o.lora_pin.end(), names[i]) != o.lora_pin.end();
        const bool loaded = runs && mapped >= bytes;
        if (runs && pin && !loaded) {
            basalt::log::error("basalt serve", "lora %s: pinned but not loaded at the start", names[i].c_str());
            return 1;
        }
        const int bit = lora_pool_.adopt(names[i], o.lora_files[i].second, runs, loaded, pin, hid, bytes, 0.0);
        LoraPool::Entry& en = lora_pool_.at(bit);
        en.modules = K::lora_pool_modules(bit, en.kinds);
        (loaded ? loaded_b : unloaded_b) += bytes;
    }
    if (!parse_arena(o.lora_arena_mib, lora_arena_cfg_)) {
        basalt::log::error("basalt serve", "--lora-arena-mib '%s': want MiB as A or A,B (CUDA0, CUDA1)", o.lora_arena_mib.c_str());
        return 1;
    }
    lora_pool_on_ = true;
    K::lora_arena_set_hooks({[this](int) { lora_arena_carve_once(); return lora_arena_done_; },
                             [this](int dev, uint64_t) { return lora_arena_evict(dev); },
                             [this](int dev, uint64_t bytes) { return lora_borrow(dev, bytes); },
                             [this](int dev, uint64_t want) { std::string e; return lora_graph_give(dev, K::lora_arena_state(dev).free + want, e); }});
    K::lora_xl_set_reclaim([this](int dev, uint64_t bytes) { return lora_xl_reclaim(dev, bytes); });
    lora_arena_refuse_oversize();
    lora_publish();
    basalt::log::info("basalt serve", "lora pool: %zu adapters, %.1f MiB loaded at the start, %.1f MiB on demand; idle unload after %d s",
                      names.size(), (double) loaded_b / 1048576.0, (double) unloaded_b / 1048576.0, o.lora_idle_s);
    return 0;
}

// ---- the arena.  Physical granules per card, held once (K::lora_arena_carve) before anything counts the card's free memory as the start's
// headroom (the first slot wake's lend_free_), so a table or an adapter window graph never takes room from the expert cache: the cache's
// layout does not depend on which adapters were loaded.  The size is --lora-arena-mib (pinned adapters' tables count in it); the carve
// leaves at least kArenaKeepFreeMib free on the card.

uint64_t Engine::lora_arena_limit(int dev) const {
    if (const K::LoraArena a = K::lora_arena_state(dev); a.on) return a.total - a.borrowed;
    return lora_arena_cfg_.empty() ? 0 : lora_arena_cfg_[(size_t) std::min(dev, 1)];
}

// a registered adapter whose tables on some card exceed that card's arena can never load: it is listed as not runnable, with the reason
void Engine::lora_arena_refuse_oversize() {
    bool any = false;
    for (int bit = 0; bit < LoraPool::kBits; ++bit) {
        if (!lora_pool_.live(bit) || !lora_pool_.at(bit).runnable) continue;
        for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {
            // (without a layer split another card's module tables are the prompt split's only: the adapter serves without them)
            const uint64_t need = stages.empty() && d.dev != home_dev() ? d.xl : d.bytes;
            if (need <= lora_arena_limit(d.dev)) continue;
            lora_pool_.at(bit).runnable = false;
            any = true;
            basalt::log::warn("basalt serve", "lora %s: refused, its tables need %llu MiB on CUDA%d and the arena holds %llu MiB (--lora-arena-mib)",
                              lora_pool_.at(bit).name.c_str(), (unsigned long long) (need >> 20), d.dev, (unsigned long long) (lora_arena_limit(d.dev) >> 20));
            break;
        }
    }
    if (any && lora_arena_done_) lora_publish();
}

void Engine::lora_arena_carve_once() {
    if (!lora_pool_on_ || lora_arena_done_) return;
    lora_arena_done_ = true;
    std::vector<int> devs;   // the cards that run modules of some adapter
    for (int bit = 0; bit < LoraPool::kBits; ++bit)
        if (lora_pool_.live(bit))
            for (const K::LoraDevBytes& d : K::lora_pool_devices(bit))
                if (std::find(devs.begin(), devs.end(), d.dev) == devs.end()) devs.push_back(d.dev);
    std::sort(devs.begin(), devs.end());
    std::string line;
    for (const int dev : devs) {
        const int64_t head = free_mib(dev);   // (the free memory at the carve: what the base consumers left)
        uint64_t want = lora_arena_cfg_[(size_t) std::min(dev, 1)];
        const uint64_t cap = (uint64_t) std::max<int64_t>(0, head - kArenaKeepFreeMib) << 20;
        if (want > cap) {
            basalt::log::warn("basalt serve", "lora arena on CUDA%d: %llu MiB asked, %lld MiB free leave %llu MiB after the %lld MiB floor", dev,
                              (unsigned long long) (want >> 20), (long long) head, (unsigned long long) (cap >> 20), (long long) kArenaKeepFreeMib);
            want = cap;
        }
        std::string e;
        const uint64_t got = K::lora_arena_carve(dev, want, e);
        if (!e.empty()) basalt::log::warn("basalt serve", "lora arena on CUDA%d: %s", dev, e.c_str());
        line += (line.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(dev) + " " + std::to_string(got >> 20) + " MiB";
        lora_arena_head_ += (lora_arena_head_.empty() ? "" : "/") + std::to_string(head);
    }
    basalt::log::info("basalt serve", "lora arena: %s (headroom %s MiB)", line.c_str(), lora_arena_head_.c_str());
    lora_arena_refuse_oversize();   // (a card that could not give what was asked)
}

// the least lately used loaded adapter that holds tables on `dev` and is neither pinned, hidden, in `busy` nor `protect`: -1 when none (an adapter
// that holds nothing on `dev` would free nothing there)
int Engine::lora_victim_on(int dev, uint32_t busy, uint32_t protect) {
    uint32_t skip = 0;
    for (;;) {
        const int v = lora_pool_.victim(busy | skip, protect);
        if (v < 0) return -1;
        for (const K::LoraDevBytes& d : K::lora_pool_devices(v))
            if (d.dev == dev && d.mapped > 0) return v;
        skip |= 1u << v;
    }
}

// one idle adapter that holds tables on `dev` (least recently used, not pinned, not hidden, not one a slot ran at the last admission or tick)
// goes, for another owner's alloc; false when none can.  Engine thread, between windows, like every unload.
bool Engine::lora_arena_evict(int dev) {
    const int v = lora_victim_on(dev, lora_busy_, 0);
    std::string e;
    return v >= 0 && lora_unload_bit(v, "room for another arena owner", e);
}

// The arena is short and no idle adapter can go: the adapter window graphs alive on `dev` hold arena granules too (they are per window class, not per
// adapter, so they outlive the adapters that made them), so the least lately used ones are destroyed, the pipeline drained first, until the arena's
// free bytes reach `need_free`; each captures again on its next use.  True when some granules came back.
bool Engine::lora_graph_give(int dev, uint64_t need_free, std::string& e) {
    const uint64_t before = K::lora_arena_state(dev).free;
    bool drained = false;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        if (stage_device((size_t) k) != dev || lora_graph_alive(k) == 0) continue;
        if (!drained && !(drained = kv_drain(e))) return false;
        for (bool more = true; more && K::lora_arena_state(dev).free < need_free;) {
            more = false;
            for (basalt::core::Verifier* v : lora_side_verifiers(k)) {
                if (K::lora_arena_state(dev).free >= need_free || !v->lora_give_graph()) continue;
                more = true;
                lora_graph_sync(k);
            }
        }
    }
    const uint64_t after = K::lora_arena_state(dev).free;
    if (after > before)
        basalt::log::info("basalt serve", "lora: adapter window graphs on CUDA%d give back %llu MiB (a table load needs room)", dev, (unsigned long long) ((after - before) >> 20));
    return after > before;
}

// the arena per card in the LORA status: what holds it (loaded adapters, adapter window graphs, other owners) in MiB
std::string Engine::lora_arena_json() {
    std::vector<int> devs;
    for (int bit = 0; bit < LoraPool::kBits; ++bit)
        if (lora_pool_.live(bit))
            for (const K::LoraDevBytes& d : K::lora_pool_devices(bit))
                if (std::find(devs.begin(), devs.end(), d.dev) == devs.end()) devs.push_back(d.dev);
    std::sort(devs.begin(), devs.end());
    std::string s = "[";
    for (const int dev : devs) {
        const K::LoraArena a = K::lora_arena_state(dev);
        if (!a.on) continue;
        std::string owners;
        const auto add = [&](const std::string& name, const char* kind, uint64_t bytes) {
            owners += std::string(owners.empty() ? "" : ",") + "{\"name\":\"" + name + "\",\"kind\":\"" + kind + "\",\"mib\":" + std::to_string(bytes >> 20) + "}";
        };
        for (int bit = 0; bit < LoraPool::kBits; ++bit) {
            if (!lora_pool_.live(bit)) continue;
            for (const K::LoraDevBytes& d : K::lora_pool_devices(bit))
                if (d.dev == dev && d.mapped > 0) add(lora_pool_.at(bit).name, "adapter", d.mapped);
        }
        if (a.graphs > 0) add("adapter-window-graphs", "graph", a.graphs);
        for (const K::LoraArenaOwner& o : K::lora_arena_owners(dev)) add(o.name, o.kind.c_str(), o.bytes);
        s += std::string(s.size() > 1 ? "," : "") + "{\"dev\":" + std::to_string(dev) + ",\"total_mib\":" + std::to_string(a.total >> 20) +
             ",\"free_mib\":" + std::to_string(a.free >> 20) + ",\"borrowed_mib\":" + std::to_string(a.borrowed >> 20) + ",\"owners\":[" + owners + "]}";
    }
    return s + "]";
}

std::vector<basalt::core::Verifier*> Engine::lora_side_verifiers(int side) {
    if (side <= 0) return {&ver, &ver_same, &ver_b};
    return {&stages[(size_t) side - 1]->ver, &stages[(size_t) side - 1]->ver_b};
}

// the device memory the adapter window graphs alive on `side` took
uint64_t Engine::lora_graph_alive(int side) {
    uint64_t alive = 0;
    for (basalt::core::Verifier* v : lora_side_verifiers(side)) alive += v->lora_graph_bytes();
    return alive;
}

// an adapter window graph about to be captured on `side`: the arena must be able to hold the graphs alive plus this one (short of that it
// borrows from the expert cache, and failing that the caller gives up its least lately used graph and asks again).  Nothing is taken yet: the capture allocates, then lora_graph_sync releases
// as many arena granules as the graph measured, so the card's free memory ends where it began.
bool Engine::lora_graph_room_side(int side, uint64_t bytes, std::string& e) {
    lora_arena_carve_once();
    const int dev = stage_device((size_t) side);
    const uint64_t want = lora_graph_alive(side) + bytes;
    if (K::lora_arena_fits_graphs(dev, want)) return true;
    const K::LoraArena a = K::lora_arena_state(dev);
    if (lora_borrow(dev, want - a.graphs - a.free)) return true;
    e = "no room in the LoRA arena on CUDA" + std::to_string(dev) + " for an adapter window graph";
    return false;
}

// (after a capture and at a tick) the arena's graph charge follows the graphs that are alive: a captured graph's pages leave the arena,
// an evicted or dropped one's come back
void Engine::lora_graph_sync(int side) {
    if (!lora_arena_done_) return;
    for (int k = 0; k <= (int) stages.size(); ++k)
        if (side < 0 || side == k) (void) K::lora_arena_graphs(stage_device((size_t) k), lora_graph_alive(k));
}

void Engine::lora_publish() { K::lora_register(lora_pool_.names(), lora_pool_.requestable()); }

std::vector<basalt::core::Verifier*> Engine::lora_verifiers() {
    std::vector<basalt::core::Verifier*> v{&ver, &ver_same, &ver_b};
    for (auto& st : stages) {
        v.push_back(&st->ver);
        v.push_back(&st->ver_b);
    }
    return v;
}

std::string Engine::lora_devices(int bit) {
    std::string s;
    for (const auto& d : K::lora_pool_devices(bit))
        s += (s.empty() ? "" : ",") + std::to_string(d.dev) + ":" + std::to_string(d.mapped) + "/" + std::to_string(d.bytes);
    return s;
}

// ---- the routed experts' slice pools (--xlora-cache-mib) in the arena: they start at their minimum with the adapter, grow from free granules and give
// granules back to a load that finds the arena short.  A reserve stays free for adapter window graphs.
constexpr int64_t kXlKeepFreeMib = 16;
constexpr double kXlGrowIdleS = 30.0;   // an idle adapter is unloaded to make room for a pool's growth only after this long

// the arena's reclaim for the slice pools (an adapter load or another owner needs room): the pipeline drains, the pools shrink toward their minimum
// (the last, coldest slots go; their table entries return to the host); the bytes freed
uint64_t Engine::lora_xl_reclaim(int dev, uint64_t bytes) {
    std::string e;
    if (K::lora_xl_shrinkable(dev) == 0 || !kv_drain(e)) return 0;
    const uint64_t got = K::lora_xl_shrink(dev, bytes, e);
    if (!e.empty()) basalt::log::warn("basalt serve", "lora: %s", e.c_str());
    if (got != 0)
        basalt::log::info("basalt serve", "lora: expert slice pool on CUDA%d shrinks by %llu MiB to %llu MiB (the arena needs room)", dev, (unsigned long long) (got >> 20),
                          (unsigned long long) (K::lora_xl_pool_bytes(dev) >> 20));
    return got;
}

// at a tick: each card's pools grow toward their size from the arena's free granules above the reserve; with none free the least lately used adapter
// idle for kXlGrowIdleS (not an expert adapter, with tables on this card) is unloaded first, one per card and tick
void Engine::lora_xl_resize(uint32_t busy) {
    for (uint32_t m = K::lora_xl_growable(); m != 0; m &= m - 1) {
        const int dev = __builtin_ctz(m);
        if (K::lora_arena_state(dev).borrowed != 0) continue;   // (borrowed room is not for slices to grow into)
        const uint64_t keep = (uint64_t) kXlKeepFreeMib << 20;
        std::string e;
        if (K::lora_arena_state(dev).free <= keep) {
            uint32_t protect = K::lora_xl_bits();
            for (int bit = 0; bit < LoraPool::kBits; ++bit) {
                bool here = false;
                for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) here = here || (d.dev == dev && d.mapped > 0);
                if (!here) protect |= 1u << bit;
            }
            const double now = lora_now();
            int v = -1;
            for (uint32_t c = lora_pool_.idle(now, kXlGrowIdleS, busy | protect); c != 0; c &= c - 1) {
                const int bit = __builtin_ctz(c);
                if (v < 0 || lora_pool_.at(bit).last_used < lora_pool_.at(v).last_used) v = bit;
            }
            if (v < 0 || !lora_unload_bit(v, "room for expert slices", e)) continue;
            if (K::lora_arena_state(dev).free <= keep) continue;
        }
        const auto t0 = Clock::now();
        if (!kv_drain(e)) {
            basalt::log::warn("basalt serve", "lora: %s", e.c_str());
            continue;
        }
        const double drain_ms = ms_since(t0);
        const uint64_t got = K::lora_xl_grow(dev, keep, e);
        if (!e.empty()) basalt::log::warn("basalt serve", "lora: %s", e.c_str());
        if (got != 0)
            basalt::log::info("basalt serve", "lora: expert slice pool on CUDA%d grows by %llu MiB to %llu MiB (drain %.2f ms)", dev, (unsigned long long) (got >> 20),
                              (unsigned long long) (K::lora_xl_pool_bytes(dev) >> 20), drain_ms);
    }
}

// ---- load and unload

// A request's adapters that are not loaded: each takes room on every device that runs it (the expert cache gives it, then the least
// recently used idle adapter), then its tables are backed and filled.  The calling request waits.
bool Engine::lora_load_bit(int bit, uint32_t busy, uint32_t protect, Clock::time_point since, std::string& e) {
    const std::string name = lora_pool_.at(bit).name;
    const auto t0 = Clock::now();
    std::vector<int> mapped_devs;
    uint64_t bytes = 0;
    std::string where;   // "MiB on CUDAd" per device
    const auto undo = [&] {
        std::string ignore;
        for (const int d : mapped_devs) {
            const basalt::core::OnDevice on(d);
            (void) K::lora_pool_unmap(bit, d, ignore);
        }
    };
    lora_arena_carve_once();
    for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {
        if (d.mapped >= d.bytes) continue;
        const uint64_t need = d.bytes - d.mapped;
        // the table comes out of the card's arena.  Short of free granules the room is made in this order: the least lately used idle adapters, then the
        // expert cache (lora_borrow), then adapter window graphs (LRU), then other owners' reclaim; short of that the request is refused (model_busy),
        // never the engine
        std::string why, ue;
        bool unload_failed = false;
        const auto fb = [&]() -> uint64_t { return K::lora_arena_state(d.dev).free; };
        const auto ev = [&](uint64_t) {
            const int v = lora_victim_on(d.dev, busy, protect | (1u << bit));
            if (v < 0) return false;
            unload_failed = !lora_unload_bit(v, ("room for " + name).c_str(), ue);
            return !unload_failed;
        };
        const auto bw = [&](uint64_t want) { return lora_borrow(d.dev, want); };
        const auto gg = [&](uint64_t want) { std::string ge; return lora_graph_give(d.dev, fb() + want, ge); };
        const auto rc = [&](uint64_t want) { return K::lora_arena_reclaim(d.dev, want); };
        const auto map = [&](uint64_t room, bool tables) {
            bool ok = K::lora_arena_state(d.dev).on || (why = "the arena on CUDA" + std::to_string(d.dev) + " is not held", false);
            ok = ok && K::arena_make_room(d.dev, room, fb, ev, bw, gg, rc, why);
            if (ok) {
                const basalt::core::OnDevice on(d.dev);
                ok = K::lora_pool_map(bit, d.dev, why, tables);
            }
            return ok;
        };
        bool ok = map(need, true);
        // without a layer split another card's module tables are the prompt split's only: short there, the adapter serves without them and its
        // long prompts read on CUDA0 alone (the routed experts' slices are still needed there)
        if (!ok && !unload_failed && stages.empty() && d.dev != home_dev()) {
            basalt::log::info("basalt serve", "lora %s: no prompt-split tables on CUDA%d (%s): long prompts with it read on CUDA0", name.c_str(), d.dev, why.c_str());
            ok = d.xl <= d.mapped || map(d.xl - d.mapped, false);
            if (ok) {
                if (d.xl > d.mapped) {
                    mapped_devs.push_back(d.dev);
                    bytes += d.xl;
                    where += (where.empty() ? "" : ", ") + std::to_string(need_mib(d.xl - d.mapped)) + " MiB on CUDA" + std::to_string(d.dev);
                }
                continue;
            }
        }
        if (!ok) {
            undo();
            e = unload_failed ? ue : "model_busy: no room for adapter " + name + " (" + why + ")";
            return false;
        }
        mapped_devs.push_back(d.dev);
        bytes += d.bytes;
        where += (where.empty() ? "" : ", ") + std::to_string(need_mib(need)) + " MiB on CUDA" + std::to_string(d.dev);
    }
    const double ms = ms_since(t0), waited = ms_since(since);
    lora_pool_.note_loaded(bit, ms, waited, total_bytes(K::lora_pool_devices(bit)), lora_now());
    std::string used;   // the arenas after the load: used of total, per card
    for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {
        const K::LoraArena a = K::lora_arena_state(d.dev);
        used += (used.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(d.dev) + " " + std::to_string((a.total - a.free - a.graphs - a.external) >> 20) + " of " +
                std::to_string(a.total >> 20);
    }
    basalt::log::info("basalt serve", "lora %s: loaded %.1f MiB (%s) in the arena (used %s MiB) in %.1f ms (waited %.1f ms)", name.c_str(),
                      (double) bytes / 1048576.0, where.c_str(), used.c_str(), ms, waited);
    return true;
}

// the tables of `bit` unmapped on every device; nothing may read them: the pipeline lands and every card is idle first
static bool unmap_all(int bit, std::string& e, const std::function<bool(std::string&)>& drain) {
    const std::vector<K::LoraDevBytes> devs = K::lora_pool_devices(bit);
    bool any = false;
    for (const auto& d : devs) any = any || d.mapped > 0;
    if (!any) return true;
    if (!drain(e)) return false;
    for (const auto& d : devs) {
        if (d.mapped == 0) continue;
        const basalt::core::OnDevice on(d.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("lora: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        if (!K::lora_pool_unmap(bit, d.dev, e)) return false;
    }
    return true;
}

bool Engine::lora_unload_bit(int bit, const char* why, std::string& e) {
    const LoraPool::Entry& en = lora_pool_.at(bit);
    if (en.state != LoraPool::State::loaded) return true;
    if (en.pinned || en.hidden) { e = "lora " + en.name + " is pinned"; return false; }
    const uint64_t b = en.bytes;
    const std::string name = en.name;
    if (!unmap_all(bit, e, [this](std::string& er) { return kv_drain(er); })) return false;
    lora_pool_.note_unloaded(bit);
    basalt::log::info("basalt serve", "lora %s: unloaded %.1f MiB (%s)", name.c_str(), (double) b / 1048576.0, why);
    return true;
}

// ---- admission and upkeep

Result Engine::lora_admit(uint32_t want, uint32_t busy) {
    if (!lora_pool_on_) return {};
    const auto since = Clock::now();
    const LoraPool::Admit a = lora_pool_.admit(want);
    if (a.bad != 0) return refuse("lora: the request names an adapter that is retired or cannot run");
    lora_pool_.touch(want, lora_now());
    lora_busy_ = busy | want;   // (what a running slot or the request being admitted may read: other owners' evictions spare it)
    for (int bit = 0; bit < LoraPool::kBits; ++bit) {
        if (!((a.load >> bit) & 1u)) continue;
        std::string e;
        if (!lora_load_bit(bit, busy, want, since, e)) return refuse("lora: " + e);
    }
    // an adapter loaded without its prompt-split tables gets them once the arena has that much free
    for (uint32_t m = want & lora_pool_.loaded(); m != 0; m &= m - 1) {
        const int bit = __builtin_ctz(m);
        for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {
            if (d.mapped >= d.bytes || K::lora_arena_state(d.dev).free < d.bytes - d.mapped) continue;
            const basalt::core::OnDevice on(d.dev);
            std::string why;
            if (!K::lora_pool_map(bit, d.dev, why)) basalt::log::warn("basalt serve", "lora: %s", why.c_str());
        }
    }
    return {};
}

void Engine::lora_retire_end(int bit, basalt::model::ModelSession::LoraRetired& done) {
    const std::string name = lora_pool_.at(bit).name;
    std::string e;
    if (!unmap_all(bit, e, [this](std::string& er) { return kv_drain(er); })) {
        basalt::log::warn("basalt serve", "lora %s: retire waits (%s)", name.c_str(), e.c_str());
        return;
    }
    const bool kv = ((K::lora_kv_mask() >> bit) & 1u) != 0;
    K::lora_pool_forget(bit);
    lora_pool_.freed(bit);
    // the decision roots read with it: they are matched by mask bit, which another adapter may take
    const auto with_it = [bit](const std::unique_ptr<DecisionRoot>& r) { return r != nullptr && ((r->lora >> bit) & 1u) != 0; };
    std::erase_if(dec_roots_, with_it);
    for (std::unique_ptr<DecisionRoot>* r : {&dec_new_, &dec_part_})
        if (with_it(*r)) r->reset();
    lora_publish();
    done.bits |= 1u << bit;
    if (kv) done.kv |= 1u << bit;
    basalt::log::info("basalt serve", "lora %s: retired, bit %d is free", name.c_str(), bit);
}

void Engine::lora_tick(uint32_t busy, basalt::model::ModelSession::LoraRetired& done) {
    lora_tick_at_ = Clock::now() + std::chrono::seconds(1);
    const double now = lora_now();
    lora_pool_.touch(busy, now);
    lora_busy_ = busy;
    lora_graph_sync();
    loop_tick();   // (q4n-aloop: the lazy loop's idle unload rides this tick)
    for (uint32_t m = lora_pool_.idle(now, (double) o.lora_idle_s, busy); m != 0; m &= m - 1) {
        std::string e;
        const int bit = __builtin_ctz(m);
        char why[48];
        std::snprintf(why, sizeof why, "idle %.0f s", now - lora_pool_.at(bit).last_used);
        if (!lora_unload_bit(bit, why, e)) basalt::log::warn("basalt serve", "lora: %s", e.c_str());
    }
    for (uint32_t m = lora_pool_.retire_ready(busy); m != 0; m &= m - 1) lora_retire_end(__builtin_ctz(m), done);
    lora_give_back(busy);
    lora_xl_resize(busy);
    if (K::lora_xl_prepare() > 0) {   // the routed experts' VRAM slice caches: promote the hottest slices (the pipeline drains first, as for an unload)
        std::string e;
        int moved = 0;
        const auto t0 = Clock::now();
        const bool drained = kv_drain(e);
        const double drain_ms = ms_since(t0);
        const auto t1 = Clock::now();
        if (!drained || !K::lora_xl_apply(e, &moved)) basalt::log::warn("basalt serve", "lora: %s", e.c_str());
        else basalt::log::info("basalt serve", "lora: expert slices: moved %d slices, drain %.2f ms, copy %.2f ms; since the last apply: %s", moved, drain_ms,
                               ms_since(t1), K::lora_xl_round_stats().c_str());
    }
}

// ---- the LORA command

std::string Engine::lora_status() {
    LoraPool tmp;   // (without the pool: the kernels' names, every runnable adapter loaded)
    const LoraPool* p = &lora_pool_;
    if (!lora_pool_on_) {
        const std::vector<std::string> names = K::lora_names();
        for (size_t i = 0; i < names.size(); ++i) {
            const bool runs = ((K::lora_runnable_mask() >> i) & 1u) != 0;
            tmp.adopt(names[i], i < o.lora_files.size() ? o.lora_files[i].second : std::string(), runs, runs, true, false, 0, 0);
        }
        p = &tmp;
    }
    const double now = lora_now();
    std::string s = std::string("{\"lazy\":") + (lora_pool_on_ ? "true" : "false") + ",\"idle_s\":" + std::to_string(o.lora_idle_s) +
                    ",\"graph_drops\":" + std::to_string(lora_graph_drops_) + ",\"adapters\":[";
    bool first = true;
    for (int i = 0; i < p->size(); ++i) {
        if (!p->live(i)) continue;
        s += (first ? "" : ",") + p->json(i, now, lora_pool_on_ ? lora_devices(i) : std::string());
        first = false;
    }
    return s + "],\"arena\":" + (lora_pool_on_ && lora_arena_done_ ? lora_arena_json() : std::string("[]")) + ",\"expert_slices\":" + K::lora_xl_status() + "}";
}

Result Engine::lora_command(const std::string& args, uint32_t busy, std::string& reply, basalt::model::ModelSession::LoraRetired& done) {
    std::istringstream in(args);
    std::string verb, name, file, extra;
    in >> verb >> name >> file >> extra;
    for (char& c : verb) c = (char) std::toupper((unsigned char) c);
    lora_busy_ = busy;
    if (verb.empty()) {
        reply = lora_status();
        return {};
    }
    if (!lora_pool_on_) return refuse("LORA " + verb + ": the engine runs without --lora-lazy");
    if (verb == "ADD") return lora_add(name, file, extra == "pin", reply);
    const int bit = lora_pool_.find(name);
    if (bit < 0) return refuse("LORA " + verb + ": no adapter " + name);
    const LoraPool::Entry& en = lora_pool_.at(bit);
    if (verb == "LOAD") {
        if (!(lora_pool_.requestable() & (1u << bit))) return refuse("LORA LOAD: " + name + " cannot be loaded (retiring, hidden or not runnable)");
        if (en.state == LoraPool::State::loaded) { reply = "OK " + name + " already loaded"; return {}; }
        const auto since = Clock::now();
        std::string e;
        if (!lora_load_bit(bit, busy, 0, since, e)) return refuse("LORA LOAD: " + e);
        char b[96];
        std::snprintf(b, sizeof b, "OK loaded %s bit %d in %.1f ms", name.c_str(), bit, lora_pool_.at(bit).last_load_ms);
        reply = b;
        return {};
    }
    if (verb == "UNLOAD") {
        if ((busy >> bit) & 1u) return refuse("LORA UNLOAD: a running slot uses " + name);
        if (en.pinned || en.hidden) return refuse("LORA UNLOAD: " + name + " is pinned");
        std::string e;
        if (!lora_unload_bit(bit, "command", e)) return refuse("LORA UNLOAD: " + e);
        reply = "OK unloaded " + name + " bit " + std::to_string(bit);
        return {};
    }
    if (verb == "RETIRE") {
        std::string e;
        if (!lora_pool_.retire(bit, e)) return refuse("LORA RETIRE: " + e);
        lora_publish();   // (no request may name it from now on)
        if (lora_pool_.retire_ready(busy) & (1u << bit)) {
            lora_retire_end(bit, done);
            reply = (done.bits >> bit) & 1u ? "OK retired " + name + " bit " + std::to_string(bit) + " free" : "OK retiring " + name + " (the unload failed: retried every second)";
        } else {
            reply = "OK retiring " + name + " bit " + std::to_string(bit) + ": it ends when the slots that run it do";
        }
        return {};
    }
    return refuse("LORA: unknown command " + verb + " (LOAD, UNLOAD, ADD, RETIRE)");
}

// ADD: read and check the file like --lora, take the lowest free bit, register its tables (the layouts change), drop the captured graphs
// that carry the old ones.  The adapter starts unloaded (`pin`: loaded now and kept).
Result Engine::lora_add(const std::string& name, const std::string& file, bool pin, std::string& reply) {
    if (name.empty() || file.empty()) return refuse("LORA ADD <name> <file> [pin]");
    for (const char c : name)
        if (!(std::isalnum((unsigned char) c) || c == '-' || c == '_' || c == '.')) return refuse("LORA ADD: the name takes letters, digits, '-', '_', '.'");
    std::string e;
    const int bit = lora_pool_.add_bit(name, e, K::rope_profile_count() == 3 ? 28 : LoraPool::kAddBits);
    if (bit < 0) return refuse("LORA ADD: " + e);
    basalt::models::qwen4exp::lora::Read r;
    if (const std::string why = basalt::models::qwen4exp::lora::read(g, name, file, bit, -1, r); !why.empty()) return refuse("LORA ADD " + name + ": " + why);
    if (!r.runnable) return refuse("LORA ADD " + name + ": this build does not run " + r.not_run);
    std::vector<K::LoraModuleHost> mods = std::move(r.layers);
    std::vector<int64_t> layers, xl_layers;   // (xl_layers: the layers with routed-expert modules, which a stage must run on every tier)
    for (const K::LoraModuleHost& m : mods) {
        layers.push_back(m.layer);
        if (m.kind >= 14) xl_layers.push_back(m.layer);
    }
    for (K::LoraHeadHost& h : r.heads) {
        K::LoraModuleHost m;
        m.kind = 0; m.layer = -1; m.bit = bit; m.rank = h.rank; m.in = (int) g.n_embd; m.out = (int) r.head_vocab; m.scale = h.scale;
        m.a = std::move(h.a);
        m.b = std::move(h.b);
        m.x = std::move(h.x);
        mods.push_back(std::move(m));
    }
    const std::vector<basalt::core::Verifier*> vs = lora_verifiers();
    for (basalt::core::Verifier* v : vs)
        if (!v->lora_accepts(layers, e) || !v->lora_accepts(xl_layers, e, true)) return refuse("LORA ADD " + name + ": " + e);
    if (!kv_drain(e)) return refuse("LORA ADD " + name + ": " + e);   // no window or prompt chunk is in flight from here
    bool changed = false;
    const bool ok = K::lora_pool_add(std::move(mods), bit, e, changed);
    if (changed) {   // the layouts moved (also on a failure that put them back): every graph that carries them recaptures on its next use
        for (basalt::core::Verifier* v : vs) {
            v->lora_refresh();
            v->lora_drop_graphs();
        }
        ++lora_graph_drops_;
    }
    if (!ok) return refuse("LORA ADD " + name + ": " + e);
    for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {   // registration: the arena of every card it runs on must hold it
        if (d.bytes <= lora_arena_limit(d.dev)) continue;
        K::lora_pool_forget(bit);
        return refuse("LORA ADD " + name + ": its tables need " + std::to_string(d.bytes >> 20) + " MiB on CUDA" + std::to_string(d.dev) +
                      " and the arena holds " + std::to_string(lora_arena_limit(d.dev) >> 20) + " MiB (--lora-arena-mib)");
    }
    const uint64_t bytes = total_bytes(K::lora_pool_devices(bit));
    o.lora_digest[(size_t) bit] = r.digest;
    lora_pool_.add(bit, name, file, true, pin, bytes, lora_now());
    LoraPool::Entry& en = lora_pool_.at(bit);
    en.modules = K::lora_pool_modules(bit, en.kinds);
    lora_publish();
    basalt::log::info("basalt serve", "lora %s: added as bit %d (%zu modules, %.1f MiB when loaded); the adapter graphs recapture on use", name.c_str(), bit,
                      r.modules, (double) bytes / 1048576.0);
    reply = "OK added " + name + " bit " + std::to_string(bit) + " bytes " + std::to_string(bytes);
    if (pin) {
        if (lora_load_bit(bit, 0, 0, Clock::now(), e)) reply += " pinned+loaded";
        else {
            lora_pool_.at(bit).pinned = false;
            reply += " (the pin load failed: " + e + ")";
        }
    }
    return {};
}

// ---- the session's side
uint32_t Session::lora_mask() const { return e_.stage_state(0, b_).lora; }
bool Session::lora_pool() const { return e_.lora_pool_on_; }
Result Session::lora_admit(uint32_t want, uint32_t busy) { return e_.lora_admit(want, busy); }
bool Session::lora_tick_due() { return e_.lora_pool_on_ && Clock::now() >= e_.lora_tick_at_; }
void Session::lora_tick(uint32_t busy, LoraRetired& done) { e_.lora_tick(busy, done); }
Result Session::lora_command(const std::string& args, uint32_t busy, std::string& reply, LoraRetired& done) {
    return e_.lora_command(args, busy, reply, done);
}

}  // namespace basalt::models::qwen4exp::serve
