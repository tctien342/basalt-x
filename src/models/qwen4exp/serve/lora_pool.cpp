// src/models/qwen4exp/serve/lora_pool.cpp - the engine's side of the LoRA adapter pool (`--lora-lazy`): load on the first request that
// names an adapter, unload when idle or when a load needs the room, `LORA` commands, hot ADD and RETIRE.  The decisions are
// lora_pool.hpp's; the tables' memory is kernels/lora.hpp's (one reserved address range per adapter and device, so the
// captured graphs' kernel parameters never change); the room comes from graph_room_side like the KV's and the graphs'.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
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
constexpr int64_t kLoraKeepFreeMib = 128;   // a load leaves at least this free on its card (graphs, the KV's grows, the driver)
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
    uint32_t hidden = 0;
    if (o.loop_lora_first >= 0)
        for (int p = 0; p < o.loop_depth; ++p) hidden |= 1u << (o.loop_lora_first + p);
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
    lora_pool_on_ = true;
    lora_publish();
    basalt::log::info("basalt serve", "lora pool: %zu adapters, %.1f MiB loaded at the start, %.1f MiB on demand; idle unload after %d s",
                      names.size(), (double) loaded_b / 1048576.0, (double) unloaded_b / 1048576.0, o.lora_idle_s);
    return 0;
}

// Room for a LoRA table or an adapter window graph on a side: the expert cache's tail gives it down to the side's reserve (what the KV's
// grows keep free), with or without the KV floor.
bool Engine::lora_room_side(int side, uint64_t bytes, std::string& e, const char* what) {
    const int64_t keep = free_kept(side) - ((int64_t) o.vram_reserve_mib << 20);
    return graph_room_side(kv_side(side), bytes, e, what, nullptr, keep, -1, true);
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
        regrow_due_ = true;
    };
    for (const K::LoraDevBytes& d : K::lora_pool_devices(bit)) {
        if (d.mapped >= d.bytes) continue;
        int side = 0;
        for (int s = 0; s <= (int) stages.size(); ++s)
            if (stage_device((size_t) s) == d.dev) side = s;
        for (;;) {
            std::string why;
            const std::string what = "adapter " + name;
            const int64_t need = (int64_t) (d.bytes - d.mapped);
            // The room comes out of the side's expert cache, to the reserve the KV's grows keep (graph_room_side does nothing without the
            // elastic KV floor, so a LoRA asks for it); then the card must keep kLoraKeepFree beyond the tables, whatever the cache gave:
            // a side that cannot shrink (or a driver that maps less) must not be filled to the last MiB.
            const bool room = lora_room_side(side, (uint64_t) need, why, what.c_str());
            if (room) {
                const int64_t left = free_mib(d.dev) - (need >> 20);
                if (left >= kLoraKeepFreeMib) {
                    const basalt::core::OnDevice on(d.dev);
                    if (K::lora_pool_map(bit, d.dev, why)) break;
                } else {
                    why = "only " + std::to_string(std::max<int64_t>(0, left)) + " MiB would stay free on CUDA" + std::to_string(d.dev);
                }
            }
            const int v = lora_pool_.victim(busy, protect | (1u << bit));
            if (v < 0) {
                undo();
                e = "model_busy: no room for adapter " + name + " (" + why + ")";
                return false;
            }
            std::string ue;
            if (!lora_unload_bit(v, ("room for " + name).c_str(), ue)) {
                undo();
                e = ue;
                return false;
            }
        }
        mapped_devs.push_back(d.dev);
        bytes += d.bytes;
        where += (where.empty() ? "" : ", ") + std::to_string(need_mib(d.bytes - d.mapped)) + " MiB on CUDA" + std::to_string(d.dev);
    }
    const double ms = ms_since(t0), waited = ms_since(since);
    lora_pool_.note_loaded(bit, ms, waited, total_bytes(K::lora_pool_devices(bit)), lora_now());
    basalt::log::info("basalt serve", "lora %s: loaded %.1f MiB (%s) in %.1f ms (waited %.1f ms)", name.c_str(),
                      (double) bytes / 1048576.0, where.c_str(), ms, waited);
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
    regrow_due_ = lora_giveback_ = true;   // the expert cache maps the room again at a round boundary (room_take), which says so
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
    for (int bit = 0; bit < LoraPool::kBits; ++bit) {
        if (!((a.load >> bit) & 1u)) continue;
        std::string e;
        if (!lora_load_bit(bit, busy, want, since, e)) return refuse("lora: " + e);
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
    regrow_due_ = lora_giveback_ = true;
    lora_publish();
    done.bits |= 1u << bit;
    if (kv) done.kv |= 1u << bit;
    basalt::log::info("basalt serve", "lora %s: retired, bit %d is free", name.c_str(), bit);
}

void Engine::lora_tick(uint32_t busy, basalt::model::ModelSession::LoraRetired& done) {
    lora_tick_at_ = Clock::now() + std::chrono::seconds(1);
    const double now = lora_now();
    lora_pool_.touch(busy, now);
    for (uint32_t m = lora_pool_.idle(now, (double) o.lora_idle_s, busy); m != 0; m &= m - 1) {
        std::string e;
        const int bit = __builtin_ctz(m);
        char why[48];
        std::snprintf(why, sizeof why, "idle %.0f s", now - lora_pool_.at(bit).last_used);
        if (!lora_unload_bit(bit, why, e)) basalt::log::warn("basalt serve", "lora: %s", e.c_str());
    }
    for (uint32_t m = lora_pool_.retire_ready(busy); m != 0; m &= m - 1) lora_retire_end(__builtin_ctz(m), done);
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
    return s + "]}";
}

Result Engine::lora_command(const std::string& args, uint32_t busy, std::string& reply, basalt::model::ModelSession::LoraRetired& done) {
    std::istringstream in(args);
    std::string verb, name, file, extra;
    in >> verb >> name >> file >> extra;
    for (char& c : verb) c = (char) std::toupper((unsigned char) c);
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
    const int bit = lora_pool_.add_bit(name, e);
    if (bit < 0) return refuse("LORA ADD: " + e);
    basalt::models::qwen4exp::lora::Read r;
    if (const std::string why = basalt::models::qwen4exp::lora::read(g, name, file, bit, -1, r); !why.empty()) return refuse("LORA ADD " + name + ": " + why);
    if (!r.runnable) return refuse("LORA ADD " + name + ": this build does not run " + r.not_run);
    std::vector<K::LoraModuleHost> mods = std::move(r.layers);
    std::vector<int64_t> layers;
    for (const K::LoraModuleHost& m : mods) layers.push_back(m.layer);
    for (K::LoraHeadHost& h : r.heads) {
        K::LoraModuleHost m;
        m.kind = 0; m.layer = -1; m.bit = bit; m.rank = h.rank; m.in = (int) g.n_embd; m.out = (int) r.head_vocab; m.scale = h.scale;
        m.a = std::move(h.a);
        m.b = std::move(h.b);
        mods.push_back(std::move(m));
    }
    const std::vector<basalt::core::Verifier*> vs = lora_verifiers();
    for (basalt::core::Verifier* v : vs)
        if (!v->lora_accepts(layers, e)) return refuse("LORA ADD " + name + ": " + e);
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
    const uint64_t bytes = total_bytes(K::lora_pool_devices(bit));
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
