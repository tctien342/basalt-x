// src/models/qwen4exp/serve/caches.cpp - Flash-Next's own caches for the `CACHE` line, and the way back to the shipped expert profile.
#include "session.hpp"
#include "tier_profile.hpp"

#include "basalt/model/beside.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::models::qwen4exp::serve {

void Engine::set_profile_rank(const std::vector<std::pair<int32_t, int32_t>>& profile) {
    prof_rank.assign((size_t) (g.n_layers * g.n_expert), (int32_t) profile.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const int64_t pl = profile[i].first, pe = profile[i].second;
        if (pl >= 0 && pl < g.n_layers && pe >= 0 && pe < g.n_expert && prof_rank[(size_t) (pl * g.n_expert + pe)] == (int32_t) profile.size())
            prof_rank[(size_t) (pl * g.n_expert + pe)] = (int32_t) i;
    }
}

// What the engine learned about its experts goes: the counts, the file the next start would place from, and the ranking, which
// is the shipped profile's again.  The cards take that ranking's experts at once where the swap rounds can bring them.
std::string Engine::reset_profile() {
    std::vector<std::pair<int32_t, int32_t>> shipped;
    int64_t slots = 0;
    std::string e;
    if (!basalt::core::read_expert_profile(basalt::core::FileRange(o.expert_profile_shipped), g.n_layers, g.n_expert, shipped, slots, e))
        return "the shipped profile cannot be read: " + e;
    if (basalt::model::beside_reading().load(std::memory_order_acquire)) return "a prompt is being read";
    // nothing may be on its way between the cards and the RAM, as before a VRAM command
    if (!finish_loan_return(true, e)) return e;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return "a prompt still has places of the experts on loan";
    if (!ver.wait_commit(e)) return e;
    ba_join();
    if (!swaps_land()) return "an expert swap failed";

    profile_loaded = shipped;
    rank_rows(shipped, g.n_layers, g.n_expert);
    weigh_ranking(shipped, layer_demand_);
    if (o.peer_device >= 1 && o.peer_devices.size() == 1 && o.gpus.given.size() == 2) {
        size_t at = 0, fill = 0;
        (void) peer_hot_share_order(shipped, o.gpus.given[1], at, fill);
    }
    set_profile_rank(shipped);
    std::remove(o.expert_profile_save.c_str());
    std::remove((o.expert_profile_save + ".heat").c_str());
    profile_reset = true;
    place_by_rank();
    std::fill(drive.d.usage.begin(), drive.d.usage.end(), 0.0f);
    std::fill(heat.begin(), heat.end(), 0.0);
    heat_ = {};
    ahead_ready_ = false;
    profile_saved_at = Clock::now();
    return {};
}

bool Engine::swaps_land() {
    for (int i = 0; i < 3; ++i) apply_pending(true);   // (a peer's swaps are issued by one call and land with the next)
    return xq_drain();
}

// Swap rounds with the ranking's own counts until they find nothing to move, with no window beside them.
void Engine::place_by_rank() {
    if (!batch_adapt || multi_gpu || !stages.empty() || drive.d.usage.empty()) return;   // the next start places them
    const Clock::time_point t0 = Clock::now();
    int64_t places = 0;
    for (const auto& c : cards_experts()) places += c.slots;
    const std::vector<float> want = usage_of_rank(prof_rank, places, layer_demand_, g.n_expert);
    int64_t moved = 0;
    int rounds = 0;
    bool ok = true;
    for (int still = 0; ok && still < 2 && Clock::now() - t0 < std::chrono::seconds(20); ++rounds) {
        drive.d.usage = want;
        ahead_ready_ = false;
        const int64_t before = xq_swapped;
        ok = xq_round();
        const bool peers = peer.valid() && peer.has_pending();
        ok = ok && swaps_land();
        moved += xq_swapped - before;
        still = xq_swapped == before && !peers ? still + 1 : 0;
    }
    std::string e;
    if (!ver.dm_presync(e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    basalt::log::info("basalt serve", "expert profile reset: %lld experts moved to the main card in %d rounds, %.1f s%s", (long long) moved, rounds,
                      std::chrono::duration<double>(Clock::now() - t0).count(), ok ? "" : "; a copy failed, the rest follow the use");
}

void Session::caches(std::vector<basalt::model::CacheRow>& out) {
    using basalt::model::CacheUse;
    Engine& e = e_;
    if (!e.host_res.empty()) {
        out.push_back({.key = "expert-profile", .place = "vram",
                       .use = [this, &e] {
                           CacheUse u;
                           u.entries = 0;
                           for (const auto& c : e.cards_experts()) { u.bytes += c.bytes; u.entries += c.slots; }
                           u.room = u.bytes;
                           u.most = e.g.n_layers * e.g.n_expert;
                           const ExpertCounts c = expert_counts();
                           u.hits = c.hits + c.offloaded;
                           u.asked = c.lookups + c.offloaded;
                           return u;
                       },
                       .note = [&e] {
                           const bool learned = !e.profile_reset && e.o.expert_profile != e.o.expert_profile_shipped;
                           return std::string(learned || std::any_of(e.heat.begin(), e.heat.end(), [](double h) { return h > 0; }) ? "learned" : "shipped");
                       }});
        if (!e.heat.empty() && !e.o.expert_profile_shipped.empty())
            out.back().reset = [&e](bool busy) { return busy ? std::string("a request is running") : e.reset_profile(); };
    }
    if (e.q2_.started())
        out.push_back({.key = "expert-copies", .place = "ram",
                       .use = [&e] {
                           const auto s = e.q2_.stats();
                           const uint64_t one = e.q2_.copy_bytes();
                           return CacheUse{.bytes = s.held * one, .room = s.target * one, .entries = (int64_t) s.held, .most = (int64_t) s.target,
                                           .hits = (int64_t) (s.used + s.read_used), .asked = (int64_t) (s.allowed + s.read_missed)};
                       },
                       .reset = [&e](bool busy) { return busy ? std::string("a request is running") : e.q2_.forget(); }});
    if (e.src.kept() != nullptr && e.src.kept()->holds)
        out.push_back({.key = "experts-kept", .place = "ram",
                       .use = [&e] {
                           CacheUse u;
                           (void) basalt::platform::file_size(e.src.kept()->file(), u.bytes);
                           u.room = u.bytes;
                           u.entries = e.g.n_layers * e.g.n_expert;
                           return u;
                       },
                       .note = [&e] { return std::string(e.src.kept()->stays ? "stays" : "goes"); }});
    if (TableRows t; table_rows(t))
        out.push_back({.key = "ngram-rows", .place = "ram",
                       .use = [this] {
                           TableRows r;
                           (void) table_rows(r);
                           return CacheUse{.bytes = r.held * r.row_bytes, .room = r.capacity * r.row_bytes, .entries = (int64_t) r.held,
                                           .most = (int64_t) r.capacity, .hits = (int64_t) (r.asked - std::min(r.asked, r.ssd)), .asked = (int64_t) r.asked};
                       },
                       .reset = [&e](bool) {
                           e.ple_table.drop_rows();
                           if (const std::string f = e.ngram_rows_file(); !f.empty()) std::remove(f.c_str());
                           return std::string();
                       }});
}

}  // namespace basalt::models::qwen4exp::serve
