// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

#include <cstdint>
#include <cstdio>

namespace basalt::models::qwen4exp::serve {

void Session::between_requests() {
    if (e_.q2_.started() && e_.stages.empty()) {   // (windows of a layer split may still run)
        e_.drive.d.q2_layer = INT64_MAX;   // whatever layer it misses first, the next window says it has begun
        e_.q2_.rest();
    }
    if (!profile_save_due(!e_.heat.empty(), e_.o.expert_profile_save_min, e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic");
}

// A prompt loan's experts go on landing after the last window: with none to come they are published here, as a window would
// (finish_loan_return without the wait), so an idle engine has its whole cache back and not only at the next reply.
bool Session::idle_step() {
    if (!e_.loan_return_.state.active()) return false;
    e_.ba_join();   // the last adaptive round may still be reading the placement
    std::string err;
    if (!e_.finish_loan_return(false, err)) {
        basalt::log::warn("basalt serve", "idle: %s", err.c_str());   // still pending: the next window takes it up and reports it
        return false;
    }
    return e_.loan_return_.state.active();
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    q2_.save();
    std::string e;
    if (const std::string rows = ngram_rows_file(); !rows.empty() && !ple_table.save_rows(rows, e))
        basalt::log::warn("basalt serve", "the n-gram table's rows were not saved: %s", e.c_str());
    if (heat.empty()) return;
    if (!drive.d.heat_counts.empty()) fold_heat_counts(heat, drive.d.heat_counts);   // --exp heat_only
    std::vector<uint8_t> resident = profile_reset ? std::vector<uint8_t>{} :
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    // the file ranks every layer's experts, those of a layer that uses another's row as that row's: it serves an engine that shares none too
    std::vector<double> hot = heat;
    if (const auto& lay = basalt::kernels::cpu::expert_layout(); lay.shared())
        for (size_t i = 0; i < hot.size(); ++i) {
            const size_t at = (size_t) (lay.row((int64_t) i / g.n_expert) * g.n_expert) + i % (size_t) g.n_expert;
            hot[i] = heat[at];
            if (i < resident.size()) resident[i] = resident[at];
        }
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, hot,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, o.model, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    if (basalt::core::exp_flag("heat_all", 0) != 0 || !drive.d.heat_counts.empty()) {
        // the raw heat beside it: n_layers x n_expert f64
        const std::string hp = o.expert_profile_save + ".heat";
        if (!write_heat_file(hp, heat))
            basalt::log::warn("basalt serve", "the heat was not saved to %s", hp.c_str());
    }
    profile_saved_at = Clock::now();
}

// PROBE state <slot> <positions>: one line of fingerprints of what a slot holds (qfn_probe_state.cpp).  Upstream dropped the
// PROBE verbs and the adapter's probe_command hook (dcaaf69c4): nothing reaches this until the serve loop passes the line on.
basalt::model::Result Engine::probe_command(const std::string& line) {
    std::string e;
    if (line.rfind("PROBE state ", 0) == 0) {
        int slot = -1;
        long long positions = 0;
        std::string reply;
        if (std::sscanf(line.c_str() + 12, "%d %lld", &slot, &positions) != 2) return {basalt::model::Status::Error, "PROBE state: expected <slot> <positions>"};
        if (!probe_state(slot, positions, reply, e)) return {basalt::model::Status::Error, e};
        std::printf("%s\n", reply.c_str());
        std::fflush(stdout);
        return {};
    }
    return {basalt::model::Status::NotImplemented, "PROBE: expected PROBE state"};
}

}  // namespace basalt::models::qwen4exp::serve
