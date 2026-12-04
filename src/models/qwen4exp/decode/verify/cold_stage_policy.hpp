#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace basalt::core {

// One layer's observed cold mix. Within a layer every expert uses that layer's layout;
// do not substitute a model-wide mean for either payload or storage checks.
struct ColdStageMix {
    int misses = 0, rows = 0, eligible = 0, baseline = 0, peer_room = 0;
    uint64_t blob = 0, competing_bytes = 0;
    std::array<int, 17> prefix_rows{};
};

struct ColdStageCost {
    double cpu_base = 0, cpu_bytes_per_us = 0, cpu_per_row = 0;
    double main_resident = 0, peer_visible = 0, peer_resident = 0;
    double measured_join = 0;
    double main_start = 0, peer_start = 0, main_bw = 0, peer_bw = 0;
    double main_per_row = 0, peer_per_row = 0, peer_return = 0, shared_bw = 0;
    bool cpu_valid = false, main_valid = false, peer_valid = false, peer_service_valid = false;
};

struct ColdStageAction {
    int main = 0, peer = 0;
    bool operator==(const ColdStageAction& x) const { return main == x.main && peer == x.peer; }
};

inline int cold_stage_limit(int misses, int slots, double hard_cap) {
    if (misses <= 0 || slots <= 0 || !(hard_cap > 0)) return 0;
    return std::min(slots, int(misses * std::min(1.0, hard_cap)));
}

struct ColdStageEstimate {
    double cpu = 0, main = 0, peer = 0, ram = 0;
    bool valid = false;
    double path() const { return valid ? std::max({cpu, main, peer}) : std::numeric_limits<double>::infinity(); }
    double finish() const { return std::max(path(), ram); }
};

inline ColdStageEstimate cold_stage_estimate(const ColdStageMix& m, const ColdStageCost& c, ColdStageAction a) {
    const int total = a.main + a.peer;
    if (!c.cpu_valid || !c.main_valid || !c.peer_valid || !(c.shared_bw > 0) ||
        a.main < 0 || a.peer < 0 || total > std::min({m.misses, m.eligible, 16}) ||
        a.peer > std::min(1, m.peer_room) || m.blob == 0 ||
        (a.main && !(c.main_bw > 0)) || (a.peer && (!c.peer_service_valid || !(c.peer_bw > 0)))) return {};
    const double cpu_bytes = double(m.misses - total) * m.blob;
    const int cpu_rows = m.rows - m.prefix_rows[total];
    if (cpu_rows < 0 || (cpu_bytes && !(c.cpu_bytes_per_us > 0))) return {};
    const double cpu = cpu_bytes ? c.cpu_base + cpu_bytes / c.cpu_bytes_per_us + cpu_rows * c.cpu_per_row : 0;
    // If probing peer, move the last selected group, not an arbitrary equal-sized blob.
    const int peer_rows = a.peer ? m.prefix_rows[total] - m.prefix_rows[total - 1] : 0;
    const double main = a.main ? std::max(c.main_resident, c.main_start + a.main * double(m.blob) / c.main_bw)
                                     + (m.prefix_rows[total] - peer_rows) * c.main_per_row : c.main_resident;
    const double peer = a.peer ? std::max(c.peer_visible, c.peer_start + double(m.blob) / c.peer_bw +
                               c.peer_resident + peer_rows * c.peer_per_row + c.peer_return) : c.peer_visible;
    const double ram = (cpu_bytes + total * double(m.blob) + m.competing_bytes) / c.shared_bw;
    return {cpu, main, peer, ram, std::isfinite(cpu) && std::isfinite(main) && std::isfinite(peer) && std::isfinite(ram)};
}

inline double cold_stage_finish(const ColdStageMix& m, const ColdStageCost& c, ColdStageAction a) {
    return cold_stage_estimate(m, c, a).finish();
}

// An equal RAM floor still limits predicted finish. In the one dense
// same-budget split only, remaining-path headroom can nominate a measured
// probe; it never predicts a full join gain or justifies growing the budget.
inline double cold_stage_nomination_margin(const ColdStageMix& m, const ColdStageCost& c,
                                            ColdStageAction from, ColdStageAction to) {
    const auto x = cold_stage_estimate(m, c, from), y = cold_stage_estimate(m, c, to);
    if (!x.valid || !y.valid) return -std::numeric_limits<double>::infinity();
    if (from.main >= 2 && from.peer == 0 && to.main == from.main - 1 && to.peer == 1 &&
        x.ram == y.ram && x.ram >= x.path() && y.ram >= y.path())
        return x.path() - y.path();
    return x.finish() - y.finish();
}

// A single integer step. Peer bootstrap holds the total and sends exactly one of
// the already selected groups; a growth probe is never an implicit sparse exception.
inline ColdStageAction cold_stage_nominate(const ColdStageMix& m, const ColdStageCost& c,
                                           ColdStageAction good, int main_slots, double ceiling,
                                           bool peer_enabled, double margin_us) {
    const int limit = cold_stage_limit(m.misses, std::min(16, main_slots + int(peer_enabled)), ceiling);
    ColdStageAction best = good;
    double time = cold_stage_finish(m, c, good);
    if (!std::isfinite(time)) return best;
    const auto consider = [&](ColdStageAction a) {
        if (a.main < 0 || a.main > main_slots || a.main + a.peer > limit) return;
        const double next = cold_stage_finish(m, c, a);
        if (next + margin_us < time) { time = next; best = a; }
    };
    if (peer_enabled && !good.peer && good.main > 0 && good.main <= limit && good.main - 1 <= main_slots) {
        const ColdStageAction split{good.main - 1, 1};
        if (cold_stage_nomination_margin(m, c, good, split) > margin_us) return split;
    }
    if (good.peer) consider({good.main + 1, 0});
    if (best == good) {
        consider({good.main - 1, good.peer});
        consider({good.main + 1, good.peer});
    }
    return best;
}

struct ColdStageTrial {
    enum Decision { hold, promoted, backed_off, rejected };
    enum Reason { no_reason, invalid_gap, expired, gap_guard, invalid_observation, join_guard, prior_guard, insufficient_wins };
    Reason reason = no_reason;
    ColdStageAction good{}, probe{}, prior{};
    double ref = 0, gap = 0, noise = 0, prior_ref = 0, prior_gap = 0;
    unsigned count = 0, wins = 0, cooldown = 0, probe_age = 0;
    bool have_prior = false;
    bool exploring = false;

    void cancel() {
        exploring = false;
        count = wins = 0;
        cooldown = 16;
    }
    void start(ColdStageAction candidate) {
        probe = candidate;
        count = wins = probe_age = 0;
        exploring = true;
    }
    Decision observe(bool comparable, double join, double output_gap, bool requested = true) {
        reason = no_reason;
        if (exploring) {
            // A different miss count cannot request this table entry. It still
            // tests the slot gap and advances the deadline, never the win count.
            if (!std::isfinite(output_gap) || output_gap <= 0) {
                reason = invalid_gap; cancel(); return rejected;
            }
            if (++probe_age > 96) { reason = expired; cancel(); return rejected; }
            if (output_gap > gap * 1.05) { reason = gap_guard; cancel(); return backed_off; }
            if (!requested) return hold;
        }
        const bool valid = comparable && std::isfinite(join) && join > 0 &&
            std::isfinite(output_gap) && output_gap > 0;
        if (!valid) {
            if (!exploring) return hold;
            reason = invalid_observation;
            cancel();
            return rejected;
        }
        if (!exploring) {
            if (have_prior && (join > prior_ref + std::max(prior_ref * .01, 2 * noise) || output_gap > prior_gap * 1.05)) {
                good = prior; ref = prior_ref; gap = prior_gap; have_prior = false;
                reason = prior_guard;
                cancel();
                return backed_off;
            }
            if (cooldown) --cooldown;
            if (ref > 0) noise = noise * 0.8 + std::abs(join - ref) * 0.2;
            ref = ref > 0 ? ref * 0.8 + join * 0.2 : join;
            gap = gap > 0 ? gap * 0.8 + output_gap * 0.2 : output_gap;
            ++count;
            return hold;
        }
        const double guard = std::max(ref * 0.01, 2 * noise);
        if (join > ref + guard || output_gap > gap * 1.05) {
            reason = join_guard;
            cancel();
            return backed_off;
        }
        wins += join + guard < ref && output_gap <= gap;
        if (++count < 8) return hold;
        const bool win = wins >= 7;
        if (win) {
            prior = good; prior_ref = ref; prior_gap = gap; have_prior = true;
            good = probe;
        }
        if (!win) reason = insufficient_wins;
        cancel();
        return win ? promoted : rejected;
    }
};

// One evidence bin per (absolute layer, miss count), scoped to a real decode
// shape and its placement generation. Keep independent reference samples and
// positive model votes: sampling only positive votes skews the control.
struct ColdStageEvidence {
    ColdStageTrial trial{};
    int eligible = -1, rows = 0;
    unsigned votes = 0;
    uint64_t last = 0;
    double local_ref = 0;
    bool observe(uint64_t tick, const ColdStageMix& mix, ColdStageAction proposed,
                 double join, double gap, double local_join = 0) {
        const ColdStageAction baseline{mix.baseline, 0};
        if (last == 0 || tick - last > 384 || mix.eligible != eligible ||
            std::abs(mix.rows - rows) > 1 || !(trial.good == baseline)) {
            *this = {};
            trial.good = baseline; eligible = mix.eligible; rows = mix.rows;
        }
        last = tick;
        trial.observe(true, join, gap);
        if (local_join > 0 && std::isfinite(local_join))
            local_ref = local_ref > 0 ? 0.8 * local_ref + 0.2 * local_join : local_join;
        if (!(proposed == baseline)) votes = std::min(3u, votes + 1);
        return trial.count >= 12 && votes >= 3 && !(proposed == baseline);
    }
};

}  // namespace basalt::core
