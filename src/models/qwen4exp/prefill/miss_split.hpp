// src/models/qwen4exp/prefill/miss_split.hpp - who computes the experts a short prompt chunk misses (--prefill-link-cost).
#pragma once

#include "basalt/kernels/cpu/expert.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

/// An expert of the layer that no card holds: its rows, which of the CPU and the second card may take it, and whether it has a Q2_0 copy.
struct MissedExpert {
    int32_t rows = 0, expert = 0;
    bool cpu = false, peer = false;
    bool copy = false;    ///< the CPU computes it from the copy
    double link = 1.0;    ///< what a link carries for it, as a share of the pack's expert
};
struct MissSplit {
    std::vector<int32_t> cpu, peer;   ///< the experts each takes; the main card streams the others
};

/// An expert's most rows on the CPU (jobs of MAXT rows): past it the GPU's products win whatever the link costs.
inline constexpr int32_t kMissCpuRows = 32;

/// What an expert costs the CPU, in the units of `link_cost` (6.4 us): a job of up to MAXT rows, and each row.
inline double miss_cpu_cost(int32_t rows, bool copy) {
    const int32_t jobs = (rows + kernels::cpu::MAXT - 1) / kernels::cpu::MAXT;
    return copy ? 2.8 * jobs + 0.3 * rows : 4.0 * jobs + rows;
}

/// Splits a layer's missed experts so that the CPU and the links end together. An expert costs the CPU `miss_cpu_cost`
/// and a link `link_cost` units (its share `link` of them) whatever its rows; with `peer_link` two links share the streamed ones. The CPU
/// takes first what costs it least for what it spares the links (the fewest rows, without copies), then the second card half of the rest,
/// fewest rows first (its rows cross both links), up to `peer_rows` rows. Costs are constants, not timings: the same routing over the same residency splits the same way.
inline MissSplit split_misses(std::vector<MissedExpert> misses, double link_cost, bool peer_link, int64_t peer_rows) {
    const auto fewest = [](const MissedExpert& a, const MissedExpert& b) { return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert; };
    std::sort(misses.begin(), misses.end(), [&](const MissedExpert& a, const MissedExpert& b) {
        const double ca = miss_cpu_cost(a.rows, a.copy) / a.link, cb = miss_cpu_cost(b.rows, b.copy) / b.link;
        return ca != cb ? ca < cb : fewest(a, b);
    });
    const double each = peer_link ? link_cost / 2 : link_cost;
    double cpu = 0, link = 0;
    for (const MissedExpert& x : misses) link += each * x.link;
    MissSplit out;
    std::vector<MissedExpert> rest;
    bool more = true;
    for (const MissedExpert& x : misses) {
        const double cost = miss_cpu_cost(x.rows, x.copy);
        if (more && x.cpu && x.rows <= kMissCpuRows) {
            more = cpu + cost <= link - each * x.link;
            if (more) {
                cpu += cost;
                link -= each * x.link;
                out.cpu.push_back(x.expert);
                continue;
            }
        }
        rest.push_back(x);
    }
    if (!peer_link) return out;
    std::erase_if(rest, [](const MissedExpert& x) { return !x.peer; });
    std::sort(rest.begin(), rest.end(), fewest);
    double left = 0;
    for (const MissedExpert& x : rest) left += x.link / 2;
    for (const MissedExpert& x : rest) {
        if (x.link > left || x.rows > peer_rows) break;
        left -= x.link;
        peer_rows -= x.rows;
        out.peer.push_back(x.expert);
    }
    return out;
}

}  // namespace basalt::prefill
