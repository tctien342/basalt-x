// src/models/qwen4exp/prefill/miss_split.hpp - who computes the experts a short prompt chunk misses (--prefill-link-cost).
#pragma once

#include "basalt/kernels/cpu/expert.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

/// An expert of the layer that no card holds: its rows, and which of the CPU and the second card may take it.
struct MissedExpert {
    int32_t rows = 0, expert = 0;
    bool cpu = false, peer = false;
};
struct MissSplit {
    std::vector<int32_t> cpu, peer;   ///< the experts each takes; the main card streams the others
};

/// An expert's most rows on the CPU (jobs of MAXT rows): past it the GPU's products win whatever the link costs.
inline constexpr int32_t kMissCpuRows = 32;

/// Splits a layer's missed experts so that the CPU and the links end together. An expert costs the CPU 4 units a job and one
/// a row, and a link `link_cost` units whatever its rows; with `peer_link` two links share the streamed ones. The CPU takes the
/// fewest rows first, then the second card half of the rest, fewest rows first too (its rows cross both links), up to
/// `peer_rows` rows. Costs are constants, not timings: the same routing over the same residency splits the same way.
inline MissSplit split_misses(std::vector<MissedExpert> misses, double link_cost, bool peer_link, int64_t peer_rows) {
    std::sort(misses.begin(), misses.end(), [](const MissedExpert& a, const MissedExpert& b) {
        return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert;
    });
    const double each = peer_link ? link_cost / 2 : link_cost;
    double cpu = 0, link = each * (double) misses.size();
    MissSplit out;
    std::vector<MissedExpert> rest;
    bool more = true;
    for (const MissedExpert& x : misses) {
        const double cost = 4.0 * ((x.rows + kernels::cpu::MAXT - 1) / kernels::cpu::MAXT) + x.rows;
        if (more && x.cpu && x.rows <= kMissCpuRows) {
            more = cpu + cost <= link - each;
            if (more) {
                cpu += cost;
                link -= each;
                out.cpu.push_back(x.expert);
                continue;
            }
        }
        rest.push_back(x);
    }
    if (!peer_link) return out;
    std::erase_if(rest, [](const MissedExpert& x) { return !x.peer; });
    for (size_t i = 0; i < rest.size() / 2 && rest[i].rows <= peer_rows; ++i) {
        peer_rows -= rest[i].rows;
        out.peer.push_back(rest[i].expert);
    }
    return out;
}

}  // namespace basalt::prefill
