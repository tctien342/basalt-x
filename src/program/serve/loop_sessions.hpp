// src/program/serve/loop_sessions.hpp - whose loop sessions a looped request may take (header-only, CPU).
//
// Looped-Qwen4: a reply of N passes holds N - 1 of the engine's loop sessions (`ModelSession::loop_holders`) while its conversation is in
// its slot; the sessions are one pool, so one reply of three passes takes the place of two of two passes.
#pragma once

#include <algorithm>
#include <optional>
#include <vector>

namespace basalt::program::serve {

/// The idle slots, longest idle first, whose loop sessions must go so that slot `b` has `need` of them; empty: its own and the free ones
/// are enough; nothing: running slots hold too many.  `holders`: the slot of each loop session (-1: free); `idle_since(slot)`: when it
/// became idle, below 0 while it runs.
template <class IdleSince>
std::optional<std::vector<int>> loop_takes_from(const std::vector<int>& holders, int b, int need, const IdleSince& idle_since) {
    int have = (int) std::count_if(holders.begin(), holders.end(), [&](int h) { return h < 0 || h == b; });
    std::vector<int> idle, from;
    for (const int h : holders)
        if (h >= 0 && h != b && idle_since(h) >= 0 && std::find(idle.begin(), idle.end(), h) == idle.end()) idle.push_back(h);
    std::stable_sort(idle.begin(), idle.end(), [&](int x, int y) { return idle_since(x) < idle_since(y); });
    for (size_t i = 0; have < need && i < idle.size(); ++i) {
        have += (int) std::count(holders.begin(), holders.end(), idle[i]);
        from.push_back(idle[i]);
    }
    if (have < need) return std::nullopt;
    return from;
}

}  // namespace basalt::program::serve
