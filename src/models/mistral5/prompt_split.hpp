// src/models/mistral5/prompt_split.hpp - which card computes which routed experts of one MoE layer while a prompt chunk is read
// (pure arithmetic, no GPU; F2 of the prefill track). Today the main card computes all 512: it uses what it holds in place and
// stages every other expert over its own link, the second card's resident experts included. With a second card that holds
// experts and has a link of its own, the second card computes what it holds in place and also takes a share of the RAM experts
// (staged over ITS link), so each link carries only what it must:
//
//     order = [ main-resident | main-staged | peer-resident | peer-staged ]      (ids in the layer; each group ascending)
//
// The main card sorts the router's picks by the position of the expert in `order` (rank), so the rows of the second card's
// experts are one contiguous block after the main card's (the layout prefill::PeerShare uses: "local first, the peer's at the end").
// An expert held by both cards is the main card's (nothing moves). The split is static for the chunk (no routing readback).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

struct SplitPlan {
    std::vector<int32_t> order;   ///< [n] expert ids, in the four groups above
    std::vector<int32_t> rank;    ///< [n] position of each expert id in `order`
    int main_res = 0, main_stage = 0, peer_res = 0, peer_stage = 0;
    int main_experts() const { return main_res + main_stage; }
    int peer_experts() const { return peer_res + peer_stage; }
};

/// `on_main[e]` / `on_peer[e]`: expert e has a copy on that card. The experts on neither are RAM experts: the second card takes
/// `link_peer / (link_main + link_peer)` of them (rounded to nearest, so both links end together), at most `peer_stage_cap`
/// (its staging room, in experts; < 0: no cap) and only among those `ram_ok` marks (the RAM experts it can read: null = all). `link_*` are bytes per second of each card's host link; a non-positive
/// `link_peer` or `peer_stage_cap == 0` leaves every RAM expert to the main card.
inline SplitPlan plan_split(const std::vector<uint8_t>& on_main, const std::vector<uint8_t>& on_peer, double link_main, double link_peer,
                            int peer_stage_cap = -1, const std::vector<uint8_t>* ram_ok = nullptr) {
    const int n = (int) on_main.size();
    SplitPlan p;
    std::vector<int32_t> mres, mram, ram, pres;
    for (int e = 0; e < n; ++e) {
        if (on_main[(size_t) e]) mres.push_back(e);
        else if (e < (int) on_peer.size() && on_peer[(size_t) e]) pres.push_back(e);
        else if (ram_ok && !(*ram_ok)[(size_t) e]) mram.push_back(e);
        else ram.push_back(e);
    }
    int take = 0;
    if (link_peer > 0 && link_main > 0 && !ram.empty() && peer_stage_cap != 0) {
        take = (int) ((double) (ram.size() + mram.size()) * link_peer / (link_main + link_peer) + 0.5);
        if (peer_stage_cap > 0) take = std::min(take, peer_stage_cap);
        take = std::max(0, std::min(take, (int) ram.size()));
    }
    // the second card's staged share: the last `take` of the RAM experts it can read, by id (a fixed rule: the same chunk always
    // splits the same way)
    const int keep = (int) ram.size() - take;
    p.main_res = (int) mres.size();
    p.main_stage = (int) mram.size() + keep;
    p.peer_res = (int) pres.size();
    p.peer_stage = take;
    p.order.reserve((size_t) n);
    p.order.insert(p.order.end(), mres.begin(), mres.end());
    p.order.insert(p.order.end(), mram.begin(), mram.end());
    p.order.insert(p.order.end(), ram.begin(), ram.begin() + keep);
    p.order.insert(p.order.end(), pres.begin(), pres.end());
    p.order.insert(p.order.end(), ram.begin() + keep, ram.end());
    p.rank.assign((size_t) n, -1);
    for (int i = 0; i < n; ++i) p.rank[(size_t) p.order[(size_t) i]] = i;
    return p;
}

}  // namespace basalt::models::mistral5
