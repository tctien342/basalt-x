#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;
    // --exp adapt_copy_only: see copy_only_filter
    bool copy_only = false;

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// --light-expert-cpu F: each layer's factor on its experts' demand in the GPU tiers' choices, F for a light layer and 1
// for the others.  A VRAM slot is worth demand x the CPU time it saves per byte: a layer is light when cost[l] / bytes[l]
// (the CPU's time for one of its experts per byte of its slot; cost 0: unmeasured, never light) is below the mean over
// the measured layers.  Empty (F 0, or no light layer): nothing is weighted.
inline std::vector<float> light_layer_weights(std::span<const float> cost, std::span<const uint64_t> bytes, double f) {
    if (!(f > 0.0) || cost.size() != bytes.size()) return {};
    std::vector<double> per_byte(cost.size(), 0.0);
    double sum = 0.0;
    size_t measured = 0;
    for (size_t l = 0; l < cost.size(); ++l) {
        if (!(cost[l] > 0.0f) || bytes[l] == 0) continue;
        per_byte[l] = (double) cost[l] / (double) bytes[l];
        sum += per_byte[l];
        ++measured;
    }
    std::vector<float> w(cost.size(), 1.0f);
    bool any = false;
    for (size_t l = 0; l < cost.size(); ++l)
        if (per_byte[l] > 0.0 && per_byte[l] < sum / (double) measured * (1.0 - 1e-6)) {   // (one format: none is light)
            w[l] = (float) f;
            any = true;
        }
    if (!any) w.clear();
    return w;
}

// The same from a model's expert layout: native layers only, and none with per-expert types.
inline std::vector<float> light_layer_weights(const basalt::kernels::cpu::ExpertLayout& lay, double f) {
    if (!(f > 0.0) || !lay.native) return {};
    std::vector<float> cost((size_t) lay.n_layers, 0.0f);
    std::vector<uint64_t> bytes((size_t) lay.n_layers, 0);
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        if (lay.has_per_expert(l)) continue;
        cost[(size_t) l] = basalt::kernels::cpu::cpu_expert_cost(lay.fmt[(size_t) l].gu_type);
        bytes[(size_t) l] = lay.blob_bytes(l);
    }
    return light_layer_weights(cost, bytes, f);
}

// The first `pairs` of a ranking (hottest first; what the main card and the peer hold together) in an order whose every
// prefix takes the same part of each layer's pairs: pair j of a layer's c sorts as (j + 0.5) / c.  The main card fills
// from the front and the peer takes the rest, so each layer's routed experts are shared by both cards.  The set of the
// first `pairs`, each layer's order in it and the ranks after it stay.
inline void even_ranking(std::vector<std::pair<int32_t, int32_t>>& ranked, size_t pairs) {
    pairs = std::min(pairs, ranked.size());
    std::vector<int32_t> count, seen;
    for (size_t r = 0; r < pairs; ++r) {
        if ((size_t) ranked[r].first >= count.size()) count.resize((size_t) ranked[r].first + 1, 0);
        ++count[(size_t) ranked[r].first];
    }
    seen.assign(count.size(), 0);
    std::vector<std::pair<double, std::pair<int32_t, int32_t>>> keyed;
    keyed.reserve(pairs);
    for (size_t r = 0; r < pairs; ++r) {
        const size_t l = (size_t) ranked[r].first;
        keyed.push_back({(seen[l]++ + 0.5) / count[l], ranked[r]});
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t r = 0; r < pairs; ++r) ranked[r] = keyed[r].second;
}

// The start's ranking (hottest first) under the layer weights.  A profile holds no counts, so demand is taken to fall as
// 1 / rank: the pair at position r sorts as (r + 1) / w.  Stable; empty weights leave it as it is.
// --exp tier_even=N: then even_ranking over the first N pairs (0: off).
inline void weigh_ranking(std::vector<std::pair<int32_t, int32_t>>& ranked, std::span<const float> w,
                          size_t even = (size_t) std::max(basalt::core::exp_flag("tier_even"), 0.0)) {
    if (w.empty()) return even_ranking(ranked, even);
    std::vector<std::pair<double, std::pair<int32_t, int32_t>>> keyed;
    keyed.reserve(ranked.size());
    for (size_t r = 0; r < ranked.size(); ++r) keyed.push_back({(double) (r + 1) / w[(size_t) ranked[r].first], ranked[r]});
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t r = 0; r < ranked.size(); ++r) ranked[r] = keyed[r].second;
    even_ranking(ranked, even);
}

// The routing counts [layer * experts + e] under the layer weights: `usage` itself without weights, else `out`.
inline std::span<const float> weigh_usage(std::span<const float> usage, std::span<const float> w, int64_t experts,
                                          std::vector<float>& out) {
    if (w.empty()) return usage;
    out.resize(usage.size());
    for (size_t i = 0; i < usage.size(); ++i) out[i] = usage[i] * w[i / (size_t) experts];
    return out;
}

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

// --exp adapt_copy_only: drops every swap whose CUDA0 victim has no peer copy, so no swap leaves a routed expert on
// the CPU tier.  A CPU-only candidate is no exception: with every expert on the GPUs, CPU-only ones are lent or
// moved for KV and come back with the loan's return, and a swap for one of them would make its victim CPU-only for
// good (w14: misses outside the loan windows).  Order kept; returns the swaps dropped.
inline size_t copy_only_filter(const SwapRankInput& input, std::vector<Swap>& swaps) {
    if (!input.copy_only || input.peer.empty()) return 0;
    const size_t before = swaps.size();
    swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& s) {
        return !input.on_peer((size_t) s.lout * input.experts + s.out);
    }), swaps.end());
    return before - swaps.size();
}

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(input.usage.size());
        vict_.reserve(input.usage.size());
        once_.reserve(input.usage.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (u >= once_bar && !input.on_peer(i)) once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

private:
    struct Entry { float usage; int32_t rank, layer, expert; };
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

}  // namespace basalt::models::qwen4exp::serve
