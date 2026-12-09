// tests/models/qwen4exp/serve/tier_policy_test.cpp - `--tier-policy cost`: the layer weights, the weighted ranking array and a
// placement case where it picks another layer than the hotness ranking (host only).
#include "models/qwen4exp/serve/tier_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Sw { float gain; int layer, in, out; };

// the across-layer rule of QfnEngine::rank_swaps: candidates (not resident, count >= 1.5) against victims (resident),
// paired best to worst while candidate >= victim + 1.5; the best gain first
static std::vector<Sw> across(const std::vector<float>& u, const std::vector<int>& res, int n_layers, int n_expert) {
    struct Ent { float u; int layer, e; };
    std::vector<Ent> cand, vict;
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e) {
            const size_t i = (size_t) (l * n_expert + e);
            if (res[i]) vict.push_back({u[i], l, e});
            else if (u[i] >= 1.5f) cand.push_back({u[i], l, e});
        }
    auto key = [](const Ent& x) { return std::make_tuple(x.layer, x.e); };
    std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) { return a.u != b.u ? a.u > b.u : key(a) < key(b); });
    std::sort(vict.begin(), vict.end(), [&](const Ent& a, const Ent& b) { return a.u != b.u ? a.u < b.u : key(a) > key(b); });
    std::vector<Sw> swaps;
    for (size_t i = 0; i < std::min(cand.size(), vict.size()); ++i) {
        if (cand[i].u < vict[i].u + 1.5f) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e});
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const Sw& a, const Sw& b) { return a.gain > b.gain; });
    return swaps;
}

int main() {
    // weights
    CHECK(cost_layer_weight(0.0f, 1.5f) == 2.5f);
    CHECK(cost_layer_weight(1.0f, 1.5f) == 1.0f);
    CHECK(cost_layer_weight(0.5f, 1.5f) == 1.75f);
    CHECK(cost_layer_weight(-3.0f, 1.5f) == 2.5f);   // below 0 -> 0
    CHECK(cost_layer_weight(7.0f, 1.5f) == 1.0f);    // above 1 -> 1
    CHECK(cost_layer_weight(std::numeric_limits<float>::quiet_NaN(), 1.5f) == 1.0f);
    CHECK(cost_layer_weight(0.0f, 0.0f) == 1.0f);
    CHECK(cost_layer_weight(0.0f, std::numeric_limits<float>::quiet_NaN()) == 1.0f);

    // missing layers: weight 1; a null / empty measurement is today's array
    {
        const std::vector<float> u = {1, 2, 3, 4, 5, 6, 7, 8};   // 4 layers x 2 experts
        const float any[2] = {0.0f, 1.0f};
        std::vector<float> out;
        cost_weighted_usage(u.data(), any, 2, 4, 2, 1.5f, out);
        CHECK(out.size() == 8);
        CHECK(out[0] == 2.5f && out[1] == 5.0f);   // layer 0: x2.5
        CHECK(out[2] == 3.0f && out[3] == 4.0f);   // layer 1: x1
        CHECK(out[4] == 5.0f && out[5] == 6.0f && out[6] == 7.0f && out[7] == 8.0f);   // layers 2, 3: absent -> x1
        cost_weighted_usage(u.data(), nullptr, 0, 4, 2, 1.5f, out);
        CHECK(std::memcmp(out.data(), u.data(), sizeof(float) * 8) == 0);
        CHECK(kCostAlpha == 1.5f);
    }

    // alpha 0: the input bit for bit (also -0, NaN and a huge value)
    {
        std::vector<float> u = {0.0f, -0.0f, 1.5f, 1e30f, std::numeric_limits<float>::quiet_NaN(), 3.25f, 0.1f, 2.0f};
        const float any[4] = {0.0f, 0.25f, 0.5f, 1.0f};
        std::vector<float> out;
        cost_weighted_usage(u.data(), any, 4, 4, 2, 0.0f, out);
        CHECK(std::memcmp(out.data(), u.data(), sizeof(float) * u.size()) == 0);
    }

    // placement: two layers x 4 experts; experts 0, 1 resident, 2, 3 on the CPU.  Layer A (0) always has CPU jobs, layer B (1)
    // is nearly CPU-free (its one CPU expert is the last), so it should get the slot although its count is lower.
    {
        const int L = 2, E = 4;
        const std::vector<int> res = {1, 1, 0, 0, 1, 1, 0, 0};
        const std::vector<float> u = {0.5f, 0.4f, 6.0f, 0.0f,    // A
                                      0.5f, 0.4f, 5.0f, 0.0f};   // B
        const float any[2] = {1.0f, 0.0f};
        const std::vector<Sw> hot = across(u, res, L, E);
        CHECK(!hot.empty() && hot[0].layer == 0 && hot[0].in == 2);
        std::vector<float> w;
        cost_weighted_usage(u.data(), any, 2, L, E, kCostAlpha, w);
        CHECK(w[2] == 6.0f && w[6] == 12.5f);
        const std::vector<Sw> cost = across(w, res, L, E);
        CHECK(!cost.empty() && cost[0].layer == 1 && cost[0].in == 2);
        // the victim of the layer-B swap is B's least counted resident (expert 1)
        CHECK(cost[0].out == 1);
    }

    if (fails == 0) std::printf("tier_policy_test: ok\n");
    return fails == 0 ? 0 : 1;
}
