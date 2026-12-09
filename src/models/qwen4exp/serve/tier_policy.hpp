// src/models/qwen4exp/serve/tier_policy.hpp - the cost-aware placement weights of `--tier-policy cost` (pure, header-only).
// The adaptive tier ranks experts by their decayed routing counts (`drive.d.usage`).  `--tier-policy cost` multiplies the
// counts of a layer by a weight that grows as the layer gets rid of its CPU jobs, so that the slots go first to the experts
// that take the LAST CPU job off a layer (see tiers.cpp `rank_usage`).  `hot` (the default) ranks by the raw counts.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// alpha = a / b of the CPU pool's cost model: a layer with any CPU job pays a fixed part a, plus b per distinct expert;
/// a layer's CPU jobs end only when its LAST one moves to VRAM.  P4 `pool_numa_bench` (report fnd-p4-cpupool): 1 expert
/// 123 us, 2: 159, 5: 328, so b ~ 50 us per further expert and the fixed part ~ 75 us; 75 / 50 = 1.5.  The owner may change
/// the value after the measurement window.
inline constexpr float kCostAlpha = 1.5f;

/// Weight of a layer's routing counts: 1 + alpha * (1 - p), p = the share of windows in which the layer had a CPU job
/// (clamped to [0, 1]; NaN counts as 1, no bonus).  A layer that always has CPU jobs keeps 1 (the `hot` ranking), a layer
/// that is nearly CPU-free reaches 1 + alpha.
inline float cost_layer_weight(float cpu_any, float alpha) {
    if (!(alpha > 0.0f)) return 1.0f;            // also NaN
    float p = std::isnan(cpu_any) ? 1.0f : cpu_any;
    p = p < 0.0f ? 0.0f : (p > 1.0f ? 1.0f : p);
    return 1.0f + alpha * (1.0f - p);
}

/// The ranking array: out[l * n_expert + e] = usage[...] * cost_layer_weight(cpu_any[l], alpha).  A layer at or beyond
/// `n_any` (the measurement may be empty or short) has weight 1; alpha <= 0 gives the input bit for bit.
inline void cost_weighted_usage(const float* usage, const float* cpu_any, size_t n_any, int64_t n_layers, int64_t n_expert,
                                float alpha, std::vector<float>& out) {
    out.resize((size_t) (n_layers * n_expert));
    for (int64_t l = 0; l < n_layers; ++l) {
        const float w = (cpu_any != nullptr && (size_t) l < n_any) ? cost_layer_weight(cpu_any[l], alpha) : 1.0f;
        const size_t o = (size_t) (l * n_expert);
        for (int64_t e = 0; e < n_expert; ++e) out[o + (size_t) e] = usage[o + (size_t) e] * w;
    }
}

}  // namespace basalt::models::qwen4exp::serve
