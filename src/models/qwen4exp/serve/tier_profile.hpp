// src/models/qwen4exp/serve/tier_profile.hpp - periodic-save timing and in-flight residency helpers (CPU only).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline bool profile_save_due(bool enabled, double interval_min,
                             std::chrono::steady_clock::time_point saved_at,
                             std::chrono::steady_clock::time_point now) {
    if (!enabled || interval_min <= 0.0) return false;
    return now - saved_at >= std::chrono::duration<double, std::ratio<60>>(interval_min);
}

template <class Swap>
std::vector<uint8_t> profile_residency(int64_t n_expert, const std::vector<int32_t>& host_res,
                                       const std::vector<std::pair<int32_t, int32_t>>& pending,
                                       int xq_stage, const std::vector<Swap>& xq,
                                       const std::vector<uint8_t>& xq_copy_ok,
                                       const std::vector<std::pair<int32_t, int32_t>>& loan_entries,
                                       size_t loan_published) {
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    if (xq_stage != 0) {
        if (xq_stage == 1) {
            for (const Swap& x : xq)
                resident[(size_t) x.lout * (size_t) n_expert + (size_t) x.out] = 0;
        }
        for (size_t i = 0; i < xq.size(); ++i) {
            if (xq_stage == 2 && i < xq_copy_ok.size() && xq_copy_ok[i] == 0) continue;
            resident[(size_t) xq[i].layer * (size_t) n_expert + (size_t) xq[i].in] = 1;
        }
    }
    for (size_t i = loan_published; i < loan_entries.size(); ++i)
        resident[(size_t) loan_entries[i].first] = 1;
    return resident;
}

/// Counts that make the swap rounds bring the experts a ranking gives the first `places` to: falling with the rank, far enough over the rounds'
/// margins, none for the rest. `weights`: each layer's factor on the counts (light_layer_weights), taken out again here.
inline std::vector<float> usage_of_rank(const std::vector<int32_t>& rank, int64_t places, const std::vector<float>& weights, int64_t n_expert) {
    std::vector<float> out(rank.size(), 0.0f);
    for (size_t i = 0; i < rank.size(); ++i) {
        if (rank[i] < 0 || rank[i] >= places) continue;
        const float w = weights.empty() ? 1.0f : weights[i / (size_t) n_expert];
        out[i] = (16.0f + 64.0f * (1.0f - (float) rank[i] / (float) places)) / w;
    }
    return out;
}

/// --exp heat_only: the routing counts since the last save join the heat, and the counts start again at zero
inline void fold_heat_counts(std::vector<double>& heat, std::vector<float>& counts) {
    for (size_t i = 0; i < heat.size() && i < counts.size(); ++i) heat[i] += (double) counts[i];
    for (float& c : counts) c = 0.0f;
}

/// A raw heat file (n f64, the layout save_profile writes) into `out`; false, `out` untouched, when it is absent or
/// holds another count of entries (another model's file).
inline bool read_heat_file(const std::string& path, size_t n, std::vector<double>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::vector<double> v(n + 1);
    const size_t got = std::fread(v.data(), sizeof(double), n + 1, f);
    std::fclose(f);
    if (got != n) return false;
    v.pop_back();
    out = std::move(v);
    return true;
}

/// The heat written whole to `<path>.tmp`, then renamed over `path` (a reader never sees half a file).
inline bool write_heat_file(const std::string& path, const std::vector<double>& heat) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    bool ok = std::fwrite(heat.data(), sizeof(double), heat.size(), f) == heat.size();
    ok = std::fclose(f) == 0 && ok;
    return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

}  // namespace basalt::models::qwen4exp::serve
