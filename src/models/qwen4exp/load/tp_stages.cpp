// src/models/qwen4exp/load/tp_stages.cpp - see tp_stages.hpp.
#include "tp_stages.hpp"

namespace basalt::models::qwen4exp {

using core::ModelGeometry;

namespace {

// The geometry's own widths agree with its head counts (the loader derives them the same way, meta.hpp) and its ratios hold.
bool consistent(const ModelGeometry& g, const char* which, std::string& err) {
    auto bad = [&](const std::string& what) {
        err = std::string(which) + ": " + what;
        return false;
    };
    const struct {
        const char* name;
        int64_t v;
    } positive[] = {{"ssm_k_heads", g.ssm_k_heads}, {"ssm_v_heads", g.ssm_v_heads}, {"n_head", g.n_head}, {"n_head_kv", g.n_head_kv}, {"n_ff", g.n_ff}};
    for (const auto& f : positive)
        if (f.v < 1) return bad(std::string(f.name) + " is below 1");
    if (g.ssm_v_heads % g.ssm_k_heads != 0) return bad("ssm_v_heads is not a multiple of ssm_k_heads");
    if (g.n_head % g.n_head_kv != 0) return bad("n_head is not a multiple of n_head_kv");
    if (g.ssm_conv_channels != (2 * g.ssm_k_heads + g.ssm_v_heads) * g.ssm_state_size) return bad("ssm_conv_channels != (2 * k heads + v heads) * state size");
    if (g.ssm_value_dim != g.ssm_v_heads * g.ssm_state_size) return bad("ssm_value_dim != v heads * state size");
    return true;
}

}  // namespace

bool tp_half_geometry(const ModelGeometry& g, ModelGeometry& half, std::string& err) {
    if (!consistent(g, "geometry", err)) return false;
    const struct {
        const char* name;
        int64_t v;
    } halved[] = {{"ssm_k_heads", g.ssm_k_heads}, {"ssm_v_heads", g.ssm_v_heads}, {"ssm_conv_channels", g.ssm_conv_channels},
                  {"ssm_value_dim", g.ssm_value_dim}, {"n_head", g.n_head},       {"n_head_kv", g.n_head_kv},
                  {"n_ff", g.n_ff}};
    for (const auto& f : halved)
        if (f.v % 2 != 0) {
            err = std::string(f.name) + " = " + std::to_string(f.v) + " does not split into two equal halves";
            return false;
        }
    ModelGeometry h = g;
    h.ssm_k_heads /= 2;
    h.ssm_v_heads /= 2;
    h.ssm_conv_channels /= 2;
    h.ssm_value_dim /= 2;
    h.n_head /= 2;
    h.n_head_kv /= 2;
    h.n_ff /= 2;
    if (!consistent(h, "half geometry", err)) return false;
    half = h;
    return true;
}

std::vector<TpStage> tp_stage_plan(int64_t core_lb, int64_t core_le, int64_t n_layers, int dev0, int dev1, std::string& err) {
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) {
        err = "TP needs two different cards, got " + std::to_string(dev0) + " and " + std::to_string(dev1);
        return {};
    }
    if (core_lb >= core_le) {
        err = "the TP core [" + std::to_string(core_lb) + ", " + std::to_string(core_le) + ") is empty";
        return {};
    }
    if (core_lb <= 0 || core_le >= n_layers) {
        err = "the TP core [" + std::to_string(core_lb) + ", " + std::to_string(core_le) + ") must leave layers before and after it (model has " +
              std::to_string(n_layers) + ")";
        return {};
    }
    return {{0, core_lb, dev0, -1}, {core_lb, core_le, dev0, 0}, {core_lb, core_le, dev1, 1}, {core_le, n_layers, dev1, -1}};
}

int tp_stage_of(const std::vector<TpStage>& plan, int64_t layer, int half) {
    for (size_t i = 0; i < plan.size(); ++i) {
        const TpStage& s = plan[i];
        if (layer < s.lb || layer >= s.le) continue;
        if (s.half < 0) return (int) i;
        if (s.half == half) return (int) i;
    }
    return -1;
}

}  // namespace basalt::models::qwen4exp
