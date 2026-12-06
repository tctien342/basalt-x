// src/models/qwen4exp/load/tp_stages.hpp - the tensor-parallel stage plan and a core layer's half geometry. Under TP the core layers
// [lb, le) run on two cards at once, card h holding half h of every core layer; the layers before and after them stay whole, one
// card each: A = [0, lb) card 0, T0 = [lb, le) card 0 half 0, T1 = [lb, le) card 1 half 1, B = [le, n) card 1. Host only, no CUDA.
#pragma once
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

/// The geometry a T stage's Verifier, sessions and arena are sized from: the GDN key / value heads and conv channels, the
/// attention query / KV heads and the expert and shared-expert width halved; everything the cards share (hidden size, hc, router,
/// indexer, head size, state size, conv taps, layer count) unchanged. False, with `err` naming the field, when `g` does not split
/// into two equal halves (an odd count, or a ratio or derived width that the halves would break); `half` is then untouched.
bool tp_half_geometry(const core::ModelGeometry& g, core::ModelGeometry& half, std::string& err);

/// One stage of the TP chain: layers [lb, le) on card `dev`, whole (`half` -1) or half 0 / 1 of a core layer.
struct TpStage {
    int64_t lb = 0, le = 0;
    int dev = 0;
    int half = -1;
};

/// A, T0, T1, B in chain order for core layers [core_lb, core_le) of `n_layers`, T0 on `dev0` with A and T1 on `dev1` with B. Empty,
/// with `err`, for a core that touches either end (A and B must hold layers), an empty core, or two equal or negative cards.
std::vector<TpStage> tp_stage_plan(int64_t core_lb, int64_t core_le, int64_t n_layers, int dev0, int dev1, std::string& err);

/// The index in `plan` of the stage that holds `layer`; inside the core, the one of half `half` (0 or 1), outside it `half` is
/// ignored. -1 when no stage holds it (layer out of range, or a core `half` that is neither 0 nor 1).
int tp_stage_of(const std::vector<TpStage>& plan, int64_t layer, int half);

}  // namespace basalt::models::qwen4exp
