#pragma once
// include/basalt/models/qwen4exp/kernels/route_mode.hpp - a decode row without its light experts: the quality modes, and adaptive K's faster.
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::kernels {

/// The rules a row may follow: 1 balance (not offered: serve/engine/flags.py) and 2 performance, the quality modes; 3 adaptive K's faster (route_trim.hpp).
inline constexpr int kRouteModes = 3;
/// What a row leaves out of its picks, whose weights sum to 1, but never the best one: a pick lighter than `held`, or than `missed` when no card holds its expert. The
/// error a pick leaves goes with its weight and its price with where it lies, so two limits get the most time for an error (docs: the folder's README).
struct RouteRule { float held, missed; };
struct RouteRules { RouteRule of[kRouteModes]; };
inline constexpr RouteRules kRouteRules = {{{0.02f, 0.06f}, {0.03f, 0.10f}, {0.07f, 0.22f}}};
/// A row's word: its rule and its slot, for the counts (route_trim_counts); 0: the model's own routing. `quality`: the slot's quality mode; faster stands before it.
inline constexpr uint8_t route_mode_word(int slot, int quality, int ask) {
    const int rule = ask_light(ask) ? 3 : quality;
    return rule > 0 ? (uint8_t) ((slot % kTrimSlots) << 4 | rule) : (uint8_t) 0;
}
/// The widest window with a mode: what the device-planned tail holds at ten picks a row (Verifier::dm_init).
inline constexpr int kRouteModeRows = kVerifyDmMaxRows < kDmCap / 10 ? kVerifyDmMaxRows : kDmCap / 10;

/// The id of a pick a row leaves out: negative as every pad's, and it still names the expert (route_left_out of it gives the id
/// back), so the adaptive placement counts what a lossy row wanted and brings it to a card like any other row's.
ROUTE_LOSSY_HD constexpr int32_t route_left_out(int32_t id) { return -2 - id; }

/// n_tok rows of `stride` picks (10 to 32, a row's best first, -1: none) out of 512 experts, after the router. A row whose word names a mode follows its rule. What it
/// leaves out gets weight 0 and a negative id (a pad: no tier, no fetch, no term of the combine): -1 for a pick too light wherever it lies, else route_left_out. The other
/// weights stay as they are. A missed expert that another row of the window keeps stays for every row: it is computed anyway. A row of word 0 is not written.
/// Needs route_trim_ready on this card (the counts).
void route_mode(const ResidentTabs& held, const uint8_t* rows, const RouteRules& rules, int32_t* ids, float* weights, int n_tok, int stride, void* stream);

}  // namespace basalt::kernels
