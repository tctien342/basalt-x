#pragma once
// include/basalt/models/qwen4exp/kernels/route_mode.hpp - a decode row's quality mode: which of its routed experts are left out.
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::kernels {

inline constexpr int kRouteModes = 2;   ///< the lossy modes: 1 balance (not offered: serve/engine/flags.py), 2 performance; 0 is quality
/// What a row of a lossy mode leaves out, rules[mode - 1]: its missed experts (no GPU holds them), the lightest first, while they
/// weigh at most this much together (a row's ten weigh 1).
struct RouteRules { float leave[kRouteModes]; };
inline constexpr RouteRules kRouteRules = {{0.05f, 0.20f}};
/// The widest window with a mode: what the device-planned tail holds at ten picks a row (Verifier::dm_init).
inline constexpr int kRouteModeRows = kVerifyDmMaxRows < kDmCap / 10 ? kVerifyDmMaxRows : kDmCap / 10;

/// The id of a pick a row leaves out: negative as every pad's, and it still names the expert (route_left_out of it gives the id
/// back), so the adaptive placement counts what a lossy row wanted and brings it to a card like any other row's.
ROUTE_LOSSY_HD constexpr int32_t route_left_out(int32_t id) { return -2 - id; }

/// n_tok rows of ten picks out of 512 experts, after the router: a row whose `modes[row]` is m > 0 follows rules.leave[m - 1]. What
/// it leaves out gets a negative id (route_left_out) and weight 0 (a pad: no tier, no fetch, no term of the combine); the other
/// weights stay as they are. A missed expert that another row of the window keeps stays for every row: it is computed anyway. A
/// row of mode 0 is not written.
void route_mode(const ResidentTabs& held, const uint8_t* modes, const RouteRules& rules, int32_t* ids, float* weights, int n_tok, void* stream);

}  // namespace basalt::kernels
