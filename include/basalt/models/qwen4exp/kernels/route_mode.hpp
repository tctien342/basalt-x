#pragma once
// include/basalt/models/qwen4exp/kernels/route_mode.hpp - a decode row's quality mode: which of its routed experts are left out.
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::kernels {

/// What a row of a lossy quality mode leaves out. A missed expert is one no GPU holds. The defaults change nothing.
struct RouteRule {
    int32_t rank = 16;        ///< a missed expert may go from this 0-based weight rank on (0: any)
    float weight = 0.0f;      ///< ... when it weighs less than this
    float sum = 0.0f;         ///< ... and all the row leaves out, from the lightest up, weigh at most this together
    float boost = 0.0f;       ///< above 0: the picks are made again with the held experts' log probability raised by this
    int32_t keep = 0;         ///< above 0: only the heaviest `keep` picks stay, held or not
    int32_t renorm = 0;       ///< 1: the weights that stay are scaled up to the row's sum
};
/// The widest window with a mode: what the device-planned tail holds at ten picks a row (Verifier::dm_init), one warp a row.
inline constexpr int kRouteModeRows = kVerifyDmMaxRows < kDmCap / 10 ? kVerifyDmMaxRows : kDmCap / 10;
inline constexpr int kRouteModes = 2;   ///< the lossy modes: rules[mode - 1]; mode 0 changes nothing
inline constexpr RouteRule kRouteRules[kRouteModes] = {};

/// The id of a pick a row leaves out: negative as every pad's, and it still names the expert (route_left_out of it gives the id
/// back), so the adaptive placement counts what a lossy row wanted and brings it to a card like any other row's.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int32_t route_left_out(int32_t id) { return -2 - id; }

/// n_tok rows of ten picks out of 512 experts, after the router: a row whose `modes[row]` is m > 0 follows rules[m - 1]. What it
/// leaves out gets a negative id (route_left_out) and weight 0 (a pad: no tier, no fetch, no term of the combine). A missed expert that another row
/// of the window keeps stays for every row: it is computed anyway. A row of mode 0 is not written.
/// counts (device, 8 words, added to): [0] picks of rows with a mode, [1] missed ones, [2] missed ones left out, [3] their weight in
/// millionths, [4] picks the boost changed, [5] rows with a mode, [6] of those the rows with a missed expert left.
void route_mode(const float* logits, const ResidentTabs& held, const uint8_t* modes, const RouteRule* rules, int32_t* ids,
                float* weights, int n_tok, unsigned long long* counts, void* stream);

}  // namespace basalt::kernels
