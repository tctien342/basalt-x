#pragma once
// include/basalt/models/qwen4exp/kernels/route_swap.hpp - route prior, row by row: a pick that no card holds gives way to an expert at hand that weighs nearly as much.
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::kernels {

/// What an expert at hand gains on its router logit before the picks are made (request key prior=), by strength 1 to 3: light, medium, strong.
inline constexpr int kPriorSteps = 3;
struct PriorSteps { float of[kPriorSteps]; };
inline constexpr PriorSteps kPriorGains = {{0.25f, 0.5f, 1.0f}};
/// The widest window with such a row: a warp a row in one block, and the device-planned tail's entries at ten picks a row.
inline constexpr int kRouteSwapRows = kVerifyDmMaxRows < kDmCap / 10 ? kVerifyDmMaxRows : kDmCap / 10;

/// n_tok rows of `stride` picks (10 to 32, a row's best first, its pads of -1 last) out of 512 experts, after the router (`logits` as it read them). A row of strength
/// 0 is not written, nor is one that changes nothing. The others get the picks that the router would make with the gain added to every expert at hand: one that a card
/// holds, or a missed one that some row of the window goes on with, which is computed anyway. Only the choice is biased: the weights are the router's own
/// probabilities, with the row's sum as it was (`norm`), or as they are, and the picks are in their order. An expert masked out of the logits (-inf) never comes in.
/// `wish`: beside each pick of a row with a strength the router's own pick that it stands for, -1 where it is that pick itself: the adaptive placement counts
/// what the router wanted, so the experts on a card do not earn their place by lying there.
void route_swap(const float* logits, const ResidentTabs& held, const uint8_t* rows, const PriorSteps& gains, int32_t* ids, float* weights, int32_t* wish, int n_tok, int stride,
                bool norm, void* stream);

}  // namespace basalt::kernels
