#pragma once
// include/basalt/models/qwen4exp/kernels/route_trim.hpp - adaptive K: a decode row uses as many of its routed experts as it needs.
#include <cstdint>
#include <string>

namespace basalt::kernels {

/// A row keeps its best picks until they weigh `share` of its best kTrimOf, and at least `fewest`: at most 10 in a layer, or the row's own
/// ceiling in the last layers, where max thinking uses more too (tools/keep/adaptive_late.py, "share").
struct TrimRule { float share; int fewest; };
/// The rules a row may ask for. 0 is adaptive K as it was; 1 to 4 go down to few picks where those weigh most; 5 to 7 are plain numbers, to compare with.
inline constexpr int kTrimLevels = 8;
struct TrimRules { TrimRule of[kTrimLevels]; };
inline constexpr TrimRules kTrimRules = {{{0.825798f, 7}, {0.75f, 3}, {0.65f, 2}, {0.5f, 1}, {0.35f, 1}, {0.0f, 1}, {0.0f, 2}, {0.0f, 4}}};
inline constexpr int kTrimOf = 16, kTrimOwn = 10, kTrimSlots = 16;

/// What a reply asks for (request key adaptk=): its ceiling in the last layers + 32 x its rule; 0: what the router picked.
inline constexpr int trim_ceiling(int ask) { return ask & 31; }
/// A row's word: its slot and what it asks for; 0 for a row that keeps what the router picked.
inline constexpr uint16_t trim_word(int slot, int ask) { return ask > 0 ? (uint16_t) ((slot % kTrimSlots) << 8 | ask) : (uint16_t) 0; }

/// n_tok rows of `stride` picks out of 512 experts, the best first, after the router (`logits` as it read them). What a row leaves out
/// becomes a pad (id -1, weight 0); with `norm` the weights that stay sum to 1 again. `late`: one of the last layers.
void route_trim(const float* logits, const uint16_t* rows, bool late, const TrimRules& rules, int32_t* ids, float* weights, int n_tok, int stride, bool norm, void* stream);

/// Takes this card's tables for the counts (before a graph with route_trim is recorded).
bool route_trim_ready(std::string& err);
/// What the slot's rows used since the last call, over all cards: picks and rows (one a layer). Waits for no window.
void route_trim_counts(int slot, uint64_t& picks, uint64_t& rows);

}  // namespace basalt::kernels
