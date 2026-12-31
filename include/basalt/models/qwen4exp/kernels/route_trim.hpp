#pragma once
// include/basalt/models/qwen4exp/kernels/route_trim.hpp - adaptive K: a decode row uses as many of its routed experts as it needs.
#include <cstdint>
#include <string>

namespace basalt::kernels {

/// A row keeps its best picks until they weigh `share` of its best kTrimOf, and at least `fewest`: at most 10 in a layer, or the row's own
/// ceiling in the last layers, where max thinking uses more too (tools/keep/adaptive_late.py, "share").
struct TrimRule { float share; int fewest; };
/// The rules by ask / 32: as many as it needs, and fast.
struct TrimRules { TrimRule of[2]; };
inline constexpr TrimRules kTrimRules = {{{0.825798f, 7}, {0.65f, 2}}};
inline constexpr int kTrimOf = 16, kTrimOwn = 10, kTrimSlots = 16;

/// What a reply asks for (request key adaptk=, serve/expert_modes.py): 0 what the router picked, 10 to 16 as many as it needs with that ceiling in the last layers,
/// 32 + 10 fast, 64 + 10 faster, which leaves out the light ones by route_mode's rule.
inline constexpr int kAskEnd = 96;
inline constexpr int trim_ceiling(int ask) { return ask & 31; }
inline constexpr bool ask_light(int ask) { return ask >= 64; }
/// A row's word: its slot and what it asks for, kTrimUncounted when a quality mode follows, whose kernel counts the row; 0 for a row that this rule leaves alone.
inline constexpr int kTrimUncounted = 128;
inline constexpr uint16_t trim_word(int slot, int ask, int quality) {
    return ask > 0 && !ask_light(ask) ? (uint16_t) ((slot % kTrimSlots) << 8 | (quality != 0 ? kTrimUncounted : 0) | ask) : (uint16_t) 0;
}

/// n_tok rows of `stride` picks out of 512 experts, the best first, after the router (`logits` as it read them). What a row leaves out
/// becomes a pad (id -1, weight 0); with `norm` the weights that stay sum to 1 again. `late`: one of the last layers.
void route_trim(const float* logits, const uint16_t* rows, bool late, const TrimRules& rules, int32_t* ids, float* weights, int n_tok, int stride, bool norm, void* stream);

/// Takes this card's tables for the counts (before a graph with route_trim is recorded).
bool route_trim_ready(std::string& err);
/// This card's table for the counts, two words a slot (picks, rows); null before route_trim_ready. route_mode counts its rows there too.
uint32_t* route_count_table();
/// What the slot's rows used since the last call, over all cards: picks and rows (one a layer). Waits for no window.
void route_trim_counts(int slot, uint64_t& picks, uint64_t& rows);

}  // namespace basalt::kernels
