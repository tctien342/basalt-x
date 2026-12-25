#pragma once
// include/basalt/models/qwen4exp/kernels/expert_set.hpp - routing among a part of each layer's experts: the published "pruned" lists
// (which experts a model cut for code, writing, ... would keep) applied to the whole model, a conversation at a time.
//
// A set is one byte an expert, layers x experts, 1 = kept. A row of set s has the logits of every other expert at -inf before the top-k
// and its softmax, which is what a model without those experts computes. Set 0 is the model itself. The tables lie at a fixed address on
// every card (graphs carry it), made with the first set: an engine that has none holds nothing.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

inline constexpr int kExpertSets = 15;   ///< named sets held at a time, numbered from 1
inline constexpr int kSlotSets = 16;     ///< and one a slot, chosen for its conversation: slot b's is at kExpertSets + 1 + b
inline constexpr int kSetPlaces = kExpertSets + kSlotSets;
inline constexpr uint8_t kCountPicks = 2;   ///< every entry of a slot's table: all experts are kept, and `expert_set_counts` gives picks, not weights

/// FNV-1a over the table: what names a set, in a request and in a conversation's tag.
uint64_t expert_set_digest(const uint8_t* keep, int64_t n);

/// Puts a table at place `index` (1..kSetPlaces) on every card. No row may be running with that index.
bool expert_set_put(int index, const uint8_t* keep, int64_t layers, int64_t experts, std::string& err);

/// One layer of set `index` on the host (the prompt path's copies); null without sets.
const uint8_t* expert_set_host(int index, int64_t layer);

/// The logits [n_tok, experts] of layer `layer`, in place, on the current device. `rows`: each row's set (mapped host memory), or null:
/// all rows are of set `all`. Throws when no table is there.
/// The rows of a slot's own set also add the weights of the ten experts they would pick among all (a row's sum is 1) to that slot's counts.
void expert_set_mask(float* logits, const uint8_t* rows, int all, int64_t layer, int n_tok, void* stream);

/// Adds the counts of the slot's place `index` over all cards to `out` (layers x experts) and starts them again; null: only that. No row may
/// be running with that index; the other slots' rows may, neither this nor `expert_set_put` waits for them.
bool expert_set_counts(int index, std::vector<float>* out, std::string& err);

}  // namespace basalt::kernels
