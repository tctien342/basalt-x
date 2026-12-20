// include/basalt/models/qwen4exp/kernels/xlora.hpp - routed-expert LoRA (BSLTLORA kinds 14/15, `experts.gate_up_proj` /
// `experts.down_proj`): the deltas of the experts a token is routed to, on CUDA0.
//
// Per (layer, expert e) an adapter has Q8 records (lora_file.hpp): A [rank][in] int8 with f16 scales per 32 inputs, B [out][rank]
// int8 with one f32 scale per row.  The delta of expert e on x is  scale * (Bq_e * Bd) @ ((Aq_e * Ad) @ x)  (dequantised in f32, f32
// accumulation).  One routed entry is (token t, slot j): entry = t * K + j, expert ids[entry] (-1: padding, skipped), weight w[entry].
//
//   gate/up:  g, u = W_gu x + dgu   with dgu[entry] = [gate delta (I) | up delta (I)]   -> xlora_gu writes dgu (+ flag)
//   down:     y = W_d h' + dW_d h'  with h' = silu(g + dg) * (u + du), written by the tier that formed it -> xlora_down adds
//             out[t] += sum_j w[t*K+j] * dW_d h'[t*K+j]   (the base y = W_d h' stays the tiers' business)
// An entry carries a delta when its id >= 0 and its row's mask (row_mask[t], or *uniform when row_mask is null) hits some table's mask.
// Several adapters add: every hit table contributes, in table order.
//
// Contract: xlora_gu writes flag[entry] (0 or 1) for EVERY entry of [0, n_tok * K) and dgu[entry][0 .. 2I) only for flagged entries
// (unflagged: dgu untouched).  xlora_down reads flag / hx and writes only out rows that have a flagged entry (out[t] += ...); rows
// without one are untouched.  Results do not depend on scheduling: one block per entry (gu) / per row (down), K entries summed in j
// order.  A table's gu (dn) may be null (the adapter has no module of that kind on the layer): it then contributes nothing there
// (dgu of a flagged entry is zero where no table has gu).  All pointers are GPU-visible (device or mapped pinned host); `tab[i].gu/dn`
// point into the adapter's pool range (stable for its life; only read for rows whose mask has `tab[i].mask`).
#pragma once

#include <cstdint>

namespace basalt::kernels {

struct XloraTable { const uint8_t* gu; const uint8_t* dn; float s_gu, s_dn; uint32_t mask; };   // one adapter's layer (device ptrs)
constexpr int kXloraMaxTables = 4;
struct XloraArgs {
    XloraTable tab[kXloraMaxTables]; int n_tab;          // adapters with expert modules on this layer (pool pointers, fixed VA)
    int rank, H, I, n_expert;
    const int32_t* ids; const float* w; int n_tok, K;     // entry = t*K + j; ids -1 = pad (skip)
    const uint32_t* row_mask; const uint32_t* uniform;    // per-row masks (verify window) or one uniform mask (prefill): *uniform
    const float* x;                                       // FFN input rows [n_tok][H] f32
    float* dgu;   uint8_t* flag;                          // out of xlora_gu: [n_tok*K][2I] f32 delta, [n_tok*K] 1 = entry has a delta
    const float* hx;                                      // in to xlora_down: [n_tok*K][I] f32 h' written by the tiers
    float* out;                                           // xlora_down: out[t] += sum_j w[t*K+j] * dW_d h'   ([n_tok][H])
};
/// Both throw std::runtime_error on a launch error or unsupported geometry (H, I not multiples of 32, rank < 1).  `stream`: a cudaStream_t.
void xlora_gu(const XloraArgs&, void* stream);
void xlora_down(const XloraArgs&, void* stream);

}  // namespace basalt::kernels
