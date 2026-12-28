// xlora_prefill.hpp - the routed-expert LoRA of a prompt chunk (xlora_prefill.cu: the kernels; expert_xlora.cpp: the hooks of
// Experts::Group::compute_mmq).  A group's experts (at most kGroup = MMQ_GROUP) have their slices (kernels/xlora.hpp) copied into a
// device scratch; one launch per group adds the gate/up delta onto the GU rows before the SwiGLU, another the down delta onto the Dm rows
// after the down product (the combine then weights it like the base row).  Host-callable only; no CUDA headers.
#pragma once

#include "basalt/models/qwen4exp/kernels/xlora.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill {

namespace xlpf {
constexpr int kGroup = 16;   // == MMQ_GROUP (layout.hpp; checked in expert_xlora.cpp)
/// The experts of one MMQ group: expert q's rows are [rel[q], rel[q + 1]) of the group's rows (rel[n] = the group's row count); slice[q]:
/// its device slice (null: the adapter has no slice there, the rows keep the base result).
struct Slices {
    int n = 0;
    int rel[kGroup + 1] = {};
    const uint8_t* slice[kGroup] = {};
    /// NVFP4 experts: expert q's {s_gate, s_up, s_down, 0} at 4 q (device), or null. `gu` takes rows without s_gate / s_up and leaves them
    /// with both, whether the expert has a slice or not; `dn` takes h with s_down folded in.
    const float* scales = nullptr;
};
/// y[t] = the q8_1 blocks (block_q8_1, H / 32 per row) of the f32 row x[t] (T rows of H); the arithmetic of the decode tiers' quantizer.
bool quantize_tokens(const float* x, void* xq, int T, int H, void* stream);
/// gu[r] (row stride 2 I: gate I, then up I) += the gate/up delta of row r's expert on the q8_1 row of its token src[r] (rows 0..nr-1).
bool gu(const Slices& g, const void* xq, const int32_t* src, float* gu, int64_t nr, float s_gu, int H, int I, int rank, void* stream);
/// dm[r] (row stride H) += the down delta of row r's expert on the f32 SwiGLU row h[r] (I floats).
bool dn(const Slices& g, const float* h, float* dm, int64_t nr, float s_dn, int H, int I, int rank, void* stream);
}  // namespace xlpf

/// The chunk machinery's state (Prefill::Impl::xl): this device's view of the expert adapter, the one the run's mask names, and the scratch.
struct XlPf {
    basalt::kernels::XlTables t;
    int tab = -1;                    ///< the table of the run's adapter
    uint8_t* slices = nullptr;       ///< kGroup device slices
    size_t slices_cap = 0;
    void* xq = nullptr;              ///< the layer's token rows as q8_1
    size_t xq_cap = 0;
};

}  // namespace basalt::prefill
