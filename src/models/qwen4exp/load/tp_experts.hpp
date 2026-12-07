// src/models/qwen4exp/load/tp_experts.hpp - the routed experts a tensor-parallel T stage holds: the ff half of every NVFP4 blob of
// its core layers [lb, le) (half 0: ff rows [0, 256), half 1: [256, 512)), 884,752 bytes against 1,769,488 (the layout's blobs end at their FP32 tail; the 144-padded 884,880 of `expert_ff_slice_bytes` is not the stride). The layout the stage's
// expert cache and tiles are sized from, and the cut of one layer's blobs out of the whole ones. Host only, no CUDA.
#pragma once
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp {

/// The expert layout of a T stage: `full` with, in layers [lb, le), the half blob (fmt of width ff / 2 with the same SwiGLU
/// settings, `bytes` = the half blob's size, 884,752, `max_blob` and `total` of the result) and every layer's `offset` repacked densely in the
/// stage's own arena order (layers outside [lb, le) keep their whole blobs). `offset` is therefore NOT where the layer lives in the
/// pack file: reads of the pack keep using the whole layout. Empty (native false), with `err`, when the range is not inside the
/// layout or a layer of it is not NVFP4 (gate, up and down type 40), has ff other than 512, or does not cut into whole blocks.
basalt::kernels::cpu::ExpertLayout tp_expert_layout(const basalt::kernels::cpu::ExpertLayout& full, int64_t lb, int64_t le,
                                                    std::string& err);

/// Half `half` (0 or 1) of one blob of `layer`: `src` is the whole blob (`full.blob_bytes(layer)`), `dst` receives
/// the half blob's `bytes` (the padding past its tail is not written). False, with `err`, when the layer is not an NVFP4 ff-512 layer or `half` is not 0 / 1.
bool tp_half_blob(const basalt::kernels::cpu::ExpertLayout& full, int64_t layer, int half, const uint8_t* src, uint8_t* dst,
                  std::string& err);

/// Half `half` of every expert of `layer`: `src_layer` holds the layer's `n_expert` whole blobs back to back, `dst` receives their
/// halves back to back (`n_expert` x the half blob size).
bool tp_fill_half_blobs(const basalt::kernels::cpu::ExpertLayout& full, const uint8_t* src_layer, int64_t layer, int half,
                        uint8_t* dst, std::string& err);

}  // namespace basalt::models::qwen4exp
