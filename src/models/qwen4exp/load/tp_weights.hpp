#pragma once
// src/models/qwen4exp/load/tp_weights.hpp - the dense weights of one tensor-parallel stage: card `half` of 2 holds half of every
// core layer in [lb, le) (tp_slice.hpp says which part of which tensor), and this puts them into a WeightTable under the pack's names
// with the half shapes. Replicated tensors are whole (dense rows in the arena by WeightTable::load, the hyper-connection FP8 rows by
// hc_fp8_place); a cut tensor is read whole from the pack, cut on the host by tp_apply and uploaded into one block of the card, where
// a row points at it (int8 projections as the int8 form WeightRef::i8, with the native int8-row matrix when `q8_1` is given, as
// DenseI8::place does; bf16 / f32 rows as `data`). The routed experts are not here.
#include "dense_i8.hpp"
#include "tp_slice.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/weights.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp {

/// What a stage's load put on its card (device memory the caller frees with release()).
struct TpWeights {
    int dev = -1;
    void* arena = nullptr;      ///< the replicated dense rows of the stage's layers (WeightTable::load, skip set)
    uint64_t arena_bytes = 0;
    void* block = nullptr;      ///< the cut tensors' halves and the replicated int8 copies, each plane padded to 256 bytes
    uint64_t block_bytes = 0;
    void* fp8 = nullptr;        ///< hc_fp8_place's matrices: the stage's layers' and the head's
    uint64_t fp8_bytes = 0;
    uint64_t cut_bytes = 0;     ///< the raw bytes of the cut tensors' halves (what the block holds of them)
    /// Frees the three allocations (on `dev`).
    void release();
};

/// Loads the dense weights of layers [lb, le) for card `half` (0 or 1) of the tensor-parallel pair onto device `dev` into `wt`.
/// `q8_1`: the decode's activation scratch on that device (null: no native int8-row matrices). The reads of the replicated rows are
/// queued on `reads` and land when the caller runs that pass; the cut tensors are on the card when this returns. `i8` is the pack's
/// DenseI8 (open() on meta.dense_i8 with the dense index's names) and hc_fp8_read(mf) must have run. False with `err` on a tensor
/// the pack and the slicer disagree on (name, store or shape), a read or CUDA failure; `out` then holds what to release().
bool tp_weights_load(const basalt::core::ModelFile& mf, const basalt::core::PackFiles& pack, const DenseI8& i8, const TpGeom& g,
                     int half, int64_t lb, int64_t le, int dev, void* q8_1, basalt::core::WeightTable& wt,
                     basalt::core::LoadPlan& reads, TpWeights& out, std::string& err);

}  // namespace basalt::models::qwen4exp
