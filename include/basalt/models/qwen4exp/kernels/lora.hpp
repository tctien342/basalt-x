// include/basalt/models/qwen4exp/kernels/lora.hpp - LoRA adapters applied unmerged, per row (`--lora NAME=FILE`).
//
// Each loaded adapter owns one bit of a row's mask (its `--lora` position).  A slot's mask comes with its request
// (`lora=<hex>`) and reaches the verify windows as one mapped u32 per row, so the captured graphs are the same for every
// mix of adapters: a row whose mask has no bit of a module's adapters is left bit-identical.
//
// Head (lm_head) adapters: after the window's head, for every row and every head adapter i in its mask,
//   logits[t] += scale_i * B_i (A_i h_t)        h_t = the head's input row (FP32), A_i, B_i BF16, FP32 accumulation.
// The head must be exact for such rows (Verifier::head_keep), so the delta is added to every logit.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct LoraHeadHost {
    int bit = 0;          // the adapter's mask bit
    int rank = 0;
    float scale = 0.0f;
    std::vector<uint16_t> a, b;   // A rank x n_embd, B n_vocab x rank (BF16)
};

/// The adapters' names in mask-bit order and which bits a request may name (every module kind runs here).
void lora_register(const std::vector<std::string>& names, uint32_t runnable);
const std::vector<std::string>& lora_names();
uint32_t lora_runnable_mask();
/// `name:r` (runnable) or `name:-` per adapter, comma-separated, for the INFO line; empty without adapters.
std::string lora_info();

/// The head adapters (host copies, once at startup); n_embd / n_vocab are the head's.
bool lora_head_set(std::vector<LoraHeadHost> adapters, int64_t n_embd, int64_t n_vocab, std::string& err);
/// The bits of the adapters that have a head module (0: none).
uint32_t lora_head_mask();
/// Upload the head tables on the current device (the head's, of n_embd x n_vocab); no-op without head adapters or
/// when already there; false when the adapters' head is of another width.
bool lora_head_replicate(int64_t n_embd, int64_t n_vocab, std::string& err);
/// Scratch floats lora_head_apply needs for T rows.
int64_t lora_head_scratch_floats(int T);
/// logits (T x n_vocab) += the head adapters of each row's mask (row_masks: T u32, GPU-visible), on `stream`.
void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream);

}  // namespace basalt::kernels
