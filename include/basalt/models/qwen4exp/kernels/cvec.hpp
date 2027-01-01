// include/basalt/models/qwen4exp/kernels/cvec.hpp - a control vector on the residual stream: the engine's side of llama.cpp's
// `llama_adapter_cvec` with the `--cvec-mode` / `--cvec-dir` extension of the `experimental-speed-projection`
// package (its `02-cvec-projection-mode.patch`, and `01-qwen4exp-cvec-hooks.patch` for WHERE it applies).
//
// After layer l's FFN write - llama.cpp's `build_cvec(res_hc, il)` right after the layer's second
// `build_hc_combine` - every one of the hc residual streams h of every token becomes
//
//   project:  h <- h - s_l (h . v_l) v_l        v_l = d / |d|, s_l = |d|, d = the scaled direction
//   add:      h <- h + d                        llama.cpp's stock additive control vector
//
// for l in [first, last].  `d` is the GGUF's `direction.<src>` times the file's scale (summed over files), with
// src = l (per-layer) or one fixed layer (single:L, project mode only), exactly as llama.cpp's loader places it;
// layer 0 has no direction.  Off unless a vector is loaded (--control-vector-scaled); a loaded one is switched
// per request through a device flag, so the captured graphs are the same either way.  With the flag off the
// result is bit-identical to the engine without a vector: the kernel then only applies the pending residual
// write, with the fused read's own arithmetic.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct Cvec {
    const float* dir = nullptr;   ///< device, n_layers * n_embd: project = the unit v_l, add = d_l; zero rows elsewhere
    const float* s = nullptr;     ///< device, n_layers: project = s_l, add = 1; 0 = the layer is not steered
    const int* on = nullptr;      ///< device int: 0 = this request runs the stock model
    int mode = 0;                 ///< 0 = project, 1 = add
    int first = 0, last = -1;     ///< the steered layers, inclusive
    int64_t n_embd = 0, hc = 0;
    bool loaded() const { return dir != nullptr; }
    /// Layer l's FFN write is followed by the vector (with a real direction there).  Decided at load time, never
    /// per request: it changes where the residual write happens, so the graphs depend on it.
    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;    ///< host copy of s_l != 0
};

/// The loaded vector (empty until `cvec_upload`).
const Cvec& cvec();

/// Upload a vector built by the loader: `dir` is n_layers * n_embd, `s` n_layers (see `Cvec`).  Starts ON.
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);

/// A split: put the loaded vector's tables on the CURRENT device too (cvec_apply uses the tables of the device it
/// runs on, and every stage of a layer split or a prompt split applies the vector on its own card).  No-op without a
/// vector or when this device has them already.
bool cvec_replicate(std::string& err);

/// The per-request switch, on every device that holds the vector.  Synchronizes them when it changes, so call it
/// between requests.
void cvec_set_enabled(bool on);
bool cvec_enabled();

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd).  With `write`, the
/// pending FFN write `R += bo * 2 sigmoid(inj / hc)` (the fused read's arithmetic) is applied first, for callers
/// whose writes are folded into the next layer's read; without it, R must already hold the layer's output.
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream);

/// Immutable startup table on the current CUDA device: unscaled FP32 B[layer first..last][width][2], row-major (Qwen4: 8..33,
/// 2048; Flash-Next: 0..47, 2560).  Layers outside first..last are not projected.
bool ucen_upload(const std::vector<float>& basis, int first, int last, int width, std::string& err);
/// Replicate the table on the current device at startup. No-op if absent or already present here.
bool ucen_replicate(std::string& err);
bool ucen_loaded();
bool ucen_covers(int64_t layer, int64_t n_embd);

/// Project packed FP32 writer rows in place before residual injection: bo -= 1.5 B (B^T bo).  The same call projects the
/// token-embedding rows (layer = the first covered layer) and the PLE value rows (layer 1) of a model whose artifact covers them;
/// where it does not cover the layer it does nothing.
/// One GPU-visible byte per row (zero leaves it untouched); nullptr projects all rows for scalar prefill.
void ucen_project(float* bo, int64_t layer, int64_t rows, const uint8_t* row_flags, cudaStream_t stream);
/// The same over BF16 rows (the prompt path's writer rows): each row is read, projected in FP32 and rounded back to BF16.
void ucen_project_bf16(uint16_t* bo, int64_t layer, int64_t rows, const uint8_t* row_flags, cudaStream_t stream);

/// Repeated runs (core::ModelGeometry::runs_made): writer row t times gains[t * stride] (GPU-visible), or times `gain` for every row
/// when `gains` is null.  A row times 1 is not touched; times 0 it is zero, so the layer's write adds nothing.
void run_gain(float* bo, int64_t rows, int64_t width, const float* gains, int64_t stride, cudaStream_t stream);
void run_gain_bf16(uint16_t* bo, int64_t rows, int64_t width, float gain, cudaStream_t stream);

}  // namespace basalt::kernels
