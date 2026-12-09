// include/basalt/models/qwen4exp/kernels/loop.hpp - the Looped-Qwen4 / Looped-FN loop ops (entry, mixers, LoopCD) on the hc state.
//
// The loop adapter (a `.bsltloop` file) is uploaded once per device.  Two semantics, selected by the file (LoopDev::semantics):
//   1  Looped-Qwen4 (file version 1): n 2048, 4 mixers (rank 128), MLX bf16 rounding, `rms_match` entry/mixer, LoopCD.
//   2  Looped FN, v3 `gated_workspace` (file version 2): n 2560, up to 16 mixers (one before every core layer), FP32 math on
//      BF16-stored weights, no rms_match, no LoopCD (omega 0).
// A state is [T][hc][n] floats (stream-major rows; hc = 4); every norm and rms is per stream row (eps 1e-6).  The ops take the
// engine's PENDING form between layers, R [T][hc][n] + bo [T][n] + inj [T][hc], whose true state is
//   flush(R, bo, inj)[c][i] = R[c][i] + bo[i] * 2 * sigmoid(inj[c] / 4)         (bo null: R is the state)
// and write R with the new state and bo zeroed, so the next layer's fold is an exact no-op.
//
// Semantics 1: the low-rank products are MLX's `(bf16(x) @ A) @ B`: the input, the rank-128 intermediate and the result are
// rounded to bf16, the accumulation is FP32; everything else is FP32.  Each op is three launches (down projection with the
// stream norms fused in, up projection with the per-stream sums of delta^2, combine).
// Semantics 2 (reference: HCPreFoldedWorkspaceEntry / HCPreFoldedCrossPassMixer):
//   norm(v) = v / sqrt(mean(v^2) + eps) * w per stream row (w as stored)
//   entry(p): ns = norm_s(s_prev), na = norm_a(anchor), s_hat = ns * rms(anchor), delta = (cat[ns, na] @ A) @ B,
//             out = anchor + gs[p] * (s_hat - anchor) + gm[p] * delta                       (three launches, like semantics 1)
//   mixer(p, i): u = norm_i(m_prev), delta_i = (u @ A_i) @ B_i, out = opd_i[p] * x + gamma_i[p] * delta_i
// where m_prev (the previous pass's output) is the same for the whole pass, so the pass's n_mix deltas are computed UP FRONT
// in one pair of launches (loop_mix_deltas, batched over the mixers) and each layer then runs ONE elementwise launch
// (loop_mix_apply).  No activation is rounded to bf16.
//
// No op does a host sync or allocation; the scratch is graph-stable.  A window of at most 64 rows reads each weight matrix once
// per tile of 8 rows; a longer prefill chunk runs the same kernels over slabs (512 rows, semantics 2: 64), the matrices
// re-read per tile.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

constexpr int kLoopMaxMixers = 16;
/// Semantics 2: a call with at least kLoopBigTEntry rows (loop_entry) or kLoopBigTMix rows (loop_mix_deltas, loop_mix_delta)
/// runs the FP32 tiled-GEMM path (split-K down GEMM, weights read once per 128 rows, slabs of 512) instead of the 8-row-tile
/// kernels (weights read once per 8 rows).  The GEMM path has a flat cost floor (a few launches of ~100-200 us whatever the
/// rows) and the 8-row path grows linearly (a weight read per 8 rows), so the thresholds are where the lines cross: see the
/// README of the kernels folder for the numbers.  The paths agree to FP32 summation order (about 1e-6 relative); a row's bits
/// depend on which side of its threshold its call is.
constexpr int kLoopBigTEntry = 96;
constexpr int kLoopBigTMix = 128;

struct LoopDev {          // device pointers into one uploaded `.bsltloop` (loop_upload); one per device
    int semantics = 1;    // 1: Looped-Qwen4 (file version 1), 2: Looped FN v3 (file version 2)
    int passes = 0, hc = 0, n = 0, rank_e = 0, rank_m = 0, n_mix = 0;
    int core_start = 0, core_end = 0;
    int mix_layer[kLoopMaxMixers] = {};
    float omega = 0.0f;   // LoopCD weight of `passes` (semantics 1; 0 for semantics 2)
    const float* norm_s = nullptr;       // the stored norm weight (1 + weight for semantics 1), [hc*n]
    const float* norm_a = nullptr;
    const uint16_t* entry_a = nullptr;   // bf16 [2*hc*n][rank_e]
    const uint16_t* entry_b = nullptr;   // bf16 [rank_e][hc*n]
    const float* gs = nullptr;           // [passes-1][hc*n]; pass p (1-based) reads row p-1
    const float* gm = nullptr;
    struct Mix {
        const float* norm = nullptr;     // [hc*n]
        const uint16_t* a = nullptr;     // bf16 [hc*n][rank_m]
        const uint16_t* b = nullptr;     // bf16 [rank_m][hc*n]
        const float* gamma = nullptr;    // [passes-1][hc*n]
        const float* opd = nullptr;
    } mix[kLoopMaxMixers];
    void* base = nullptr;                // the one device allocation (loop_free)
};

/// Parse and validate a `.bsltloop` (layout in serve/engine/loop.py), copy it to the current device.  false + err on a
/// malformed file or a shape the kernels do not run (version 1: hc 4, n 2048, ranks 128, 4 mixers, 2 or 3 passes; version 2:
/// hc 4, n 2560, ranks 128, 1..16 mixers inside the core range, `semantics` 2, 2..8 passes).
bool loop_upload(const void* host_file_bytes, size_t len, LoopDev& out, std::string& err);
void loop_free(LoopDev&);
/// Scratch bytes the ops need for up to max_T rows (graph-stable: the caller owns it, any op may use all of it).  The version
/// without the device is semantics 1 only; semantics 2 (entry, loop_mix_deltas) needs the overload with the device.
size_t loop_scratch_bytes(int max_T);
size_t loop_scratch_bytes(int max_T, const LoopDev&);
/// Bytes of the delta buffer loop_mix_deltas fills for up to max_T rows ([n_mix][T][hc*n] floats, n_mix <= 16, hc*n = 10240).
size_t loop_deltas_bytes(int max_T);

// States in the PENDING form are R [T][hc][n], bo [T][n] or null (already flushed), inj [T][hc] (ignored without bo).
// anchor, s_prev, m_prev and s0 are FLUSHED [T][hc][n]; `pass` is 1-based (gate row pass-1, at most passes-1).

/// out = flush(R, bo, inj); R, bo unchanged.  Both semantics.
void loop_flush(const float* R, const float* bo, const float* inj, float* out, int T, const LoopDev&, cudaStream_t);
/// s_prev_out = flush(R, bo, inj) (the previous pass's output, which this pass's mixers read); R <- entry(pass, anchor,
/// s_prev); bo zeroed.  Both semantics (the entry formula follows LoopDev::semantics).
void loop_entry(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t);
/// Semantics 1: R <- mixer(pass, layer mix_layer[mixer_index], flush(R, bo, inj), s_prev); bo zeroed.
void loop_mixer(float* R, float* bo, const float* inj, const float* s_prev, int mixer_index, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t);
/// Semantics 1: R <- rms_match(res + omega * (res - s0), res) per stream with res = flush(R, bo, inj); bo zeroed.
void loop_cd(float* R, float* bo, const float* inj, const float* s0, int T, const LoopDev&, void* scratch,
             cudaStream_t);

/// Semantics 2, once per pass: deltas[i][t] = (norm_i(m_prev[t]) @ A_i) @ B_i for every mixer i < n_mix, T rows; deltas is
/// [n_mix][T][hc*n] FP32, caller-owned (loop_deltas_bytes(max_T) >= n_mix * T * hc*n * 4; mixer i's rows start at
/// deltas + i*T*hc*n), scratch from loop_scratch_bytes(max_T, dev).  `pass` is only range-checked (the deltas do not depend on
/// it).  Two launches per slab of 64 rows below the threshold or of 512 rows (the GEMM path).
void loop_mix_deltas(const float* m_prev, int pass, int T, const LoopDev&, float* deltas, void* scratch, cudaStream_t);
/// The same for ONE mixer: delta [T][hc*n] = (norm_i(m_prev) @ A_i) @ B_i, what loop_mix_deltas puts in mixer
/// i's slice (to FP32 summation order: the GEMM path's split-K count depends on the batch).  For prefill chunks of thousands of rows, where the [n_mix][T][hc*n] buffer (40 KiB x 16 per row) is too large:
/// compute a mixer's delta right before its layer (T = 4096: 168 MB).
void loop_mix_delta(const float* m_prev, int mixer_index, int pass, int T, const LoopDev&, float* delta, void* scratch,
                    cudaStream_t);
/// Semantics 2, one launch per layer: R <- opd_i[pass-1] * flush(R, bo, inj) + gamma_i[pass-1] * delta_i; bo zeroed.
/// delta_i = deltas + mixer_index * T * hc*n of loop_mix_deltas.  Elementwise (each output element needs only its own R, bo, inj
/// gate and delta element), so a layer's input fold could absorb it: see the README of this folder.
void loop_mix_apply(float* R, float* bo, const float* inj, const float* delta_i, int mixer_index, int pass, int T,
                    const LoopDev&, cudaStream_t);

}  // namespace basalt::kernels
