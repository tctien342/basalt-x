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
    bool all_depths = false;   // semantics 2: gs / gm / gamma / opd hold the gates of every depth 2 .. passes (loop_gate_row), not of `passes` alone
    int core_start = 0, core_end = 0;
    int mix_layer[kLoopMaxMixers] = {};
    float omega = 0.0f;   // LoopCD weight of `passes` (semantics 1; 0 for semantics 2)
    const float* norm_s = nullptr;       // the stored norm weight (1 + weight for semantics 1), [hc*n]
    const float* norm_a = nullptr;
    const uint16_t* entry_a = nullptr;   // bf16 [2*hc*n][rank_e]
    const uint16_t* entry_b = nullptr;   // bf16 [rank_e][hc*n]
    const float* gs = nullptr;           // [passes-1][hc*n]; pass p (1-based) reads row p-1 (all_depths: row loop_gate_row)
    const float* gm = nullptr;
    struct Mix {
        const float* norm = nullptr;     // [hc*n]
        const uint16_t* a = nullptr;     // bf16 [hc*n][rank_m]
        const uint16_t* b = nullptr;     // bf16 [rank_m][hc*n]
        const float* gamma = nullptr;    // [passes-1][hc*n]
        const float* opd = nullptr;
    } mix[kLoopMaxMixers];
    void* base = nullptr;                // the one device allocation (loop_free)
    bool base_owned = true;              // false: the caller's memory (loop_upload's `mem`), not freed by loop_free
    // --exp loop_exit (semantics 1, omega 0; loop_exit_setup): the per-token exit of Adaptive-Looped-Qwen4 (loop_exit below)
    int exit_mode = 0;                   // 0: LoopCD; 1: exit select; 2: measure only (syndromes counted, every row keeps the last pass)
    float tau1 = 2.536153f, tau2 = 2.607781f;
    unsigned* syn_hist = nullptr;        // device [2][kLoopSynBins][kLoopSynBins] (source 0 prompt, 1 decode; s1 bin, s2 bin); null: none
};

/// The syndrome histogram: kLoopSynBins bins of 4 / kLoopSynBins over [0, 4) (a value outside lands in the edge bin).
constexpr int kLoopSynBins = 800;

/// The gate row of pass `pass` of a reply of `depth` passes: the gates depend on both, the matrices and norms are shared.
inline int loop_gate_row(const LoopDev& L, int depth, int pass) { return (L.all_depths ? (depth - 1) * (depth - 2) / 2 : 0) + pass - 1; }
/// `L` as the loop of `depth` passes, for rows that all run that many (the prompt path): the same device memory, which stays L's to free.
LoopDev loop_at_depth(const LoopDev& L, int depth);

/// Parse and validate a `.bsltloop` (layout in serve/engine/loop.py), copy it to the current device.  false + err on a
/// malformed file or a shape the kernels do not run (version 1: hc 4, n 2048, ranks 128, 4 mixers, 2 or 3 passes; version 2:
/// hc 4, n 2560, ranks 128, 1..16 mixers inside the core range, `semantics` 2, 2..8 passes).
/// `mem` (len bytes of device memory, the caller's): the weights go there and loop_free leaves it; `header_only`: the header's facts
/// only, no device memory and null weight pointers (a lazy loop: loaded with its first use).  Both keep `out`'s loop_exit setup.
bool loop_upload(const void* host_file_bytes, size_t len, LoopDev& out, std::string& err, void* mem = nullptr, bool header_only = false);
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
/// `gate_rows` (device, [T]; semantics 2 below kLoopBigTEntry rows, here and in loop_mix_apply): each row's own gate row, for rows of
/// different depths in one call; an all_depths device needs it.  Null: row pass-1 for all.
void loop_entry(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t, const int32_t* gate_rows = nullptr);
/// Semantics 1: R <- mixer(pass, layer mix_layer[mixer_index], flush(R, bo, inj), s_prev); bo zeroed.
void loop_mixer(float* R, float* bo, const float* inj, const float* s_prev, int mixer_index, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t);
/// Semantics 1: R <- rms_match(res + omega * (res - s0), res) per stream with res = flush(R, bo, inj); bo zeroed.
void loop_cd(float* R, float* bo, const float* inj, const float* s0, int T, const LoopDev&, void* scratch,
             cudaStream_t);

/// Adaptive-Looped-Qwen4 (rapid-mlx; reference vllm `_hc_syndrome_l27`), in place of loop_cd at the last pass's end (exit_mode
/// 1 or 2, semantics 1, omega 0).  Per row, FP32, the hc syndrome of a flushed core exit x:
///     syn(x) = hc - |sum_a x_a / (|x_a| + 1e-8)|^2 / hc          (range [0, 4]; streams a = 0..3)
/// s1 = syn(s0) (pass 0's exit), s2 = syn(s1) (pass 1's exit; passes 3 only).  exit_mode 1: R <- s0 when s1 <= tau1, else
/// (passes 3) s1 when s2 <= tau2, else flush(R, bo, inj) (the last pass's); exit_mode 2: R <- flush(R, bo, inj).  bo zeroed.
/// Every pass has run (compute all: the vllm semantics); only the state the layers after the core read changes.  With
/// syn_hist, each row adds 1 at [source][bin(s1)][bin(s2)] (source 0 prompt, 1 decode; s2 bin 0 at 2 passes).
void loop_exit(float* R, float* bo, const float* inj, const float* s0, const float* s1, int T, const LoopDev&, int source,
               cudaStream_t);
/// Sets the exit fields of an uploaded semantics-1 file on the current device; `hist` allocates syn_hist (zeroed; freed by
/// loop_free).  false + err for semantics 2, omega != 0 or a mode outside 0..2.
bool loop_exit_setup(LoopDev&, int mode, float tau1, float tau2, bool hist, std::string& err);
/// Adds syn_hist (2 * kLoopSynBins^2 counts) into `acc` (sized by the caller); false when there is none.  Synchronous copy.
bool loop_syn_hist_add(const LoopDev&, unsigned long long* acc);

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
                    const LoopDev&, cudaStream_t, const int32_t* gate_rows = nullptr);

}  // namespace basalt::kernels
