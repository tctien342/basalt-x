// include/basalt/models/qwen4exp/kernels/loop.hpp - the Looped-Qwen4 loop ops (entry, mixers, LoopCD) on the hc state.
//
// The loop adapter (a `.bsltloop` file, 1 + 4 mixers of rank 128) is uploaded once per device.  A state is [T][hc][n]
// floats (stream-major rows; hc = 4, n = 2048); every norm and rms is per stream row (eps 1e-6).  The ops take the
// engine's PENDING form between layers, R [T][hc][n] + bo [T][n] + inj [T][hc], whose true state is
//   flush(R, bo, inj)[c][i] = R[c][i] + bo[i] * 2 * sigmoid(inj[c] / 4)         (bo null: R is the state)
// and write R with the new state and bo zeroed, so the next layer's fold is an exact no-op.
//
// The low-rank products are MLX's `(bf16(x) @ A) @ B`: the input, the rank-128 intermediate and the result are rounded
// to bf16, the accumulation is FP32; everything else is FP32.  Each op is three launches (down projection with the
// stream norms fused in, up projection with the per-stream sums of delta^2, combine) with no host sync, no allocation
// and graph-stable scratch.  A window of at most 64 rows reads each weight matrix once per tile of 8 rows; a longer
// prefill chunk runs the same kernels over slabs of at most 512 rows (the matrices re-read per tile).
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

struct LoopDev {          // device pointers into one uploaded `.bsltloop` (loop_upload); one per device
    int passes = 0, hc = 0, n = 0, rank_e = 0, rank_m = 0, n_mix = 0;
    int mix_layer[4] = {};
    float omega = 0.0f;   // LoopCD weight of `passes`
    const float* norm_s = nullptr;       // 1 + workspace_entry.norm_s.weight, [hc*n]
    const float* norm_a = nullptr;
    const uint16_t* entry_a = nullptr;   // bf16 [2*hc*n][rank_e]
    const uint16_t* entry_b = nullptr;   // bf16 [rank_e][hc*n]
    const float* gs = nullptr;           // [passes-1][hc*n]; pass p (1-based) reads row p-1
    const float* gm = nullptr;
    struct Mix {
        const float* norm = nullptr;     // 1 + mixer.L.norm.weight, [hc*n]
        const uint16_t* a = nullptr;     // bf16 [hc*n][rank_m]
        const uint16_t* b = nullptr;     // bf16 [rank_m][hc*n]
        const float* gamma = nullptr;    // [passes-1][hc*n]
        const float* opd = nullptr;
    } mix[4];
    void* base = nullptr;                // the one device allocation (loop_free)
};

/// Parse and validate a `.bsltloop` (layout in serve/engine/loop.py), copy it to the current device.  false + err on a
/// malformed file or a shape the kernels do not run (hc 4, n 2048, ranks 128, 4 mixers).
bool loop_upload(const void* host_file_bytes, size_t len, LoopDev& out, std::string& err);
void loop_free(LoopDev&);
/// Scratch bytes the ops need for up to max_T rows (graph-stable: the caller owns it, any op may use all of it).
size_t loop_scratch_bytes(int max_T);

// States in the PENDING form are R [T][hc][n], bo [T][n] or null (already flushed), inj [T][hc] (ignored without bo).
// anchor, s_prev and s0 are FLUSHED [T][hc][n]; `pass` is 1-based (gate row pass-1, at most passes-1).

/// out = flush(R, bo, inj); R, bo unchanged.
void loop_flush(const float* R, const float* bo, const float* inj, float* out, int T, const LoopDev&, cudaStream_t);
/// s_prev_out = flush(R, bo, inj) (the previous pass's output, which this pass's mixers read); R <- entry(pass, anchor,
/// s_prev); bo zeroed.
void loop_entry(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t);
/// R <- mixer(pass, layer mix_layer[mixer_index], flush(R, bo, inj), s_prev); bo zeroed.
void loop_mixer(float* R, float* bo, const float* inj, const float* s_prev, int mixer_index, int pass, int T,
                const LoopDev&, void* scratch, cudaStream_t);
/// R <- rms_match(res + omega * (res - s0), res) per stream with res = flush(R, bo, inj); bo zeroed.
void loop_cd(float* R, float* bo, const float* inj, const float* s0, int T, const LoopDev&, void* scratch,
             cudaStream_t);
/// B2+ pullback (split max): R <- (1 + c[s]) * res - c[s] * s0 per stream s (0..3), res = flush(R, bo, inj); s0 = the pass-0 flushed
/// state; bo zeroed.  c = 0 leaves res exactly.  FP32, no reduction; `c` is read on the host at the call (a kernel argument).
void loop_pullback(float* R, float* bo, const float* inj, const float* s0, const float c[4], int T, const LoopDev&, cudaStream_t);

}  // namespace basalt::kernels
