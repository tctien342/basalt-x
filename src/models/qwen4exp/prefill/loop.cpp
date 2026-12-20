// src/models/qwen4exp/prefill/loop.cpp - Looped-Qwen4 prompt pieces; see the folder README.
//
// A piece (Prefill::set_loop_piece) is one run() over a sub-range of the stage's layers.  Between layers the prefill's R
// is the FLUSHED state ([T][hc*n_embd], bo already folded in by gr_write), so the loop ops take bo = null and the
// next layer's norm starts from the changed R: the write that precedes a boundary where an op changes R is never
// fused with the next half's norm (loop_changes), and `normed` is false there.
#include "run.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <exception>
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace {

int mixer_index(const kernels::LoopDev& d, int64_t l) {
    for (int i = 0; i < d.n_mix; ++i)
        if (d.mix_layer[i] == l) return i;
    return -1;
}

// the scratch the loop ops run on: the piece's own (a looped read under loop_p1) or the layout's
inline void* scratch_of(const LoopPiece& lp, void* layout) { return lp.scratch != nullptr ? lp.scratch : layout; }

}  // namespace

bool Prefill::Run::loop_check() {
    auto fail = [&](const std::string& why) {
        err = "prefill: loop piece: " + why;
        return false;
    };
    if (owner.rows_in_place_) return fail("cannot follow continue_in_place");
    if (lp.lb < owner.stage_lb_ || lp.le > owner.stage_le_ || lp.lb >= lp.le) return fail("layers outside the stage's range");
    if (lp.in == nullptr && lp.lb != 0) return fail("a piece that does not start at layer 0 needs input rows");
    if (lp.last != (lp.le == g.n_layers)) return fail("last must be set exactly when the piece ends at the last layer");
    if (lp.last && owner.next_ != nullptr) return fail("the last piece's stage has a successor");
    if (lp.pass < 0 || lp.core_lb >= lp.core_le) return fail("pass or core range");
    const bool core_end = lp.lb < lp.core_le && lp.core_le <= lp.le;   // the piece contains layer core_le - 1 as a layer it ends or passes
    const bool entry = lp.pass >= 1 && lp.lb == lp.core_lb;
    if (lp.pass >= 1 && lp.lb < lp.core_lb) return fail("a pass >= 1 piece cannot start before the core");
    bool mixers = false;
    if (lp.pass >= 1 && lp.dev != nullptr) {
        for (int i = 0; i < lp.dev->n_mix; ++i) {
            const int64_t l = lp.dev->mix_layer[i];
            mixers = mixers || (l >= std::max(lp.lb, lp.core_lb) && l < std::min(lp.le, lp.core_le));
        }
    }
    const bool ops = lp.pass >= 1 || (core_end && lp.loop_cd);
    if (ops && lp.dev == nullptr) return fail("the loop weights are missing");
    if (lp.dev != nullptr && (lp.dev->hc != HC || lp.dev->n != N)) return fail("the loop weights' shape differs from the model's");
    if (lp.pass >= 1 && lp.dev != nullptr && lp.pass > lp.dev->passes - 1) return fail("pass beyond the loop's depth");
    if (ops && lp.scratch == nullptr && m.loop_scr == nullptr)
        return fail("this prompt path's layout has no loop scratch (set_loop_scratch before init) and the piece brings none");
    if (lp.scratch != nullptr && lp.dev != nullptr && lp.dev->semantics == 2) return fail("a piece's own scratch is for semantics 1 (no mixer deltas)");
    if (entry && (lp.anchor == nullptr || lp.s_prev == nullptr)) return fail("the entry needs anchor and s_prev");
    if (!entry && mixers && lp.s_prev == nullptr) return fail("the mixers need s_prev");
    if (core_end && lp.write_sprev && lp.s_prev == nullptr) return fail("write_sprev needs s_prev");
    if (lp.dev != nullptr && lp.dev->semantics == 2 && (lp.loop_cd || (lp.pass >= 1 && lp.dev->n_mix < 1))) return fail("semantics 2 has no LoopCD and needs its mixers");
    if (core_end && lp.loop_cd && lp.s0 == nullptr) return fail("loop_cd needs s0");
    if (core_end && lp.loop_cd && lp.dev->exit_mode != 0 && lp.s_prev == nullptr) return fail("loop_exit needs s_prev");
    return true;
}

// Whether an op changes R at the boundary before layer nl (LB < nl < LE): a mixer, or loop_cd after the core.
bool Prefill::Run::Chunk::loop_changes(int64_t nl) const {
    const LoopPiece& lp = run.lp;
    if (lp.pass >= 1 && lp.dev != nullptr && nl >= lp.core_lb && nl < lp.core_le && mixer_index(*lp.dev, nl) >= 0) return true;
    return lp.loop_cd && nl == lp.core_le;
}

namespace {

// this chunk's rows of a run-wide host buffer
inline float* rows_at(float* base, int64_t c0, int64_t D_) { return base != nullptr ? base + (size_t) c0 * D_ : nullptr; }

}  // namespace

void Prefill::Run::Chunk::r_f32() {
    if (r_wide) return;
    r_widen(m.Rb, T * D, m.cs);
    r_wide = true;
}

void Prefill::Run::Chunk::r_bf16() {
    if (!r_wide) return;
    r_narrow(m.Rb, T * D, m.cs);
    r_wide = false;
}

// Semantics 2 (Looped FN): mixer `mi` of the pass on the chunk's rows: its delta over s_prev (the pass's m_prev) in slabs of
// kLoopDeltaRows rows into the deltas the layout carved after the ops' scratch, then the elementwise apply.  The kernels take the
// mixers as a batch (loop_mix_deltas: all n_mix of the pass); a chunk needs this one only, so they run on a copy of the loop
// weights with the one mixer, whose pointers are the same device memory.
static void mix_v2(const LoopPiece& lp, int mi, float* R, const float* inj, int64_t T, int64_t c0, int64_t D, void* scratch,
            int64_t layout_T, cudaStream_t cs) {
    kernels::LoopDev one = *lp.dev;
    one.n_mix = 1;
    one.mix[0] = lp.dev->mix[mi];
    float* deltas = (float*) ((uint8_t*) scratch + loop_ops_bytes(layout_T));
    for (int64_t t0 = 0; t0 < T; t0 += kLoopDeltaRows) {
        const int rows = (int) std::min<int64_t>(kLoopDeltaRows, T - t0);
        kernels::loop_mix_deltas(rows_at(lp.s_prev, c0 + t0, D), lp.pass, rows, one, deltas, scratch, cs);
        kernels::loop_mix_apply(R + (size_t) t0 * D, nullptr, inj + (size_t) t0 * HC, deltas, 0, lp.pass, rows, one, cs);
    }
}

// This chunk's rows of R to the run-wide host buffer `host` (R as FP32: r_f32 first).
bool Prefill::Run::Chunk::rows_out(float* host) {
    if (cudaMemcpyAsync(rows_at(host, c0, D), m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
        err = std::string("prefill: loop piece: the host rows' copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Prefill::Run::Chunk::loop_before(int64_t l) {
    const LoopPiece& lp = run.lp;
    try {
        if (l > LB && l == lp.core_le) {
            r_f32();
            if (!loop_core_end()) return false;
        }
        if (lp.pass == 0 && lp.anchor != nullptr && l == lp.core_lb) {
            r_f32();
            if (!rows_out(lp.anchor)) return false;
        }
        if (lp.pass >= 1 && l == lp.core_lb && l == LB) {
            r_f32();
            kernels::loop_entry(m.R, nullptr, m.inj, rows_at(lp.anchor, c0, D), rows_at(lp.s_prev, c0, D), lp.pass, (int) T,
                                *lp.dev, scratch_of(lp, m.loop_scr), cs);
        }
        if (lp.pass >= 1 && lp.dev != nullptr && l >= lp.core_lb && l < lp.core_le) {
            if (const int mi = mixer_index(*lp.dev, l); mi >= 0) {
                r_f32();
                if (lp.dev->semantics == 2) mix_v2(lp, mi, m.R, m.inj, T, c0, D, scratch_of(lp, m.loop_scr), m.T, cs);
                else kernels::loop_mixer(m.R, nullptr, m.inj, rows_at(lp.s_prev, c0, D), mi, lp.pass, (int) T, *lp.dev, scratch_of(lp, m.loop_scr), cs);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("prefill: loop piece: ") + e.what();
        return false;
    }
    return true;
}

// The state after the core's last layer: it goes to s_prev (and s0 in pass 0), then loop_cd.
bool Prefill::Run::Chunk::loop_core_end() {
    const LoopPiece& lp = run.lp;
    if (lp.write_sprev && (!rows_out(lp.s_prev) || (lp.pass == 0 && lp.s0 != nullptr && !rows_out(lp.s0)))) return false;
    if (lp.loop_cd && lp.dev->exit_mode != 0)   // --exp loop_exit: the per-token exit select (s_prev = pass P-2's exit here)
        kernels::loop_exit(m.R, nullptr, m.inj, rows_at(lp.s0, c0, D), rows_at(lp.s_prev, c0, D), (int) T, *lp.dev, 0, cs);
    else if (lp.loop_cd)
        kernels::loop_cd(m.R, nullptr, m.inj, rows_at(lp.s0, c0, D), (int) T, *lp.dev, scratch_of(lp, m.loop_scr), cs);
    return true;
}

bool Prefill::Run::Chunk::loop_end() {
    const LoopPiece& lp = run.lp;
    try {
        if (LE == lp.core_le) {
            r_f32();
            if (!loop_core_end()) return false;
        }
        if (lp.out != nullptr) r_f32();
    } catch (const std::exception& e) {
        err = std::string("prefill: loop piece: ") + e.what();
        return false;
    }
    return lp.out == nullptr || rows_out(lp.out);
}

}  // namespace basalt::prefill
