// src/models/qwen4exp/decode/verify/loop_window.cpp - Looped-Qwen4 batch windows (pieces); see the folder README.
//
// A looped window is a sequence of PIECES, each one captured batch graph on one stage verifier over a layer sub-range of the
// stage, whose rows are bound to the real slots (pass 0 and the tail) or to the pass-p loop sessions.  Stage 0 (the head of the
// chain) builds the list once (loop_plan) and drives every stage in order, host-serial like run_slot_segs:
//
//   M0  [0, 20)  real   embed   anchor tap before layer 12                              -> hand-out
//   C0  [20, 28) real   hand-in after 27: s0 = flush, s_prev = s0                        -> loop back
//   Lp0 [12, 20) pass p loop back  entry(p) at start, mixers before 15 and 19             -> hand-out
//   Lp1 [20, 28) pass p hand-in mixers before 23 and 27; after 27: s_prev = flush       -> loop back (p < P - 1)
//                                                        or LoopCD(s0) in place          -> keep      (p = P - 1)
//   CD  [28, 40) real   keep    the layers past the core and the head
//
// A window's segments may run different numbers of passes (a loop file of every depth): they stand most passes first, pass p's pieces run
// the prefix that has it, and the rows that are done stay in the stage's buffers until the tail, as a plain slot's do.
// (P - 1 loop passes, p = 1..P - 1; the list is built from the chain's stage ranges, so one card and other splits follow.)
// The pending state between graphs is (R_, bo_, inj2_) as between layers; "keep" continues from the stage's own buffers, "loop back"
// is the rows the stage of layer 27 writes and the stage of layer 12 reads (in that reader's VRAM, written peer to peer; see link_rows).
#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// ================================ REPLAY ROWS ================================
//
// What a window stores for its commit (qkv, h, gate, beta by GDN ordinal; the indexer's raw keys by QSA ordinal).  Pass 0 is the
// window's own storage; a loop pass has its own copy of the stage's core layers, indexed from the first core ordinal.

float* Verifier::rep_qkv(int pass, int64_t gi) const {
    const int64_t C = g_->ssm_conv_channels, MT = max_t_;
    return pass == 0 ? qkv_L_ + (size_t) gi * MT * C : loop_rep_[(size_t) pass - 1].qkv + (size_t) (gi - loop_g0_) * MT * C;
}
float* Verifier::rep_h(int pass, int64_t gi) const {
    const int64_t C = g_->ssm_conv_channels, MT = max_t_;
    return pass == 0 ? h_L_ + (size_t) gi * MT * C : loop_rep_[(size_t) pass - 1].h + (size_t) (gi - loop_g0_) * MT * C;
}
float* Verifier::rep_gate(int pass, int64_t gi) const {
    const int64_t HV = g_->ssm_v_heads, MT = max_t_;
    return pass == 0 ? gate_L_ + (size_t) gi * MT * HV : loop_rep_[(size_t) pass - 1].gate + (size_t) (gi - loop_g0_) * MT * HV;
}
float* Verifier::rep_beta(int pass, int64_t gi) const {
    const int64_t HV = g_->ssm_v_heads, MT = max_t_;
    return pass == 0 ? beta_L_ + (size_t) gi * MT * HV : loop_rep_[(size_t) pass - 1].beta + (size_t) (gi - loop_g0_) * MT * HV;
}
float* Verifier::rep_idx(int pass, int64_t qi) const {
    const int64_t ID = g_->idx_key_dim, MT = max_t_;
    return pass == 0 ? idx_raw_L_ + (size_t) qi * MT * ID : loop_rep_[(size_t) pass - 1].idx + (size_t) (qi - loop_q0_) * MT * ID;
}

// ================================ SET_LOOP ================================

bool Verifier::set_loop(const basalt::kernels::LoopDev* dev, int64_t core_lb, int64_t core_le, float* back, std::string& err) {
    using namespace basalt::kernels;
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: set_loop before init"; return false; }
    if (!slots_.empty()) { err = "verify: set_loop after init_slots"; return false; }
    const ModelGeometry& g = *g_;
    if (dev == nullptr || dev->passes < 2 || dev->passes > (dev->semantics == 2 ? 8 : 3) || dev->hc != (int) g.hc ||
        dev->n != (int) g.n_embd) {
        err = "verify: set_loop needs the loop weights of 2 or 3 passes (semantics 2: up to 8) at the model's width";
        return false;
    }
    if (core_lb < 1 || core_le <= core_lb || core_le >= g.n_layers) {
        err = "verify: set_loop: the core must lie inside the layers and leave the head's layers after it";
        return false;
    }
    for (int m = 0; m < dev->n_mix; ++m)
        if (dev->mix_layer[m] < core_lb || dev->mix_layer[m] >= core_le) { err = "verify: set_loop: a mixer layer is outside the core"; return false; }
    if (dm_ != nullptr && gs_nk0_ > 0) {
        // (a peer expert tier is fine: a piece launches the peer's persistent window for its own rings, see batch_launch)
        err = "verify: looped windows do not run with the GDN mixer split";
        return false;
    }
    const OnDevice on_device(device_);
    const bool holds_cl = lb_ <= core_lb && core_lb < le_, holds_last = lb_ < core_le && core_le <= le_;
    for (int m = 0; m < dev->n_mix; ++m) {
        const int64_t l = dev->mix_layer[m];
        if (l >= lb_ && l < le_ && !holds_cl && !holds_last) {
            err = "verify: set_loop: a mixer layer lies on a stage that holds neither the core's first nor its last layer";
            return false;
        }
    }
    const int64_t ca = std::max(lb_, core_lb), cb = std::min(le_, core_le);
    int64_t g0 = 0, q0 = 0, ng = 0, nq = 0;
    for (int64_t l = 0; l < ca; ++l) (is_qsa_layer(g, l) ? q0 : g0) += 1;
    for (int64_t l = ca; l < cb; ++l) (is_qsa_layer(g, l) ? nq : ng) += 1;
    const int passes = dev->passes;
    const bool p1 = exp_flag("loop_p1", 0) != 0;
    if (p1 && dev->semantics != 1) { err = "verify: commit_p1 (--exp loop_p1) runs the rapid / Looped-Qwen4 semantics only"; return false; }
    if (back == nullptr && !p1) { err = "verify: set_loop needs the loop-back rows"; return false; }
    loop_release();
    loop_dev_ = dev;
    loop_cl_ = core_lb;
    loop_ch_ = core_le;
    loop_back_ = back;
    loop_g0_ = g0; loop_ng_ = ng; loop_q0_ = q0; loop_nq_ = nq;
    loop_p1_ = p1;
    if (dev->all_depths && h_loop_gate_ == nullptr &&
        !mapped((size_t) max_t_ * sizeof(int32_t), (void**) &h_loop_gate_, (void**) &m_loop_gate_, "loop gate rows", &err))
        return false;
    loop_bytes_ = std::max<uint64_t>(loop_carve(nullptr), 256);
    // commit_p1 is lazy: the buffers come with the loop's first use (loop_mem) and go when it idles; else they are taken now
    if (!p1 && !loop_mem(nullptr, err)) return false;
    ov_ = LoopOverlap{};
    ov_.on = exp_flag("loop_overlap", 0) != 0;
    ov_.every = std::max(1, (int) exp_flag("loop_overlap_every", 200));
    if (ov_.on) {
        ov_.layer.assign((size_t) (core_le - core_lb), LoopOverlap::Acc{});
        ov_.prev.assign((size_t) (core_le - core_lb) * (size_t) max_t_ * LoopOverlap::kK, -1);
        ov_.prev_rows.assign((size_t) (core_le - core_lb), 0);
    }
    basalt::log::info("basalt verify", "looped windows: %d passes over layers [%lld, %lld); this stage [%lld, %lld) holds %lld GDN and "
                      "%lld QSA core layers, %.1f MiB of loop buffers%s", passes, (long long) core_lb, (long long) core_le,
                      (long long) lb_, (long long) le_, (long long) ng, (long long) nq, (double) loop_bytes_ / 1048576.0,
                      p1 ? " (taken with the first looped window: commit_p1, passes >= 1 on the real slots)" : "");
    return true;
}

// The loop's device buffers over `base` (null: only sized, nothing kept), their bytes: the stage's own rows, the ops' scratch, the replay
// rows of the passes p >= 1 and, with commit_p1, pass 0's raw core K/V.
uint64_t Verifier::loop_carve(void* base) {
    using namespace basalt::kernels;
    Bump b;
    b.base = (uint8_t*) base;
    const bool reps = base != nullptr;
    const ModelGeometry& g = *g_;
    const LoopDev& D = *loop_dev_;
    const bool holds_cl = lb_ <= loop_cl_ && loop_cl_ < le_, holds_last = lb_ < loop_ch_ && loop_ch_ <= le_;
    const int64_t MT = max_t_, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim;
    loop_anchor_ = holds_cl ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
    loop_s0_ = holds_last ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
    loop_sp_ = holds_cl || holds_last ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
    loop_scratch_ = b.take<uint8_t>(D.semantics == 2 ? loop_scratch_bytes((int) MT, D) : loop_scratch_bytes((int) MT));
    loop_deltas_ = D.semantics == 2 ? b.take<float>(loop_deltas_bytes((int) MT) / sizeof(float)) : nullptr;
    if (reps) loop_rep_.clear();
    for (int p = 1; p < D.passes; ++p) {
        LoopRep r;
        r.qkv = b.take<float>((uint64_t) (loop_ng_ * MT * C)); r.h = b.take<float>((uint64_t) (loop_ng_ * MT * C));
        r.gate = b.take<float>((uint64_t) (loop_ng_ * MT * HV)); r.beta = b.take<float>((uint64_t) (loop_ng_ * MT * HV));
        r.idx = b.take<float>((uint64_t) (loop_nq_ * MT * ID));
        if (reps) loop_rep_.push_back(r);
    }
    loop_kv_save_ = loop_p1_ ? b.take<float>((uint64_t) (loop_nq_ * 2 * MT * g.n_head_kv * g.head_dim)) : nullptr;
    loop_gate_ = D.all_depths ? b.take<int32_t>((uint64_t) MT) : nullptr;
    if (!reps) {
        loop_gate_ = nullptr;
        loop_anchor_ = loop_s0_ = loop_sp_ = nullptr;
        loop_scratch_ = nullptr;
        loop_deltas_ = nullptr;
        loop_kv_save_ = nullptr;
    }
    return b.used;
}

bool Verifier::loop_mem(void* mem, std::string& err) {
    if (loop_dev_ == nullptr) { err = "verify: loop_mem before set_loop"; return false; }
    const OnDevice on_device(device_);
    void* arena = mem;
    if (arena == nullptr && cudaMalloc(&arena, loop_bytes_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: the loop's device buffers (" + std::to_string(loop_bytes_ >> 20) + " MiB) do not fit";
        return false;
    }
    loop_release();
    cudaMemset(arena, 0, loop_bytes_);
    loop_arena_ = arena;
    loop_arena_owned_ = mem == nullptr;
    (void) loop_carve(arena);
    return true;
}

// The looped pieces' graphs (they hold the buffers' addresses) and the buffers (freed when loop_mem took them itself); set_loop's facts
// stay, so loop_mem can take them again
void Verifier::loop_release() {
    // (commit_p1: the card's free memory around the graphs' destruction and the arena's charge coming back, logged: where their pages go)
    const bool charged = !lp_charge_.empty();
    size_t f0 = 0, f1 = 0, f2 = 0, f3 = 0, tb = 0;
    if (charged) { (void) cudaDeviceSynchronize(); (void) cudaMemGetInfo(&f0, &tb); }
    for (auto& kv : exec_lp_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_lp_.clear();
    for (auto& kv : commit_lp_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    commit_lp_.clear();
    if (charged) {
        (void) cudaDeviceSynchronize();
        (void) cudaMemGetInfo(&f1, &tb);
        (void) cudaDeviceGraphMemTrim(device_);
        (void) cudaMemGetInfo(&f2, &tb);
    }
    uint64_t charge = 0;
    for (const auto& c : lp_charge_) charge += c.second;
    lp_kept_ += charge;   // (kept: lp_drop_kept)
    lp_charge_.clear();
    if (charged)
        basalt::log::info("basalt verify", "loop: graphs released on CUDA%d: charge %.1f MiB kept (%.1f in all); free %+.1f MiB after destroy, %+.1f after trim",
                          device_, (double) charge / 1048576.0, (double) lp_kept_ / 1048576.0, ((double) f1 - (double) f0) / 1048576.0,
                          ((double) f2 - (double) f1) / 1048576.0);
    if (loop_arena_ && loop_arena_owned_) cudaFree(loop_arena_);
    loop_arena_ = nullptr;
    loop_arena_owned_ = false;
    loop_anchor_ = loop_s0_ = loop_sp_ = nullptr;
    loop_scratch_ = nullptr;
    loop_deltas_ = nullptr;
    loop_kv_save_ = nullptr;
    loop_gate_ = nullptr;
    loop_rep_.clear();
}

uint64_t Verifier::lp_drop_kept() {
    const uint64_t b = lp_kept_;
    if (b != 0 && loop_graph_release) loop_graph_release(b);
    lp_kept_ = 0;
    return b;
}

void Verifier::lp_uncharge(uint64_t key) {
    for (auto c = lp_charge_.begin(); c != lp_charge_.end();) {
        if (key != UINT64_MAX && c->first != key) { ++c; continue; }
        if (loop_graph_release) loop_graph_release(c->second);
        c = lp_charge_.erase(c);
    }
}

void Verifier::set_loop_adapters(std::vector<uint32_t> pass_bits, uint32_t coda_bit) {
    loop_pass_bits_ = std::move(pass_bits);
    loop_coda_bit_ = coda_bit;
}

uint32_t Verifier::loop_seg_bits(const LoopPiece* pc, int s) const {
    if (pc == nullptr || loop_seg_passes_[(size_t) s] < 2) return 0;   // (a plain segment: the model's own layers, in the tail too)
    if (pc->tail) return loop_coda_bit_;
    if (pc->pass < 1) return 0;
    const size_t row = (size_t) basalt::kernels::loop_gate_row(*loop_dev_, loop_seg_passes_[(size_t) s], pc->pass);
    return row < loop_pass_bits_.size() ? loop_pass_bits_[row] : 0u;
}

// ================================ THE RECORDER'S HOOKS ================================
//
// The loop ops act on the pending state (R_, bo_, inj2_) at a layer boundary and leave bo_ zero when they write R_, so the next
// pre(l)'s fold is an exact no-op.  A control vector on a layer next to a loop op would have folded the write itself: refused.

bool Verifier::WindowRecorder::loop_before(int64_t l) {
    using namespace basalt::kernels;
    const LoopDev& D = *v_.loop_dev_;
    const int64_t cl = v_.loop_cl_;
    bool mixer = false;
    int mi = -1;
    for (int m = 0; m < D.n_mix; ++m)
        if (D.mix_layer[m] == l) { mixer = true; mi = m; }
    const bool tap = pass_ == 0 && !pc_->tail && l == cl;
    const bool entry = pass_ >= 1 && l == cl;
    if (pass_ >= 1 && l == a_ && D.all_depths) copy_i32_from_mapped(v_.loop_gate_, v_.m_loop_gate_, T, cs);
    if (!(tap || entry || (mixer && pass_ >= 1))) return true;
    if (cvec().covers(l - 1)) { err = "verify: looped windows do not run with a control vector on layer " + std::to_string(l - 1); return false; }
    if (comb_def) flush_comb();   // the loop op reads the formed FFN output (record_moe.cpp defers a one-row window's combine to the next read)
    try {
        if (tap) {
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_anchor_, T, D, cs);
        } else {
            if (entry) loop_entry(v_.R_, v_.bo_, v_.inj2_, v_.loop_anchor_, v_.loop_sp_, pass_, T, D, v_.loop_scratch_, cs, v_.loop_gate_);
            if (D.semantics == 2) {   // the pass's mixer deltas all read the previous pass's output (= loop_sp_ after the entry): once, up front
                if (entry) loop_mix_deltas(v_.loop_sp_, pass_, T, D, v_.loop_deltas_, v_.loop_scratch_, cs);
                if (mixer) loop_mix_apply(v_.R_, v_.bo_, v_.inj2_, v_.loop_deltas_ + (size_t) mi * T * HC * N, mi, pass_, T, D, cs, v_.loop_gate_);
            } else if (mixer) {
                loop_mixer(v_.R_, v_.bo_, v_.inj2_, v_.loop_sp_, mi, pass_, T, D, v_.loop_scratch_, cs);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("verify loop op: ") + e.what();
        return false;
    }
    after_loop_op_ = true;   // the read after a loop op (the tap too) launches without programmatic dependency
    return true;
}

// After the piece's last core layer (a piece that ends at the core's end): the pass's end.
bool Verifier::WindowRecorder::loop_after() {
    using namespace basalt::kernels;
    if (b_ != v_.loop_ch_) return true;
    const LoopDev& D = *v_.loop_dev_;
    if (D.semantics == 2) { after_loop_op_ = false; return true; }   // no s0, no LoopCD: the next piece's entry reads the pending state
    if (cvec().covers(b_ - 1)) { err = "verify: looped windows do not run with a control vector on layer " + std::to_string(b_ - 1); return false; }
    try {
        if (pass_ == 0) {   // s0 = the model's own output of the core; the first pass's mixers read it as s_prev
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_s0_, T, D, cs);
            if (cudaMemcpyAsync(v_.loop_sp_, v_.loop_s0_, (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "verify loop: the s_prev copy failed";
                return false;
            }
        } else if (pass_ < D.passes - 1) {
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_sp_, T, D, cs);
        } else if (D.exit_mode != 0) {   // --exp loop_exit: the per-token exit select over s0 / s1 (= loop_sp_) / this pass
            loop_exit(v_.R_, v_.bo_, v_.inj2_, v_.loop_s0_, v_.loop_sp_, T, D, 1, cs);
        } else {
            loop_cd(v_.R_, v_.bo_, v_.inj2_, v_.loop_s0_, T, D, v_.loop_scratch_, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("verify loop op: ") + e.what();
        return false;
    }
    after_loop_op_ = false;
    return true;
}

// A piece that ends before the head: its state on to the next stage, to the loop-back rows, or kept in this stage's buffers.
bool Verifier::WindowRecorder::loop_out() {
    using namespace basalt::kernels;
    if (pc_->out == Verifier::kLpKeepOut) return true;
    const bool back = pc_->out == Verifier::kLpBackOut;
    float* hout = back ? v_.loop_back_ : v_.hand_out_;
    // the loop-back rows' bo / inj blocks sit at the buffer's full row count (kVerifyMaxT, as allocated), not T: the window's
    // pass 0 (R rows) writes what a pass >= 1 piece (the looped prefix) reads
    const size_t rows = back ? (size_t) kVerifyMaxT : (size_t) T;
    copy_from_mapped(hout, v_.R_, (int64_t) T * HC * N, cs);
    copy_from_mapped(hout + rows * HC * N, v_.bo_, (int64_t) T * N, cs);
    copy_from_mapped(hout + rows * (HC + 1) * N, v_.inj2_, (int64_t) T * HC, cs);
    return true;
}

// ================================ THE PLAN ================================

bool Verifier::loop_plan(std::string& err) {
    if (!loop_plan_.empty()) return true;
    const ModelGeometry& g = *g_;
    std::vector<Verifier*> st;
    for (Verifier* v = this; v != nullptr; v = v->next_) st.push_back(v);
    if (st[0]->lb_ != 0) { err = "verify: a looped window starts on the stage of layer 0"; return false; }
    for (size_t i = 0; i < st.size(); ++i) {
        Verifier* v = st[i];
        if (v->loop_dev_ == nullptr || v->loop_dev_->passes != loop_dev_->passes || v->loop_cl_ != loop_cl_ || v->loop_ch_ != loop_ch_ ||
            v->loop_back_ != loop_back_ || v->loop_n_sess_ != loop_n_sess_ || v->slots_.size() != slots_.size()) {
            err = "verify: every stage needs set_loop (the same weights' passes, core and loop-back rows) and the same sessions before a looped window";
            return false;
        }
        if (i + 1 < st.size() && v->le_ != st[i + 1]->lb_) { err = "verify: the stages' layer ranges are not contiguous"; return false; }
    }
    if (st.back()->le_ != g.n_layers) { err = "verify: the last stage does not end at the last layer"; return false; }
    const int P = loop_dev_->passes;
    const int64_t cl = loop_cl_, ch = loop_ch_;
    std::vector<LoopPiece> pl;
    auto add = [&](Verifier* v, int64_t a, int64_t b, int pass, bool tail) {
        LoopPiece p;
        p.v = v; p.idx = (int) pl.size(); p.a = a; p.b = b; p.pass = pass; p.tail = tail;
        pl.push_back(p);
    };
    for (Verifier* v : st)
        if (v->lb_ < std::min(v->le_, ch)) add(v, v->lb_, std::min(v->le_, ch), 0, false);
    for (int p = 1; p < P; ++p)
        for (Verifier* v : st)
            if (std::max(v->lb_, cl) < std::min(v->le_, ch)) add(v, std::max(v->lb_, cl), std::min(v->le_, ch), p, false);
    for (Verifier* v : st)
        if (std::max(v->lb_, ch) < v->le_) add(v, std::max(v->lb_, ch), v->le_, 0, true);
    if (pl.size() > 31) { err = "verify: too many looped pieces"; return false; }
    pl.front().in = kLpEmbed;
    pl.back().out = kLpHead;
    for (size_t k = 0; k + 1 < pl.size(); ++k) {
        LoopPiece &x = pl[k], &y = pl[k + 1];
        if (y.v == x.v && (y.a == x.b || (y.pass >= 1 && y.a == cl && x.b == ch))) {
            x.out = kLpKeepOut; y.in = kLpKeep;
        } else if (y.v == x.v->next_ && y.a == x.b && x.b == x.v->le_) {
            x.out = kLpHandOut; y.in = kLpHandIn;
        } else if (y.pass >= 1 && y.a == cl && x.b == ch && loop_back_ != nullptr) {
            x.out = kLpBackOut; y.in = kLpBack;
        } else {
            err = "verify: this stage split has no looped piece sequence (piece " + std::to_string(k) + " to " + std::to_string(k + 1) + ")";
            return false;
        }
    }
    loop_plan_ = std::move(pl);
    std::string s;
    for (const LoopPiece& p : loop_plan_) {
        char b[96];
        std::snprintf(b, sizeof b, " [%lld,%lld)%s", (long long) p.a, (long long) p.b, p.tail ? "t" : (p.pass ? ("p" + std::to_string(p.pass)).c_str() : ""));
        s += b;
    }
    basalt::log::info("basalt verify", "looped window: %zu pieces:%s", loop_plan_.size(), s.c_str());
    return true;
}

// ================================ THE SYNDROME DUMP (--exp loop_exit, BASALT_LOOP_SYN_DUMP) ================================
//
// At most every 10 s, on the chain's head after a looped window: every stage's syndrome histogram (kernels/loop.hpp; only the
// stage of the core's last layer counts) summed, the exit shares at the loaded thresholds logged per source, and the raw counts
// written to $BASALT_LOOP_SYN_DUMP (tmp + rename): u32 magic 'LSYN', u32 bins, f32 tau1, f32 tau2, u64 counts[2][bins][bins].

void Verifier::loop_syn_dump(const std::vector<Verifier*>& st) {
    static const char* const path = std::getenv("BASALT_LOOP_SYN_DUMP");
    if (path == nullptr || *path == 0 || loop_dev_ == nullptr || loop_dev_->syn_hist == nullptr) return;
    static Clock::time_point last{};
    const Clock::time_point now = Clock::now();
    if (last != Clock::time_point{} && now - last < std::chrono::seconds(10)) return;
    last = now;
    constexpr int B = basalt::kernels::kLoopSynBins;
    std::vector<unsigned long long> acc((size_t) 2 * B * B, 0ull);
    for (Verifier* v : st)
        if (v->loop_dev_ != nullptr) {
            const OnDevice on(v->device_);
            (void) basalt::kernels::loop_syn_hist_add(*v->loop_dev_, acc.data());
        }
    const float t1 = loop_dev_->tau1, t2 = loop_dev_->tau2;
    const bool three = loop_dev_->passes >= 3;
    for (int src = 0; src < 2; ++src) {
        unsigned long long n = 0, e1 = 0, e2 = 0;
        for (int a = 0; a < B; ++a)
            for (int b = 0; b < B; ++b) {
                const unsigned long long c = acc[((size_t) src * B + a) * B + b];
                n += c;
                // a bin counts as below a threshold when its upper edge is (the shares are exact to one bin, 0.005)
                if ((a + 1) * (4.0f / B) <= t1) e1 += c;
                else if (three && (b + 1) * (4.0f / B) <= t2) e2 += c;
            }
        if (n > 0)
            basalt::log::info("basalt verify", "loop syndrome (%s): %llu rows, exit at pass 1 %.1f%%, pass 2 %.1f%%, pass 3 %.1f%% (tau %.6f %.6f)",
                              src == 0 ? "prompt" : "decode", n, 100.0 * (double) e1 / (double) n, 100.0 * (double) e2 / (double) n,
                              100.0 * (double) (n - e1 - e2) / (double) n, (double) t1, (double) t2);
    }
    const std::string tmp = std::string(path) + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        const uint32_t head[2] = {0x4e59534cu, (uint32_t) B};
        const float taus[2] = {t1, t2};
        bool ok = std::fwrite(head, sizeof head, 1, f) == 1 && std::fwrite(taus, sizeof taus, 1, f) == 1 &&
                  std::fwrite(acc.data(), sizeof(unsigned long long), acc.size(), f) == acc.size();
        ok = std::fclose(f) == 0 && ok;
        if (ok) std::rename(tmp.c_str(), path);
    }
}

// ================================ THE WINDOW ================================

bool Verifier::run_loop_segs(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             const int* loop_slots, const int* passes, const int* keep_of, PoolMultiFn pool, void* user, int32_t* out,
                             std::string& err) {
    if (loop_arena_ == nullptr) { err = "verify: a looped window before the loop's buffers are loaded (loop_mem)"; return false; }
    if (loop_dev_ == nullptr || (loop_n_sess_ <= 0 && !loop_p1_) || slots_.empty()) { err = "verify: a looped window needs set_loop and loop sessions"; return false; }
    const int P = loop_dev_->passes;
    if (S < 1 || passes[0] < 2) { err = "verify: a looped window needs a looped segment in front"; return false; }
    for (int s = 0; s < S; ++s)
        if (passes[s] < 1 || passes[s] > P || (passes[s] > 1 && passes[s] < P && !loop_dev_->all_depths) || (s > 0 && passes[s] > passes[s - 1])) {
            err = "verify: a looped window's segments stand most passes first, each with a number of passes the loop file has";
            return false;
        }
    for (int s = 0; keep_of != nullptr && s < S; ++s) {
        bool dup = keep_of[s] < 0 || keep_of[s] >= S;
        for (int j = 0; !dup && j < s; ++j) dup = keep_of[j] == keep_of[s];
        if (dup) { err = "verify: a looped window's commit order is not a permutation of its segments"; return false; }
    }
    if (!loop_plan(err)) return false;
    const int first_loop = (int) slots_.size() - loop_n_sess_;
    const auto runs = [&](int i) { return passes[i % S] > i / S + 1; };   // (segment i % S runs pass i / S + 1)
    for (int i = 0; !loop_p1_ && i < (P - 1) * S; ++i) {   // (commit_p1: loop_slots unused)
        if (!runs(i)) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) dup = dup || (runs(j) && loop_slots[j] == loop_slots[i]);
        if (loop_slots[i] < first_loop || loop_slots[i] >= (int) slots_.size() || dup) {
            err = "verify: a looped window's loop session is not one of the loop sessions, or is named twice";
            return false;
        }
    }
    // the segments and rows that run pass p (0: all of them)
    std::vector<int> n_seg((size_t) P, 0), n_row((size_t) P, 0);
    for (int p = 0; p < P; ++p)
        for (int s = 0; s < S && passes[s] > p; ++s) { ++n_seg[(size_t) p]; n_row[(size_t) p] += lens != nullptr ? lens[s] : 1; }
    std::vector<int> ones;
    if (lens == nullptr) ones.assign((size_t) S, 1);
    const int* ln = lens != nullptr ? lens : ones.data();
    std::vector<Verifier*> st;
    std::vector<void*> users;
    for (Verifier* v = this; v != nullptr; v = v->next_) { users.push_back(v == this ? user : st.back()->next_user_); st.push_back(v); }
    loop_commit_pending_ = false;
    loop_commit_done_ = false;
    loop_runs_.clear();
    for (Verifier* v : st) {
        v->loop_seg_passes_.assign(passes, passes + S);
        if (v->ov_.on) v->ov_window_begin();
    }
    // Every piece's graph room is taken before any piece runs: a refusal (the LoRA arena short) then leaves every slot's state
    // as the window found it (the pieces append their rows' K/V cells and indexer tails in place; plain rows share the window).
    for (const LoopPiece& pc : loop_plan_) {
        const int* ids = pc.pass == 0 || loop_p1_ ? slots : loop_slots + (size_t) (pc.pass - 1) * (size_t) S;
        const int Sp = n_seg[(size_t) pc.pass], Rp = n_row[(size_t) pc.pass];
        if (Sp > 0 && !pc.v->batch_room(ids, slots, Sp, Rp, &pc, err)) return false;
    }
    for (const LoopPiece& pc : loop_plan_) {
        // pass 0 and the tail: every segment on its real slot; a pass >= 1: the prefix that runs it on its loop sessions (flags of the real
        // slots), or with commit_p1 on the real slots too (the pass reads their committed state, leaves it as pass 0 left it: record_qsa/record_gdn)
        const int* ids = pc.pass == 0 || loop_p1_ ? slots : loop_slots + (size_t) (pc.pass - 1) * (size_t) S;
        const int Sp = n_seg[(size_t) pc.pass], Rp = n_row[(size_t) pc.pass];
        if (Sp == 0) continue;   // (no reply in this window has that many passes)
        size_t si = 0;
        while (st[si] != pc.v) ++si;
        if (!pc.v->loop_run_piece(pc, ids, slots, ln, Sp, tokens, pos, pool, users[si], out, err)) return false;
        LoopRun r;
        r.piece = pc.idx; r.R = Rp; r.S = Sp;
        r.slots.assign(ids, ids + Sp);
        r.lens.assign(ln, ln + Sp);
        r.pos0.assign(pos, pos + Sp);
        r.tokens.assign(tokens, tokens + Rp);
        r.keep_of.resize((size_t) Sp);
        for (int s = 0; s < Sp; ++s) r.keep_of[(size_t) s] = keep_of != nullptr ? keep_of[s] : s;
        loop_runs_.push_back(std::move(r));
    }
    ++loop_windows_;
    loop_commit_pending_ = true;
    loop_syn_dump(st);
    for (Verifier* v : st)
        if (v->ov_.on && ++v->ov_.windows % v->ov_.every == 0) v->ov_log("periodic");
    return true;
}

bool Verifier::loop_run_piece(const LoopPiece& pc, const int* slot_ids, const int* flag_slots, const int* lens, int S,
                              const int32_t* tokens, const int64_t* pos0, PoolMultiFn pool, void* user, int32_t* out,
                              std::string& err) {
    const OnDevice on_device(device_);
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    const Clock::time_point t0 = Clock::now();
    if (!stage_batch(slot_ids, lens, S, tokens, pos0, err, flag_slots, &pc)) return false;
    const int R = last_t_;
    if (!batch_launch(exec_lp_[lkey_of(bkey(R), pc.idx)], pc.a, pc.b, pool, user, err, &pc)) return false;
    if (pc.out == kLpHead) {
        // (the rows were sampled behind the piece's graph, in batch_launch)
        for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        progress_at("decode");
        progress_beat();
    }
    if ((int) loop_ms_.size() <= pc.idx) loop_ms_.resize((size_t) pc.idx + 1, 0.0);
    loop_ms_[(size_t) pc.idx] += ms_since(t0);
    return true;
}

// ================================ THE COMMIT ================================
//
// Every piece of the window is committed with the window's n_keep per segment: the piece's segment tables are staged again (the
// window's staging was overwritten by the pieces after it), its commit graph launched on its stage and waited for.  A loop
// session's state outside the stage's part of the core does not exist: a piece's commit touches only its own layers' state.

bool Verifier::loop_commit(const int* n_keep, std::string& err) {
    loop_commit_pending_ = false;
    // The commit graphs read the staging tables from host memory, so pieces whose tables are the same (pass 0 and the tail: every segment
    // on its real slot) are launched back to back and the stream is waited for only before a different set of tables replaces them; the last
    // group is left running beside the drafts, as a plain window's commit is, and commit_slots_end waits for it.  (The pieces' commits touch
    // disjoint state, so their order does not matter.)
    const auto same = [](const LoopRun& x, const LoopRun& y) {
        return x.S == y.S && x.slots == y.slots && x.lens == y.lens && x.pos0 == y.pos0 && x.keep_of == y.keep_of;
    };
    const size_t n = loop_runs_.size();
    std::vector<char> launched(n, 0);
    for (size_t i = 0; loop_p1_ && i < n; ++i)   // commit_p1: a pass >= 1 piece has nothing to commit (its writes are undone)
        if (loop_plan_[(size_t) loop_runs_[i].piece].pass >= 1) launched[i] = 1;
    for (size_t i = 0; i < n; ++i) {
        if (launched[i]) continue;
        Verifier* const v = loop_plan_[(size_t) loop_runs_[i].piece].v;
        bool first = true;
        for (size_t j = i; j < n; ++j) {
            const LoopRun& r = loop_runs_[j];
            if (launched[j] || loop_plan_[(size_t) r.piece].v != v || !same(loop_runs_[i], r)) continue;
            launched[j] = 1;
            if (!v->loop_commit_piece(r, loop_plan_[(size_t) r.piece], n_keep, first, err)) return false;
            first = false;
        }
    }
    loop_commit_done_ = true;
    return true;
}

bool Verifier::loop_commit_end(std::string& err) {
    bool ok = true;
    for (const LoopPiece& p : loop_plan_) {
        Verifier* const v = p.v;
        if (!v->loop_commit_open_) continue;
        v->loop_commit_open_ = false;
        const OnDevice on_device(v->device_);
        const cudaError_t se = cudaStreamSynchronize(v->cs_);
        v->ms_commit += ms_since(v->loop_commit_t0_);
        if (se != cudaSuccess && ok) { err = std::string("verify: looped batch commit: ") + cudaGetErrorString(se); ok = false; }
    }
    return ok;
}

bool Verifier::loop_commit_piece(const LoopRun& run, const LoopPiece& pc, const int* n_keep, bool restage, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    if (!commit_flush(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const ModelGeometry& g = *g_;
    const int64_t CB = 2 + max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const auto kept = [&](int sg) { return n_keep[run.keep_of[(size_t) sg]]; };   // (the window's segment sg, in the caller's n_keep)
    if (n_keep != nullptr)
        for (int sg = 0; sg < run.S; ++sg)
            if (kept(sg) < 1 || kept(sg) > run.lens[(size_t) sg]) { err = "verify: commit count out of range"; return false; }
    if (restage) {   // (a different set of tables: the graphs launched with the previous set are done reading them first)
        if (loop_commit_open_) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: looped batch commit: ") + cudaGetErrorString(se); return false; }
        }
        for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};
        for (int sg = 0, r0 = 0; sg < run.S; r0 += run.lens[(size_t) sg], ++sg) {
            const int n = run.lens[(size_t) sg], k = n_keep != nullptr ? kept(sg) : n, slot = run.slots[(size_t) sg];
            const SessionState& sx = *slots_[(size_t) slot];
            h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{slot, r0, n, 0};
            int32_t* c = h_commitb_ + (size_t) slot * CB;
            c[0] = k;
            c[1] = k - 1;
            for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < k ? (int32_t) (run.pos0[(size_t) sg] + j) : -1;
            for (int j = 0; j < n; ++j) {
                const int t = r0 + j;
                h_qseg_[t] = QsaSeg{slot, r0, n, 0};
                SegRow& e = h_segb_[t];
                e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_floats * sizeof(float));
                e.row0 = r0; e.j = j; e.n = n; e.n_keep = k; e.slot = slot; e.pos = (int32_t) (run.pos0[(size_t) sg] + j);
                e.tree_parent = nullptr;
            }
            h_segf_[sg] = h_segb_[r0];   // the segment's first row, as stage_batch leaves it (the commit graph's GDN launch reads these)
        }
        for (int sg = run.S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    order_after_commit();
    cudaGraphExec_t cex = commit_lp_[lkey_of((uint64_t) run.R, pc.idx)];
    if (cex == nullptr) { err = "verify: a looped piece's commit graph is gone"; return false; }
    if (!loop_commit_open_) { loop_commit_open_ = true; loop_commit_t0_ = t0; }
    const cudaError_t le = cudaGraphLaunch(cex, cs_);
    if (le != cudaSuccess) { err = std::string("verify: looped commit launch: ") + cudaGetErrorString(le); return false; }
    if (ple_stage() && pc.a <= 1 && 1 < pc.b)   // (the PLE history the commit leaves is known from the tokens: it advances now)
        for (int sg = 0, r0 = 0; sg < run.S; r0 += run.lens[(size_t) sg], ++sg) {
            SessionState& sx = *slots_[(size_t) run.slots[(size_t) sg]];
            const int k = n_keep != nullptr ? kept(sg) : run.lens[(size_t) sg];
            for (int j = 0; j < k; ++j) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = run.tokens[(size_t) (r0 + j)];
            }
        }
    return true;   // (the graph runs beside the caller: loop_commit_end waits for it)
}

// ================================ ROUTING OVERLAP (--exp loop_overlap=1) ================================

void Verifier::ov_window_begin() {
    std::fill(ov_.prev_rows.begin(), ov_.prev_rows.end(), 0);
}

// One ring of a looped piece: `ids` are its rows' picks (row-major, K a row).  A core layer's pass-p picks are compared per row with
// the stored pass-(p-1) picks of the same token (the looped rows are the window's first rows in every pass), then stored.
void Verifier::ov_step(const LoopPiece& pc, int64_t l, const int32_t* ids, int rows, int K, int n_cpu, double wait_ms, double pool_ms) {
    if ((size_t) pc.idx >= ov_.piece.size()) ov_.piece.resize((size_t) pc.idx + 1);
    LoopOverlap::Piece& p = ov_.piece[(size_t) pc.idx];
    p.a = pc.a; p.b = pc.b; p.pass = pc.pass; p.tail = pc.tail;
    p.steps += 1; p.cpu += n_cpu; p.wait_ms += wait_ms; p.pool_ms += pool_ms;
    constexpr int KK = LoopOverlap::kK;
    if (pc.tail || l < loop_cl_ || l >= loop_ch_ || K < 1 || K > KK || rows < 1 || rows > max_t_) return;
    const size_t c = (size_t) (l - loop_cl_);
    int32_t* const prev = ov_.prev.data() + c * (size_t) max_t_ * KK;
    const int have = ov_.prev_rows[c];
    if (pc.pass >= 1 && have > 0) {
        LoopOverlap::Acc& a = ov_.layer[c];
        for (int t = 0; t < std::min(rows, have); ++t) {
            const int32_t* x = ids + (size_t) t * K;
            const int32_t* y = prev + (size_t) t * KK;
            int vx = 0, vy = 0, sh = 0;
            for (int i = 0; i < K; ++i) {
                if (x[i] < 0) continue;
                ++vx;
                for (int j = 0; j < KK; ++j) sh += y[j] == x[i];
            }
            for (int j = 0; j < KK; ++j) vy += y[j] >= 0;
            const int un = vx + vy - sh;
            a.n += 1; a.shared += sh; a.valid += vx; a.uni += un; a.jac += un > 0 ? (double) sh / un : 1.0;
        }
    }
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < KK; ++i) prev[(size_t) t * KK + i] = i < K ? ids[(size_t) t * K + i] : -1;
    ov_.prev_rows[c] = rows;
}

void Verifier::ov_log(const char* why) {
    if (!ov_.on || ov_.windows <= 0) return;
    LoopOverlap::Acc tot;
    std::string s;
    for (size_t c = 0; c < ov_.layer.size(); ++c) {
        const LoopOverlap::Acc& a = ov_.layer[c];
        tot.n += a.n; tot.shared += a.shared; tot.valid += a.valid; tot.jac += a.jac; tot.uni += a.uni;
        if (a.n <= 0) continue;
        char b[64];
        std::snprintf(b, sizeof b, " %lld:%.2f/%.2f/%.1f", (long long) loop_cl_ + (long long) c, a.shared / a.valid, a.jac / a.n, a.uni / a.n);
        s += b;
    }
    if (tot.n > 0) {
        basalt::log::info("basalt verify", "loop overlap (%s) after %lld looped windows, %.0f row-pairs: mean shared/K %.3f, Jaccard %.3f, union %.1f",
                          why, (long long) ov_.windows, tot.n, tot.shared / tot.valid, tot.jac / tot.n, tot.uni / tot.n);
        basalt::log::info("basalt verify", "loop overlap per layer (layer:shared/K:jaccard:union):%s", s.c_str());
    } else {
        basalt::log::info("basalt verify", "loop overlap (%s) after %lld looped windows: no pass >= 1 pairs yet", why, (long long) ov_.windows);
    }
    for (size_t i = 0; i < ov_.piece.size(); ++i) {
        const LoopOverlap::Piece& p = ov_.piece[i];
        if (p.steps <= 0) continue;
        basalt::log::info("basalt verify", "loop overlap piece %zu [%lld,%lld) %s: per window %.1f CPU-pool entries, host wait %.3f ms, pool %.3f ms (%.1f layers)",
                          i, (long long) p.a, (long long) p.b, p.tail ? "tail" : p.pass == 0 ? "pass 0" : ("pass " + std::to_string(p.pass)).c_str(),
                          p.cpu / (double) ov_.windows, p.wait_ms / (double) ov_.windows, p.pool_ms / (double) ov_.windows, p.steps / (double) ov_.windows);
    }
}

// ================================ PROFILE ================================

std::string Verifier::loop_report() {
    if (loop_plan_.empty() || loop_windows_ <= 0) return {};
    std::string out;
    double total = 0;
    for (const LoopPiece& p : loop_plan_) {
        const double ms = (size_t) p.idx < p.v->loop_ms_.size() ? p.v->loop_ms_[(size_t) p.idx] / (double) loop_windows_ : 0.0;
        total += ms;
        char b[160];
        std::snprintf(b, sizeof b, "loop piece %d: layers [%lld, %lld) %s %.3f ms/window\n", p.idx, (long long) p.a, (long long) p.b,
                      p.tail ? "tail" : p.pass == 0 ? "pass 0" : ("pass " + std::to_string(p.pass)).c_str(), ms);
        out += b;
        if ((size_t) p.idx < p.v->loop_bd_.size()) {   // the piece's boundary: dm_begin + places, launch, the wait after the last ring, dm_end
            LoopBd& d = p.v->loop_bd_[(size_t) p.idx];
            const double w = (double) loop_windows_;
            std::snprintf(b, sizeof b, "loop piece %d boundary: dm_begin %.3f launch %.3f tail wait %.3f dm_end %.3f ms/window\n", p.idx,
                          d.begin / w, d.launch / w, d.sync / w, d.end / w);
            out += b;
            d = LoopBd{};
        }
        if ((size_t) p.idx < p.v->loop_ms_.size()) p.v->loop_ms_[(size_t) p.idx] = 0.0;
    }
    char b[96];
    std::snprintf(b, sizeof b, "loop windows %lld: %.3f ms/window in all pieces\n", (long long) loop_windows_, total);
    out += b;
    loop_windows_ = 0;
    return out;
}

}  // namespace basalt::core
