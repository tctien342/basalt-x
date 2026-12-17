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
// (P - 1 loop passes, p = 1..P - 1; the list is built from the chain's stage ranges, so one card and other splits follow.)
// A SPLIT window (B2+ split max) is the same list with P = 2 whose pass-1 pieces end in the pullback R = (1 + c) * h2 - c * s0 instead
// of LoopCD (split_plan_, its piece numbers continue after loop_plan_'s so the graph keys never meet).
// The pending state between graphs is (R_, bo_, inj2_) as between layers; "keep" continues from the stage's own buffers, "loop back"
// is the rows the stage of layer 27 writes and the stage of layer 12 reads (in that reader's VRAM, written peer to peer; see link_rows).
#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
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
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

namespace { constexpr int HC_DUMP = 4, N_DUMP = 2048; }   // FIT BUILD: the hc state's rows of the dump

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
    if (dev == nullptr || back == nullptr || dev->passes < 2 || dev->passes > 3 || dev->hc != (int) g.hc || dev->n != (int) g.n_embd) {
        err = "verify: set_loop needs the loop weights of 2 or 3 passes at the model's width and the loop-back rows";
        return false;
    }
    if (core_lb < 1 || core_le <= core_lb || core_le >= g.n_layers) {
        err = "verify: set_loop: the core must lie inside the layers and leave the head's layers after it";
        return false;
    }
    for (int m = 0; m < dev->n_mix; ++m)
        if (dev->mix_layer[m] < core_lb || dev->mix_layer[m] >= core_le) { err = "verify: set_loop: a mixer layer is outside the core"; return false; }
    if (dm_ != nullptr && (dm_->pdev >= 0 || !dm_->xp.empty() || gs_nk0_ > 0)) {
        // a piece serves only its own layers' rings: a peer card's persistent window of the whole stage would wait for the rest
        err = "verify: looped windows do not run with a peer expert tier or the GDN mixer split";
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
    const int64_t MT = max_t_, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim;
    const int passes = dev->passes;
    const uint64_t row_bytes = (uint64_t) MT * g.hc * g.n_embd * sizeof(float);
    Bump count;
    auto carve = [&](Bump& b, std::vector<LoopRep>* rep) {
        loop_anchor_ = holds_cl ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
        loop_s0_ = holds_last ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
        loop_sp_ = holds_cl || holds_last ? b.take<float>((uint64_t) MT * g.hc * g.n_embd) : nullptr;
        loop_scratch_ = b.take<uint8_t>(loop_scratch_bytes((int) MT));
        for (int p = 1; p < passes; ++p) {
            LoopRep r;
            r.qkv = b.take<float>((uint64_t) (ng * MT * C)); r.h = b.take<float>((uint64_t) (ng * MT * C));
            r.gate = b.take<float>((uint64_t) (ng * MT * HV)); r.beta = b.take<float>((uint64_t) (ng * MT * HV));
            r.idx = b.take<float>((uint64_t) (nq * MT * ID));
            if (rep != nullptr) rep->push_back(r);
        }
    };
    carve(count, nullptr);
    void* arena = nullptr;
    if (cudaMalloc(&arena, std::max<uint64_t>(count.used, 256)) != cudaSuccess) {
        (void) cudaGetLastError();
        loop_anchor_ = loop_s0_ = loop_sp_ = nullptr;
        loop_scratch_ = nullptr;
        err = "verify: the loop's device buffers (" + std::to_string(count.used >> 20) + " MiB) do not fit";
        return false;
    }
    cudaMemset(arena, 0, count.used);
    loop_release();
    loop_arena_ = arena;
    Bump b;
    b.base = (uint8_t*) arena;
    loop_rep_.clear();
    carve(b, &loop_rep_);
    loop_dev_ = dev;
    loop_cl_ = core_lb;
    loop_ch_ = core_le;
    loop_back_ = back;
    loop_g0_ = g0; loop_ng_ = ng; loop_q0_ = q0; loop_nq_ = nq;
    (void) row_bytes;
    basalt::log::info("basalt verify", "looped windows: %d passes over layers [%lld, %lld); this stage [%lld, %lld) holds %lld GDN and "
                      "%lld QSA core layers, %.1f MiB of loop buffers", passes, (long long) core_lb, (long long) core_le,
                      (long long) lb_, (long long) le_, (long long) ng, (long long) nq, (double) count.used / 1048576.0);
    return true;
}

bool Verifier::set_split(const float c[4], std::string& err) {
    if (loop_dev_ == nullptr) { err = "verify: set_split before set_loop"; return false; }
    for (int s = 0; s < 4; ++s)
        if (!std::isfinite(c[s])) { err = "verify: set_split: a pullback coefficient is not finite"; return false; }
    if (loop_dev_->passes != 3) { err = "verify: set_split (FIT BUILD) needs a 3-pass loop file"; return false; }
    for (int s = 0; s < 4; ++s) split_c_[s] = c[s];
    split_on_ = true;
    if (const char* path = std::getenv("BASALT_B2_DUMP"); path != nullptr && *path != 0 && lb_ < loop_ch_ && loop_ch_ <= le_) {
        // FIT BUILD: the stage of the core's last layer keeps h1 / h2 / h3 of every window row for the host ([3][max_t][hc * n])
        const OnDevice on_device(device_);
        const size_t bytes = (size_t) 3 * max_t_ * g_->hc * g_->n_embd * sizeof(float);
        if (cudaHostAlloc((void**) &dump_h_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &dump_d_, dump_h_, 0) != cudaSuccess) {
            err = "verify: set_split: the dump buffer could not be allocated";
            return false;
        }
        dump_path_ = path;
    }
    basalt::log::info("basalt verify", "split windows: pullback c = [%g, %g, %g, %g] at the core exit", c[0], c[1], c[2], c[3]);
    return true;
}

void Verifier::loop_release() {
    for (auto& kv : exec_lp_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_lp_.clear();
    for (auto& kv : commit_lp_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    commit_lp_.clear();
    if (loop_arena_) cudaFree(loop_arena_);
    loop_arena_ = nullptr;
    loop_anchor_ = loop_s0_ = loop_sp_ = nullptr;
    loop_scratch_ = nullptr;
    loop_rep_.clear();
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
    if (!(tap || entry || (mixer && pass_ >= 1))) return true;
    if (cvec().covers(l - 1)) { err = "verify: looped windows do not run with a control vector on layer " + std::to_string(l - 1); return false; }
    if (comb_def) flush_comb();   // the loop op reads the formed FFN output (record_moe.cpp defers a one-row window's combine to the next read)
    try {
        if (tap) {
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_anchor_, T, D, cs);
        } else {
            if (entry) loop_entry(v_.R_, v_.bo_, v_.inj2_, v_.loop_anchor_, v_.loop_sp_, pass_, T, D, v_.loop_scratch_, cs);
            if (mixer) loop_mixer(v_.R_, v_.bo_, v_.inj2_, v_.loop_sp_, mi, pass_, T, D, v_.loop_scratch_, cs);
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
    if (cvec().covers(b_ - 1)) { err = "verify: looped windows do not run with a control vector on layer " + std::to_string(b_ - 1); return false; }
    try {
        if (pass_ == 0) {   // s0 = the model's own output of the core; the first pass's mixers read it as s_prev
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_s0_, T, D, cs);
            if (cudaMemcpyAsync(v_.loop_sp_, v_.loop_s0_, (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "verify loop: the s_prev copy failed";
                return false;
            }
        } else if (pass_ < D.passes - 1) {   // (FIT BUILD: a split window runs every pass; pass 1's output stays in loop_sp_)
            loop_flush(v_.R_, v_.bo_, v_.inj2_, v_.loop_sp_, T, D, cs);
        } else if (pc_->split) {   // FIT BUILD: the last pass's exit with c (0: a plain flush = h3); h1 = s0, h2 = sp (pass 1's output,
            // which pass 2's mixers read and never write), h3 = the flushed R_ go to the host dump
            loop_pullback(v_.R_, v_.bo_, v_.inj2_, v_.loop_s0_, v_.split_c_, T, D, cs);
            if (v_.dump_d_ != nullptr) {
                const int64_t W = HC * N, MTr = v_.max_t_;
                copy_from_mapped(v_.dump_d_, v_.loop_s0_, (int64_t) T * W, cs);
                copy_from_mapped(v_.dump_d_ + MTr * W, v_.loop_sp_, (int64_t) T * W, cs);
                copy_from_mapped(v_.dump_d_ + 2 * MTr * W, v_.R_, (int64_t) T * W, cs);
            }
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
    std::vector<LoopPiece> pl;
    if (!build_plan(loop_dev_->passes, false, pl, err)) return false;
    loop_plan_ = std::move(pl);
    log_plan("looped", loop_plan_);
    return true;
}

// The split windows' list (B2+ split max): the looped list with 2 passes, whose pass-1 pieces end in the pullback.  Every stage needs
// the same coefficients (set_split).
bool Verifier::split_plan(std::string& err) {
    if (!split_plan_.empty()) return true;
    if (!loop_plan(err)) return false;
    for (Verifier* v = this; v != nullptr; v = v->next_)
        if (!v->split_on_ || std::memcmp(v->split_c_, split_c_, sizeof split_c_) != 0) {
            err = "verify: every stage needs set_split with the same coefficients before a split window";
            return false;
        }
    std::vector<LoopPiece> pl;
    if (!build_plan(loop_dev_->passes, true, pl, err)) return false;   // (FIT BUILD: every pass)
    split_plan_ = std::move(pl);
    log_plan("split", split_plan_);
    return true;
}

void Verifier::log_plan(const char* what, const std::vector<LoopPiece>& pl) const {
    std::string s;
    for (const LoopPiece& p : pl) {
        char b[96];
        std::snprintf(b, sizeof b, " [%lld,%lld)%s", (long long) p.a, (long long) p.b, p.tail ? "t" : (p.pass ? ("p" + std::to_string(p.pass)).c_str() : ""));
        s += b;
    }
    basalt::log::info("basalt verify", "%s window: %zu pieces:%s", what, pl.size(), s.c_str());
}

// The pieces of a P-pass window over the chain (the first piece number follows the pieces already planned: a split list's graph keys
// continue after the looped list's).
bool Verifier::build_plan(int P, bool split, std::vector<LoopPiece>& pl, std::string& err) {
    std::vector<Verifier*> st;
    for (Verifier* v = this; v != nullptr; v = v->next_) st.push_back(v);
    const int64_t cl = loop_cl_, ch = loop_ch_;
    const int idx0 = split ? (int) loop_plan_.size() : 0;
    auto add = [&](Verifier* v, int64_t a, int64_t b, int pass, bool tail) {
        LoopPiece p;
        p.v = v; p.idx = idx0 + (int) pl.size(); p.a = a; p.b = b; p.pass = pass; p.tail = tail; p.split = split;
        pl.push_back(p);
    };
    for (Verifier* v : st)
        if (v->lb_ < std::min(v->le_, ch)) add(v, v->lb_, std::min(v->le_, ch), 0, false);
    for (int p = 1; p < P; ++p)
        for (Verifier* v : st)
            if (std::max(v->lb_, cl) < std::min(v->le_, ch)) add(v, std::max(v->lb_, cl), std::min(v->le_, ch), p, false);
    for (Verifier* v : st)
        if (std::max(v->lb_, ch) < v->le_) add(v, std::max(v->lb_, ch), v->le_, 0, true);
    if (idx0 + pl.size() > 31) { err = "verify: too many looped pieces"; return false; }
    pl.front().in = kLpEmbed;
    pl.back().out = kLpHead;
    for (size_t k = 0; k + 1 < pl.size(); ++k) {
        LoopPiece &x = pl[k], &y = pl[k + 1];
        if (y.v == x.v && (y.a == x.b || (y.pass >= 1 && y.a == cl && x.b == ch))) {
            x.out = kLpKeepOut; y.in = kLpKeep;
        } else if (y.v == x.v->next_ && y.a == x.b && x.b == x.v->le_) {
            x.out = kLpHandOut; y.in = kLpHandIn;
        } else if (y.pass >= 1 && y.a == cl && x.b == ch) {
            x.out = kLpBackOut; y.in = kLpBack;
        } else {
            err = "verify: this stage split has no looped piece sequence (piece " + std::to_string(k) + " to " + std::to_string(k + 1) + ")";
            return false;
        }
    }
    return true;
}

// ================================ THE WINDOW ================================

bool Verifier::run_loop_segs(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             const int* loop_slots, int S_loop, const int* keep_of, bool split, PoolMultiFn pool, void* user,
                             int32_t* out, std::string& err) {
    if (loop_dev_ == nullptr || loop_n_sess_ <= 0 || slots_.empty()) { err = "verify: a looped window needs set_loop and loop sessions"; return false; }
    if (S_loop < 1 || S_loop > S) { err = "verify: a looped window needs 1..S looped segments"; return false; }
    for (int s = 0; keep_of != nullptr && s < S; ++s) {
        bool dup = keep_of[s] < 0 || keep_of[s] >= S;
        for (int j = 0; !dup && j < s; ++j) dup = keep_of[j] == keep_of[s];
        if (dup) { err = "verify: a looped window's commit order is not a permutation of its segments"; return false; }
    }
    if (!(split ? split_plan(err) : loop_plan(err))) return false;
    const std::vector<LoopPiece>& plan = split ? split_plan_ : loop_plan_;
    const int P = loop_dev_->passes;   // (FIT BUILD: a split window runs every pass)
    const int first_loop = (int) slots_.size() - loop_n_sess_;
    for (int i = 0; i < (P - 1) * S_loop; ++i) {
        bool dup = false;
        for (int j = 0; j < i; ++j) dup = dup || loop_slots[j] == loop_slots[i];
        if (loop_slots[i] < first_loop || loop_slots[i] >= (int) slots_.size() || dup) {
            err = "verify: a looped window's loop session is not one of the loop sessions, or is named twice";
            return false;
        }
    }
    int R = 0, R_l = 0;
    for (int s = 0; s < S; ++s) {
        R += lens != nullptr ? lens[s] : 1;
        if (s < S_loop) R_l = R;
    }
    std::vector<int> ones;
    if (lens == nullptr) ones.assign((size_t) S, 1);
    const int* ln = lens != nullptr ? lens : ones.data();
    std::vector<Verifier*> st;
    std::vector<void*> users;
    for (Verifier* v = this; v != nullptr; v = v->next_) { users.push_back(v == this ? user : st.back()->next_user_); st.push_back(v); }
    loop_commit_pending_ = false;
    loop_commit_done_ = false;
    loop_runs_.clear();
    for (const LoopPiece& pc : plan) {
        // pass 0 and the tail: every segment on its real slot; a pass >= 1: the looped prefix on its loop sessions (flags of the real slots)
        const int* ids = pc.pass == 0 ? slots : loop_slots + (size_t) (pc.pass - 1) * (size_t) S_loop;
        const int Sp = pc.pass == 0 ? S : S_loop, Rp = pc.pass == 0 ? R : R_l;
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
    if (split) {   // FIT BUILD: the R_l split rows' h1 / h2 / h3 of the stage of the core's last layer, appended to BASALT_B2_DUMP
        for (Verifier* v : st)
            if (v->dump_h_ != nullptr) {
                const size_t W = (size_t) HC_DUMP * N_DUMP, MTr = (size_t) v->max_t_;
                if (FILE* f = std::fopen(v->dump_path_.c_str(), "ab")) {
                    for (int t = 0; t < R_l; ++t)
                        for (int k = 0; k < 3; ++k) std::fwrite(v->dump_h_ + ((size_t) k * MTr + (size_t) t) * W, sizeof(float), W, f);
                    std::fclose(f);
                } else {
                    err = "verify: the BASALT_B2_DUMP file cannot be opened";
                    return false;
                }
            }
    }
    ++(split ? split_windows_ : loop_windows_);
    loop_commit_pending_ = true;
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
    if (!batch_launch(exec_lp_[lkey_of(bkey(R), pc.idx)], pc.a, pc.b, pool, user, err)) return false;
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
    for (const LoopRun& r : loop_runs_) {
        const LoopPiece& pc = piece_of(r.piece);
        if (!pc.v->loop_commit_piece(r, pc, n_keep, err)) return false;
    }
    loop_commit_done_ = true;
    return true;
}

bool Verifier::loop_commit_piece(const LoopRun& run, const LoopPiece& pc, const int* n_keep, std::string& err) {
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
    std::atomic_thread_fence(std::memory_order_seq_cst);
    order_after_commit();
    cudaGraphExec_t cex = commit_lp_[lkey_of((uint64_t) run.R, pc.idx)];
    if (cex == nullptr) { err = "verify: a looped piece's commit graph is gone"; return false; }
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
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: looped batch commit: ") + cudaGetErrorString(se); return false; }
    ms_commit += ms_since(t0);
    return true;
}

// ================================ PROFILE ================================

std::string Verifier::loop_report() {
    std::string out;
    for (const bool split : {false, true}) {
        const std::vector<LoopPiece>& plan = split ? split_plan_ : loop_plan_;
        int64_t& windows = split ? split_windows_ : loop_windows_;
        if (plan.empty() || windows <= 0) continue;
        double total = 0;
        for (const LoopPiece& p : plan) {
            const double ms = (size_t) p.idx < p.v->loop_ms_.size() ? p.v->loop_ms_[(size_t) p.idx] / (double) windows : 0.0;
            total += ms;
            char b[160];
            std::snprintf(b, sizeof b, "%s piece %d: layers [%lld, %lld) %s %.3f ms/window\n", split ? "split" : "loop", p.idx, (long long) p.a,
                          (long long) p.b, p.tail ? "tail" : p.pass == 0 ? "pass 0" : ("pass " + std::to_string(p.pass)).c_str(), ms);
            out += b;
            if ((size_t) p.idx < p.v->loop_ms_.size()) p.v->loop_ms_[(size_t) p.idx] = 0.0;
        }
        char b[96];
        std::snprintf(b, sizeof b, "%s windows %lld: %.3f ms/window in all pieces\n", split ? "split" : "loop", (long long) windows, total);
        out += b;
        windows = 0;
    }
    return out;
}

}  // namespace basalt::core
