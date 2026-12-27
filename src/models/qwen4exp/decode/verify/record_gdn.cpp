#include "common.hpp"
#include "gdn_fold.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>

namespace basalt::core {
using namespace verify_detail;

// Layer l's first mixer projection into L2 while CUDA0 waits for the previous layer's CPU share (the device-planned
// tail's wait: its resident experts are done, so neither their reads nor their L2 lines are in the way): the start of the
// GDN qkv matrix (then z) or of the QSA query matrix, the bytes the layer's first projection reads first.  A plain launch
// (after the resident experts end) of dense_tc_l2_kernel, which lets the wait in at once; the bits are unchanged.
// --exp mixer_pf=MB (default 0: off; dense_tc_parity --bench-pf measured no gain from the bulk L2 prefetch).
int64_t Verifier::WindowRecorder::mixer_pf_mb() {
    static const int64_t mb = (int64_t) basalt::core::exp_flag("mixer_pf", 0);
    return mb;
}

void Verifier::WindowRecorder::mixer_pf(int64_t l) {
    const int64_t mb = mixer_pf_mb();
    if (mb <= 0 || l >= b_ || l < a_) return;
    if (!is_qsa_layer(g, l) && v_.gs_nk0_ > 0 && !v_.batch_rec_) return;   // a key-head split layer reads its own copies
    const LayerView v(wt, l);
    const WeightRef* w[2] = {nullptr, nullptr};
    if (is_qsa_layer(g, l)) w[0] = v.get("attn_q.weight");
    else { w[0] = v.get("attn_qkv.weight"); w[1] = v.get("attn_gate.weight"); }
    size_t left = (size_t) mb << 20;
    for (const WeightRef* r : w) {
        if (r == nullptr || r->native_data == nullptr || left == 0) break;
        const size_t bytes = std::min(left, basalt::kernels::native_mmvq_weight_bytes(r->native_type, (int) r->ne0,
                                                                                        (int) r->ne1)) & ~(size_t) 15;
        basalt::kernels::PdlScope ps(false);
        kernels::dense_tc_l2_prefetch(r->native_data, bytes, cs);
        left -= std::min(left, bytes);
    }
}

bool Verifier::WindowRecorder::gdn(int64_t l, const LayerView& v, bool read_q8, bool gs_split) {
    using namespace basalt::kernels;
    const int n = T;
    const GdnGate gate_act = g.gdn_gate_silu ? GdnGate::Silu : GdnGate::Sigmoid;
    float* xm = v_.mixed_;
    // ======================= GDN =======================
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    auto out_proj = [&] {
        dense_proj(4, wout->native_type, wout->native_data, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
    };
    if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
        !native_of(wout, v.name("ssm_out.weight"), err))
        return false;
    const int64_t gi = gdn_idx[(size_t) l];
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = v_.rep_qkv(pass_, gi);   // (pass 0: qkv_L_ + gi * MT * C, the window's own rows; a loop pass: its own)
    float* hb = v_.rep_h(pass_, gi);
    float* gate = v_.rep_gate(pass_, gi);
    float* beta = v_.rep_beta(pass_, gi);
    PdlScope ps(pdl);   // the layer's GDN kernels, after the hc read
    namespace lk = basalt::models::qwen4exp::lora;
    const bool lw = (v_.lora_win_ & Verifier::kLwGdn) != 0;   // GDN adapter hooks
    // an adapter window's hooks: qkv and z before the recurrence reads them, the out projection on the normed rows
    // (the fused recurrences write them to y_ too, ra.y)
    auto lora_in = [&] {
        v_.lora_pair(lk::kGdnQkv, qkv, lk::kGdnZ, v_.z_, l, xm, n, cs);
    };
    auto lora_out = [&] { v_.lora_layer(lk::kGdnOut, l, v_.y_, nullptr, kLoraInF32, v_.bo_, n, cs); };
    // in_proj_a / in_proj_b: the deltas of the alpha and beta sums into the lora scratch ([n][HV] each, zero for a row
    // without the adapter), which the gate kernels add before softplus / sigmoid (DecRecArgs::ab_da, gdn_ab_multi's da)
    const float *dab_a = nullptr, *dab_b = nullptr;
    auto lora_ab = [&] {
        if (!lw || (!basalt::kernels::lora_module_on(lk::kGdnA, l) && !basalt::kernels::lora_module_on(lk::kGdnB, l))) return;
        float* d = basalt::kernels::lora_ab_delta(v_.lora_scratch_, n);
        cudaMemsetAsync(d, 0, (size_t) 2 * n * HV * sizeof(float), cs);
        v_.lora_pair(lk::kGdnA, d, lk::kGdnB, d + (size_t) n * HV, l, xm, n, cs);
        dab_a = d;
        dab_b = d + (size_t) n * HV;
    };
    if (gs_split) {   // CUDA0's key heads in place (dec_gdn_rec's head map); the peer's arrive in the combine
        const GsLayer& GL = v_.gs_layers_[(size_t) (gi - gdn_first)];
        const int C0 = (int) (C / HK * v_.gs_nk0_), Z0 = (int) (ZV / HK * v_.gs_nk0_);
        kernels::dense_tc_pair(GL.tq, GL.wqkv0, v_.gs_qkv0_, C0, GL.tz, GL.wz0, v_.gs_z0_, Z0, v_.xq_, (int) N, n, cs);
        DecRecArgs ra;
        ra.state = state; ra.qkv = v_.gs_qkv0_; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.gs_z0_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.k0 = 0; ra.nk = v_.gs_nk0_; ra.qkv_out = qkv;
        dec_gdn_rec(ra, n, cs);
        dense_proj(4, GL.to, GL.wo0, v_.xq_, v_.bo_, Z0, (int) N, n, cs);
        goto gdn_done;
    }
    using basalt::models::qwen4exp::Proj;
    if (v_.batch_rec_ ? batch_gdn_in_place(N) || adapted : touched_gdn(l)) {
        // the gates in one launch, qkv + z, the recurrence of each segment (a one-row segment writes its state back) and
        // the gated norm with the output's q8_1, then the out projection
        const bool pair_ok = kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
                             ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0;
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        // (commit_p1: a looped piece leaves the state as the window found it, for the passes after; the commit replays pass 0)
        ra.o = v_.y_; ra.single_in_place = v_.batch_rec_ && batch_gdn_in_place(N) && !(v_.loop_p1_ && pc_ != nullptr && !pc_->tail);
        if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        lora_ab();
        ra.ab_da = dab_a; ra.ab_db = dab_b;
        if (touched(l, Proj::Alpha) || touched(l, Proj::Beta)) {   // the gates are made of the sums, so what they gain comes first
            cudaMemsetAsync(v_.ad_ab_, 0, (size_t) n * 2 * HV * sizeof(float), cs);
            PdlScope pa(pdl, true);
            adapt(l, {{Proj::Alpha, v_.ad_ab_, 2 * HV}, {Proj::Beta, v_.ad_ab_ + HV, 2 * HV}}, xm, N, kAdMain, cs);
            ra.ab_add = v_.ad_ab_;
        }
        if (touched(l, Proj::Out)) ra.y = v_.ad_y_;
        dec_gdn_gates(ra, n, v_.gab_, cs);
        if (pair_ok) {
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C, wg->native_type, wg->native_data,
                                   v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        } else {
            dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
            dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
        }
        if (lw) { lora_in(); ra.y = v_.y_; }
        adapt(l, {{Proj::Qkv, qkv, C}, {Proj::Z, v_.z_, ZV}}, xm, N, kAdMain, cs);
        if (v_.batch_rec_ && v_.fold_ != nullptr) v_.fold_record_layer(gi, ra, n, cs);
        else dec_gdn_rec_seg_split(ra, v_.segf_, (size_t) gi * gdn_floats, v_.batch_rec_ ? std::min(n, v_.segf_cap_) : 1,
                              v_.batch_rec_ ? std::min(n, v_.batch_seg_max_) : n, n, cs, nullptr, 0, 0, v_.gab_);
        out_proj();
        lora_out();
        adapt(l, {{Proj::Out, v_.bo_, N}}, v_.ad_y_, ZV, kAdMain, cs);
        return true;
    }
    // conv, gates, recurrence, gated norm and the output's q8_1 in dec_gdn_rec's one or two launches; at
    // 2/3 the z projection runs on the side stream beside the recurrence (gdn_window.hpp)
    {
    // a batch window may take the fused recurrence where the qkv and z projections are one pair launch.  It runs each
    // segment from its own state, and a segment holds at most kSegMaxT rows; a wider row count takes the whole window
    // it: the unfused chain rounds a row differently, and a slot's tokens would depend on how many rows the other slots
    // put in the window
    const bool pair_ok = kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
                         ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0;
    // (an adapter window: mode 1 at most, z on the main stream before the recurrence, where its hook runs)
    const int gdnf = ((!v_.batch_rec_ || pair_ok) && dec_gdn_rec_supported((int) N) && (v_.batch_rec_ || n <= kVerifySegMaxT))
                         ? (lw ? std::min(dec_gdnf_mode(), 1) : dec_gdnf_mode())
                         : 0;
    auto rec = [&](const DecRecArgs& ra) {
        if (v_.batch_rec_) dec_gdn_rec_seg(ra, v_.segb_, (size_t) gi * gdn_floats, n, std::min(n, v_.batch_seg_max_), cs);
        else dec_gdn_rec(ra, n, cs);
    };
    const bool gdnf_fork = gdnf >= 2 && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr;
    // the forked z joins back into the split kernel's sequence only; the dense path recomputes z on its own stream
    const bool gdnf_split = gdnf_fork && n <= kernels::kSegMaxT;
    auto gdnf_z_side = [&] {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_cs_, v_.ev_fork_, 0);
        PdlScope pz(pdl, true);
        dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_cs_);
        cudaEventRecord(v_.ev_join_, v_.sh_cs_);
    };
    if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
    // qkv and z in one dense_tc_pair launch for every window width, then the
    // one-launch recurrence with the gated norm
    if (gdnf && !pair_ok)
        note_fallback("GDN qkv + z without dense_tc_pair", wqkv->native_type,
                      wg->native_type);
    if (gdnf && pair_ok) {
        {
            PdlScope pp(pdl);   // after the hc read or the q8_1 kernel
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C,
                                   wg->native_type, wg->native_data, v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        }
        for (int i = 2; i <= 5; ++i) stamp(l, i);
        if (lw) lora_in();
        lora_ab();
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.early_trigger = pdl;   // PDL2: the out projection stages its weights
        ra.ab_da = dab_a; ra.ab_db = dab_b;
        if (lw) ra.y = v_.y_;
        {
            PdlScope pr(pdl && dab_a == nullptr);   // (the recurrence kernel reads the a/b deltas before its grid wait: they must be complete)
            rec(ra);
        }
        stamp(l, 6);
        out_proj();
        lora_out();   // (an adapter window's hook reads the float rows the recurrence wrote to y_)
        goto gdn_done;
    }
    const bool pk_z = gdnf_fork && v_.sh_hi_ != nullptr && n <= 2;
    if (pk_z) {   // z at the greatest priority beside qkv, then the one-launch recurrence
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_hi_, v_.ev_fork_, 0);
        {
            PdlScope pz(pdl, true);
            dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_hi_);
        }
        cudaEventRecord(v_.ev_join_, v_.sh_hi_);
        dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
        stamp(l, 2);
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        cudaStreamWaitEvent(cs, v_.ev_join_, 0);
        for (int i = 3; i <= 5; ++i) stamp(l, i);
        {
            PdlScope pr(pdl, true);   // after the join
            dec_gdn_rec(ra, n, cs);
        }
        stamp(l, 6);
        out_proj();
        goto gdn_done;
    }
    if (gdnf_split && gdnf == 3) gdnf_z_side();   // its join is waited on only by the split path below
    dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
    stamp(l, 2);
    if (gdnf) {
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.early_trigger = pdl;   // PDL2: the out projection stages its weights
        if (gdnf_split) {   // the split kernel takes at most kSegMaxT rows
            if (gdnf == 2) gdnf_z_side();
            ra.o = v_.y_;
            dec_gdn_rec_split(ra, n, cs);
            for (int i = 3; i <= 5; ++i) stamp(l, i);
            cudaStreamWaitEvent(cs, v_.ev_join_, 0);
            PdlScope pn(pdl, true);   // the norm follows the join
            dec_gdn_rec_norm(ra, n, cs);
            stamp(l, 6);
            out_proj();
        } else {
            dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
            for (int i = 3; i <= 5; ++i) stamp(l, i);
            if (lw) { lora_in(); ra.y = v_.y_; }
            lora_ab();
            ra.ab_da = dab_a; ra.ab_db = dab_b;
            {
                PdlScope pr(pdl && dab_a == nullptr);   // (as above)
                dec_gdn_rec(ra, n, cs);
            }
            stamp(l, 6);
            out_proj();
            lora_out();
        }
        goto gdn_done;
    }
    }
    if (lw) v_.lora_layer(lk::kGdnQkv, l, xm, nullptr, kLoraInF32, qkv, n, cs);
    if (v_.batch_rec_) {   // each row from its segment's conv history, the slots read from the table
        gdn_conv_l2_seg(v_.segb_, (size_t) gi * gdn_floats + (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                        qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs);
    } else
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0);
    stamp(l, 3);
    lora_ab();
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV,
                 n, cs, dab_a, dab_b, v_.batch_rec_ ? kernels::kGlueMaxT : kernels::kVerifySegMaxT);
    stamp(l, 4);
    dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
    if (lw) v_.lora_layer(lk::kGdnZ, l, xm, nullptr, kLoraInF32, v_.z_, n, cs);
    stamp(l, 5);
    // the recurrence from the untouched state over tokens [0, T); outputs only for this group's
    if (v_.batch_rec_) {   // each segment's recurrence from its own slot's state
        gdn_step_norm_seg(v_.segb_, (size_t) gi * gdn_floats, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data,
                          EPS, v_.y_, (int) HK, (int) HV, n, cs, g.gdn_gate_silu);
    } else
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data, EPS, v_.y_, (int) HK,
                        (int) HV, T, nullptr, cs, 0, g.gdn_gate_silu);
    stamp(l, 6);
    native_quantize_q8_1(v_.y_, v_.xq_, (int) ZV, n, cs);
    out_proj();
    lora_out();
    gdn_done:;
    return true;
}

}  // namespace basalt::core
