// src/models/qwen4exp/prefill/multi.cpp - one prompt run over the rows of several sequences (a decision batch, chats read together).
//
// `Prefill::set_segments` lays the sequences' rows one after the other in a single chunk.  Everything that works on rows alone
// (the hyper-connection reads and writes, the dense products, the whole MoE half: its routing, expert weights and syncs) runs
// once over all the rows, exactly as for one sequence.  What belongs to a sequence is done per sequence on its own rows and its
// own session: the GDN recurrence (state and conv history), the QSA half's norms/rope, KV append, indexer, selection and
// attention (page table, position), the PLE n-gram hash at the sequence's first rows and the PLE block's history.  A run with no
// table never comes here: Chunk::gdn, Chunk::qsa, Chunk::ple_rows and Run::ple_gather are the statements a chat read runs.
//
// Supported layout: int8/FP16 KV without rotation, whole in VRAM or streamed from the host (kv_mode 1), the batched PLE block, one
// chunk, no pictures.  The last stage's `on_chunk`, if set, is the caller's over all the final rows (a decision's head, the chats' drafter rows).
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include <algorithm>
#include <future>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

void Prefill::set_segments(std::vector<model::RowSegment> rows, std::vector<core::SessionState*> sessions, std::vector<SegGdn> gdn) {
    seg_rows_ = std::move(rows);
    seg_ss_ = std::move(sessions);
    seg_gdn_ = std::move(gdn);
}

bool Prefill::segments_ok(std::string& why) const {
    const Impl& m = *impl_;
    if (m.ss == nullptr || m.g == nullptr) { why = "no session bound"; return false; }
    // the sequences' own KV is whole in VRAM (mode 0, plain FP16 / INT8 cells): a session over shared host pages attends tile by
    // tile over selected host pages, which this pass does not do
    if (mapped_split_kv(*m.ss, *m.g)) { why = "the bound session is a split session over shared host pages"; return false; }
    // the PLE block of layer 1, when this stage holds it, must be the batched one (it reads a sequence's rows from its own history)
    const bool ple_on = m.ss->ple.ready() && stage_lb_ <= 1 && 1 < stage_le_;
    const bool ple_batch = ple_on && (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * basalt::kernels::ple_hc_dim() + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    if (ple_on && !ple_batch) { why = "the PLE block runs token by token here"; return false; }
    // (`on_chunk` of the last stage is the caller's: it reads the final rows of the sequences, never a drafter's)
    if (embd_rows != nullptr || drafter_taps() != nullptr) { why = "block-drafter taps or picture rows are on this stage"; return false; }
    return true;
}

// the checks of a run that holds several sequences (before its first chunk); err says what is not supported
bool Prefill::Run::multi_check() {
    std::string why;
    if (!owner.segments_ok(why)) { err = "prefill: several sequences in one run: " + why; return false; }
    if (looped || owner.keep_last_ || owner.keep_here) { err = "prefill: several sequences in one run: a looped or kept read"; return false; }
    if (!model::segments_valid(segs, n) || seg_ss.size() != segs.size() || seg_ss[0] != &ss) {
        err = "prefill: several sequences in one run: the rows do not tile the run, or its first sequence is not the bound session";
        return false;
    }
    for (const core::SessionState* s : seg_ss)
        if (s == nullptr) { err = "prefill: several sequences in one run: a sequence has no session"; return false; }
    if (owner.decision_moe_ && n > mmq::kMmqOnlyRows) {
        err = "prefill: several sequences in one run: the rows would run the NVFP4 experts, not the serial read's";
        return false;
    }
    if (n > m.T || head != 0) { err = "prefill: several sequences in one run: the rows do not fit one chunk"; return false; }
    return true;
}

// the sequences' history after their rows: what the next part of each reads its PLE hash from
void Prefill::Run::finish_multi() {
    for (size_t i = 0; i < segs.size(); ++i) {
        int32_t p[2];
        model::ple_prev_after(segs[i], tokens, p);
        seg_ss[i]->ple_prev[0] = p[0];
        seg_ss[i]->ple_prev[1] = p[1];
    }
}

// Run::ple_gather over the rows of several sequences: a row's n-gram hash reads the two tokens before it in its own sequence
bool Prefill::Run::ple_gather_multi(int64_t c0, int buf, std::string& e) {
    const int64_t T = chunk_len(c0);
    auto part = [&](int64_t a, int64_t b, std::string& pe) {
        uint32_t* const ids = m.ple_rows[buf].data();
        for (int64_t t = a; t < b; ++t) {
            int32_t pv[2];
            model::ple_prev_at(segs[model::segment_at(segs, c0 + t)], tokens, c0 + t, pv);
            const int32_t tok = (int32_t) tokens[c0 + t];
            basalt::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts, ids + t * basalt::kernels::PLE_N_HEADS);
        }
        if (!ss.ple.table->gather_rows(ids + a * basalt::kernels::PLE_N_HEADS, (size_t) (b - a), m.ple_emb_host[buf] + a * N, pe))
            return false;
        for (size_t i = 0; i < segs.size(); ++i) {   // each sequence's own packs over its rows
            const int64_t t0 = std::max(a, segs[i].row0 - c0), t1 = std::min(b, segs[i].row0 + segs[i].n - c0);
            if (t0 < t1 && seg_ss[i]->ple.packs != nullptr)
                seg_ss[i]->ple.lay(ids + t0 * basalt::kernels::PLE_N_HEADS, (size_t) (t1 - t0), m.ple_emb_host[buf] + t0 * N);
        }
        return true;
    };
    constexpr int64_t kPerThread = 2048;   // as ple_gather
    const int nt = (int) std::clamp<int64_t>(T / kPerThread, 1, 8);
    if (nt == 1) return part(0, T, e);
    std::vector<std::string> errs((size_t) nt);
    std::vector<std::future<bool>> fut;
    for (int w = 1; w < nt; ++w)
        fut.push_back(std::async(std::launch::async, part, T * w / nt, T * (w + 1) / nt, std::ref(errs[(size_t) w])));
    bool ok = part(0, T / nt, errs[0]);
    for (std::future<bool>& f : fut) ok = f.get() && ok;
    if (!ok)
        for (const std::string& x : errs)
            if (!x.empty()) { e = x; break; }
    return ok;
}

// the QSA step records of every row, at its own sequence's position
void Prefill::Run::Chunk::steps_multi() {
    for (const model::RowSegment& sg : run.segs)
        for (int64_t t = 0; t < sg.n; ++t)
            basalt::kernels::qsa_step_fill(m.steps_host.data() + (sg.row0 + t) * basalt::kernels::kStepCount, sg.pos + t, s);
}

// Chunk::ple_rows' batched branch, per sequence: the key and value products on the sequence's rows, the history it advances its own
bool Prefill::Run::Chunk::ple_rows_multi() {
    const auto tp = Clock::now();
    const basalt::kernels::PleWeights& pw = ss.ple.w;
    const int64_t HD = basalt::kernels::ple_hc_dim();
    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * 2 + 4096;
    const int64_t SB = (int64_t) (m.region_bytes / per_token);
    for (size_t i = 0; i < run.segs.size(); ++i) {
        const model::RowSegment& sg = run.segs[i];
        core::SessionState& si = *run.seg_ss[i];
        for (int64_t s0 = 0; s0 < sg.n; s0 += SB) {
            const int64_t nb = std::min(SB, sg.n - s0), row = sg.row0 + s0;
            uint8_t* q = m.region;
            auto carve_f = [&](size_t k) { float* p = (float*) q; q += (k * 4 + 255) & ~(size_t) 255; return p; };
            float* key = carve_f((size_t) nb * HD);
            float* qn = carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
            const float* emb = m.ple_emb + row * N;
            if (pw.key_bf16 != nullptr) {
                to_bf16(emb, e16, nb * N, m.cs);
                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
            } else {
                to_f16(emb, e16, nb * N, m.cs);
                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                to_bf16(emb, e16, nb * N, m.cs);
            }
            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
            try {
                if (owner.ucen_) basalt::kernels::ucen_project(val, 1, nb, nullptr, m.cs);   // (before the gate and the norm)
                basalt::kernels::native_ple_postops_batch(key, m.R + row * D, val, si.ple.hist, pw, qn, gate, (int) nb, m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
        }
    }
    owner.stats_.ms_ple += ms_since(tp);
    return true;
}

// Chunk::gdn over several sequences: the projections, gates and the out product on all the rows; the recurrence per sequence on its
// own state, its rows' offsets in every row array
bool Prefill::Run::Chunk::gdn_multi(const core::LayerView& v) {
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    if (!lora16(lora::kGdnQkv, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.qkv) ||
        !lora16(lora::kGdnZ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.z))
        return false;
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    // in_proj_a / in_proj_b adapters: onto the alpha | beta rows before the gates' softplus / sigmoid read them
    if (!lora(lora::kGdnA, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.ab, 2 * (int) HV) ||
        !lora(lora::kGdnB, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.ab + HV, 2 * (int) HV))
        return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    const bool plane_path = !g.native_dense && !lora_on(lora::kGdnOut);
    void* plane = plane_path ? m.gemm.i8_plane() : nullptr;
    float* const plane_sc = plane_path ? i8::plane_scales(plane, T, K) : nullptr;
    // each sequence's state on this layer: in its own session's rows (updated in place), or, for a sequence that starts from a stored root
    // (SegGdn), copied from the root's rows into the scratch first, which the recurrence then updates (the root is never written).  One
    // stream runs the sequences in order, so they share the scratch; a root the next sequence has too waits in `base` meanwhile
    const float* base_of = nullptr;
    const auto from_root = [&](size_t i, const Prefill::SegGdn& gd) {
        const size_t bytes = (size_t) gdn_floats * 4;
        const float* const row = gd.from + (size_t) (gdn_index - run.seg_ss[i]->gdn_ord0) * gdn_floats;
        const bool again = i + 1 < run.seg_gdn.size() && run.seg_gdn[i + 1].from == gd.from;
        cudaError_t ce = cudaSuccess;
        if (again && base_of != gd.from) {
            ce = cudaMemcpyAsync(gd.base, row, bytes, cudaMemcpyDefault, (cudaStream_t) m.cs);
            base_of = gd.from;
        }
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(gd.work, base_of == gd.from ? gd.base : row, bytes, cudaMemcpyDefault, (cudaStream_t) m.cs);
        if (ce != cudaSuccess) err = std::string("prefill: the root's GDN state: ") + cudaGetErrorString(ce);
        return ce == cudaSuccess;
    };
    for (size_t i = 0; i < run.segs.size(); ++i) {
        const model::RowSegment& sg = run.segs[i];
        const int64_t r = sg.row0;
        const Prefill::SegGdn* gd = i < run.seg_gdn.size() && run.seg_gdn[i].from != nullptr ? &run.seg_gdn[i] : nullptr;
        if (gd != nullptr && !from_root(i, *gd)) return false;
        float* state = gd != nullptr ? gd->work : run.seg_ss[i]->gdn_state + (size_t) (gdn_index - run.seg_ss[i]->gdn_ord0) * gdn_floats;
        float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        if (plane_path)
            gdn_recurrence_bf16(state, conv, m.qkv + r * C, (const float*) wc->data, m.gate + r * HV, m.beta + r * HV, m.z + r * ZV,
                                (const float*) wnm->data, EPS, m.gdn_work, m.y + r * ZV, sg.n, m.cs, act, nullptr, nullptr, nullptr,
                                nullptr, (int) HV, (int8_t*) plane + r * K, plane_sc + r);
        else
            gdn_recurrence_bf16(state, conv, m.qkv + r * C, (const float*) wc->data, m.gate + r * HV, m.beta + r * HV, m.z + r * ZV,
                                (const float*) wnm->data, EPS, m.gdn_work, m.y + r * ZV, sg.n, m.cs, act, nullptr, nullptr,
                                nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn + r * ZV);
        if (gd == nullptr || gd->to == nullptr) continue;
        if (const cudaError_t ce = cudaMemcpyAsync(gd->to + (size_t) (gdn_index - run.seg_ss[i]->gdn_ord0) * gdn_floats, state, (size_t) gdn_floats * 4,
                                                   cudaMemcpyDefault, (cudaStream_t) m.cs); ce != cudaSuccess) {
            err = std::string("prefill: the GDN state for the next part: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    if (plane_path) {
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16)) return false;
    } else {
        if (!dense_proj(m.gemm, g.native_dense, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16)) return false;
        if (!lora16(lora::kGdnOut, m.yn, nullptr, basalt::kernels::kLoraInF16, m.bo)) return false;
    }
    ++gdn_index;
    return true;
}

// Chunk::qsa over several sequences: the products on all the rows; per sequence the K norm and rope,
// the KV append into its cells, the q and indexer-q norms, the indexer append, the block scores and selection, and the union attention
// whose int8 rows land in the shared plane at the sequence's row offset.  Both row layouts: BF16 rows (m.qsa_bf16) and FP32 rows.
bool Prefill::Run::Chunk::qsa_multi(const core::LayerView& v) {
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    const bool bf = m.qsa_bf16;
    const bool idx_i8 = wiq->i8 != nullptr && wik->i8 != nullptr;
    auto indexer_bf16 = [&]() {
        return bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err) &&
               bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err);
    };
    if (bf) {
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_q.weight", wq, m.Qfb}, {"attn_k.weight", wk, m.Kb},
                                                                  {"attn_v.weight", wv, m.Vb}}, err, i8::Epilogue::StoreBF16) ||
            !(idx_i8 ? dense_proj(m.gemm, false, v, nullptr, T, {{"indexer.q_proj.weight", wiq, m.q_idx},
                                                                 {"indexer.k_proj.weight", wik, m.idx_raw}}, err)
                     : indexer_bf16()))
            return false;
        if (!lora16(lora::kK, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Kb) ||
            !lora16(lora::kV, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Vb) ||
            !lora16(lora::kQ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Qfb))
            return false;
    } else {
        if (idx_i8) {
            if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                            {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                             {"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err))
                return false;
        } else if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                               {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc}}, err) ||
                   !indexer_bf16()) {
            return false;
        }
        if (!lora(lora::kK, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Kc) ||
            !lora(lora::kV, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Vc) ||
            !lora(lora::kQ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.Qf))
            return false;
    }
    namespace tp = basalt::kernels::two_pass;
    static const bool tp_off = basalt::core::exp_flag("qsa_select_3x", 0) != 0;
    const uint64_t tp_bytes = m.attn_bytes;
    void* const plane = !g.native_dense ? m.gemm.i8_plane() : nullptr;
    float* const plane_sc = plane != nullptr ? i8::plane_scales(plane, T, ZV) : nullptr;
    // The union kernel takes 8 query heads a KV head (Qwen4: 16 heads, 2 KV heads).  A model it does not take (Flash-Next: 24 heads) runs
    // the other gated kernel of the single-sequence prompt path, per sequence over its own rows, in FP32 rows: it has no int8 plane
    // epilogue (the o-projection then reads attn_h).
    bool gated_rows = false;
    for (size_t i = 0; i < run.segs.size(); ++i) {
        const model::RowSegment& sg = run.segs[i];
        const core::QsaState& st = run.seg_ss[i]->qsa_states[qsa_index];
        const int64_t r = sg.row0, Ti = sg.n, pi = sg.pos;
        const basalt::kernels::RopeScaling& rs = basalt::kernels::rope_scaling(run.seg_ss[i]->rope_prof);   // the sequence's profile
        // KV streaming (kv_mode 1): as qsa() does, the sequence's cells before its rows come to the staging pool, its rows go to the
        // host copy, the staging pool and the resident blocks.  One stream runs the sequences in order, so they share the pool.
        const bool staged = st.kv_mode == 1;
        if ((st.kv_mode != 0 && !staged) || st.kv_rot || st.kv_hybrid || st.kv_q4 || st.kv_k8v5 ||
            (!staged && (st.kv_arena != nullptr || st.host.host_pages != nullptr)) || pi + Ti > st.max_cells ||
            (staged && pi + Ti > owner.stage_cells_)) {
            err = "prefill: several sequences in one run: a sequence's KV is not of plain cells, or its rows pass its cells or the staging pool";
            return false;
        }
        const basalt::kernels::KvHostPools* const stage = staged ? &m.stage : nullptr;
        const bool sparse = staged && use_sparse_history(st, pi, Ti, 0);   // (its selected pages, once they are known)
        if (staged && !sparse && !basalt::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host, core::qsa_kv_format(st),
                                                           (pi + s.page_size - 1) / s.page_size, s, m.cs)) {
            err = "prefill: staging KV history";
            return false;
        }
        if (bf) {
            norm_rope(m.Kb + r * 512, 512, 256, m.Kb + r * 512, 512, 256, (const float*) wkn->data, Ti, 2, 256, EPS, pi,
                      rs, m.cs);
            kv_append(m.Kb + r * 512, m.Vb + r * 512, Ti, pi, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host, stage);
            norm_rope(m.Qfb + r * NH * 512, NH * 512, 512, m.qb + r * ZV, ZV, 256, (const float*) wqn->data, Ti, NH, 256, EPS, pi,
                      rs, m.cs);
        } else {
            norm_rope(m.Kc + r * 512, 512, 256, m.Kc + r * 512, 512, 256, (const float*) wkn->data, Ti, 2, 256, EPS, pi,
                      rs, m.cs);
            kv_append(m.Kc + r * 512, m.Vc + r * 512, Ti, pi, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host, stage);
            norm_rope(m.Qf + r * NH * 512, NH * 512, 512, m.q + r * ZV, ZV, 256, (const float*) wqn->data, Ti, NH, 256, EPS, pi,
                      rs, m.cs);
        }
        norm_rope(m.q_idx + r * IDXQ, IDXQ, IDXD, m.q_idx + r * IDXQ, IDXQ, IDXD, (const float*) wiqn->data, Ti, 4, IDXD, EPS, pi,
                  rs, m.cs);
        const basalt::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride, st.idx_block_pos};
        try {
            basalt::kernels::native_qsa_indexer_append_batch(m.idx_raw + r * IDXD, Ti, pi, 0, (const float*) wikn->data, EPS, ib, s,
                                                             st.max_cells, rs, m.cs);
        } catch (const std::exception& e) {
            err = std::string("prefill indexer (several sequences): layer ") + std::to_string(v.layer()) + ": " + e.what();
            return false;
        }
        // the selection as qsa() makes it, over this sequence's queries
        const int64_t tp_nbid = (int64_t) m.steps_host[(size_t) ((r + Ti - 1) * basalt::kernels::kStepCount + basalt::kernels::kStepNBid)];
        bool tp_ok = false, tp_tried = false;
        int64_t sel_win = m.sel_batch, sel_stride = m.max_blocks;
        if (basalt::kernels::qsa_block_scores_bf16_ready(s)) {
            const int64_t cols = std::min<int64_t>(m.max_blocks, (tp_nbid + 2 + 63) / 64 * 64);
            constexpr int64_t kWindowScoreBytes = 24ll << 20;
            const int64_t rows = std::min((m.sel_batch * m.max_blocks) / cols, kWindowScoreBytes / (cols * 4)) / 256 * 256;
            if (rows > m.sel_batch) {
                sel_win = std::min<int64_t>(rows, 4096);
                sel_stride = cols;
            }
        }
        for (int64_t t0 = 0; t0 < Ti; t0 += sel_win) {
            const int64_t nb = std::min(sel_win, Ti - t0), ra = r + t0;
            const int32_t* steps0 = m.steps_dev + ra * basalt::kernels::kStepCount;
            const int64_t active = (int64_t) m.steps_host[(size_t) ((ra + nb - 1) * basalt::kernels::kStepCount +
                                                                    basalt::kernels::kStepNBid)] + 1;
            const bool bf_call = basalt::kernels::qsa_block_scores_bf16(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + ra * IDXQ,
                                                                        steps0, nb, sel_stride, s, m.sel_scores, m.cs, active);
            if (!bf_call && !tp_tried) {
                tp_tried = true;
                tp_ok = !tp_off && IDXD == 128 && tp_nbid + 1 >= tp::kMinBlocks &&
                        basalt::kernels::qsa_two_pass_keys(st.idx_pooled, st.idx_pooled_stride, tp_nbid, m.sel_batch, sel_stride, m.attn,
                                                           tp_bytes, m.cs);
            }
            const bool tp_call = !bf_call && tp_ok && active >= tp::kMinBlocks &&
                                 basalt::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_pooled_stride, st.idx_dead,
                                                                            m.q_idx + ra * IDXQ, steps0, nb, m.sel_batch, sel_stride, s,
                                                                            m.sel_scores, m.attn, tp_bytes, m.cs, active);
            if (!bf_call && !tp_call &&
                !basalt::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + ra * IDXQ, steps0, nb,
                                                      sel_stride, s, m.sel_scores, m.cs, active))
                basalt::kernels::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + ra * IDXQ, steps0, nb,
                                                  sel_stride, s, m.sel_scores, m.cs, active);
            if (!(bf_call && basalt::kernels::qsa_block_topk_part(m.sel_scores, steps0, nb, sel_stride, m.cap, s, m.sel_ids + ra * m.cap,
                                                                  m.attn, tp_bytes, m.cs, active)))
                basalt::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sel_stride, m.cap, s, m.sel_ids + ra * m.cap, m.cs, active);
        }
        if (sparse) {
            const basalt::kernels::QsaAttnPools resident = core::qsa_attn_pools(st);
            if (!basalt::kernels::kv_stage_selected(pools_of(m.stage, m.ident_table), st.host, core::qsa_kv_format(st), s, pi, Ti, m.cap,
                                                    m.sel_ids + r * m.cap, m.steps_dev + r * basalt::kernels::kStepCount,
                                                    reinterpret_cast<uint32_t*>(m.attn), m.cs,
                                                    resident.page_table != nullptr ? &resident : nullptr)) {
                err = "prefill: staging selected KV history";
                return false;
            }
        }
        basalt::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table) : core::qsa_attn_pools(st);
        pools.kv_fp4 = st.kv_fp4;
        bool ran = false;
        if (gated_rows) {
        } else if (bf)
            ran = basalt::kernels::qsa_prompt_attn_union_bf16(m.qb + r * ZV, pools, m.sel_ids + r * m.cap,
                                                              m.steps_dev + r * basalt::kernels::kStepCount, m.cap, s, m.Qfb + r * NH * 512,
                                                              m.attn_h + r * ZV, Ti, m.attn, tp_bytes, m.cs,
                                                              plane != nullptr ? (int8_t*) plane + r * ZV : nullptr,
                                                              plane_sc != nullptr ? plane_sc + r : nullptr);
        else if (plane != nullptr)
            ran = basalt::kernels::qsa_prompt_attn_union(m.q + r * ZV, pools, m.sel_ids + r * m.cap,
                                                         m.steps_dev + r * basalt::kernels::kStepCount, m.cap, s, nullptr,
                                                         m.Qf + r * NH * 512, m.attn_h + r * ZV, Ti, m.attn, tp_bytes, m.cs,
                                                         (int8_t*) plane + r * ZV, plane_sc + r);
        else
            ran = basalt::kernels::qsa_prompt_attn_union(m.q + r * ZV, pools, m.sel_ids + r * m.cap,
                                                         m.steps_dev + r * basalt::kernels::kStepCount, m.cap, s, nullptr,
                                                         m.Qf + r * NH * 512, m.attn_h + r * ZV, Ti, m.attn, tp_bytes, m.cs);
        if (!ran && !bf && i == 0) gated_rows = true;   // (the union declined this layer: it wrote nothing)
        if (gated_rows)
            ran = basalt::kernels::qsa_prompt_attn_gated(m.q + r * ZV, pools, m.sel_ids + r * m.cap,
                                                         m.steps_dev + r * basalt::kernels::kStepCount, m.cap, s, m.Qf + r * NH * 512,
                                                         m.attn_h + r * ZV, Ti, m.cs);
        if (!ran) {
            err = "prefill: " + v.name("attn_output.weight") + ": the union attention did not run (several sequences)";
            return false;
        }
    }
    const bool rows_i8 = plane != nullptr && !gated_rows;
    if (!dense_proj(m.gemm, g.native_dense, v, rows_i8 ? nullptr : m.attn_h, T, {{"attn_output.weight", wo, m.bo}}, err,
                    i8::Epilogue::StoreBF16))
        return false;
    if (!lora16(lora::kO, m.attn_h, nullptr, basalt::kernels::kLoraInF16, m.bo)) return false;
    ++qsa_index;
    return true;
}

}  // namespace basalt::prefill
