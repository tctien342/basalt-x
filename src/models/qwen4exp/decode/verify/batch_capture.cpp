#include "common.hpp"
#include "gdn_fold.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cmath>
#include <exception>
#include <string>

namespace basalt::core {
using namespace verify_detail;

bool Verifier::capture_batch_rows(int R, std::string& err) {
    {
        const OnDevice on_device(device_);
        adapted_ = false;
        if (!refresh_ar(err)) return false;
        if (!capture_batch(R, err) || !capture_commit_batch(R, err)) return false;
    }
    if (tp_peer_ != nullptr && !tp_peer_->capture_batch_rows(R, err)) return false;
    return true;
}

bool Verifier::capture_batch(int R, std::string& err, const LoopPiece* pc) {
    const uint64_t key = pc != nullptr ? lkey_of(bkey(R), pc->idx) : bkey(R);
    cudaGraphExec_t& ex = pc != nullptr ? exec_lp_[key] : exec_bm_[key];   // (a looped piece's graph: its own map and key)
    if (ex != nullptr) return true;
    size_t free_before = 0, total_b = 0;
    cudaDeviceSynchronize();
    basalt::core::gpu_mem_info(&free_before, &total_b);
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-row batch window failed with programmatic dependent launch (%s): "
                             "capturing it without", R, why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        ex = nullptr;
        return capture_batch(R, err, pc);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    pdl_rec_ = pdl_try;
    std::string rerr;
    const bool ok = record_window(R, cs_, rerr, pc);
    batch_rec_ = false;
    pdl_rec_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        if (mode_refused_) (void) cudaGetLastError();   // (a recording left half way: its error is not the next call's)
        if (pdl_try && !mode_refused_) return retry_plain(!ok ? rerr : cudaGetErrorString(ce));
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (!instantiate_batch(ex, graph, err, true)) {
        // out of device memory: a row count that has not run lately gives its graphs up, then this one is captured again
        if (room_after(err, R, pc == nullptr || pc->idx == 0)) return capture_batch(R, err, pc);
        if (pdl_try && err.find("out of memory") == std::string::npos) return retry_plain(err);   // (a full card is not what it is turned off for)
        return false;
    }
    size_t free_after = 0;
    basalt::core::gpu_mem_info(&free_after, &total_b);
    if (pc != nullptr)
        basalt::log::info("basalt verify", "captured looped piece %d (layers [%lld, %lld), pass %d) for %d rows (%.1f MiB)", pc->idx,
                          (long long) pc->a, (long long) pc->b, pc->pass, R,
                          free_before > free_after ? (double) (free_before - free_after) / 1048576.0 : 0.0);
    else
    basalt::log::info("basalt verify", "captured the batch window for %d rows%s (%.1f MiB)", R, adapted_ ? ", adapted" : "",
                      free_before > free_after ? (double) (free_before - free_after) / 1048576.0 : 0.0);
    return true;
}

bool Verifier::instantiate_batch(cudaGraphExec_t& ex, cudaGraph_t graph, std::string& err, bool priority) {
    const cudaError_t ie = priority ? cudaGraphInstantiateWithFlags(&ex, graph, cudaGraphInstantiateFlagUseNodePriority)
                                    : cudaGraphInstantiate(&ex, graph, 0);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) { ex = nullptr; err = std::string("verify: batch instantiate: ") + cudaGetErrorString(ie); return false; }
    cudaGraphUpload(ex, cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Verifier::capture_commit_batch(int R, std::string& err, const LoopPiece* pc) {
    if (pc != nullptr) return (loop_p1_ && pc->pass >= 1) || capture_commit_piece(R, err, pc);   // (commit_p1: a pass >= 1 commits nothing)
    return capture_commit_gdn_batch(R, err) && capture_commit_side_batch(R, err);
}

// A looped window's piece: the commit of its layers [a, b) in one graph (the GDN and the side commit together), as before the
// split into two graphs: a piece's commit is not run beside the drafts.
bool Verifier::capture_commit_piece(int R, std::string& err, const LoopPiece* pc) {
    cudaGraphExec_t& cex = pc != nullptr ? commit_lp_[lkey_of((uint64_t) R, pc->idx)] : commit_bm_[R];
    if (cex != nullptr) return true;
    const int64_t la = pc != nullptr ? pc->a : lb_, lb = pc != nullptr ? pc->b : le_;   // the layers committed
    const int pass = pc != nullptr ? pc->pass : 0;
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, MT = max_t_;
    const int64_t CB = 2 + MT;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * ple_hc_dim();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commitb_, m_commitb_, (int64_t) slots_.size() * CB, cs_);
        copy_i32_from_mapped((int32_t*) segb_, (const int32_t*) m_segb_, (int64_t) R * kSegRowWords, cs_);
        copy_i32_from_mapped((int32_t*) segf_, (const int32_t*) m_segf_, (int64_t) std::min<int64_t>(R, segf_cap_) * kSegRowWords, cs_);
        copy_i32_from_mapped((int32_t*) d_qrows_, (const int32_t*) m_qseg_, (int64_t) (kQsaSegMaxRows + kVerifyMaxT) * kQsaSegWords, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < la; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        {   // every segment's GDN layers in one launch (the keep counts come from the table)
            GdnCommitSeg ga;
            ga.rows = segf_; ga.state_off = (size_t) gdn_index * gdn_floats; ga.state_stride = gdn_floats;
            ga.h = rep_h(pass, gdn_index); ga.qkv = rep_qkv(pass, gdn_index);   // (pass 0: the window's own rows, indexed by ordinal)
            ga.gate = rep_gate(pass, gdn_index); ga.beta = rep_beta(pass, gdn_index);
            ga.h_stride = (size_t) MT * C; ga.gb_stride = (size_t) MT * HV;
            ga.C = (int) C; ga.h_k = (int) g.ssm_k_heads; ga.h_v = (int) HV; ga.n_rows = (int) std::min<int64_t>(R, segf_cap_);
            ga.single_in_place = batch_gdn_in_place(g.n_embd) && !(loop_p1_ && pc != nullptr && !pc->tail) ? 1 : 0;   // (record_gdn)
            for (int64_t l = la; l < lb; ++l) ga.n_layers += is_qsa_layer(g, l) ? 0 : 1;
            if (pc == nullptr || ga.n_layers > 0) gdn_commit_layers_seg(ga, cs_, kCommitSegBlocks);
        }
        {   // every QSA layer's indexer tail restore and appends, per segment, in one launch
            QsaSegCommit qc;
            qc.segs = d_qsegs_; qc.pos = commitb_ + 2; qc.pos_stride = (int) CB; qc.epsilon = EPS; qc.n_seg = R;
            qc.rope_pos = pos_ + MT * g.n_head; qc.rope_stride = (int) g.n_head_kv;   // the window's rows, as its appends rotated them
            for (int64_t l = la; l < lb && ok; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const LayerView v(*wt_, l);
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn || qc.n_layers >= kQsaCommitMaxLayers) { ok = false; break; }
                QsaSegCommitLayer& q = qc.layer[qc.n_layers++];
                q.slots = d_qslots_[(size_t) qsa_index];
                q.raw = rep_idx(pass, qsa_index);
                q.gamma = (const float*) wikn->data;
                ++qsa_index;
            }
            if (ok && (pc == nullptr || qc.n_layers > 0)) native_qsa_indexer_commit_seg(qc, s, rope_profiles(), cs_);
        }
        if (ok && ss_->ple.ready() && ple_stage() && (pc == nullptr || (la <= 1 && 1 < lb))) ple_hist_scatter(d_ple_slots_, hist_snap_, segb_, HS, R, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (instantiate_batch(cex, graph, err)) return true;
    if (room_after(err, R, pc == nullptr || pc->idx == 0)) return capture_commit_piece(R, err, pc);
    return false;
}

// The side commit: the indexer and PLE commits and the copies of the window's tables, on the window's stream, so the
// drafts that follow them in that stream wait only for these.
bool Verifier::capture_commit_side_batch(int R, std::string& err) {
    cudaGraphExec_t& cex = commit_bm_[R];
    if (cex != nullptr) return true;
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT;
    const int64_t HS = (int64_t) NG_HIST * ple_hc_dim();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commitb_, m_commitb_, (int64_t) slots_.size() * CB, cs_);
        copy_i32_from_mapped((int32_t*) segb_, (const int32_t*) m_segb_, (int64_t) R * kSegRowWords, cs_);
        copy_i32_from_mapped((int32_t*) segf_, (const int32_t*) m_segf_, (int64_t) std::min<int64_t>(R, segf_cap_) * kSegRowWords, cs_);
        copy_i32_from_mapped((int32_t*) d_qrows_, (const int32_t*) m_qseg_, (int64_t) (kQsaSegMaxRows + kVerifyMaxT) * kQsaSegWords, cs_);
        int64_t qsa_index = 0;
        for (int64_t l = 0; l < lb_; ++l) qsa_index += is_qsa_layer(g, l) ? 1 : 0;
        {   // every QSA layer's indexer tail restore and appends, per segment, in one launch
            QsaSegCommit qc;
            qc.segs = d_qsegs_; qc.pos = commitb_ + 2; qc.pos_stride = (int) CB; qc.epsilon = EPS; qc.n_seg = R;
            qc.rope_pos = pos_ + MT * g.n_head; qc.rope_stride = (int) g.n_head_kv;   // the window's rows, as its appends rotated them
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const LayerView v(*wt_, l);
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn || qc.n_layers >= kQsaCommitMaxLayers) { ok = false; break; }
                QsaSegCommitLayer& q = qc.layer[qc.n_layers++];
                q.slots = d_qslots_[(size_t) qsa_index];
                q.raw = idx_raw_L_ + (size_t) (qsa_index * MT) * ID;
                q.gamma = (const float*) wikn->data;
                ++qsa_index;
            }
            if (ok) native_qsa_indexer_commit_seg(qc, s, rope_profiles(), cs_);
        }
        if (ok && ss_->ple.ready() && ple_stage()) ple_hist_scatter(d_ple_slots_, hist_snap_, segb_, HS, R, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (instantiate_batch(cex, graph, err)) return true;
    if (room_after(err, R)) return capture_commit_side_batch(R, err);
    return false;
}

// The GDN commit of every segment, one launch, in a graph of its own: the commit stream runs it beside the drafts, and the
// next window's first node waits for it (order_after_commit).
bool Verifier::capture_commit_gdn_batch(int R, std::string& err) {
    cudaGraphExec_t& gex = commit_gm_[R];
    if (gex != nullptr) return true;
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch GDN commit capture failed";
        return false;
    }
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < lb_; ++l) gdn_index += is_qsa_layer(g, l) ? 0 : 1;
    GdnCommitSeg ga;
    ga.rows = segf_; ga.state_off = (size_t) gdn_index * gdn_floats; ga.state_stride = gdn_floats;
    ga.h = h_L_ + (size_t) gdn_index * MT * C; ga.qkv = qkv_L_ + (size_t) gdn_index * MT * C;
    ga.gate = gate_L_ + (size_t) gdn_index * MT * HV; ga.beta = beta_L_ + (size_t) gdn_index * MT * HV;
    ga.h_stride = (size_t) MT * C; ga.gb_stride = (size_t) MT * HV;
    ga.C = (int) C; ga.h_k = (int) g.ssm_k_heads; ga.h_v = (int) HV; ga.n_rows = (int) std::min<int64_t>(R, segf_cap_);
    ga.single_in_place = batch_gdn_in_place(g.n_embd) ? 1 : 0;
    for (int64_t l = lb_; l < le_; ++l) ga.n_layers += is_qsa_layer(g, l) ? 0 : 1;
    ga.conv_only = fold_ != nullptr ? 1 : 0;   // the fold: the kept rows wait in P (gdn_fold.cpp)
    gdn_commit_layers_seg(ga, cs_, kCommitSegBlocks, batch_seg_max_);
    if (fold_ != nullptr) fold_record_commit(R, cs_);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch GDN commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (instantiate_batch(gex, graph, err)) return true;
    if (room_after(err, R)) return capture_commit_gdn_batch(R, err);
    return false;
}

bool Verifier::room_after(const std::string& err, int keep, bool whole) {
    room_refused_ = false;
    if (err.find("out of memory") == std::string::npos) return false;
    if (evict_batch_graph(keep) || evict_solo_set()) { (void) cudaGetLastError(); return true; }
    room_refused_ = whole && lb_ == 0;   // (a later stage's window comes after the first one ran: an error)
    return false;
}

bool Verifier::evict_solo_set() {
    auto victim = solo_sets_.begin();
    for (auto i = solo_sets_.begin(); i != solo_sets_.end(); ++i)
        if (i->second.bound < victim->second.bound) victim = i;
    if (victim == solo_sets_.end()) return false;
    (void) cudaDeviceSynchronize();
    destroy_graphs(victim->second);
    solo_sets_.erase(victim);
    basalt::log::info("basalt verify", "the device is full: a slot's own graphs are given up, the one alone the longest ago (%zu slots keep theirs)", solo_sets_.size());
    return true;
}

bool Verifier::evict_batch_graph(int keep) {
    int victim = -1;
    uint64_t at = UINT64_MAX;
    for (const auto& kv : exec_bm_) {
        const int r = rows_of(kv.first);
        if (kv.second == nullptr || r == keep || r == last_cap_ || r == last_t_) continue;   // (last_cap_: the last window's commit may still be to launch)
        const auto u = bm_used_.find(r);
        const uint64_t used = u == bm_used_.end() ? 0 : u->second;
        if (used < at) { at = used; victim = r; }
    }
    for (const auto& kv : exec_lp_) {   // a looped window's piece graphs go with their row count too (their key: bits 48-52 the piece)
        const int r = rows_of(kv.first);
        if (kv.second == nullptr || r == keep || r == last_cap_ || r == last_t_) continue;
        const auto u = bm_used_.find(r);
        const uint64_t used = u == bm_used_.end() ? 0 : u->second;
        if (used < at) { at = used; victim = r; }
    }
    if (victim < 0) return false;
    (void) cudaDeviceSynchronize();
    for (auto x = exec_bm_.begin(); x != exec_bm_.end();) {   // every variant of the row count (doorbell, adapters)
        if (rows_of(x->first) != victim) { ++x; continue; }
        if (x->second != nullptr) cudaGraphExecDestroy(x->second);
        x = exec_bm_.erase(x);
    }
    for (auto x = exec_lp_.begin(); x != exec_lp_.end();) {
        if (rows_of(x->first) != victim) { ++x; continue; }
        if (x->second != nullptr) cudaGraphExecDestroy(x->second);
        lp_uncharge(x->first);
        x = exec_lp_.erase(x);
    }
    for (auto x = commit_lp_.begin(); x != commit_lp_.end();) {
        if ((int) (x->first & 0xffffffffu) != victim) { ++x; continue; }   // (a commit's key: the row count, then the piece in bits 48-52)
        if (x->second != nullptr) cudaGraphExecDestroy(x->second);
        x = commit_lp_.erase(x);
    }
    auto gc = commit_gm_.find(victim);
    if (gc != commit_gm_.end()) { if (gc->second != nullptr) cudaGraphExecDestroy(gc->second); commit_gm_.erase(gc); }
    auto c = commit_bm_.find(victim);
    if (c != commit_bm_.end()) { if (c->second != nullptr) cudaGraphExecDestroy(c->second); commit_bm_.erase(c); }
    bm_used_.erase(victim);
    basalt::log::info("basalt verify", "the device is full: the %d-row batch window's graphs are given up for the %d-row one's", victim, keep);
    return true;
}

}  // namespace basalt::core
