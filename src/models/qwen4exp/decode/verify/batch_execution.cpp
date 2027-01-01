#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "gdn_fold.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>

namespace basalt::core {
using namespace verify_detail;

bool Verifier::batch_tail(int R) const {
    if (!tail_on() || !batch_dm_ || R > dm_rows_) return false;
    return !(adapted_ && g_->adapters->experts() && dm_->pdev >= 0);
}

uint64_t Verifier::batch_graph_charge() const {
    const auto count = std::count_if(exec_bm_.begin(), exec_bm_.end(), [](const auto& entry) { return entry.second != nullptr; });
    return (uint64_t) count * kBatchGraphBytes;
}

// The window's graph key inputs (lora_win_, wide_win_) and the room its graph and commit need.  stage_batch calls it (twice:
// the room can send experts out of the cache, which turns the window from the zero-doorbell graph to the doorbell one, the graph
// is chosen again after it, the doorbell graph's room made in turn, and the choice made last, #1566); run_loop_segs takes every
// looped piece's room through it before any piece runs, so a refusal leaves every slot's state as the window found it.
bool Verifier::batch_room(const int* slots, const int* flag_slots, int S, int R, const LoopPiece* pc, std::string& err) {
    const int* const fs = flag_slots != nullptr ? flag_slots : slots;   // (a looped piece's rows carry the real slots' flags)
    uint32_t win_lora = 0;
    for (int s = 0; s < S; ++s) win_lora |= (slots_[(size_t) fs[s]]->lora | loop_seg_bits(pc, s)) & lora_layers_;
    lora_win_ = lora_classes(win_lora);
    {   // max thinking: a window with a thinking row is a wide window (a looped piece never is); the other rows keep the model's picks
        bool any_wide = false, all_wide = true;
        for (int s = 0; s < S; ++s) {
            const bool w = slots_[(size_t) fs[s]]->wide || basalt::kernels::trim_ceiling(slots_[(size_t) fs[s]]->adapt) > basalt::kernels::kTrimOwn;
            any_wide = any_wide || w;
            all_wide = all_wide && w;
        }
        pick_wide_window(R, any_wide && pc == nullptr, !all_wide, true);
        bool any_mode = false;
        for (int s = 0; s < S; ++s) any_mode = any_mode || basalt::kernels::route_mode_word(0, slots_[(size_t) fs[s]]->quality, slots_[(size_t) fs[s]]->adapt) != 0;
        pick_mode_window(R, any_mode && pc == nullptr, true);
        bool any_trim = false;
        for (int s = 0; s < S; ++s) any_trim = any_trim || basalt::kernels::trim_word(0, slots_[(size_t) fs[s]]->adapt, 0) != 0;
        pick_trim_window(R, any_trim && pc == nullptr, true);
        prior_win_ = false;
        for (int s = 0; s < S; ++s) prior_win_ = prior_win_ || (slots_[(size_t) fs[s]]->prior != 0 && pc == nullptr && can_pick(R, true));
        runs_win_ = false;
        int most = 0;
        for (int s = 0; s < S; ++s) {
            const int runs = slots_[(size_t) fs[s]]->runs;
            runs_win_ = runs_win_ || runs != 0;
            most = std::max(most, runs != 0 ? runs : g_->runs_made);
        }
        kept_win_ = pc == nullptr ? runs_computed(most, adapted_) : 0;
        set_win_ = false;
        for (int s = 0; s < S; ++s) set_win_ = set_win_ || slots_[(size_t) fs[s]]->experts != 0;
        for (int s = 0; s < S; ++s) note_left_out(*slots_[(size_t) fs[s]], false, pc != nullptr);
    }
    if (!refresh_ar(err)) return false;
    if (!graph_room) return true;
    const int rb = pc != nullptr ? R : batch_graph_rows(R);   // (a looped piece's graphs stay exact: no padded rows)
    if (pc == nullptr) {
        if (exec_bm_[bkey(rb)] != nullptr && commit_bm_[rb] != nullptr && commit_gm_[rb] != nullptr) return true;
        if (graph_room(kBatchGraphBytes, err)) return true;
    } else {
        if (exec_lp_[lkey_of(bkey(R), pc->idx)] != nullptr &&
            (commit_lp_[lkey_of((uint64_t) R, pc->idx)] != nullptr || (loop_p1_ && pc->pass >= 1)))
            return true;
        const uint64_t room = std::max<uint64_t>(
            6ull << 20, kBatchGraphBytes * (uint64_t) (pc->b - pc->a) / (uint64_t) std::max<int64_t>(le_ - lb_, 1));
        if (loop_graph_room) {   // (commit_p1: the arena's, once per graph; short, the least lately used row count gives its graphs up below)
            const uint64_t k = lkey_of(bkey(R), pc->idx);
            if (lp_charge_.count(k) != 0) return true;
            const uint64_t kept = std::min(lp_kept_, room);   // (the charge the last sleep kept first)
            if (kept == room || loop_graph_room(room - kept, err)) { lp_kept_ -= kept; lp_charge_[k] = room; return true; }
        } else if (graph_room(room, err)) {
            return true;
        }
    }
    err.clear();   // the cache cannot give more: a row count that has not run lately gives up its graphs instead
    if (pc != nullptr) return evict_batch_graph(rb);   // (a looped window's refusal has its own words: loop_short)
    err = "verify: no room on the card for the window's graphs (out of memory)";
    if (!room_after(err, rb)) return false;
    err.clear();
    return true;
}

bool Verifier::stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           std::string& err, const int* flag_slots, const LoopPiece* pc) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    int R = 0;
    for (int s = 0; s < S; ++s) R += lens != nullptr ? lens[s] : 1;
    if (S < 1 || S > max_t_ || R < S || R > max_t_) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int s = 0; s < S; ++s) {
        bool dup = false;
        for (int u = 0; u < s; ++u) dup = dup || slots[u] == slots[s];
        // a segment never takes more rows than its kernel holds: the start clamps windows to kSegMaxT
        // (session.cpp's max_window), so this catches a wider segment where it is staged
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup ||
            (lens != nullptr && (lens[s] < 1 || lens[s] > kSegMaxT))) {
            err = "verify: a batch segment's slot is out of range or twice, or its length is outside 1..kSegMaxT";
            return false;
        }
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (basalt::kernels::wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    if (fold_ != nullptr && !fold_stage(slots, lens, S, err)) return false;   // the outstanding window dies first
    const ModelGeometry& g = *g_;
    for (int s = 0; s < S; ++s)
        if (pos0[s] < 0 || pos0[s] + (lens != nullptr ? lens[s] : 1) > slots_[(size_t) slots[s]]->max_cells) {
            err = "verify: slot " + std::to_string(slots[s]) + " runs past its context";
            return false;
        }
    const int* const fs = flag_slots != nullptr ? flag_slots : slots;   // (a looped piece's rows carry the real slots' flags)
    // a row count's graphs are captured by its first window, with room made for them first (they are never warmed). A looped
    // piece makes room for its share of a stage's window, and its commit (batch_room).
    const auto adapter_of = [&](int slot) { return g.adapters != nullptr ? slot_ad_[(size_t) slot] : -1; };
    adapted_ = adapter_of(slots[0]) >= 0;
    for (int s = 1; s < S; ++s)
        if ((adapter_of(slots[s]) >= 0) != adapted_) { err = "verify: a batch window of the base model's rows and an adapter's"; return false; }
    if (!batch_room(slots, flag_slots, S, R, pc, err) || !batch_room(slots, flag_slots, S, R, pc, err)) return false;
    if (!refresh_ar(err)) return false;
    const int Rb = pc != nullptr ? R : batch_graph_rows(R);   // (a looped piece's graphs stay exact: no padded rows)
    if (!capture_batch(Rb, err, pc) || !capture_commit_batch(Rb, err, pc)) return false;
    room_refused_ = false;   // (whatever it took: from here on a failure is the window's own)
    bm_used_[Rb] = ++bm_tick_;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const bool do_ple = ss_->ple.ready() && ple_stage() && tp_rank_ != 1 && (pc == nullptr || (pc->a <= 1 && 1 < pc->b));
    ple_any_packs_ = false;
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        const SessionState& sf = *slots_[(size_t) fs[sg]];   // the flags' session: the real slot's
        const uint32_t piece_bits = loop_seg_bits(pc, sg);
        const int gate_row = h_loop_gate_ != nullptr && pc != nullptr && pc->pass >= 1 ? loop_gate_row(*loop_dev_, loop_seg_passes_[(size_t) sg], pc->pass) : -1;
        int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
        h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{slots[sg], r0, n, 0};
        int32_t* c = h_commitb_ + (size_t) slots[sg] * CB;   // the commit's rows, all kept until commit_slots says less
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < n ? (int32_t) (pos0[sg] + j) : -1;
        for (int j = 0; j < n; ++j) {
            const int t = r0 + j;
            const int64_t pos = pos0[sg] + j;
            h_tok_[t] = tokens[t];
            if (ucen_rows_h_) ucen_rows_h_[t] = sf.ucen;
            for (int r = 0; run_rows_h_ && r < ModelGeometry::kMaxRuns; ++r) run_rows_h_[t * ModelGeometry::kMaxRuns + r] = sf.run_gain(r);
            if (lora_rows_h_) lora_rows_h_[t] = sf.lora | piece_bits;
            if (lora_slots_h_) lora_slots_h_[t] = (uint32_t) fs[sg];
            if (wide_rows_h_) wide_rows_h_[t] = sf.wide || basalt::kernels::trim_ceiling(sf.adapt) > kTrimOwn;
            trim_rows_h_[t] = trim_word(fs[sg], sf.adapt, sf.quality);
            mode_rows_h_[t] = route_mode_word(fs[sg], sf.quality, sf.adapt);
            prior_rows_h_[t] = sf.prior;
            q2_rows_[(size_t) t] = pc != nullptr ? 0 : sf.copies_of(j > 0, false);
            set_rows_h_[t] = sf.experts;
            if (adapted_) h_ad_[t] = adapter_of(slots[sg]);
            if (gate_row >= 0) h_loop_gate_[t] = gate_row;
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            const int32_t rope_pos = basalt::kernels::rope_word((int32_t) pos + ((size_t) fs[sg] < slot_rope_off_.size() ? slot_rope_off_[(size_t) fs[sg]] : 0), sf.rope_prof);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
                ple_row_packs_[t] = sf.ple.packs;
                ple_any_packs_ = ple_any_packs_ || sf.ple.packs != nullptr;
            }
            h_qseg_[t] = QsaSeg{slots[sg], r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            e.gdn = gdn_layer0(g, sx);
            e.row0 = r0; e.j = j; e.n = n; e.n_keep = n; e.slot = slots[sg]; e.pos = (int32_t) pos;
            e.tree_parent = nullptr;   // a chain, not a tree
            last_rows_[t] = fs[sg];
            last_tokens_[t] = tokens[t];
            last_pos_b_[t] = pos;
        }
        h_segf_[sg] = h_segb_[r0];   // the segment's first row (n_keep: commit_slots_begin sets it)
        last_seg_slot_[sg] = slots[sg];
        last_seg_len_[sg] = n;
        r0 += n;
    }
    for (int t = R; t < Rb; ++t) {   // masked padding rows: valid token/pos for dense/MoE, slot -1 so GDN/QSA/PLE skip them
        h_tok_[t] = 0;
        if (ucen_rows_h_) ucen_rows_h_[t] = 0;
        for (int r = 0; run_rows_h_ && r < ModelGeometry::kMaxRuns; ++r) run_rows_h_[t * ModelGeometry::kMaxRuns + r] = 1.0f;
        if (lora_rows_h_) lora_rows_h_[t] = 0;
        if (lora_slots_h_) lora_slots_h_[t] = 0;
        if (wide_rows_h_) wide_rows_h_[t] = 0;
        trim_rows_h_[t] = 0;
        mode_rows_h_[t] = 0;
        prior_rows_h_[t] = 0;
        q2_rows_[(size_t) t] = 0;
        set_rows_h_[t] = 0;
        if (adapted_) h_ad_[t] = -1;
        int32_t* st = h_step_ + t * kStepCount;
        st[kStepPos] = 0;
        st[kStepNKv] = 0;
        st[kStepNBid] = -1;
        st[kStepWidth] = 0;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = 0;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = 0;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = 0;
        h_segb_[t] = SegRow{};
        h_segb_[t].j = 1;
        h_segb_[t].slot = -1;
    }
    for (int sg = S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    ple_defer_n_ = 0;
    // gathered once the graph is launched (batch_launch): the zero-doorbell graph and the device-planned one both copy the rows at
    // layer 1 behind the flag the host raises after the gather (ar_handoff / layer 0's ring), so the reads overlap layer 0
    if (do_ple && Rb > R) std::fill(h_ple_ + (size_t) R * (size_t) g.n_embd, h_ple_ + (size_t) Rb * (size_t) g.n_embd, 0.0f);
    const bool dm_win = batch_tail(R);   // (batch_launch's `dm`, the graph's own record test)
    if (do_ple && (ar_on() || dm_win) && lb_ == 0) {
        ple_defer_keys_.assign(ple_rows, ple_rows + (size_t) R * PLE_N_HEADS);
        ple_defer_n_ = (size_t) R;
    } else if (do_ple && !gather_window_ple(ple_rows, (size_t) R, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    if (dm_ != nullptr && dm_->h_cw != nullptr) std::memset(dm_->h_cw, 0, (size_t) kVerifyDmMaxRows * basalt::kernels::kDmWordStride * 4);   // (a padded window's rows too)
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    last_cap_ = Rb;
    in_place_run_ = -1;
    last_nseg_ = S;
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

// the staged window's PLE rows into h_ple_: one gather, then each row's own slot's packs over it
bool Verifier::gather_window_ple(const uint32_t* rows, size_t n, std::string& err, bool spin) {
    if (!ss_->ple.table->gather_batch(rows, n, h_ple_, err, spin)) return false;
    stamp_ple();
    for (size_t t = 0; ple_any_packs_ && t < n; ++t)
        if (ple_row_packs_[t] != nullptr)
            ple_row_packs_[t]->apply(*ss_->ple.table, rows + t * basalt::kernels::PLE_N_HEADS, basalt::kernels::PLE_N_HEADS,
                                      h_ple_ + t * (size_t) g_->n_embd);
    return true;
}

bool Verifier::run_slot_segs_one(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                                 PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    loop_commit_pending_ = false;   // (a looped window not committed is abandoned)
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    if (tp_peer_ != nullptr) {
        {
            const OnDevice on1(tp_peer_->device_);
            if (!tp_peer_->stage_batch(rows, lens, S, tokens, pos, err)) return false;
        }
        order_after_commit();
        if (wait_ev_ != nullptr) {
            cudaEvent_t wv = wait_ev_;
            wait_ev_ = nullptr;
            if (cudaStreamWaitEvent(cs_, wv, 0) != cudaSuccess) {
                err = std::string("verify: batch wait event: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        set_head_keep(batch_head_keep(R));
        if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        const Clock::time_point run0 = Clock::now();
        {
            const OnDevice on1(tp_peer_->device_);
            tp_peer_->order_after_commit();
            if (tp_peer_->h_plan_err_ != nullptr) *(volatile uint32_t*) tp_peer_->h_plan_err_ = 0;
            const cudaError_t le1 = cudaGraphLaunch(tp_peer_->exec_bm_[tp_peer_->bkey(tp_peer_->last_cap_)], tp_peer_->cs_);
            if (le1 != cudaSuccess) {
                err = std::string("verify: batch launch (tp2 rank 1): ") + cudaGetErrorString(le1);
                return false;
            }
            (void) cudaStreamQuery(tp_peer_->cs_);
        }
        const cudaError_t le0 = cudaGraphLaunch(exec_bm_[bkey(last_cap_)], cs_);
        if (le0 != cudaSuccess) {
            tp_peer_->release_gpu_waits(5000);
            err = std::string("verify: batch launch (tp2 rank 0): ") + cudaGetErrorString(le0);
            return false;
        }
        (void) cudaStreamQuery(cs_);
        if (ple_defer_n_ > 0) {
            const size_t n = ple_defer_n_;
            ple_defer_n_ = 0;
            if (!gather_window_ple(ple_defer_keys_.data(), n, err)) {
                ar_handoff();
                tp_peer_->ar_handoff();
                (void) cudaStreamSynchronize(cs_);
                { const OnDevice on1(tp_peer_->device_); (void) cudaStreamSynchronize(tp_peer_->cs_); }
                return false;
            }
            std::memcpy(tp_peer_->h_ple_, h_ple_, (size_t) last_cap_ * (size_t) g.n_embd * sizeof(float));
        }
        ar_handoff();
        tp_peer_->ar_handoff();
        if (!sample_rows(R, err, false)) return false;
        if (taps_hook_) {
            const std::function<void()> f = std::move(taps_hook_);
            taps_hook_ = nullptr;
            f();
        }
        progress_at("verify batch (tp2): waiting for GPUs to finish the window", R);
        const cudaError_t se0 = cudaStreamSynchronize(cs_);
        cudaError_t se1 = cudaSuccess;
        {
            const OnDevice on1(tp_peer_->device_);
            se1 = cudaStreamSynchronize(tp_peer_->cs_);
        }
        ms_stage_run += ms_since(run0);
        if (!window_intact(err)) return false;
        if (basalt::kernels::tp_sync_timed_out(*tp_sync_) || basalt::kernels::tp_sync_timed_out(*tp_peer_->tp_sync_)) {
            err = "tensor mode: an all-reduce between the cards timed out in this window; the link resets before the next one";
            return false;
        }
        if (se0 != cudaSuccess) { err = std::string("verify batch (tp2 rank 0): ") + cudaGetErrorString(se0); return false; }
        if (se1 != cudaSuccess) { err = std::string("verify batch (tp2 rank 1): ") + cudaGetErrorString(se1); return false; }
        if (!basalt::core::cuda_drain_error("the batch window's end")) {
            err = "verify batch (tp2): an error latched at the window's end";
            return false;
        }
        if (!ar_plan_intact(err)) return false;
        if (prof_on_) collect_profile();
        ++windows;
        ++tp_peer_->windows;
        for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        progress_at("decode");
        progress_beat();
        return true;
    }
    if (!batch_launch(exec_bm_[bkey(last_cap_)], lb_, le_, pool, user, err)) return false;
    if (le_ >= g.n_layers) {   // (the rows were sampled behind the window's graph, in batch_launch)
        for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        progress_at("decode");
        progress_beat();
    }
    return true;
}

// The launch of a staged window's graph and the host's service of the rings of layers [l0, l1) of this stage (a plain window: all of
// them), with the device-planned tail's begin / end around it, then the wait and the window's checks.  The window graph is `ex`.
bool Verifier::batch_launch(cudaGraphExec_t ex, int64_t l0, int64_t l1, PoolMultiFn pool, void* user, std::string& err,
                            const LoopPiece* pc) {
    using namespace basalt::kernels;
    const int R = last_t_;   // the window's rows
    const bool dm = tail_on() && batch_dm_ && R <= dm_rows_;
    LoopBd bd;   // (a looped piece's boundary clocks: only read when pc != nullptr)
    Clock::time_point bt = pc != nullptr ? Clock::now() : Clock::time_point{};
    const auto lap = [&](double& into) { if (pc != nullptr) { const Clock::time_point n = Clock::now(); into += std::chrono::duration<double, std::milli>(n - bt).count(); bt = n; } };
    const int kept = pc != nullptr ? 0 : kept_win_;   // (the layers left out ring nothing)
    const int64_t rings = l1 - l0 - g_->left_out_before(l1, kept);
    // (a piece's rings are its own, numbered from pc->ring0, and the peer's persistent window serves exactly those)
    if (dm && !dm_begin(err, nullptr, rings)) return false;
    lap(bd.begin);
    order_after_commit();
    if (wait_ev_ != nullptr) {
        cudaEvent_t wv = wait_ev_;
        wait_ev_ = nullptr;
        if (cudaStreamWaitEvent(cs_, wv, 0) != cudaSuccess) {
            if (dm) { release_gpu_waits(5000); (void) peer_released(); }
            err = std::string("verify: batch wait event: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    set_head_keep(batch_head_keep(R));
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    const Clock::time_point run0 = Clock::now();
    const cudaError_t le = cudaGraphLaunch(ex, cs_);
    if (le != cudaSuccess) {
        if (dm) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: batch launch: ") + cudaGetErrorString(le);
        return false;
    }
    lap(bd.launch);
    // the fold's ticket is published at the launch; any failure from here leaves its slots indeterminate
    struct FoldEnd {
        Verifier* v;
        bool ok = false;
        ~FoldEnd() { if (v != nullptr) v->fold_window_end(ok); }
    } fold_end{fold_ != nullptr ? this : nullptr};
    if (fold_ != nullptr) fold_launched(last_seg_slot_, last_nseg_);
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    // the zero-doorbell graph rings no layer; a piece serves its own layers' rings (ordinals ring0 + l - l0, a plain window's l - lb_)
    const int64_t ring0 = pc != nullptr ? pc->ring0 : l0 - lb_, k0 = ring0, steps = ar_on() ? 0 : ring0 + rings;
    // the GPU runs the window's head while the rows are gathered; the graph waits for the hand-off: of a device-planned window,
    // layer 0's, whose experts the pool computes meanwhile
    struct PleJoin {
        Verifier* v = nullptr;
        ~PleJoin() { std::string e; if (v != nullptr) (void) v->ple_async_join(e); }
    } ple_join;
    if (ple_defer_n_ > 0 && dm && steps > k0) {
        const size_t n = ple_defer_n_;
        ple_defer_n_ = 0;
        ple_join.v = this;
        ple_async_start([this, n](std::string& e) { return gather_window_ple(ple_defer_keys_.data(), n, e, /*spin=*/false); }, false);
    } else if (ple_defer_n_ > 0) {
        const size_t n = ple_defer_n_;
        ple_defer_n_ = 0;
        if (!gather_window_ple(ple_defer_keys_.data(), n, err)) {
            if (dm) {   // the device-planned window waits on its rings: release them; it is discarded with the error
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ar_handoff();   // the window runs on stale rows and is discarded with the error
            (void) cudaStreamSynchronize(cs_);
            return false;
        }
    }
    if (ar_on()) ar_handoff();
    for (int64_t k = k0, l = l0; k < steps; ++k, l = g_->layer_after(l, kept)) {
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000)) +
                      peer_released();
                return false;
            }
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        progress_at("verify batch: the CPU experts of layer", l);
        const basalt::kernels::DmRing* const ring_dm = dm ? &dm_->h_ring[k] : nullptr;
        if (dm) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& Rg = dm_->h_ring[k];
            sink_.ext_kind = Rg.kind;
            sink_.ext_w = dm_->h_pw != nullptr ? dm_->h_pw + (size_t) k * kDmCap : nullptr;
            sink_.ext_wish = prior_win_ ? dm_->h_wish + (size_t) k * kDmCap : nullptr;
            sink_.prior_rows = prior_rows_h_;
            sink_.q2_rows = q2_rows_.data();
            sink_.ext_words = dm_->h_cw;
            sink_.ext_ring = want;
            if (pool != nullptr) pool(user, dm_->h_x + (size_t) k * dm_->x_stride, Rg.ids, R, layer_k(l), h_ymiss_, l);
            sink_.ext_kind = nullptr;
            sink_.ext_w = nullptr;
            sink_.ext_wish = nullptr;
            sink_.ext_words = nullptr;
        } else if (pool != nullptr) pool(user, h_x_, h_ids_, R, layer_k(l), h_ymiss_, l);
        note_pool_k(l);
        stamp_host(l, b, ring_dm != nullptr ? ring_dm->n_cpu : 1);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (k == k0 && ple_join.v != nullptr) {
            ple_join.v = nullptr;
            if (!ple_async_join(err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
        }
        *flag = want;
        if (dm && k + 1 < steps) warm_next_layer(k, g_->layer_after(l, kept), R);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        if (ov_.on && pc != nullptr)   // --exp loop_overlap=1 (host stats only; nothing here when off)
            ov_step(*pc, l, ring_dm != nullptr ? ring_dm->ids : h_ids_, ring_dm != nullptr ? ring_dm->n_tok : R, (int) layer_k(l),
                    ring_dm != nullptr ? ring_dm->n_cpu : 0, std::chrono::duration<double, std::milli>(b - a).count(), ms_since(b));
    }
    if (dm && dm_->warm != nullptr) warm_pool_->idle_stop();
    // the sampling is queued behind the window's graph before the host waits for it: the picks' launches overlap the graph's
    // tail instead of following its wait (the stream orders them; a window that fails is discarded whole, its picks with it)
    const bool tail_sample = l1 >= g_->n_layers;   // (a looped piece that ends before the head leaves its rows to the pieces after it)
    if (tail_sample && !sample_rows(R, err, false)) return false;
    progress_at("verify batch: waiting for the GPU to finish the window", R);
    if (pc != nullptr) bt = Clock::now();   // (the clock for the wait after the last ring starts here)
    const cudaError_t se = cudaStreamSynchronize(cs_);
    lap(bd.sync);
    ms_stage_run += ms_since(run0);
    const bool dm_ok = !dm || dm_end(err);
    lap(bd.end);
    if (pc != nullptr) {
        if ((int) loop_bd_.size() <= pc->idx) loop_bd_.resize((size_t) pc->idx + 1);
        LoopBd& t = loop_bd_[(size_t) pc->idx];
        t.begin += bd.begin; t.launch += bd.launch; t.sync += bd.sync; t.end += bd.end;
    }
    if (!window_intact(err) || !dm_ok) return false;
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (!basalt::core::cuda_drain_error("the batch window's end")) {
        err = "verify batch: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    if (fold_ != nullptr && !fold_window_check(err)) return false;   // check mode: a difference fails the window
    fold_end.ok = true;
    if (prof_on_) collect_profile(pc);
    ++windows;
    return true;
}

bool Verifier::run_slot_segs(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    if (!run_slot_segs_one(rows, lens, S, tokens, pos, pool, user, out, err)) return false;
    return le_ >= g_->n_layers || next_ == nullptr || next_->run_slot_segs(rows, lens, S, tokens, pos, pool, next_user_, out, err);
}

bool Verifier::commit_slots(const int* n_keep, std::string& err, const FoldKeep* keep) {
    return commit_slots_begin(n_keep, err, keep) && commit_slots_end(err);
}

bool Verifier::commit_slots_begin(const int* n_keep, std::string& err, const FoldKeep* keep) {
    if (!commit_flush(err)) return false;
    if (loop_commit_pending_) return loop_commit(n_keep, err);   // a looped window: every piece, in order (loop_window.cpp)
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    if (fold_ != nullptr && !fold_keep(n_keep, keep, err)) return false;   // the window's ticket, before any table write
    commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    if (n_keep != nullptr) {
        for (int sg = 0; sg < last_nseg_; ++sg)
            if (n_keep[sg] < 1 || n_keep[sg] > last_seg_len_[sg]) { err = "verify: commit count out of range"; return false; }
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            const int k = n_keep[sg], n = last_seg_len_[sg];
            for (int j = 0; j < n; ++j) h_segb_[r0 + j].n_keep = k;
            h_segf_[sg].n_keep = k;
            int32_t* c = h_commitb_ + (size_t) last_seg_slot_[sg] * CB;
            c[0] = k;
            c[1] = k - 1;
            for (int j = k; j < n; ++j) c[2 + j] = -1;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    order_after_commit();
    // the tables, indexer and PLE commits go out on the window's stream, so the drafts behind them wait only for these;
    // the GDN commit follows on the commit stream and runs beside the drafts (commit_slots_end joins it)
    const cudaError_t le = cudaGraphLaunch(commit_bm_[last_cap_], cs_);
    if (fold_ != nullptr) fold_commit_launched(n_keep, le == cudaSuccess);
    if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess || cudaStreamWaitEvent(cm_, ev_commit_go_, 0) != cudaSuccess) {
        err = std::string("verify: batch GDN commit fork: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const cudaError_t ge = cudaGraphLaunch(commit_gm_[last_cap_], cm_);
    if (ge != cudaSuccess) { err = std::string("verify: batch GDN commit launch: ") + cudaGetErrorString(ge); return false; }
    if (cudaEventRecord(commit_done_, cm_) != cudaSuccess) { err = "verify: batch GDN commit event failed"; return false; }
    commit_pending_ = true;
    // (the PLE history the commit leaves is known from the tokens: it advances now, the graph runs beside the caller)
    if (ple_stage())
        for (int sg = 0, r0 = 0; sg < last_nseg_; r0 += last_seg_len_[sg], ++sg) {
            SessionState& sx = *slots_[(size_t) last_seg_slot_[sg]];
            const int k = n_keep != nullptr ? n_keep[sg] : last_seg_len_[sg];
            for (int j = 0; j < k; ++j) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[r0 + j];
            }
        }
    commit_next_keep_.assign(n_keep != nullptr ? n_keep : nullptr, n_keep != nullptr ? n_keep + last_nseg_ : nullptr);
    // tensor mode: rank 1's verifier commits the same rows (its own KV and states) beside rank 0's
    if (tp_peer_ != nullptr && !tp_peer_->commit_slots_begin(n_keep, err)) return false;
    return true;
}

bool Verifier::commit_slots_end(std::string& err) {
    if (loop_commit_done_) { loop_commit_done_ = false; return loop_commit_end(err); }   // the looped window's pieces were launched by begin
    {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        if (cudaStreamWaitEvent(cs_, commit_done_, 0) != cudaSuccess) { err = "verify: batch commit join failed"; return false; }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (fold_ != nullptr) fold_commit_end(se == cudaSuccess);
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    }
    if (tp_peer_ != nullptr && !tp_peer_->commit_slots_end(err)) return false;
    ms_commit += ms_since(commit_t0_);
    return next_ == nullptr || next_->commit_slots(commit_next_keep_.empty() ? nullptr : commit_next_keep_.data(), err);
}

int Verifier::batch_head_keep(int S) const {
    using namespace basalt::kernels;
    const bool tp = tp_peer_ != nullptr;
    // (off TP=2, a window of more than kGlueMaxT rows records the exact head)
    if (S <= 0 || le_ < g_->n_layers || last_cap_ > (tp ? kQwenHeadKeepMaxT : kGlueMaxT)) return 0;
    if (!tp && head_adapted()) return 0;
    bool all_greedy = true;
    bool any_greedy = false;
    int max_k = 1;
    for (int t = 0; t < S; ++t) {
        const SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        if (sp.logit_bias != nullptr) return 0;
        if (sp.n_drawn > 0) return 0;
        // a biased continuation may lie outside the list, and a head adapter moves logits the screen did not bound
        if (!tp && (sp.loop_bias_id >= 0 || (lora_head_on_ && lora_rows_h_ != nullptr && (lora_rows_h_[t] & lora_head_mask()) != 0)))
            return 0;
        if (bh_d_ != nullptr && sp.penalty_last_n > 0 &&
            (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f))
            return 0;
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        if (greedy) {
            any_greedy = true;
        } else {
            all_greedy = false;
            const int k = sampler_list_len(sp.top_k, (int) n_vocab_);
            if (k > TpSync::kHeadMaxK) return 0;
            if (k > max_k) max_k = k;
        }
    }
    if (all_greedy) return 1;
    if (tp && any_greedy) return 0;   // mixed greedy + sampled: tp_head_finish only writes m_out for keep == 1 or keep == 0
    return max_k;
}

bool Verifier::sample_rows(int S, std::string& err, bool sync) {
    // one launch for the sampled rows: each row its own slot's params and position, as its one-row call had
    std::vector<basalt::kernels::SamplerParams> rows((size_t) S);
    bool pen_any = false, exact = false;
    for (int t = 0; t < S; ++t) {
        basalt::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        exact = exact || needs_exact_head(sp, (int) n_vocab_, !sp.greedy && sp.temperature > 0.0f);

        bind_batch_drawn_row(sp, t, h_segb_[t].j, h_segb_[t].n, tok_);

        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (!pen) sp.penalty_last_n = 0;
        pen_any = pen_any || pen;
        rows[(size_t) t] = sp;
    }
    if (exact && !exact_head_rows(S, err)) return false;
    bool any = false;
    const bool batched = basalt::kernels::sample_rows_supported(rows.data(), S, (int) n_vocab_, cs_);
    if (batched) {
        basalt::kernels::sample_rows_sorted(head_logits_, S, (int) n_vocab_, pen_any ? bh_d_ : nullptr,
                                            pen_any ? bh_len_ : 0, rows.data(), m_out_, cs_);
        any = true;
    }
    for (int t = 0; t < S; ++t) {
        const basalt::kernels::SamplerParams& sp = rows[(size_t) t];
        const bool pen = sp.penalty_last_n > 0;
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        if (greedy && !pen && sp.logit_bias == nullptr && sp.loop_bias_id < 0) continue;   // the recorded greedy pick stands
        if (batched && !greedy) continue;
        basalt::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_,
                                       pen ? bh_d_ + (size_t) t * (size_t) bh_len_ : nullptr, pen ? bh_len_ : 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && sync && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

}  // namespace basalt::core
