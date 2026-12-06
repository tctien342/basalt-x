#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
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
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>

namespace basalt::core {
using namespace verify_detail;

namespace {
/// What one row count's window and commit graphs take on the device (the largest seen: 20 MiB and a few more)
constexpr uint64_t kBatchGraphBytes = 28ull << 20;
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
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup ||
            (lens != nullptr && (lens[s] < 1 || lens[s] > kVerifySegMaxT))) {
            err = "verify: a batch segment's slot is invalid or duplicated, or its length is out of range";
            return false;
        }
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (basalt::kernels::wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int s = 0; s < S; ++s)
        if (pos0[s] < 0 || pos0[s] + (lens != nullptr ? lens[s] : 1) > slots_[(size_t) slots[s]]->max_cells) {
            err = "verify: slot " + std::to_string(slots[s]) + " runs past its context";
            return false;
        }
    refresh_ar();
    uint32_t win_lora = 0;   // the rows' adapters that change this stage's layers: the graphs of their classes
    const int* const fs = flag_slots != nullptr ? flag_slots : slots;   // (a looped piece's rows carry the real slots' flags)
    for (int s = 0; s < S; ++s) win_lora |= slots_[(size_t) fs[s]]->lora & lora_layers_;
    lora_win_ = lora_classes(win_lora);
    // a row count's graphs are captured by its first window, with room made for them first (they are never warmed)
    if (pc == nullptr) {
        if (graph_room && (exec_bm_[bkey(R)] == nullptr || commit_bm_[R] == nullptr) && !graph_room(kBatchGraphBytes, err)) {
            // the cache cannot give more: a row count that has not run lately gives up its graphs instead
            if (!evict_batch_graph(R)) return false;
            err.clear();
        }
    } else {   // a looped piece: its share of a stage's window, and its commit
        const uint64_t room = std::max<uint64_t>(6ull << 20, kBatchGraphBytes * (uint64_t) (pc->b - pc->a) / (uint64_t) std::max<int64_t>(le_ - lb_, 1));
        const uint64_t lk = lkey_of(bkey(R), pc->idx);
        if (graph_room && (exec_lp_[lk] == nullptr || commit_lp_[lkey_of((uint64_t) R, pc->idx)] == nullptr) && !graph_room(room, err)) {
            if (!evict_batch_graph(R)) return false;
            err.clear();
        }
    }
    if (!capture_batch(R, err, pc) || !capture_commit_batch(R, err, pc)) return false;
    bm_used_[R] = ++bm_tick_;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const bool do_ple = ss_->ple.ready() && ple_stage() && (pc == nullptr || (pc->a <= 1 && 1 < pc->b));
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        const SessionState& sf = *slots_[(size_t) fs[sg]];   // the flags' session: the real slot's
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
            if (lora_rows_h_) lora_rows_h_[t] = sf.lora;
            if (wide_rows_h_) wide_rows_h_[t] = sf.wide;
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            const int32_t rope_pos = (int32_t) pos + ((size_t) fs[sg] < slot_rope_off_.size() ? slot_rope_off_[(size_t) fs[sg]] : 0);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
            h_qseg_[t] = QsaSeg{slots[sg], r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_floats * sizeof(float));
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
    for (int sg = S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    ple_defer_n_ = 0;
    if (do_ple && ar_on() && lb_ == 0) {   // gathered once the graph is launched (run_slot_segs)
        ple_defer_keys_.assign(ple_rows, ple_rows + (size_t) R * PLE_N_HEADS);
        ple_defer_n_ = (size_t) R;
    } else if (do_ple && !ss_->ple.table->gather_batch(ple_rows, (size_t) R, h_ple_, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    in_place_run_ = -1;
    last_nseg_ = S;
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

// The staged share's RAM addresses (a mapped, 16-byte aligned copy or 0), read again when the source's places moved
// since: between windows, on the window's stream ahead of it.  The last window synchronized its stream, so the host
// copy is free to rewrite.
bool Verifier::dm_stage_places(std::string& err) {
    DecMoe* d = dm_;
    if (d == nullptr || d->stage_src == nullptr) return true;
    const uint64_t gen = warm_src_->places_generation();
    if (gen == d->stage_gen) return true;
    const ModelGeometry& g = *g_;
    const int64_t LE = g.n_layers * g.n_expert;
    bool changed = false;
    for (int64_t i = 0; i < LE; ++i) {
        const unsigned long long p = (unsigned long long) warm_src_->device_alias(i / g.n_expert, i % g.n_expert);
        const unsigned long long v = (p & 15ull) == 0 ? p : 0ull;
        changed = changed || d->stage_host[i] != v;
        d->stage_host[i] = v;
    }
    d->stage_gen = gen;
    if (changed && cudaMemcpyAsync(d->stage_src, d->stage_host, (size_t) LE * 8, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = std::string("verify: the staged share's addresses: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Verifier::run_slot_segs(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    loop_commit_pending_ = false;   // (a looped window not committed is abandoned)
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    if (le_ < g.n_layers && batch_chain_ok()) {
        // the next stage's window goes out while this stage's graph runs: staged, ordered behind this graph by hand_ev_ and
        // launched, so the next card starts when this one ends instead of after the host's wait, staging and launch
        Verifier& nx = *next_;
        if (!batch_launch_go(exec_bm_[bkey(R)], lb_, le_, pool, user, err)) return false;
        std::string nerr;
        bool launched = false, ok = cudaEventRecord(hand_ev_, cs_) == cudaSuccess;
        {
            const OnDevice on_next(nx.device_);
            nx.loop_commit_pending_ = false;
            nx.gs_split_ = false;
            ok = ok && nx.stage_batch(rows, lens, S, tokens, pos, nerr) && cudaStreamWaitEvent(nx.cs_, hand_ev_, 0) == cudaSuccess;
            launched = ok;
            ok = ok && nx.batch_launch_go(nx.exec_bm_[nx.bkey(nx.last_t_)], nx.lb_, nx.le_, pool, next_user_, nerr);
        }
        const bool mine = batch_launch_wait(err);
        if (launched) {   // (a next stage that failed after its launch is waited for before the window is discarded)
            const OnDevice on_next(nx.device_);
            if (!ok) (void) cudaStreamSynchronize(nx.cs_);
            else ok = nx.batch_launch_wait(nerr);
        }
        if (!mine) return false;
        if (!ok) {
            err = nerr.empty() ? std::string("verify: the next stage's chained window failed") : nerr;
            return false;
        }
        for (int t = 0; t < nx.last_t_; ++t) out[t] = ((volatile int32_t*) nx.h_out_)[t];
        progress_at("decode");
        progress_beat();
        return true;
    }
    if (!batch_launch(exec_bm_[bkey(R)], lb_, le_, pool, user, err)) return false;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_segs(rows, lens, S, tokens, pos, pool, next_user_, out, err);
    // (the rows were sampled behind the window's graph, in batch_launch)
    for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    progress_at("decode");
    progress_beat();
    return true;
}

// The launch of a staged window's graph and the host's service of the rings of layers [l0, l1) of this stage (a plain window: all of
// them), with the device-planned tail's begin / end around it, then the wait and the window's checks.  The window graph is `ex`.
bool Verifier::batch_launch(cudaGraphExec_t ex, int64_t l0, int64_t l1, PoolMultiFn pool, void* user, std::string& err) {
    return batch_launch_go(ex, l0, l1, pool, user, err) && batch_launch_wait(err);
}

bool Verifier::batch_chain_ok() {
    const Verifier* nx = next_;
    const auto no_peer = [](const Verifier& v) {
        return !v.gs_live_ && (v.dm_ == nullptr || (v.dm_->pdev < 0 && v.dm_->xp.empty()));
    };
    if (nx == nullptr || nx->next_ != nullptr || nx->le_ < g_->n_layers || nx->device_ == device_ || !ar_on() || !nx->ar_on() ||
        !no_peer(*this) || !no_peer(*nx))
        return false;
    if (hand_ev_ == nullptr && cudaEventCreateWithFlags(&hand_ev_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        hand_ev_ = nullptr;
    }
    return hand_ev_ != nullptr;
}

bool Verifier::batch_launch_go(cudaGraphExec_t ex, int64_t l0, int64_t l1, PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    const int R = last_t_;   // the window's rows
    const bool dm = dm_ != nullptr && batch_dm_ && R <= dm_rows_;
    bl_dm_ = dm;
    if (dm && !dm_begin(err, nullptr)) return false;
    if (dm && !dm_stage_places(err)) {
        release_gpu_waits(5000);
        (void) peer_released();
        return false;
    }
    order_after_commit();
    set_head_keep(0);   // the slots sample with their own parameters: every row exact
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    const cudaError_t le = cudaGraphLaunch(ex, cs_);
    if (le != cudaSuccess) {
        if (dm) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: batch launch: ") + cudaGetErrorString(le);
        return false;
    }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t k0 = l0 - lb_, steps = ar_on() ? 0 : l1 - lb_;   // the zero-doorbell graph rings no layer; a piece serves its own layers' rings
    if (ple_defer_n_ > 0) {   // the GPU runs the window's head while the rows are gathered; the graph waits for the hand-off
        const size_t n = ple_defer_n_;
        ple_defer_n_ = 0;
        if (!ss_->ple.table->gather_batch(ple_defer_keys_.data(), n, h_ple_, err)) {
            ar_handoff();   // the window runs on stale rows and is discarded with the error
            (void) cudaStreamSynchronize(cs_);
            return false;
        }
    }
    if (ar_on()) ar_handoff();
    for (int64_t k = k0; k < steps; ++k) {
        const int64_t l = lb_ + k;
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
        if (dm) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& Rg = dm_->h_ring[k];
            sink_.ext_kind = Rg.kind;
            if (pool != nullptr) pool(user, dm_->h_x + (size_t) k * dm_->x_stride, Rg.ids, R, ss_->k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr) pool(user, h_x_, h_ids_, R, ss_->k, h_ymiss_, l);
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
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // the sampling is queued behind the window's graph before the host waits for it: the picks' launches overlap the graph's
    // tail instead of following its wait (the stream orders them; a window that fails is discarded whole, its picks with it)
    const bool tail_sample = l1 >= g_->n_layers;   // (a looped piece that ends before the head leaves its rows to the pieces after it)
    if (tail_sample && !sample_rows(R, err, false)) return false;
    return true;
}

bool Verifier::batch_launch_wait(std::string& err) {
    const bool dm = bl_dm_;
    bl_dm_ = false;
    progress_at("verify batch: waiting for the GPU to finish the window", last_t_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    const bool dm_ok = !dm || dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (!ar_plan_intact(err)) return false;
    if (prof_on_) collect_profile();
    ++windows;
    return true;
}

bool Verifier::commit_slots(const int* n_keep, std::string& err) {
    return commit_slots_begin(n_keep, err) && commit_slots_end(err);
}

bool Verifier::commit_slots_begin(const int* n_keep, std::string& err) {
    if (!commit_flush(err)) return false;
    if (loop_commit_pending_) return loop_commit(n_keep, err);   // a looped window: every piece, in order (loop_window.cpp)
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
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
    const cudaError_t le = cudaGraphLaunch(commit_bm_[last_t_], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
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
    // the next stage's commit goes out now as well: it runs on its own card beside what follows on this one (the drafts),
    // and commit_slots_end waits for both
    return next_ == nullptr || next_->commit_slots_begin(n_keep, err);
}

bool Verifier::commit_slots_end(std::string& err) {
    if (loop_commit_done_) { loop_commit_done_ = false; return true; }   // the looped window's pieces were all committed by begin
    const OnDevice on_device(device_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    ms_commit += ms_since(commit_t0_);
    return next_ == nullptr || next_->commit_slots_end(err);
}

bool Verifier::sample_rows(int S, std::string& err, bool sync) {
    bool any = false, wide = false;
    for (int t = 0; t < S; ++t) {
        const basalt::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        wide = wide || (!sp.greedy && sp.temperature > 0.0f &&
                        basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab_) > basalt::kernels::kSamplerNarrowMax);
    }
    if (wide && !exact_head_rows(S, err)) return false;
    // one launch for the sampled rows: each row its own slot's params and position, as its one-row call had
    std::vector<basalt::kernels::SamplerParams> rows((size_t) S);
    bool pen_any = false;
    for (int t = 0; t < S; ++t) {
        basalt::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (!pen) sp.penalty_last_n = 0;
        pen_any = pen_any || pen;
        rows[(size_t) t] = sp;
    }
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
        if (greedy && !pen && sp.loop_bias_id < 0) continue;   // the recorded greedy pick stands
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
