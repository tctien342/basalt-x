#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/atomic_lora.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/atomic_lora.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/dec_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <string>
#include <immintrin.h>

namespace basalt::core {
using namespace verify_detail;

bool Verifier::stage_batch(const int* slots, const int* lens, int S, int hbase, const int32_t* tokens,
                           const int64_t* pos0, std::string& err) {
    using namespace basalt::kernels;
    int R = 0;
    for (int s = 0; s < S && s < 9; ++s) R += lens != nullptr ? lens[s] : 1;
    if (S < 1 || S > max_t_ || R < S || R > max_t_ || hbase < 0 || (hbase > 0 && hbase + R > (int) slots_.size())) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int s = 0; s < S; ++s) {
        bool dup = false;
        for (int u = 0; u < s; ++u) dup = dup || slots[u] == slots[s];
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup || (lens != nullptr && lens[s] < 1)) {
            err = "verify: a batch segment's slot is out of range or twice, or its length is empty";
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
    swift_batch_window_ = false;
    if (swift_lora_)
        for (int s = 0; s < S; ++s)
            swift_batch_window_ |= slot_swift_scale_[(size_t) slots[s]] != 0.0f;
    if (!capture_batch(R, hbase, err) || !capture_commit_batch(R, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const bool do_ple = ss_->ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + 8; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    const int64_t nQ = g.n_qsa_layers();
    const int64_t TS = (s.idx_block - 1) * g.idx_key_dim;
    const int64_t interval = std::max<int64_t>(g.qsa_interval, 1);
    for (int64_t qi = lb_ / interval; qi < le_ / interval; ++qi)
        for (int sg = 0; sg < S; ++sg) {
            const QsaState& st = slots_[(size_t) slots[sg]]->qsa_states[qi];
            QsaSegSlot& e = h_qslots_[(size_t) qi * max_t_ + sg];
            e.k_pool = st.k_pool; e.v_pool = st.v_pool; e.k_q = st.k_q; e.v_q = st.v_q;
            e.k_scale = st.k_scale; e.v_scale = st.v_scale; e.page_table = st.page_table; e.host = st.host;
            e.map = st.kv_mode == 1 ? st.map : decltype(e.map){};
            e.tail = st.idx_tail; e.dead = st.idx_dead; e.pooled = st.idx_pooled;
            e.tail_snap = tail_snap_b_ + ((size_t) sg * nQ + qi) * TS;
            e.block_pos = st.idx_block_pos; e.max_cells = (int32_t) st.max_cells;
        }
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        h_ple_slots_[sg] = sx.ple_hist;
        int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
        h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{sg, r0, n, 0};
        int32_t* c = h_commitb_ + (size_t) sg * CB;   // the commit's rows, all kept until commit_slots says less
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < n ? (int32_t) (pos0[sg] + j) : -1;
        for (int j = 0; j < n; ++j) {
            const int t = r0 + j;
            const int64_t pos = pos0[sg] + j;
            h_tok_[t] = tokens[t];
            h_adapter_scale_[t] = slot_adapter_scale_[(size_t) slots[sg]];
            if (h_swift_scale_) h_swift_scale_[t] = slot_swift_scale_[(size_t) slots[sg]];
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
            h_qseg_[t] = QsaSeg{sg, r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_floats * sizeof(float));
            e.row0 = r0; e.j = j; e.n = n; e.n_keep = n; e.segment = sg; e.pos = (int32_t) pos;
            last_rows_[t] = slots[sg];
            last_tokens_[t] = tokens[t];
            last_pos_b_[t] = pos;
        }
        last_seg_slot_[sg] = slots[sg];
        last_seg_len_[sg] = n;
        r0 += n;
    }
    if (do_ple && !ss_->ple.table->gather_batch(ple_rows, (size_t) R, h_ple_, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    last_rope_context_ = basalt::kernels::rope_context_index();
    last_nseg_ = S;
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    return run_slot_segs(rows, nullptr, S, tokens, pos, pool, user, out, err);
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
    if (d->cold_peer_src != nullptr) {
        std::fill(d->cold_aliases.begin(), d->cold_aliases.end(), 0);
        {
            const OnDevice peer_device(d->pdev);
            for (int64_t i = 0; i < LE; ++i) {
                const auto l = i / g.n_expert, e = i % g.n_expert;
                if (!d->stage_host[i] || !warm_src_->pinned(l, e)) continue;
                const auto* host = warm_src_->resident_blob(l, e);
                void* alias = nullptr;
                if (host && cudaHostGetDevicePointer(&alias, const_cast<uint8_t*>(host), 0) == cudaSuccess &&
                    !(reinterpret_cast<uintptr_t>(alias) & 15u))
                    d->cold_aliases[i] = reinterpret_cast<uintptr_t>(alias);
                else (void) cudaGetLastError();
            }
            if (cudaMemcpy(d->cold_peer_src, d->cold_aliases.data(), LE * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "verify: peer stage aliases";
                return false;
            }
        }
        if (cudaMemcpy(d->cold_peer_lookup, d->cold_aliases.data(), LE * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: peer stage eligibility lookup";
            return false;
        }
    }
    if (changed && cudaMemcpyAsync(d->stage_src, d->stage_host, (size_t) LE * 8, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = std::string("verify: the staged share's addresses: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    d->stage_gen = gen;
    return true;
}

int Verifier::batch_cold_mode() const { return batch_pcie_tunable() && batch_dm_ && !ar_on() ? dm_->cold_mode : 0; }

bool Verifier::cold_probe() const {
    return dm_ && dm_->cold_shape && dm_->cold_shape->trial.exploring;
}

void Verifier::pause_cold_policy() {
    if (cold_probe()) dm_->cold_shape->trial.cancel();
    if (dm_) dm_->cold_shape = nullptr;
}

bool Verifier::prepare_cold_policy(uint64_t shape, bool row_trial, double hard_cap) {
    if (!batch_cold_mode() || shape <= 0) { pause_cold_policy(); return false; }
    auto& d = *dm_;
    auto& states = d.cold_shapes;
    auto it = std::find_if(states.begin(), states.end(), [shape](const auto& s) { return s.key == shape; });
    if (it == states.end()) it = std::min_element(states.begin(), states.end(),
        [](const auto& a, const auto& b) { return a.used < b.used; });
    const bool cancelled = cold_probe() && (d.cold_shape != &*it || row_trial);
    if (cancelled) d.cold_shape->trial.cancel();
    d.cold_shape = &*it;
    const auto gen = warm_src_->places_generation();
    const bool generation_changed = it->key == shape && it->placement != gen;
    const bool changed = generation_changed && it->sampled;
    if (it->key != shape || generation_changed) { *it = {}; it->key = shape; it->placement = gen; }
    it->used = ++d.cold_tick;
    d.cold_freeze = row_trial;
    d.cold_cap = hard_cap;
    return changed || cancelled;
}

bool Verifier::batch_pcie_tunable() const {
    return dm_ != nullptr && dm_->stage_tune;
}

bool Verifier::prepare_batch_pcie(int rows, int pinned_q8, double bandwidth_gbps, double hard_cap, std::string& err) {
    batch_cold_ = batch_pcie_active_ = batch_pcie_timing_ = false;
    if (!batch_pcie_tunable() || rows <= 0 || hard_cap <= 0.0) return true;
    using namespace basalt::kernels;
    auto& d = *dm_;
    const bool pinned = pinned_q8 >= 0;
    batch_cold_ = pinned && batch_cold_mode() && d.cold_shape;
    batch_pcie_timing_ = (batch_cold_ || !pinned) && d.h_stage_timing != nullptr && (batch_cold_ || bandwidth_gbps > 0.0);
    if (!batch_pcie_timing_ && (!pinned || pinned_q8 == 0)) return true;
    if (batch_pcie_timing_) {
        const uint64_t placement = warm_src_->places_generation();
        if (d.stage_rows != 0 && placement != d.stage_last_placement) ++d.stage_placement_changes;
        d.stage_last_placement = placement;
        // Shape changes change the service estimates. Placement only changes the live
        // miss count and aliases, which the route and dm_stage_places refresh separately.
        if (!batch_cold_ && d.stage_rows != rows) {
            std::fill(d.stage_cost.begin(), d.stage_cost.end(), PcieLayerCost{});
            std::fill(d.stage_misses.begin(), d.stage_misses.end(), 0);
            d.stage_rows = rows;
            ++d.stage_shape_resets;
        }
        d.stage_bandwidth = bandwidth_gbps * 1000.0; // GB/s -> bytes/us
        std::fill_n(d.h_stage_timing, d.stage_cost.size() * DmPcieTimingWords, 0ull);
    }

    const auto& layout = basalt::kernels::cpu::expert_layout();
    const int max_misses = std::min(kDmCap, rows * (int) routed_k_);
    std::fill(d.stage_next.begin(), d.stage_next.end(), 0);
    for (int64_t l = lb_; l < le_; ++l) {
        auto* row = d.stage_next.data() + l * (kDmCap + 1);
        const uint64_t blob = layout.blob_bytes(l);
        const int last_misses = std::min(max_misses, d.stage_misses[l]);
        for (int m = 1; m <= max_misses; ++m) {
            if (pinned) {
                const double initial_cap = batch_cold_ ? std::min(0.18, hard_cap) : hard_cap;
                row[m] = (int) std::min<uint64_t>(cold_stage_limit(m, d.stage_cap, initial_cap),
                    m * std::clamp(pinned_q8, 0, 256) * d.stage_reference_bytes / (256 * blob));
                if (batch_cold_) {
                    const auto& s = *d.cold_shape;
                    if (d.cold_mode == 4 && row[m] >= d.cold_probe_min_groups) {
                        const bool selected = d.cold_probe_layer_mask
                            ? d.cold_probe_layer_selected(l)
                            : l == basalt::core::exp_flag("decode_cold_peer_layer", -1);
                        if (selected && !d.cold_path_hold_peer) row[m] |= DmRouteArgs::cold_peer_bit;
                    }
                    if (s.sampled && s.layer == l && s.misses == m && d.cold_mode <= 2) {
                        const auto a = s.trial.exploring ? s.trial.probe : s.trial.good;
                        const int total = a.main + a.peer;
                        if (total <= cold_stage_limit(m, d.stage_cap, hard_cap))
                            row[m] = total | (a.peer ? DmRouteArgs::cold_peer_bit : 0);
                    }
                }
            } else {
                PcieBudget reason = PcieBudget::no_timing;
                row[m] = pcie_layer_experts(d.stage_cost[l], m, d.stage_cap,
                                            (double) dec_moe_stage_stride(blob), hard_cap, m == last_misses ? &reason : nullptr);
                if (m == last_misses) ++d.stage_decisions[(size_t) reason];
            }
            row[0] |= row[m] > 0;
            if (row[m] & DmRouteArgs::cold_peer_bit) row[0] |= DmRouteArgs::cold_peer_any;
        }
        // The previous route decides whether to replay the graph with a staging branch. Its
        // per-layer policy still uses the current window's miss count as the table index.
        batch_pcie_active_ |= pinned ? row[0] != 0 : last_misses > 0 && row[last_misses] > 0;
    }
    if (!batch_pcie_active_ || d.stage_next == d.stage_table) return true;
    const OnDevice on_device(device_);
    const auto status = cudaMemcpyAsync(d.stage_k, d.stage_next.data(), d.stage_next.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs_);
    if (status != cudaSuccess) {
        err = std::string("verify: PCIe staging table upload: ") + cudaGetErrorString(status);
        return false;
    }
    d.stage_table.swap(d.stage_next);
    return true;
}

std::string Verifier::take_batch_pcie_budget_report() {
    if (!batch_pcie_tunable()) return {};
    auto& d = *dm_;
    for (size_t i = 0; i < d.cold_trace_size; ++i) {
        const auto& x = d.cold_trace[i];
        basalt::log::info("basalt PCIe cold trace", "tick=%llu shape=%016llx layer=%d misses=%d gate=%d "
            "count=%u->%u cooldown=%u gap_ms=%.3f first_poll=%d service=%d incumbent_us=%.2f "
            "swap_us=%.2f proposal_us=%.2f margin_us=10 action=%d/%d "
            "layer_us=%.2f ref_layer_us=%.2f window_us=%.2f ref_window_us=%.2f ref_gap_ms=%.3f "
            "reason=%d requested=%d realized=%d comparable=%d",
            (unsigned long long) x.tick, (unsigned long long) x.shape, x.layer, x.misses, x.decision,
            x.before, x.after, x.cooldown, x.gap_ms, x.early_ack, x.service,
            x.incumbent_us, x.swap_us, x.proposal_us, x.main, x.peer,
            x.measured_layer_us, x.ref_layer_us, x.measured_window_us, x.ref_window_us, x.ref_gap_ms,
            x.reason, x.requested, x.realized, x.comparable);
    }
    if (d.cold_trace_dropped)
        basalt::log::info("basalt PCIe cold trace", "dropped=%zu", d.cold_trace_dropped);
    d.cold_trace_size = d.cold_trace_dropped = 0;
    if (d.cold_dual_layers)
        basalt::log::info("basalt PCIe cold", "dual layers=%llu main_bytes=%llu peer_bytes=%llu route_join_us=%.1f",
            (unsigned long long) d.cold_dual_layers, (unsigned long long) d.cold_dual_main_bytes,
            (unsigned long long) d.cold_dual_peer_bytes, d.cold_dual_join_us);
    d.cold_dual_layers = d.cold_dual_main_bytes = d.cold_dual_peer_bytes = 0;
    d.cold_dual_join_us = 0;
    if (d.cold_total_main_bytes || d.cold_total_peer_bytes)
        basalt::log::info("basalt cold totals", "main_bytes=%llu peer_bytes=%llu misses=%llu",
            (unsigned long long) d.cold_total_main_bytes, (unsigned long long) d.cold_total_peer_bytes,
            (unsigned long long) d.cold_total_misses);
    d.cold_total_main_bytes = d.cold_total_peer_bytes = d.cold_total_misses = 0;
    for (const auto& x : d.cold_layer_samples)
        basalt::log::info("basalt cold layer", "epoch=%llu route=%016llx work=%016llx rows=%d misses=%d "
            "main_bytes=%llu peer_bytes=%llu main_us=%.3f peer_us=%.3f join_us=%.3f overlap_lb_us=%.3f span_ub_us=%.3f gain_us=%.3f",
            (unsigned long long) x.epoch, (unsigned long long) x.route_hash, (unsigned long long) x.work_hash, x.rows, x.misses,
            (unsigned long long) x.main_bytes, (unsigned long long) x.peer_bytes, x.main_us, x.peer_us, x.join_us,
            x.overlap_lb_us, x.span_ub_us, x.model_gain_us);
    d.cold_layer_samples.clear();
    for (const auto& x : d.cold_path_samples)
        basalt::log::info("basalt cold path layer", "epoch=%llu layer=%d rows=%d work=%016llx main_bytes=%llu peer_bytes=%llu join_us=%.3f cpu_us=%.3f after_publish_us=%.3f",
            (unsigned long long) x.epoch, x.layer, x.rows, (unsigned long long) x.work,
            (unsigned long long) x.main_bytes, (unsigned long long) x.peer_bytes, x.join_us, x.cpu_us, x.after_publish_us);
    for (const auto& x : d.cold_path_windows)
        basalt::log::info("basalt cold path window", "epoch=%llu work=%016llx bytes=%llu misses=%llu wall_us=%.3f tail_us=%.3f",
            (unsigned long long) x.epoch, (unsigned long long) x.work, (unsigned long long) x.bytes,
            (unsigned long long) x.misses, x.wall_us, x.tail_us);
    if (d.cold_path_mask)
        basalt::log::info("basalt cold path count", "windows=%zu dropped=%zu held_requests=%llu",
            d.cold_path_windows.size(), d.cold_path_dropped, (unsigned long long) d.cold_path_candidate_layers);
    d.cold_path_samples.clear(); d.cold_path_windows.clear(); d.cold_path_dropped = 0;
    d.cold_path_candidate_layers = 0;
    for (const auto& x : d.cold_evidence_samples)
        basalt::log::info("basalt cold evidence", "tick=%llu shape=%016llx generation=%llu misses=%d eligible=%d rows=%d "
            "baseline=%d proposed_main=%d proposed_peer=%d retained=%u votes=%u",
            (unsigned long long) x.tick, (unsigned long long) x.shape, (unsigned long long) x.generation,
            x.misses, x.eligible, x.rows, x.baseline, x.proposed_main, x.proposed_peer, x.retained, x.votes);
    d.cold_evidence_samples.clear();
    const auto& w = d.stage_decisions;
    if (std::all_of(w.begin(), w.end(), [](uint64_t count) { return count == 0; })) return {};
    char result[256];
    std::snprintf(result, sizeof result, "last-route layer decisions: no_timing=%llu peer_unobserved=%llu "
        "cpu_not_last=%llu hard_cap=%llu no_savings=%llu stage=%llu shape_resets=%llu placement_changes=%llu",
        (unsigned long long) w[(size_t) PcieBudget::no_timing], (unsigned long long) w[(size_t) PcieBudget::peer_unobserved],
        (unsigned long long) w[(size_t) PcieBudget::cpu_not_last], (unsigned long long) w[(size_t) PcieBudget::hard_cap],
        (unsigned long long) w[(size_t) PcieBudget::no_savings], (unsigned long long) w[(size_t) PcieBudget::stage],
        (unsigned long long) d.stage_shape_resets, (unsigned long long) d.stage_placement_changes);
    d.stage_decisions.fill(0);
    d.stage_shape_resets = d.stage_placement_changes = 0;
    return result;
}

Verifier::PcieWindow Verifier::batch_pcie_window() {
    using namespace basalt::kernels;
    PcieWindow result;
    if (!batch_pcie_tunable() || !batch_dm_ || ar_on()) return result;
    auto& d = *dm_;
    const auto& layout = basalt::kernels::cpu::expert_layout();
    const bool path_requested = batch_cold_ && d.cold_path_mask;
    const bool path = path_requested && d.cold_path_windows.size() < 512;
    uint64_t path_work = 14695981039346656037ull;
    const auto hash = [](uint64_t h, uint64_t word) { return (h ^ word) * 1099511628211ull; };
    std::fill(d.stage_seen.begin(), d.stage_seen.end(), 0);
    for (int64_t l = lb_; l < le_; ++l) {
        const auto& ring = d.h_ring[l - lb_];
        const int entries = ring.n_tok * (int) layer_k(l);
        const int marker = (int) (l - lb_ + 1);
        const uint64_t blob = layout.blob_bytes(l);
        int cpu = 0, local = 0, staged = 0;
        const int peer_cold = batch_cold_ && ring.stage_epoch == d.cold_window && ring.stage_id ? 1 : 0;
        result.peer_groups += peer_cold;
        result.peer_bytes += peer_cold * blob;
        ColdStageMix mix;
        mix.blob = blob;
        mix.peer_room = 1; // production-shaped route does not cap resident groups
        // Account for both mapped activation and result traffic. Other readers,
        // when present, are excluded by the scheduler or supplied as a bound.
        mix.competing_bytes = (uint64_t) (ring.n_cpu + ring.n_peer) * g_->n_embd * sizeof(float);
        std::array<int, kDmCap> candidates{};
        int candidates_n = 0;
        uint64_t layer_work = hash(14695981039346656037ull, entries);
        for (int t = 0; t < entries; ++t) {
            const int id = ring.ids[t], kind = ring.kind[t];
            if (path) {
                const int tier = kind == 2 && peer_cold && (uint32_t) id + 1 == ring.stage_id ? 1 : kind;
                layer_work = hash(hash(layer_work, (uint32_t) id), (uint32_t) tier);
            }
            if (id < 0 || id >= g_->n_expert) continue;
            if (kind == 1) ++result.staged_rows;
            if (d.stage_seen[id] == marker) continue;
            d.stage_seen[id] = marker;
            local += kind == 0;
            cpu += kind < 0;
            staged += kind == 1;
            if (kind >= 0 && kind != 1 && !(peer_cold && (uint32_t) id + 1 == ring.stage_id)) continue;
            const auto alias = batch_pcie_active_ ? d.stage_host[(size_t) l * g_->n_expert + id]
                : (uintptr_t) warm_src_->device_alias(l, id);
            const bool aligned = alias != 0 && (alias & 15u) == 0;
            result.eligible += aligned;
            if (batch_cold_) {
                int rows = 0, last = -1;
                bool duplicate = false;
                for (int j = t; j < entries; ++j) if (ring.ids[j] == id) {
                    const int row = j / (int) layer_k(l);
                    duplicate |= last == row;
                    last = row;
                    ++rows;
                }
                mix.rows += rows;
                if (aligned && !duplicate) candidates[candidates_n++] = rows;
            }
        }
        result.staged += staged;
        result.staged_bytes += staged * blob;
        result.misses += cpu + staged + peer_cold;
        if (batch_cold_) {
            mix.misses = cpu + staged + peer_cold;
            mix.eligible = candidates_n;
            mix.baseline = staged + peer_cold;
            std::sort(candidates.begin(), candidates.begin() + candidates_n, std::greater<int>{});
            for (int j = 0; j < std::min(candidates_n, 16); ++j) mix.prefix_rows[j+1] = mix.prefix_rows[j] + candidates[j];
            d.cold_mix[l] = mix;
        }
        if (!batch_pcie_timing_) continue;
        d.stage_misses[l] = cpu + staged;

        const auto* t = d.h_stage_timing + l * DmPcieTimingWords;
        if (batch_cold_) {
            ColdStageCost c;
            const auto us = [](auto end, auto start) { return start && end > start ? (end - start) / 1000.0 : 0.0; };
            const auto route = t[DmPcieRoute], poll = t[DmPcieJoinPoll], flags = t[DmPcieJoinFlags];
            const auto begin = *std::min_element(t + DmPcieCopyBegin, t + DmPcieCopyEnd);
            const auto end = *std::max_element(t + DmPcieCopyEnd, t + DmPcieJoinPoll);
            const double mcopy = us(end, begin);
            const double pcopy = us(t[DmPciePeerCopyEnd], t[DmPciePeerCopyBegin]);
            const double join = us(t[DmPcieJoinDone], route);
            const bool valid = route && poll >= route && join > 0 && !(flags & 4) &&
                (!ring.n_cpu || t[DmPcieJoinCpu]) && (!ring.n_peer || t[DmPcieJoinPeer]) &&
                (!staged || mcopy > 0) && (!peer_cold || pcopy > 0);
            if (valid) {
                ++result.timed_layers;
                result.join_us += join;
                result.cpu_wait_us += us(t[DmPcieJoinCpu], poll);
                result.peer_wait_us += us(t[DmPcieJoinPeer], poll);
                result.main_copy_us += mcopy;
                result.peer_copy_us += pcopy;
                if (staged && peer_cold) {
                    ++d.cold_dual_layers;
                    d.cold_dual_main_bytes += staged * blob;
                    d.cold_dual_peer_bytes += blob;
                    d.cold_dual_join_us += join;
                }
            } else ++result.rejected_layers;
            if (path) {
                path_work = hash(path_work, layer_work);
                if ((d.cold_path_mask >> l) & 1) {
                    // Table-level counterfactual at the observed miss count;
                    // peer eligibility itself is checked by the matched C arm.
                    if (d.cold_path_hold_peer && batch_pcie_active_ && mix.misses > 0 && mix.misses <= kDmCap &&
                        d.stage_table[l * (kDmCap + 1) + mix.misses] >= d.cold_probe_min_groups)
                        ++d.cold_path_candidate_layers;
                    d.cold_path_samples.push_back({d.cold_window, layer_work, staged * blob, peer_cold * blob,
                        (int) l, ring.n_tok, valid ? join : 0, d.stage_cpu_us[l], d.cold_after_publish_us[l]});
                }
            }
            c.measured_join = valid ? join : 0;
            c.cpu_valid = valid && (!cpu || d.stage_cpu_us[l] > 0);
            c.main_valid = valid && t[DmPcieLocal] >= route;
            c.peer_valid = valid; // first observation is an upper bound, not evidence of slack
            c.main_resident = us(t[DmPcieLocal], route);
            const double visible = us(t[DmPcieJoinPeer], route);
            const double peer_service = us(t[DmPciePeerComputeEnd], t[DmPciePeerStart]);
            const bool first_poll = ring.n_peer && (flags & 1);
            d.cold_first_poll += first_poll;
            c.peer_service_valid = valid && (!ring.n_peer || peer_service > 0);
            // ACK already present is a bound, not a service sample. For ranking
            // only, use device-local work with a conservative dispatch allowance.
            // Promotion still compares the actual primary route-to-join interval.
            c.peer_resident = std::max(0.0, peer_service - pcopy);
            c.peer_visible = first_poll && c.peer_service_valid ? std::min(visible, peer_service + 40.0) : visible;
            c.cpu_base = cpu ? std::min(15.0, d.stage_cpu_us[l] * 0.1) : 0.0;
            c.cpu_per_row = ring.n_cpu ? 0.15 * d.stage_cpu_us[l] / ring.n_cpu : 0;
            c.cpu_bytes_per_us = cpu ? double(cpu) * blob / (d.stage_cpu_us[l] - c.cpu_base - ring.n_cpu*c.cpu_per_row) : 0;
            c.main_bw = mcopy > 0 ? std::min(d.stage_bandwidth * .90, staged * double(blob) / mcopy) : 0;
            c.peer_bw = basalt::core::exp_flag("decode_cold_peer_gbps") * 1000.0;
            if (pcopy > 0) c.peer_bw = std::min(c.peer_bw, blob / pcopy);
            c.shared_bw = basalt::core::exp_flag("decode_cold_ram_gbps") * 1000.0;
            c.main_start = us(begin, route);
            c.peer_start = std::max(20.0, c.main_start);
            c.main_per_row = staged > 0 ? us(t[DmPcieGrouped], std::max(end, t[DmPcieLocal])) /
                std::max(1, mix.prefix_rows[std::min(mix.baseline, 16)]) : 0;
            c.peer_per_row = std::max(30.0, c.main_per_row);
            c.peer_return = 20;
            d.cold_cost[l] = c;
            if (valid && l == d.cold_measure_layer && mix.baseline >= 2 && d.cold_layer_samples.size() < 512) {
                uint64_t rh = 14695981039346656037ull, wh = rh;
                for (int j = 0; j < entries; ++j) {
                    rh = (rh ^ (uint32_t) ring.ids[j]) * 1099511628211ull;
                    const int kind = ring.kind[j] == 2 && peer_cold && (uint32_t) ring.ids[j] + 1 == ring.stage_id
                        ? 1 : ring.kind[j];
                    wh = (wh ^ (uint32_t) kind) * 1099511628211ull;
                }
                double overlap = 0.0, span = mcopy, gain = 0.0;
                if (peer_cold) {
                    // Both clocks report ns, but offsets are not comparable.
                    // Doorbell stamp precedes peer copy. Peer compute end precedes ACK.
                    // Use the extreme placements allowed by causality, not clock subtraction.
                    const double earliest = 0.0;
                    const double latest = visible - pcopy - us(t[DmPciePeerComputeEnd], t[DmPciePeerCopyEnd]);
                    const double mb = us(begin, route), me = us(end, route);
                    if (latest >= earliest && t[DmPciePeerComputeEnd] >= t[DmPciePeerCopyEnd] && begin >= route) {
                        const auto against = [=](double p) { return std::min(me, p + pcopy) - std::max(mb, p); };
                        overlap = std::max(0.0, std::min(against(earliest), against(latest)));
                        span = std::max(me, latest + pcopy) - std::min(mb, earliest);
                    } else span = 0.0;
                } else {
                    gain = cold_stage_finish(mix, c, {staged, 0}) - cold_stage_finish(mix, c, {staged - 1, 1});
                }
                d.cold_layer_samples.push_back({d.cold_window, rh, wh, staged * blob, peer_cold * blob,
                    mcopy, pcopy, join, overlap, span, gain, ring.n_tok, mix.misses});
            }
            continue;
        }
        if (cpu == 0 || t[DmPcieRoute] == 0 || t[DmPcieLocal] == 0) continue;
        auto elapsed_us = [](unsigned long long a, unsigned long long b) {
            return a > b ? (a - b) / 1000.0 : 0.0;
        };
        auto update = [](double& value, double current) {
            value = value > 0.0 ? value * 0.75 + current * 0.25 : current;
        };
        auto& cost = d.stage_cost[l];
        const double per_cpu = d.stage_cpu_us[l] / cpu;
        if (cost.cpu_per_miss > 0.0) update(cost.error_us, std::abs(per_cpu - cost.cpu_per_miss));
        update(cost.cpu_per_miss, per_cpu);
        update(cost.local, elapsed_us(t[DmPcieLocal], t[DmPcieRoute]));
        // The peer acknowledgement is observed by the main combine during its normal CPU wait.
        // A peer that has not acknowledged by then is a conservative floor, not spare slack.
        cost.peer_censored = ring.n_peer > 0 && t[DmPciePeer] == 0;
        if (!cost.peer_censored) update(cost.peer, elapsed_us(t[DmPciePeer], t[DmPcieRoute]));
        if (!cost.measured_stage) {
            cost.bytes_per_us = d.stage_bandwidth * 0.8;
            cost.gpu_per_expert = std::max(60.0, cost.local / std::max(1, local));
        }
        if (staged > 0) {
            const auto copy_first = *std::min_element(t + DmPcieCopyBegin, t + DmPcieCopyEnd);
            const auto copy_last = *std::max_element(t + DmPcieCopyEnd, t + DmPcieTimingWords);
            const auto copy_us = elapsed_us(copy_last, copy_first);
            const auto compute_us = elapsed_us(t[DmPcieGrouped], std::max(t[DmPcieLocal], copy_last));
            if (copy_first != 0 && copy_us > 0.0 && compute_us > 0.0) {
                update(cost.copy_start, elapsed_us(copy_first, t[DmPcieRoute]));
                update(cost.bytes_per_us, std::min(d.stage_bandwidth, staged * (double) blob / copy_us));
                update(cost.gpu_per_expert, compute_us / staged);
                cost.measured_stage = true;
            }
        }
    }
    if (batch_cold_) {
        d.cold_join = result.join_us; d.cold_rejected = result.rejected_layers;
        if (path) d.cold_path_windows.push_back({d.cold_window, path_work, result.staged_bytes + result.peer_bytes,
            result.misses, d.cold_path_wall_us, d.cold_path_tail_us});
        else if (path_requested) ++d.cold_path_dropped;
        d.cold_total_main_bytes += result.staged_bytes;
        d.cold_total_peer_bytes += result.peer_bytes;
        d.cold_total_misses += result.misses;
    }
    return result;
}

bool Verifier::observe_cold_policy(double gap_ms, bool complete) {
    if (!batch_cold_ || !dm_->cold_shape || dm_->cold_mode > 2) return false;
    auto& d = *dm_;
    auto& s = *d.cold_shape;
    if (d.cold_freeze) return false;
    const bool valid = complete && !d.cold_rejected && d.cold_join > 0 && s.placement == warm_src_->places_generation();
    d.cold_valid_windows += valid;
    if (d.cold_tick % 64 == 0)
        basalt::log::info("basalt PCIe cold", "sample valid=%llu nominated=%llu comparable=%llu starts=%llu first_poll=%llu",
            (unsigned long long) d.cold_valid_windows, (unsigned long long) d.cold_nominations,
            (unsigned long long) d.cold_comparable, (unsigned long long) d.cold_starts, (unsigned long long) d.cold_first_poll);
    if (!s.sampled) {
        if (!valid || !std::isfinite(gap_ms) || gap_ms <= 0) return false;
        constexpr size_t stride = basalt::kernels::kDmCap + 1;
        if (s.evidence.empty()) s.evidence.resize((size_t) (le_ - lb_) * stride);
        double best = 0;
        int layer = -1;
        ColdStageAction selected{};
        ColdStageEvidence* bin = nullptr;
        for (int l = (int) lb_; l < le_; ++l) {
            if (d.cold_candidate_layer >= 0 && l != d.cold_candidate_layer) continue;
            const auto& m = d.cold_mix[l];
            const auto& c = d.cold_cost[l];
            if (m.misses < 1 || m.misses >= (int) stride) continue;
            const ColdStageAction initial{m.baseline, 0};
            const double base = cold_stage_finish(m, c, initial);
            if (!std::isfinite(base)) continue;
            const auto a = cold_stage_nominate(m, c, initial, d.stage_cap, d.cold_cap, d.cold_mode == 2, 10);
            d.cold_nominations += !(a == initial);
            auto& e = s.evidence[(size_t) (l - lb_) * stride + m.misses];
            ++d.cold_comparable;
            const bool ready = e.observe(d.cold_tick, m, a, d.cold_join, gap_ms,
                                         d.cold_trace_decision ? c.measured_join : 0.0);
            if (d.cold_trace_decision && l == d.cold_candidate_layer && d.cold_evidence_samples.size() < 512)
                d.cold_evidence_samples.push_back({d.cold_tick, s.key, s.placement, m.misses, m.eligible, m.rows,
                    m.baseline, a.main, a.peer, e.trial.count, e.votes});
            if (!ready || d.cold_tick < s.next_probe_tick) continue;
            const double gain = cold_stage_nomination_margin(m, c, initial, a);
            if (gain <= best) continue;
            best = gain; layer = l; selected = a; bin = &e;
        }
        if (!bin) return false;
        s.layer = layer;
        s.misses = d.cold_mix[layer].misses;
        s.mix = d.cold_mix[layer];
        s.cost = d.cold_cost[layer];
        s.trial = bin->trial;
        s.shadow_local_ref = bin->local_ref;
        *bin = {};
        s.trial.start(selected);
        s.sampled = true;
        ++d.cold_starts;
        basalt::log::info("basalt PCIe cold", "shape=%016llx layer=%d misses=%d probe main=%d peer=%d nomination_margin_us=%.2f",
            (unsigned long long) s.key, layer, s.misses, selected.main, selected.peer, best);
        return true;
    }
    const auto& m = d.cold_mix[s.layer];
    const auto& c = d.cold_cost[s.layer];
    const auto previous = s.trial.exploring ? s.trial.probe : s.trial.good;
    const bool comparable = valid && m.misses == s.misses && m.eligible == s.mix.eligible &&
        std::abs(m.rows - s.mix.rows) <= 1 && m.baseline == previous.main + previous.peer &&
        int(d.h_ring[s.layer - lb_].stage_id != 0) == previous.peer && c.main_valid && c.cpu_valid && c.peer_valid;
    d.cold_comparable += comparable && gap_ms > 0 && std::isfinite(gap_ms);
    // Miss count is the dispatch table index. The same count with a missing
    // realized assignment is a requested-but-failed probe, not a skipped one.
    const bool requested = m.misses == s.misses;
    const auto before = s.trial.count;
    const double ref_window = s.trial.ref, ref_gap = s.trial.gap;
    const auto decision = s.trial.observe(comparable, d.cold_join, gap_ms, requested || !valid);
    // Non-scored diagnostic only. Buffer comparable decisions and any rejected
    // observation; log at batch drain rather than in the gap-sensitive loop.
    const auto trace = [&](int gate, ColdStageAction proposed) {
        if (!d.cold_trace_decision || (!comparable && decision == ColdStageTrial::hold)) return;
        if (d.cold_trace_size == d.cold_trace.size()) { ++d.cold_trace_dropped; return; }
        const auto* t = d.h_stage_timing + s.layer * basalt::kernels::DmPcieTimingWords;
        const auto g = s.trial.good;
        const bool swap = d.cold_mode == 2 && g.main > 0 && !g.peer &&
            g.main <= cold_stage_limit(m.misses, d.stage_cap, d.cold_cap);
        auto& x = d.cold_trace[d.cold_trace_size++];
        x = {d.cold_tick, s.key, gate < 4 ? 0.0 : cold_stage_finish(m, c, g),
             gate >= 4 && swap ? cold_stage_finish(m, c, {g.main - 1, 1}) : 0.0,
             gate < 4 ? 0.0 : cold_stage_finish(m, c, proposed), gap_ms,
             c.measured_join, s.shadow_local_ref, d.cold_join, ref_window, ref_gap, s.layer, m.misses,
             gate, proposed.main, proposed.peer, before, s.trial.count, s.trial.cooldown,
             (t[basalt::kernels::DmPcieJoinFlags] & 1) != 0, c.peer_service_valid, (int) s.trial.reason,
             requested, d.h_ring[s.layer - lb_].stage_id != 0, comparable};
    };
    if (decision != ColdStageTrial::hold) {
        trace(6, s.trial.good);
        basalt::log::info("basalt PCIe cold", "shape=%016llx layer=%d outcome=%d main=%d peer=%d",
                          (unsigned long long) s.key, s.layer, int(decision), s.trial.good.main, s.trial.good.peer);
        if (!s.trial.have_prior && decision != ColdStageTrial::promoted) {
            s.sampled = false;
            s.next_probe_tick = d.cold_tick + 16;
        }
        return true;
    }
    if (!s.trial.exploring && comparable && !s.trial.cooldown && s.trial.count >= 12) {
        const auto a = cold_stage_nominate(m, c, s.trial.good, d.stage_cap, d.cold_cap, d.cold_mode == 2, 10);
        trace(a == s.trial.good ? 4 : 5, a);
        if (!(a == s.trial.good)) {
            s.trial.start(a);
            ++d.cold_starts;
            basalt::log::info("basalt PCIe cold", "shape=%016llx layer=%d probe main=%d peer=%d",
                (unsigned long long) s.key, s.layer, a.main, a.peer);
            return true;
        }
    } else {
        trace(s.trial.exploring ? 3 : s.trial.cooldown ? 2 : 1, s.trial.good);
    }
    return false;
}

// First completed real move only. Read the preserved peer blob and activation,
// replay the exact main staged-group math into disposable buffers, and compare
// by original route entry with the primary's pre-combine snapshot.
bool Verifier::dm_cold_audit(std::string& err) {
    using namespace basalt::kernels;
    auto& d = *dm_;
    if (!d.cold_audit_result || d.cold_audited) return true;
    const int l = d.cold_audit_layer;
    const auto& r = d.h_ring[l - lb_];
    if (!r.stage_id) return true;
    d.cold_audited = true;
    const int e = (int) r.stage_id - 1, R = r.n_tok, K = (int) layer_k(l), N = (int) g_->n_embd;
    const auto& f = basalt::kernels::cpu::expert_layout().fmt[l];
    const auto L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0, f.up_type);
    const auto* weight = warm_src_->resident_blob(l, e);
    if (!weight || L.bytes != r.stage_bytes || R != last_t_ || R * K > kDmCap) {
        err = "verify: cold-stage audit inputs invalid";
        return false;
    }
    DmPlan pp{};
    pp.counts[0] = 1;
    for (int i = 0; i < R * K; ++i) if (r.ids[i] == e && r.kind[i] == 2) {
        const int j = pp.counts[1]++;
        pp.dst[j] = i; pp.tok[j] = i / K;
    }
    pp.start[1] = pp.counts[1];
    if (!pp.counts[1]) { err = "verify: cold-stage audit has no consumer"; return false; }
    std::vector<uint8_t> blob(L.bytes);
    {
        const OnDevice on(d.pdev);
        if (cudaMemcpy(blob.data(), d.cold_peer_buf, L.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "verify: cold-stage audit weight read";
            return false;
        }
    }
    const bool same_weights = !std::memcmp(blob.data(), weight, L.bytes);
    const bool compact = d.cold_fp32_rows != nullptr;
    const bool fp16 = !compact && d.peer_device_rows && basalt::core::exp_flag("decode_peer_fp16") != 0;
    const size_t entry_values = (size_t) R * K * N;
    const size_t peer_values = compact ? (size_t) R * N : entry_values;
    std::vector<float> ref(entry_values), peer(peer_values);
    std::vector<__half> half(fp16 ? entry_values : 0);
    struct Scratch {
        void *weights = nullptr, *x = nullptr, *plan = nullptr, *ids = nullptr, *out = nullptr, *work = nullptr;
        ~Scratch() { for (void* p : {weights, x, plan, ids, out, work}) if (p) cudaFree(p); }
    } tmp;
    const size_t qbytes = (size_t) R * (N / 32) * 36;
    if (qbytes > d.xq_stride || cudaMalloc(&tmp.weights, L.bytes) != cudaSuccess ||
        cudaMalloc(&tmp.x, qbytes) != cudaSuccess || cudaMalloc(&tmp.plan, sizeof pp) != cudaSuccess ||
        cudaMalloc(&tmp.ids, (size_t) R * K * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&tmp.out, entry_values * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&tmp.work, native_expert_scratch_bytes(R * K, L.n_ff)) != cudaSuccess) {
        err = "verify: cold-stage audit replay allocation";
        return false;
    }
    pp.ptr[0] = (unsigned long long) tmp.weights;
    auto* const plan = static_cast<DmPlan*>(tmp.plan);
    const auto* x = d.h_xq + (size_t) (l - lb_) * d.xq_stride;
    if (cudaMemcpy(tmp.weights, weight, L.bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(tmp.x, x, qbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(tmp.plan, &pp, sizeof pp, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(tmp.ids, r.ids, (size_t) R * K * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "verify: cold-stage audit replay upload";
        return false;
    }
    try {
        PdlScope no_pdl(false);
        auto* out = static_cast<float*>(tmp.out);
        native_expert_grouped(L, plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
                              R * K, R * K, tmp.x, tmp.work, out, cs_, kPcieGroupRows);
        if (lora_) {
            const auto name = LayerView(*wt_, l).name("ffn_down_exps.weight");
            atomic_lora_grouped_down(tmp.work, plan->counts + 1, plan->dst, static_cast<int32_t*>(tmp.ids), R*K,
                (int) L.n_ff, N, lora_->input_factor(name), lora_->output_factor(), m_adapter_scale_, out, cs_, K);
        }
    } catch (const std::exception& e) {
        err = std::string("verify: cold-stage audit replay: ") + e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess ||
        cudaMemcpy(ref.data(), tmp.out, entry_values * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(fp16 ? (void*) half.data() : (void*) peer.data(), d.cold_audit_result,
                   peer_values * (fp16 ? sizeof(__half) : sizeof(float)), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "verify: cold-stage audit replay result";
        return false;
    }
    size_t different = 0, rounded_different = 0, nonfinite = 0;
    double maxabs = 0.0;
    for (int j = 0; j < pp.counts[1]; ++j) for (int k = 0; k < N; ++k) {
        const size_t i = (size_t) pp.dst[j] * N + k;
        const float actual = fp16 ? __half2float(half[i]) : peer[compact ? (size_t) pp.tok[j] * N + k : i];
        const float expected = ref[i];
        different += std::memcmp(&actual, &expected, sizeof(float)) != 0;
        const float rounded = fp16 ? __half2float(__float2half_rn(expected)) : expected;
        rounded_different += std::memcmp(&actual, &rounded, sizeof(float)) != 0;
        if (!std::isfinite(actual) || !std::isfinite(expected)) ++nonfinite;
        else maxabs = std::max(maxabs, std::fabs((double) actual - expected));
    }
    basalt::log::info("basalt cold audit", "layer=%d expert=%d epoch=%u rows=%d entries=%d bytes=%u weight_equal=%d "
        "fp16=%d compact=%d adapter_bound=%d different=%zu rounded_different=%zu nonfinite=%zu maxabs=%.9g",
        l, e, r.stage_epoch, R, pp.counts[1], r.stage_bytes, same_weights, fp16, compact, lora_ != nullptr,
        different, rounded_different, nonfinite, maxabs);
    return true;
}

bool Verifier::run_slot_segs(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                             PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, 0, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    const bool dm = dm_ != nullptr && batch_dm_;
    if (dm && (!dm_->stage_tune || batch_pcie_active_) && !dm_stage_places(err)) return false;
    if (dm && !dm_begin(err, nullptr)) return false;
    const auto abort_batch = [&] {
        if (!dm) return;
        if (release_gpu_waits(5000)) {
            std::string ignored;
            (void) peer_released();
            if (!gpu_left_running().load()) (void) dm_end(ignored);
        }
    };
    order_after_commit();
    set_head_keep(0);   // the slots sample with their own parameters: every row exact
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    const bool path = dm && batch_cold_ && dm_->cold_path_mask && dm_->cold_path_windows.size() < 512;
    const auto path_start = path ? Clock::now() : Clock::time_point{};
    auto published = path_start;
    const uint64_t graph_key = bkey(R, 0);
    const cudaError_t le = cudaGraphLaunch(exec_bm_[graph_key], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); abort_batch(); return false; }
    static const double mtp_trace_slot = basalt::core::exp_flag("shared_mtp_window_trace_slot", -1);
    if (mtp_trace_slot >= 0 && out != nullptr) {
        int flat_row = 0;
        for (int sg = 0; sg < S; ++sg) {
            if (rows[sg] == mtp_trace_slot) {
                std::string layout;
                for (int j = 0; j < S; ++j) {
                    if (j) layout += ',';
                    layout += std::to_string(rows[j]) + ':' + std::to_string(lens ? lens[j] : 1);
                }
                basalt::log::raw("MTP_GRAPH %d %lld %llu %d %d %s\n", rows[sg], (long long) pos[sg],
                                 (unsigned long long) graph_key, R, flat_row, layout.c_str());
            }
            flat_row += lens ? lens[sg] : 1;
        }
    }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = ar_on() ? 0 : le_ - lb_;   // the zero-doorbell graph rings no layer
    if (ar_on()) ar_handoff();
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    abort_batch();
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l);
                if (dm) abort_batch(); else (void) release_gpu_waits(5000);
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (path && k > 0) dm_->cold_after_publish_us[l - 1] = std::chrono::duration<double, std::micro>(b - published).count();
        cur_layer_ = want - 1;
        set_plan_slot();
        progress_at("verify batch: the CPU experts of layer", l);
        if (dm) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& Rg = dm_->h_ring[k];
            sink_.ext_kind = Rg.kind;
            if (pool != nullptr) pool(user, dm_->h_x + (size_t) k * dm_->x_stride, Rg.ids, R, routed_k_, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr) pool(user, h_x_, h_ids_, R, routed_k_, h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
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
        if (path) published = Clock::now();
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        const double pool_ms = ms_since(b);
        ms_pool += pool_ms;
        if (dm && batch_pcie_timing_) dm_->stage_cpu_us[l] = pool_ms * 1000.0;
    }
    progress_at("verify batch: waiting for the GPU to finish the window", R);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    const auto synced = path ? Clock::now() : Clock::time_point{};
    const bool dm_ok = !dm || dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (path) {
        dm_->cold_after_publish_us[le_ - 1] = 0; // tail has no successor doorbell
        dm_->cold_path_tail_us = std::chrono::duration<double, std::micro>(synced - published).count();
        dm_->cold_path_wall_us = std::chrono::duration<double, std::micro>(Clock::now() - path_start).count();
    }
    if (dm && batch_cold_) {
        for (int64_t l = lb_; l < le_; ++l) {
            const auto* timing = dm_->h_stage_timing + l * DmPcieTimingWords;
            if (timing[DmPcieJoinFlags] & 4) {
                err = "verify: cold-stage terminal ring " + std::to_string(l - lb_ + 1);
                return false;
            }
        }
    }
    if (!ar_plan_intact(err)) return false;
    if (dm && batch_cold_ && !dm_cold_audit(err)) return false;
    report_dm_wait(R);
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_segs(rows, lens, S, tokens, pos, pool, next_user_, out, err);
    if (out != nullptr) {
        if (!sample_rows(R, err)) return false;
        for (int t = 0; t < R; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    }
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) { return commit_slots(nullptr, err); }

bool Verifier::commit_slots(const int* n_keep, std::string& err) {
    return commit_slots_begin(n_keep, err) && commit_slots_end(err);
}

bool Verifier::commit_slots_begin(const int* n_keep, std::string& err) {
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
            int32_t* c = h_commitb_ + (size_t) sg * CB;
            c[0] = k;
            c[1] = k - 1;
            for (int j = k; j < n; ++j) c[2 + j] = -1;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    order_after_commit();
    const cudaError_t le = cudaGraphLaunch(commit_bm_[commit_batch_key(last_t_, last_rope_context_)], cs_);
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
    commit_next_keep_.assign(n_keep != nullptr ? n_keep : nullptr, n_keep != nullptr ? n_keep + last_nseg_ : nullptr);
    return true;
}

bool Verifier::commit_slots_end(std::string& err) {
    const OnDevice on_device(device_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    ms_commit += ms_since(commit_t0_);
    return next_ == nullptr || next_->commit_slots(commit_next_keep_.empty() ? nullptr : commit_next_keep_.data(), err);
}

bool Verifier::sample_rows(int S, std::string& err) {
    bool any = false, wide = false;
    for (int t = 0; t < S; ++t) {
        const basalt::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
        wide = wide || (!sp.greedy && sp.temperature > 0.0f &&
                        basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab_) > basalt::kernels::kSamplerNarrowMax);
    }
    if (wide && !exact_head_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) {
        basalt::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = bh_d_ != nullptr && sp.penalty_last_n > 0;
        if ((sp.greedy || sp.temperature <= 0.0f) && !pen) continue;   // the recorded greedy pick stands
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (!pen) sp.penalty_last_n = 0;
        basalt::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_,
                                       pen ? bh_d_ + (size_t) t * (size_t) bh_len_ : nullptr, pen ? bh_len_ : 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = base + t;
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, nullptr, S, base, tokens, pos, err)) return false;
    order_after_commit();
    set_head_keep(0);   // the slots sample with their own parameters: every row exact
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(S, base)], cs_);
    if (le == cudaSuccess) le = cudaGraphLaunch(commit_bm_[commit_batch_key(S, basalt::kernels::rope_context_index())], cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ar_on()) ar_handoff();
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_running_ = true;
    b_k_ = 0;
    b_steps_ = ar_on() ? 0 : le_ - lb_;   // the zero-doorbell graph rings no layer
    b_last_ = Clock::now();
    return true;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    const OnDevice on_device(device_);
    volatile uint32_t* const seq = h_seq_;
    const int S = last_t_;
    while (b_k_ < b_steps_) {
        const uint32_t want = (uint32_t) (b_k_ + 1);
        if (*seq < want) {
            const auto now = Clock::now();
            if (now - b_last_ > std::chrono::milliseconds(2)) {
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    b_running_ = false;
                    return -1;
                }
                if (now - b_last_ > std::chrono::seconds(20)) {
                    err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) + released_note(release_gpu_waits(5000));
                    b_running_ = false;
                    return -1;
                }
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, routed_k_, h_ymiss_, lb_ + b_k_);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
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
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        b_last_ = Clock::now();
        ++b_k_;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) {
        if (Clock::now() - b_last_ > std::chrono::seconds(20)) {
            err = "verify batch: timed out at the window's end" + released_note(release_gpu_waits(5000));
            b_running_ = false;
            return -1;
        }
        return 0;
    }
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    if (!window_intact(err) || !ar_plan_intact(err)) { b_running_ = false; return -1; }
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

}  // namespace basalt::core
