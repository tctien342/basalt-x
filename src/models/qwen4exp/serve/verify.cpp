// src/models/qwen4exp/serve/verify.cpp - verify operations for the persistent engine.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"
#include "loop_refusal.hpp"
#include "prompt_read.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "pool_floor_room.hpp"
#include "../cli/kv_batch.hpp"
#include "basalt/core/load_progress.hpp"
#include <cstdlib>
#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

namespace basalt::models::qwen4exp::serve {

basalt::core::Verifier & Engine::stage_ver(int st) {
    return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
}

void Engine::tp_recover(bool prompt) {
    if (!tp.active || !tp.sync_ready) return;
    constexpr int kDrainMs = 5000;
    std::string e;
    if (prompt ? basalt::kernels::tp_sync_recover(tp.pf_sync, kDrainMs, e) : basalt::kernels::tp_sync_recover(tp.dec_sync, kDrainMs, e))
        return;
    basalt::log::error("basalt tensor", "%s; exiting", e.c_str());
    basalt::platform::hard_exit(1);
}

int Engine::pcie_num_of(double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); }

// --diag-fixed-experts: a window's residency on `dev` says no expert is in VRAM (the CPU pool computes every row)
bool Engine::fixed_experts(basalt::core::VerifyHits& h, int dev) {
    if (!o.diag_fixed_experts) return true;
    const size_t le = (size_t) (g.n_layers * g.n_expert);
    if (fixed_res.empty()) fixed_res.assign(le, -1);
    h.h_res = fixed_res.data();
    for (const auto& [d, p] : fixed_res_d)
        if (d == dev) { h.d_res = p; return true; }
    const basalt::core::OnDevice on(dev);
    int32_t* p = nullptr;
    if (cudaMalloc((void**) &p, le * 4) != cudaSuccess || cudaMemset(p, 0xff, le * 4) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        basalt::log::error("basalt serve", "--diag-fixed-experts: the residency table on CUDA%d", dev);
        return false;
    }
    fixed_res_d.emplace_back(dev, p);
    h.d_res = p;
    return true;
}

basalt::core::Verifier & Engine::stage_verb(int st) { return st == 0 ? ver_b : stages[(size_t) st - 1]->ver_b; }

// Rows one card's graphs write and another card's graphs read (the layer split's hand-off, the loop-back rows): in the
// READER's VRAM when the writer reaches it peer to peer (the writer's copy kernel stores across the link once and the reader
// copies from its own memory), else mapped pinned host memory both cards address (`host` = that block, to free; null for VRAM).
// A reader starts after the writer's stream ended (the batch windows run the stages host-serially).  Without batch windows
// (o.batch <= 0: the solo and pipelined windows) the stages are chained by a mapped flag in host memory, which orders host rows
// but not a peer store landing in the reader's VRAM: those rows stay in host memory.
float* Engine::link_rows(int writer, int reader, size_t bytes, float*& host) {
    host = nullptr;
    int can = writer == reader ? 1 : 0;
    if (writer != reader && cudaDeviceCanAccessPeer(&can, writer, reader) != cudaSuccess) can = 0;
    if (o.batch <= 0) can = 0;
    if (can && writer != reader) {
        const basalt::core::OnDevice on(writer);
        const cudaError_t pe = cudaDeviceEnablePeerAccess(reader, 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) can = 0;
    }
    (void) cudaGetLastError();
    if (can) {
        const basalt::core::OnDevice on(reader);
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) == cudaSuccess && cudaMemset(d, 0, bytes) == cudaSuccess) {
            link_vram.emplace_back(reader, d);
            return d;
        }
        if (d != nullptr) cudaFree(d);
        (void) cudaGetLastError();
    }
    float* hh = nullptr;
    float* d = nullptr;
    if (cudaHostAlloc((void**) &hh, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d, hh, 0) != cudaSuccess) {
        if (hh != nullptr) cudaFreeHost(hh);
        (void) cudaGetLastError();
        return nullptr;
    }
    std::memset(hh, 0, bytes);
    host = hh;
    return d;
}

int Engine::init_verify() {

    d_hist = nullptr;
    hist_stage = std::vector<int32_t>(kHistSlots, -1);
    hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
    if (const basalt::core::OnDevice on_h(hist_dev); cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
        basalt::log::error("basalt serve", "the penalty-history allocation failed");
        return 1;
    }

    vh.d_res = thits.d_res;
    vh.h_res = host_res.empty() ? nullptr : host_res.data();
    vh.cache_base = thits.cache_base;
    vh.blob = thits.blob;
    vh.slot_off = xcache.slot_offsets();   // the device plan's pointers
    vh.n_slots = xcache.slots();
    if (!fixed_experts(vh, 0)) return 1;

    n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
    // two stages, the drafter and one conversation at a time: windows are pipelined over two chains of verifiers
    pipe_batch_on = pipe_batch_want && n_stages == 2;
    pipe_reserve_held_ = pipe_batch_on;
    // serve alternates the chains (job k on chain k%2), and so does the batch check
    stage_alt_ = pipe_batch_on;
    d_hist_b = nullptr;
    if (pipe_batch_on) {
        const basalt::core::OnDevice on_h(hist_dev);
        if (cudaMalloc(&d_hist_b, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            basalt::log::error("basalt serve", "the penalty-history allocation failed");
            return 1;
        }
    }

    // max thinking: the thinking rows' wide expert count in the last layers, on every chain of every stage
    if (o.target_k_thinking_num > 0) {
        const int kw = o.target_k_thinking_num;
        const int64_t first = std::max<int64_t>(0, (int64_t) g.n_layers - o.target_k_last_layer_num);
        if (kw <= (int) g.n_expert_used || !basalt::kernels::native_router_wide_supported(g.n_expert, g.n_expert_used, kw)) {
            basalt::log::error("basalt serve", "max thinking: %d picks are not built for %lld experts and %lld picks", kw,
                               (long long) g.n_expert, (long long) g.n_expert_used);
            return 1;
        }
        ver.set_wide(kw, first);
        ver_b.set_wide(kw, first);
        ver_same.set_wide(kw, first);
        for (auto& gs : stages) {
            gs->ver.set_wide(kw, first);
            gs->ver_b.set_wide(kw, first);
        }
        basalt::log::info("basalt serve", "max thinking: %d routed experts per thinking row in layers %lld-%lld", kw,
                          (long long) first, (long long) g.n_layers - 1);
    }
    if (n_stages > 1) {
        const size_t hb = (size_t) basalt::kernels::kVerifyMaxT *
                          (size_t) basalt::core::Verifier::handoff_floats(g) * sizeof(float);
        std::vector<float*> hand((size_t) n_stages - 1, nullptr);
        bool hand_vram = true;
        for (size_t st = 0; st < hand.size(); ++st) {   // stage st writes it, stage st + 1 reads it
            float* hh = nullptr;
            hand[st] = link_rows(split_same ? 0 : stage_device(st), split_same ? 0 : stage_device(st + 1), hb, hh);
            if (hand[st] == nullptr) {
                basalt::log::error("basalt serve", "the layer-split hand-off allocation failed");
                return 1;
            }
            if (hh != nullptr) hand_hosts.push_back(hh);
            hand_vram = hand_vram && hh == nullptr;
        }
        split_drive.base = &drive;
        split_drive.n = n_stages;
        for (int st = 0; st < n_stages; ++st) {
            stage_ver(st).set_route_tail_skip(o.route.tail_skip);
            stage_ver(st).set_route_prior(o.route.prior);
            stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                    st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
            split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
            split_drive.cache_base[st] = drive.d.cache_base;
            split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
            split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
        }
        for (int st = 1; st < n_stages; ++st) {
            bool ok_s = false;
            if (split_same) {
                ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec));
            } else {
                GpuStage& gs = *stages[(size_t) st - 1];
                const basalt::core::OnDevice on(gs.dev);
                basalt::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!fixed_experts(vs, gs.dev)) return 1;
                ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec));
                if (ok_s && gs.window_arena_planned != 0 && gs.ver.arena_held() != gs.window_arena_planned)
                    basalt::log::warn("basalt serve", "layer split, CUDA%d verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                                      gs.dev, (double) gs.ver.arena_held() / 1048576.0, (double) gs.window_arena_planned / 1048576.0);
                split_drive.cache_base[st] = gs.cache.device_slot(0);
                split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                split_drive.pcie_num[st] = pcie_num_of(gs.pcie_frac);
            }
            if (!ok_s) {
                basalt::log::error("basalt serve", "layer split, stage %d: %s", st + 1, err.c_str());
                return 1;
            }
        }
        for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
        if (pipe_batch_on) {
            GpuStage& gs = *stages[0];
            float* hand_b = link_rows(0, gs.dev, hb, hb_host);
            if (hand_b == nullptr) {
                basalt::log::error("basalt serve", "the pipelined windows' buffers failed");
                return 1;
            }
            ver_b.set_route_tail_skip(o.route.tail_skip);
            gs.ver_b.set_route_tail_skip(o.route.tail_skip);
            ver_b.set_route_prior(o.route.prior);
            gs.ver_b.set_route_prior(o.route.prior);
            ver_b.set_stage(0, split_at[0], nullptr, hand_b);
            gs.ver_b.set_stage(split_at[0], -1, hand_b, nullptr);
            const basalt::core::OnDevice on(gs.dev);
            basalt::core::VerifyHits vs;
            vs.d_res = gs.d_res;
            vs.h_res = host_res.empty() ? nullptr : host_res.data();
            vs.cache_base = gs.cache.device_slot(0);
            vs.blob = thits.blob;
            vs.slot_off = gs.cache.slot_offsets();
            vs.n_slots = gs.cache.slots();
            if (!fixed_experts(vs, gs.dev)) return 1;
            if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec))) {
                basalt::log::error("basalt serve", "pipelined windows, stage 2: %s", err.c_str());
                return 1;
            }
            ver_b.set_next(&gs.ver_b, &split_drive_b);
            split_drive_b = split_drive;
            basalt::log::info("basalt serve", "pipelined windows: on");
        }
        std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
        for (int st = 1; st < n_stages; ++st)
            plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                      " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
        basalt::log::info("basalt serve", "layer split: layers %s, one hand-off per window (%s)", plan_s.c_str(),
                          hand_vram ? "peer to peer, into the next card's VRAM" : "through mapped host memory");
    }
    ver.set_route_tail_skip(o.route.tail_skip);
    ver.set_route_prior(o.route.prior);
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        basalt::core::VerifyHits vh1;
        vh1.d_res = tp.d_res;
        vh1.h_res = tp.host_res.empty() ? nullptr : tp.host_res.data();
        vh1.cache_base = tp.cache.device_slot(0);
        vh1.blob = thits.blob;
        vh1.slot_off = tp.cache.slot_offsets();
        vh1.n_slots = tp.cache.slots();
        tp.ver.set_route_tail_skip(o.route.tail_skip);
        tp.ver.set_route_prior(o.route.prior);
        tp.ver.set_tp_rank1(&tp.dec_sync[1], tp.head_w, tp.head_logits, tp.head_r0, tp.head_r1);
        if (!tp.ver.init(tp.wt, g, tp.ss, vh1, nullptr, basalt::models::qwen4exp::window_rows(o), err)) {
            basalt::log::error("basalt serve", "TP=2 rank 1 verify init: %s", err.c_str());
            return 1;
        }
        ver.set_tp_rank0(&tp.ver, &tp.dec_sync[0], tp.head_r0, tp.head_r1);
    }
    if (peer.valid()) {
        const uint64_t growth = xcache.segmented() ? basalt::core::session_kv_grow_bytes(ss, ss.max_cells) : 0;
        ver.set_peer(&peer, growth > 0 && growth > (uint64_t) room_above_reserve());
    }
    for (const auto& xpe : xpeers)
        if (xpe->valid()) ver.add_peer(xpe.get());
    ver.set_cpu_warm(drive.d.pool, drive.d.src);
    // A lone active slot can bind the solo graphs even on a multi-slot server. Batched commits
    // still use the segmented kernels, whose per-slot bound is independent of the solo width.
    const int segment = std::min(o.spec, basalt::kernels::kSegMaxT);
    const int single = o.batch > 1 && !wide_lookup() ? segment : std::min(o.spec, basalt::kernels::kVerifySegMaxT);
    // Borrow rows already provisioned for batch decode. Keep the MTP buffers and ordinary windows at --spec.
    using basalt::program::GpuMode;
    if (o.serve && o.batch > 1 && mtp_on && !dm_on && !df_on && o.suffix_draft > 0 &&
        o.spec == basalt::kernels::kGlueMaxT && (o.mtp_max_t == 0 || o.mtp_max_t == o.spec) &&
        (o.gpus.mode == GpuMode::One || o.gpus.mode == GpuMode::Peer) && o.kv_disk.empty() && !o.kv_resident)
        ver.enable_series();
    if (!o.q2_experts.empty()) ver.set_pick_weights();
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o),
                  err, segment, single, df_on ? &dflash2 : nullptr) ||
        (mtp_on && !mtp.bind(wt, multi_gpu ? &mtp_head : &native_head, ver.final_R_all(), err)) ||
        (df_on && !dflash2.bind(multi_gpu ? &mtp_head : &native_head, n_vocab, err)) ||
        (dm_on && !dmtp.bind(&native_head, n_vocab, err))) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    if (tp.active) {
        if (tp.link == basalt::kernels::TpLink::Host) {   // rank 1's rows go through mapped host rows
            tp.ver.set_tp_peer_logits(tp.head_xfer, tp.head_r1);
            ver.set_tp_r1_rows(tp.head_xfer);
        } else {
            tp.ver.set_tp_peer_logits(ver.head_logits_ptr() + tp.head_r0, (int) n_vocab);
        }
        basalt::log::info("basalt serve", "TP=2 verifiers ready on CUDA0 + CUDA%d (zero-doorbell=%d/%d)",
                          tp.dev, (int) ver.zero_doorbell(), (int) tp.ver.zero_doorbell());
    }
    if (df_on && ver.max_t() > dflash2.tap_rows(0)) {
        basalt::log::error("basalt serve", "dflash2: windows of %d rows, the drafter's taps hold %d", ver.max_t(),
                           dflash2.tap_rows(0));
        return 1;
    }
    if (window_arena_planned != 0 && ver.arena_held() != window_arena_planned)
        basalt::log::warn("basalt serve", "verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                          (double) ver.arena_held() / 1048576.0, (double) window_arena_planned / 1048576.0);
    if (df_on) {   // the windows and the prompt chunks write the block drafter's taps
        if (!multi_gpu) {
            for (int st = 0; st < n_stages; ++st)
                stage_ver(st).set_dflash2_taps(dflash2.taps(0), dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
            sp.set_dflash2_taps(dflash2.taps(1), dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows, dflash2.config().targets,
                                dflash2.config().hc_mean);
        } else {
            auto alloc_mapped_taps = [&](size_t bytes, float*& dev_out) -> bool {
                float* host = nullptr;
                if (cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    basalt::log::error("basalt serve", "dflash2: layer-split tap allocation failed");
                    return false;
                }
                if (cudaHostGetDevicePointer((void**) &dev_out, host, 0) != cudaSuccess) {
                    cudaFreeHost(host);
                    basalt::log::error("basalt serve", "dflash2: layer-split tap mapping failed");
                    return false;
                }
                std::memset(host, 0, bytes);
                df_tap_hosts.push_back(host);
                return true;
            };
            const size_t dec_bytes = (size_t) ver.max_t() * (size_t) dflash2.tap_ld() * sizeof(float);
            if (!alloc_mapped_taps(dec_bytes, df_tap_dev[0])) return 1;
            if (pipe_batch_on && !alloc_mapped_taps(dec_bytes, df_tap_dev[1])) return 1;
            for (int st = 0; st < n_stages; ++st) {
                const basalt::core::OnDevice on(st == 0 ? 0 : stages[(size_t) st - 1]->dev);
                stage_ver(st).set_dflash2_taps(df_tap_dev[0], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
            }
            const size_t pf_bytes = (size_t) basalt::core::Dflash2Drafter::kTapRows * (size_t) dflash2.tap_ld() * sizeof(float);
            df_pf_tap_dev.assign((size_t) n_stages, nullptr);
            for (int st = 0; st < n_stages; ++st)
                if (!alloc_mapped_taps(pf_bytes, df_pf_tap_dev[(size_t) st])) return 1;
            sp.set_dflash2_taps_ring(df_pf_tap_dev, dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows,
                                     dflash2.config().targets, dflash2.config().hc_mean);
            for (int st = 1; st < n_stages; ++st) {
                const basalt::core::OnDevice on(stages[(size_t) st - 1]->dev);
                stages[(size_t) st - 1]->sp.set_dflash2_taps(nullptr, dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows,
                                                       dflash2.config().targets, dflash2.config().hc_mean);
            }
        }
    }
    if (dm_on) {   // the DMTP drafter's taps take the same wiring (the two block drafters never load together)
        ver.set_dmtp_taps(dmtp.taps(0), dmtp.tap_ld(), dmtp.config().targets);
        sp.set_dmtp_taps(dmtp.taps(1), dmtp.tap_ld(), basalt::core::DmtpDrafter::kTapRows, dmtp.config().targets);
        if (!basalt::core::diagnostics().exp_case.empty()) dmtp.set_case_dump(basalt::core::diagnostics().exp_case);
        basalt::log::info("basalt serve", "dmtp drafter: MTP first token + DFlash2 block, %d proposals, windows of %d rows",
                          1 + dmtp.drafts(), o.spec);
    }
    if (pipe_batch_on && !ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec))) {
        basalt::log::error("basalt serve", "pipelined windows: %s", err.c_str());
        return 1;
    }
    if (pipe_batch_on && df_on && multi_gpu) {
        ver_b.set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
        const basalt::core::OnDevice on(stages[0]->dev);
        stage_verb(1).set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
    }
    // the window chains: chain A is ver with its stage partner; chain B is ver_b with stages[0]->ver_b (pipe_batch_on only)
    chains_[0] = Chain{&ver, n_stages > 1 ? &stage_ver(1) : nullptr};
    if (pipe_batch_on) chains_[1] = Chain{&ver_b, &stages[0]->ver_b};
    // each stage's verifier gets its stage's slot sessions (a K/V without batch kernels has none: the slots take turns)
    turns = o.batch > 0 && !cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
    if (g.adapters != nullptr && (o.batch <= 0 || turns)) {
        basalt::log::error("basalt serve", "--adapter: no slot fits beside the model, and an adapter needs one (a smaller --max-context)");
        return 1;
    }
    if (g.adapters != nullptr) {
        const basalt::core::NativeHead& head = n_stages > 1 ? stages.back()->head : native_head;
        if (g.adapters->touches(head_place(g)) && (!head.loaded() || n_vocab < kVocabRows)) {
            basalt::log::error("basalt serve", "--adapter: an adapter on the output head needs the model file's own head over its whole vocabulary");
            return 1;
        }
        slot_adapter.assign((size_t) o.batch, -1);
    }
    if (turns && o.batch >= 2)
        basalt::log::warn("basalt serve", "--kv %s with %d slots: the slots take turns (no batch kernels for this K/V)",
                          o.kv.c_str(), o.batch);
    // Looped Qwen4 / FN: the loop file on every stage's device and the loop sessions after the real slots (load/sessions.cpp)
    int n_loop = 0;
    const bool loop_p1 = basalt::core::exp_flag("loop_p1", 0) != 0;   // (commit_p1: no loop sessions, set_loop still runs)
    if (o.loop_depth > 1) {
        n_loop = bslot_ss.empty() ? 0 : (int) bslot_ss[0].size() - o.batch;
        if (turns || split_same || n_loop < (loop_p1 ? 0 : 1)) {
            basalt::log::error("basalt serve", "--loop-depth %d needs the batch windows over loop sessions on distinct devices", o.loop_depth);
            return 1;
        }
        if (!loop_setup(err)) {
            basalt::log::error("basalt serve", "--loop-depth %d: %s", o.loop_depth, err.c_str());
            return 1;
        }
    }
    if (o.batch > 0 && !turns) {
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            std::vector<basalt::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            basalt::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
            const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (o.loop_depth > 1 && !vk.set_loop(loop_dev[k], o.loop_core_lb, o.loop_core_hi, loop_back_, err)) {
                basalt::log::error("basalt serve", "loop, stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
            if (o.loop_depth > 1 && o.loop_lora_first >= 0) {   // Looped FN: the hidden adapters' mask bits the pass pieces and the tail carry
                uint32_t pass_bits[8] = {};
                for (int p = 1; p < o.loop_depth && p <= 8; ++p) pass_bits[p - 1] = 1u << lora_bit_of(loop_lora_name(p));
                vk.set_loop_adapters(pass_bits, o.loop_depth - 1, 1u << lora_bit_of(loop_lora_name(0)));
            }
            if (!vk.init_slots(ptrs, err, n_loop)) {
                basalt::log::error("basalt serve", "slots, stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
        if (tp.active) {
            std::vector<basalt::core::SessionState*> ptrs1;
            for (auto& u : tp.bslot_ss) ptrs1.push_back(u.get());
            const basalt::core::OnDevice on1(tp.dev);
            if (!tp.ver.init_slots(ptrs1, err)) {
                basalt::log::error("basalt serve", "TP=2 rank 1 slots: %s", err.c_str());
                return 1;
            }
        }
    }
    // the GDN fold on every batch window where its rule holds (Verifier::fold_rule, which the start's budget counted);
#ifdef BASALT_MTP_SLOT_CHECKS
    const bool check = o.diag_batch_check;
#else
    constexpr bool check = false;
#endif
    if (basalt::core::Verifier::fold_rule(g, o.serve, o.batch, o.gpus.mode == GpuMode::One, o.batch > 0 && !turns,
                                          mtp_on && !df_on && !dm_on, !mrope_host.empty(), o.spec)) {
        std::string why;
        if (ver.fold_fits(why) && !ver.fold_init(check ? 2 : 1, err)) {
            if (check) {
                basalt::log::error("basalt serve", "%s", err.c_str());
                return 1;
            }
            (void) cudaGetLastError();   // a failed allocation leaves the fold off, nothing else
            basalt::log::warn("basalt serve", "gdn fold: off: %s", err.c_str());
            err.clear();
        }
        if (!why.empty()) basalt::log::info("basalt serve", "gdn fold: off with %s", why.c_str());
    }
    if (pipe_batch_on && o.batch > 0 && !turns) {   // chain B's slot windows: the same slot sessions on each stage
        for (size_t k = 0; k < 2; ++k) {
            std::vector<basalt::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            basalt::core::Verifier& vk = stage_verb((int) k);
            const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, err)) {
                basalt::log::error("basalt serve", "slots, chain B stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
    }
    for (int st = 0; st < n_stages && n_stages > 1; ++st) {
        split_drive.plan[st] = stage_ver(st).plan_sink();
        if (pipe_batch_on) split_drive_b.plan[st] = stage_verb(st).plan_sink();
    }
    // each stage's verifier takes its own side's graph room (side st = stage st, its card's cache); kv_side() hands out
    // pointers into stage_evicted, so it is sized here before the lambdas can call it
    stage_evicted.assign(stages.size(), {});
    for (int st = 1; st < n_stages; ++st) {
        const int side = st;
        stage_ver(st).graph_room = [this, side](uint64_t bytes, std::string& e) { return graph_room_side(kv_side(side), bytes, e); };
        stage_verb(st).graph_room = [this, side](uint64_t bytes, std::string& e) { return graph_room_side(kv_side(side), bytes, e); };
        stage_ver(st).lora_graph_room = [this, side](uint64_t bytes, std::string& e) { return lora_graph_room_side(side, bytes, e); };
        stage_verb(st).lora_graph_room = stage_ver(st).lora_graph_room;
        stage_ver(st).lora_graph_done = [this, side] { lora_graph_sync(side); };
        stage_verb(st).lora_graph_done = stage_ver(st).lora_graph_done;
    }
    // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
    win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
    win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
    return 0;
}

// Looped Qwen4 / FN: the loop file once per stage device (it must run the depth's passes over the core flags.cpp read from its header),
// the loop-back rows every stage reads and writes (mapped, portable, the hand-off's layout), the seat table, and what the
// conversations of this loop are tied to.
bool Engine::loop_setup(std::string& e) {
    std::vector<uint8_t> file;
    {
        std::ifstream f(o.loop_file, std::ios::binary | std::ios::ate);
        if (!f) { e = "cannot read the loop file " + o.loop_file; return false; }
        file.resize((size_t) f.tellg());
        f.seekg(0);
        if (!f.read((char*) file.data(), (std::streamsize) file.size())) { e = "cannot read the loop file " + o.loop_file; return false; }
    }
    loop_p1_ = basalt::core::exp_flag("loop_p1", 0) != 0;
    if (loop_p1_ && (bslot_ss.size() != 1 || o.loop_version != 1)) {
        e = "--exp loop_p1=1 runs the single-stage Qwen4 loop (version 1) only";
        return false;
    }
    const size_t n_dev = bslot_ss.size();
    loop_lent_ = !loop_p1_ && slot_lend_on && n_dev == 1 && bslot_ss[0][(size_t) o.batch].get_deleter().arena != nullptr;
    loop_devs_.assign(n_dev, basalt::kernels::LoopDev{});   // (no reallocation after: loop_dev points into it)
    loop_dev.clear();
    for (size_t k = 0; k < n_dev; ++k) {
        const basalt::core::OnDevice on(stage_device(k));
        // (the lazy loop: the header only; loop_wake loads the weights)
        if (!basalt::kernels::loop_upload(file.data(), file.size(), loop_devs_[k], e, nullptr, loop_p1_ || loop_lent_)) {
            e = "CUDA" + std::to_string(stage_device(k)) + ": " + e;
            return false;
        }
        if (loop_devs_[k].passes != o.loop_depth) {
            e = "the loop file runs " + std::to_string(loop_devs_[k].passes) + " passes, not --loop-depth " + std::to_string(o.loop_depth);
            return false;
        }
        if (loop_devs_[k].semantics != o.loop_version || loop_devs_[k].core_start != o.loop_core_lb || loop_devs_[k].core_end != o.loop_core_hi) {
            e = "the loop file's header changed since the flags were read";
            return false;
        }
        {   // --exp loop_exit=1|2 (Adaptive-Looped: exit select | measure), loop_tau1/loop_tau2; syndrome counts with BASALT_LOOP_SYN_DUMP
            const int mode = (int) basalt::core::exp_flag("loop_exit", 0);
            const char* dump = std::getenv("BASALT_LOOP_SYN_DUMP");
            if (!basalt::kernels::loop_exit_setup(loop_devs_[k], mode, (float) basalt::core::exp_flag("loop_tau1", 2.536153),
                                                  (float) basalt::core::exp_flag("loop_tau2", 2.607781), dump != nullptr && *dump != 0, e))
                return false;
            if (mode != 0 && k == 0)
                basalt::log::info("basalt serve", "loop: per-token exit %s, tau %.6f %.6f%s", mode == 1 ? "select" : "measure only",
                                  (double) loop_devs_[k].tau1, (double) loop_devs_[k].tau2, loop_devs_[k].syn_hist ? ", syndrome counts on" : "");
        }
        loop_dev.push_back(&loop_devs_[k]);
        size_t fb = 0, tb = 0;
        basalt::core::gpu_mem_info(&fb, &tb);
        basalt::log::info("basalt serve", "loop: %s (%zu MiB, %d passes) on CUDA%d; %.2f GiB free", o.loop_file.c_str(), file.size() >> 20,
                          loop_devs_[k].passes, stage_device(k), (double) fb / 1073741824.0);
    }
    const size_t bytes = (size_t) basalt::kernels::kVerifyMaxT * (size_t) basalt::core::Verifier::handoff_floats(g) * sizeof(float);
    // the stage of the core's last layer writes them, the stage of its first layer reads them
    auto stage_of = [&](int64_t l) {
        size_t k = 0;
        while (k < split_at.size() && l >= split_at[k]) ++k;
        return k;
    };
    // (loop_p1: one stage, whose pieces keep their rows: no loop-back rows)
    float* back = loop_p1_ ? nullptr : link_rows(stage_device(stage_of(o.loop_core_hi - 1)), stage_device(stage_of(o.loop_core_lb)), bytes, loop_back_host_);
    if (back == nullptr && !loop_p1_) {
        e = "the loop-back rows could not be allocated";
        return false;
    }
    loop_back_ = back;
    const int n_sessions = (int) bslot_ss[0].size() - o.batch;   // per stage: seats * (depth - 1)
    seat_holder_.assign(loop_p1_ ? 0 : (size_t) n_sessions / (size_t) (o.loop_depth - 1), -1);
    seat_of_.assign((size_t) o.batch, -1);
    char id[128];
    std::snprintf(id, sizeof id, "loop depth=%d size=%zu hash=%016llx", o.loop_depth, file.size(),
                  (unsigned long long) basalt::core::conversation_store_hash(file.data(), file.size(), 1));
    loop_identity_ = id;
    loop_depth = o.loop_depth;
    if (loop_lent_) {
        loop_file_ = std::move(file);
        basalt::log::info("basalt serve", "loop: in host memory until a looped request; its VRAM is the expert cache's again after %.0f s without one",
                          basalt::core::exp_flag("loop_idle_s", 120));
    }
    if (loop_p1_) {
        basalt::log::info("basalt serve", "loop: commit_p1 (no loop seats); lazy: %zu MiB of weights + the verifier's buffers taken by the "
                          "first looped request, given back after %.0f s without one", file.size() >> 20, basalt::core::exp_flag("loop_idle_s", 120));
        loop_file_ = std::move(file);
        // the looped pieces' graphs in the LoRA arena too (no arena on the card: the cache's room, as a plain window's graphs)
        const int dev0 = stage_device(0);
        ver.loop_graph_room = [this, dev0](uint64_t bytes, std::string& ge) {
            if (!basalt::kernels::lora_arena_state(dev0).on) return graph_room(bytes, ge);
            if (basalt::kernels::lora_arena_graph_room(dev0, bytes, "looped-graphs", &ge)) return true;
            loop_refuse(loop_busy_refusal("the looped window's graphs on CUDA" + std::to_string(dev0), ge));   // (a refusal: the request ends, the engine serves on)
            return false;
        };
        ver.loop_graph_release = [dev0](uint64_t bytes) {
            if (basalt::kernels::lora_arena_state(dev0).on) basalt::kernels::lora_arena_graph_release(dev0, bytes, "looped-graphs");
        };
    }
    basalt::log::info("basalt serve", "loop: depth %d, %zu seat%s, %s; loop-back rows %s", loop_depth, seat_holder_.size(),
                      seat_holder_.size() == 1 ? "" : "s", id, loop_back_host_ == nullptr ? "in VRAM (peer to peer)" : "in mapped host memory");
    return true;
}

// The lazy loop with seats (loop_lent_, slot lending on): the first looped request maps the loop file's and the verifier's range and the loop
// sessions' out of the expert cache's tail, as a lent slot wakes; loop_lend gives them back.  The addresses never move.  Refused (a prompt
// read borrows the tail, or the cache is at its floor) nothing stays mapped and the request waits or ends (loop_short).
bool Engine::loop_wake_lent(std::string& e) {
    const auto t0 = Clock::now();
    const basalt::core::OnDevice on(stage_device(0));
    const int64_t before = xcache.slots();
    loop_short = false;
    loop_short_why.clear();
    kv_short = false;
    loop_awake_ = true;   // (slot_wake asks for it)
    bool ok = true;
    if (!loop_range_.valid()) {
        ok = loop_range_.open({loop_file_.size(), ver.loop_mem_bytes()}, 1, 1, e);
        loop_room_.max_cells = 1;
        loop_room_.kv_extra = {&loop_range_};
    }
    ok = ok && kv_fit(loop_room_, 1, e, true) &&
         basalt::kernels::loop_upload(loop_file_.data(), loop_file_.size(), loop_devs_[0], e, loop_range_.array(0)) &&
         ver.loop_mem(loop_range_.array(1), e);
    for (int i = o.batch; ok && i < (int) bslot_ss[0].size(); ++i) ok = slot_wake(i, e);
    if (!ok) {
        const bool room = kv_short;
        std::string le;
        if (!loop_lend(le) && !le.empty()) basalt::log::warn("basalt serve", "loop: %s", le.c_str());
        kv_short = room;
        e = loop_busy_refusal("the loop's memory on CUDA" + std::to_string(stage_device(0)), e);
        loop_refuse(e);
        basalt::log::warn("basalt serve", "%s", e.c_str());
        return false;
    }
    basalt::log::info("basalt serve", "loop: loaded for a looped request in %.1f ms, the expert cache %lld -> %lld slots",
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) before, (long long) xcache.slots());
    return true;
}

bool Engine::loop_lend(std::string& e) {
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return false;   // (the cache cannot move now: loop_tick comes again)
    if (!kv_drain(e)) return false;
    loop_awake_ = false;   // (from here the next looped request puts back whatever went)
    for (int i = o.batch; i < (int) bslot_ss[0].size(); ++i) {
        const basalt::core::SessionState& u = slot_state(i);
        const int64_t backed = basalt::core::session_kv_cells(u);
        if (backed <= 0) continue;
        const int64_t held = u.host_lease ? (int64_t) u.host_lease->pages().size() * basalt::core::SharedKvPages::cells_per_page : 0;
        if (!slot_lend(i, std::min(held, backed), e)) return false;
    }
    ver.loop_unload();   // (its graphs too)
    if (!kv_release(loop_room_, 0, e, false, true)) return false;
    regrow_due_ = true;
    return true;
}

// --exp loop_p1 (lazy): the loop's device memory is taken by the first looped request (loop_bind, a looped window, a looped read) and
// given back by loop_tick after --exp loop_idle_s seconds without one: the weights on the stage's card and the verifier's buffers (its
// looped graphs go with them).  The prompt path's snapshot scratch is taken by its first looped read and given back here too.
bool Engine::loop_wake(std::string& e) {
    loop_used_ = Clock::now();
    if (loop_awake_ || !(loop_p1_ || loop_lent_)) return true;
    if (loop_lent_) return loop_wake_lent(e);
    const auto t0 = Clock::now();
    const int dev = stage_device(0);
    const basalt::core::OnDevice on(dev);
    size_t f0 = 0, f1 = 0, tb = 0;
    basalt::core::gpu_mem_info(&f0, &tb);
    void* w = nullptr;
    void* vb = nullptr;
    std::string fail_why;   // the final message (refused: loop_busy_refusal's "loop: model_busy: ...")
    const auto undo = [&](bool refused) {
        ver.loop_unload();
        std::string e2;
        (void) basalt::kernels::loop_upload(loop_file_.data(), loop_file_.size(), loop_devs_[0], e2, nullptr, true);
        for (void* p : {vb, w})
            if (p != nullptr) loop_mem_arena_ ? basalt::kernels::lora_arena_free(dev, p) : (void) cudaFree(p);
        (void) cudaGetLastError();
        e = refused ? fail_why : "loop: loading for a looped request: " + fail_why;
        if (refused) loop_refuse(e);
        basalt::log::error("basalt serve", "%s", e.c_str());
        return false;
    };
    // from the LoRA arena (its idle adapters go first; the reclaim below gives the loop back when another owner needs the room and no looped
    // window ran for 5 s), else (no arena on this card) plain device memory
    loop_mem_arena_ = basalt::kernels::lora_arena_state(dev).on;
    loop_short = false;
    loop_short_why.clear();
    const auto reclaim = [this](int, uint64_t) -> uint64_t {   // (asleep: the graphs' kept charge only)
        uint64_t held = 0;
        if (loop_awake_) {
            if (Clock::now() - loop_used_ < std::chrono::seconds(5)) return 0;
            held = loop_file_.size() + ver.loop_mem_bytes();
            loop_sleep("the arena wanted the room");
        }
        return held + ver.lp_drop_kept();
    };
    std::string ue;
    const auto take = [&](uint64_t bytes) -> void* {
        if (loop_mem_arena_) return basalt::kernels::lora_arena_alloc(dev, bytes, "looped", &ue, reclaim);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { (void) cudaGetLastError(); ue = "no device memory"; return nullptr; }
        return p;
    };
    if ((w = take(loop_file_.size())) == nullptr) {
        fail_why = loop_busy_refusal("the loop's weights on CUDA" + std::to_string(dev), ue);
        return undo(true);
    }
    if (!basalt::kernels::loop_upload(loop_file_.data(), loop_file_.size(), loop_devs_[0], ue, w)) {
        fail_why = ue;
        return undo(false);
    }
    if ((vb = take(ver.loop_mem_bytes())) == nullptr) {
        fail_why = loop_busy_refusal("the verifier's buffers on CUDA" + std::to_string(dev), ue);
        return undo(true);
    }
    if (!ver.loop_mem(vb, ue)) {
        fail_why = ue;
        return undo(false);
    }
    loop_mem_ = {w, vb};
    loop_awake_ = true;
    basalt::core::gpu_mem_info(&f1, &tb);
    basalt::log::info("basalt serve", "loop: loaded on CUDA%d for a looped request (weights %.1f MiB + buffers %.1f MiB; %.1f MiB of VRAM), %.0f ms",
                      dev, (double) loop_file_.size() / 1048576.0, (double) ver.loop_mem_bytes() / 1048576.0,
                      ((double) f0 - (double) f1) / 1048576.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

void Engine::loop_sleep(const char* why) {
    if (!loop_held()) return;
    if (loop_lent_) {
        const auto t0 = Clock::now();
        std::string le;
        if (loop_lend(le))
            basalt::log::info("basalt serve", "loop: unloaded (%s) in %.1f ms, the expert cache takes its VRAM", why,
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        else if (!le.empty()) {
            loop_used_ = Clock::now();   // (once more after the idle time)
            basalt::log::warn("basalt serve", "loop: not unloaded: %s", le.c_str());
        }
        return;
    }
    const int dev = stage_device(0);
    const basalt::core::OnDevice on(dev);
    (void) cudaDeviceSynchronize();
    size_t f0 = 0, f1 = 0, tb = 0;
    basalt::core::gpu_mem_info(&f0, &tb);
    ver.loop_unload();
    loop_p1_release();
    std::string e;
    (void) basalt::kernels::loop_upload(loop_file_.data(), loop_file_.size(), loop_devs_[0], e, nullptr, true);   // (the header stays)
    for (void* p : loop_mem_) loop_mem_arena_ ? basalt::kernels::lora_arena_free(dev, p) : (void) cudaFree(p);
    loop_mem_.clear();
    loop_awake_ = false;
    basalt::core::gpu_mem_info(&f1, &tb);
    basalt::log::info("basalt serve", "loop: unloaded (%s): %.1f MiB of CUDA%d back", why, ((double) f1 - (double) f0) / 1048576.0, dev);
}

void Engine::loop_tick() {
    if (loop_held() && Clock::now() - loop_used_ > std::chrono::duration<double>(basalt::core::exp_flag("loop_idle_s", 120))) loop_sleep("idle");
}

void Engine::loop_free() {
    if (loop_lent_) ver.loop_unload();   // (its ranges go with the engine)
    else loop_sleep("stop");
    (void) ver.lp_drop_kept();   // (the graphs' charge the sleep kept)
    for (size_t k = 0; k < loop_devs_.size(); ++k) {
        const basalt::core::OnDevice on(stage_device(k));
        (void) cudaDeviceSynchronize();
        basalt::kernels::loop_free(loop_devs_[k]);
    }
    loop_devs_.clear();
    loop_dev.clear();
    if (loop_back_host_ != nullptr) { cudaFreeHost(loop_back_host_); loop_back_host_ = nullptr; }
    loop_back_ = nullptr;
}

int Engine::capture_windows() {

    ver.graph_room = [this](uint64_t bytes, std::string& e) { return graph_room(bytes, e); };
    ver_b.graph_room = [this](uint64_t bytes, std::string& e) { return graph_room(bytes, e); };
    ver.lora_graph_room = [this](uint64_t bytes, std::string& e) { return lora_graph_room_side(0, bytes, e); };
    ver_b.lora_graph_room = ver.lora_graph_room;
    ver.lora_graph_done = [this] { lora_graph_sync(0); };
    ver_b.lora_graph_done = ver.lora_graph_done;
    // every solo window width's graph is captured before READY, not by the first request that needs it
    if (o.serve && stages.empty() && !ver.warm_graphs(err)) {
        basalt::log::error("basalt serve", "capturing the verify windows failed: %s", err.c_str());
        return 1;
    }
    // `o.spec` can size a packed verifier, but serving feeds one sequence per segment (including deferred prompt rows).
    S = o.serve ? std::min(o.spec, basalt::kernels::kVerifySegMaxT) : o.spec;
    // the MTP's windows: the chain (kMtpChainMax) bounds them and suffixes go up to S; a wide --spec leaves the
    // rows above the chain's window to the lookup
    S_mtp = std::min(o.mtp_max_t > 0 ? o.mtp_max_t : S, std::min(S, basalt::core::kMtpChainMax));
    if (S < o.spec)
        basalt::log::info("basalt serve", "spec=%d limited to %d rows per sequence (%d MTP drafts max)", o.spec, S,
                          mtp_on ? S_mtp - 1 : 0);
    if (mtp_on && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
    if (dm_on) {   // one MTP draft per round, its pre-head hidden captured for the block: in the graphs before prewarm
        mtp.set_max_drafts(1);
        mtp.set_capture_hidden(true);
    }
    if (mtp_on && !mtp.prewarm(err)) {
        basalt::log::error("basalt serve", "capturing the draft graphs failed: %s", err.c_str());
        return 1;
    }
    if (dm_on) {   // the block's draft graphs: one per session's rings, the MTP's T1 outputs beside them
        dmtp.set_draft_sources(mtp.draft_tok_dev(), mtp.draft_prob_dev(), mtp.draft_hidden());
        if (!dmtp.prewarm(err)) {
            basalt::log::error("basalt serve", "capturing the dmtp draft graphs failed: %s", err.c_str());
            return 1;
        }
    }
    ple_table.rearm_keepalive();   // a long load must not lapse the SSD keep-alive window before the first request
    std::printf("INFO %s\n", basalt::program::spill_words(tier_spill).c_str());   // experts only the file holds
    basalt::core::LoadProgress::complete();   // the weights bar ends before the engine says ready

    rounds = 0;
    // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images and videos.  The
    // file is one or more basalt-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
    // order, one per picture and one per two-frame video group; each record's rows go to its run of <|image_pad|> or
    // <|video_pad|> tokens, whose M-RoPE positions are Qwen3-VL's (mrope_positions.hpp): t = p, h = p + y,
    // w = p + x, and the text after the run continues at p + max(nx, ny).
    mrope_identity = true;

    // ---- VRAM <reserve_mib>, between requests, only with --vram-elastic.  It shrinks the expert cache until that
    // much VRAM is free for other programs, or grows it back towards its full size when more than that is free.
    // Never on its own: only this command (the server's POST /v1/vram) moves it.  A shrink gives back the cache's
    // last segments: the experts in their slots become CPU misses, as any expert outside the cache is (no output
    // changes beyond what a smaller cache decodes; in the resident RAM mode each is first copied to a RAM home),
    // the prompt path's loan moves down to the end of what is left
    // (a smaller chunk when it no longer fits).  A grow maps them again and puts each slot's expert back (or, when
    // the adaptive tier already brought that one back, the most-routed missing expert of the same layer); the
    // adaptive tier carries on from there.
    chunk_full = o.prefill_chunk;              // the loan's chunk with the whole cache

    // ---- the elastic KV (core::kElasticKvBase): a session's K/V pools back their cells on demand, out of the expert
    // cache's tail.  `kv_fit` backs `cells` of a session before anything writes them: the work in flight lands,
    // the cache gives back its last segments (their experts become CPU misses, read from their RAM copies), and the
    // pools map that VRAM, zeroed.  `kv_release` gives a session's cells past `cells` back and the cache maps its
    // tail again, each returned slot refilled from RAM.  Both run between windows, never inside one.
    // a request's room past its prompt, and each later step (batch slots: a smaller step, as their base)
    kKvGrowCells = kv_grow_cells(o.batch);
    kv_moves = 0;

    kv_short = false;   // the last kv_fit refused: the cells would take the cache below its floor
    kv_keep_routed = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
