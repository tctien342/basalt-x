#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "peer_coverage.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

int Verifier::tile_type(int64_t l) const {
    // NVFP4: CUDA0's groups run on the tiles whichever tier the window's other experts sit in (the CPU share runs the q8_1
    // dot on its own rows). Beside a peer card or a layer split's stage, CUDA0 keeps the tiles for the all-resident graph.
    const int t = tile_format(l);
    const bool alone = peer_ == nullptr && xpeers_.empty() && lb_ == 0 && (le_ < 0 || le_ == g_->n_layers);
    return t == 40 && !(ar_on() || alone) ? 0 : t;
}

int Verifier::tile_format(int64_t l) const {
    if (g_ == nullptr || g_->dense() || l < 0) return 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native || (size_t) l >= lay.fmt.size() || lay.has_per_expert(l)) return 0;
    const auto& f = lay.fmt[(size_t) l];
    if (f.n_embd != 2048 || (f.n_ff != 512 && f.n_ff != 256) || f.up_type != f.gu_type || f.d_type != f.gu_type) return 0;
    const basalt::kernels::NativeExpertLayout L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    if (f.gu_type == 40 && L.bytes == basalt::kernels::moe::tail_offset(2048, (int) f.n_ff) + 16) return 40;
    if (f.gu_type == 46 && L.bytes == lay.blob_bytes(l)) return 46;
    return 0;
}
using namespace verify_detail;

// The staged copies of the last batch window, in ns: [layer * 2] the copy's start and [layer * 2 + 1] its end (0: none this window)
bool Verifier::link_stamps(std::vector<unsigned long long>& out) {
    if (link_st_ == nullptr) return false;
    out.assign((size_t) (le_ - lb_) * 2, 0);
    const OnDevice on_device(device_);
    return cudaMemcpy(out.data(), link_st_, out.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool Verifier::dm_init(std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const char* why = nullptr;
    peer_only_tail_ = false;
    bool needs_coverage = false;
    bool fine = false;   // the planner is off because nothing needs it
    const bool peers = peer_ != nullptr || !xpeers_.empty();
    // an EXL3/STQ pack: the float-row layers (CPU warm-up and the peer's EXL3 product)
    const bool float_rows = std::any_of(lay.fmt.begin(), lay.fmt.end(), [](const basalt::kernels::cpu::NativeFmt& f) {
        return f.gu_act == basalt::kernels::cpu::kNativeActF32;
    });
    const int64_t layer_end = le_ < 0 ? g.n_layers : le_;
    // a split stage's slot table covers its own cache, and the upload reads every layer's slot ids, so a width the
    // grouped kernels take on one card stays off here. 640-wide layers still join, as they do on a peer.
    const bool split = lb_ != 0 || layer_end != g.n_layers;
    // a window's rows: the same on one card and beside a peer (the peer's groups run in tiles), kDmCap entries at most
    const int rows = (std::min)((int) kVerifyDmMaxRows, (int) (kDmCap / (std::max)((int64_t) 1, ss_->k)));
    // A model that starts with every expert of its card in VRAM runs the zero-doorbell graph and takes the tail once
    // some leave (refresh_ar), so its tail is built here all the same; beside a peer card the experts that leave are the
    // ones the peer holds copies of, and the tail brings the head and mixer splits with it.  A stage of a layer split
    // keeps the host-planned doorbell graph for those windows, and a forced zero-doorbell graph never leaves.
    const bool leaves = !split && !ar_forced_;
    if (!lay.native) why = "the experts are not a native pack";
    else if (all_resident_ && !leaves) { why = "every expert is resident"; fine = true; }
    else if (hits_.h_res == nullptr) why = "no host residency table";
    else if ((int64_t) std::min(max_t_, rows) * ss_->k > kDmCap) why = "the window is too large";   // (a batch window of more rows than a segment runs the host-planned tail)
    for (int64_t l = 0; why == nullptr && l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        // A host-planned miss can run on the GPU over PCIe. The device plan always sends it to the CPU,
        // whose Q5_K dot rounds differently. Keep these pairs on the host plan unless both cards cover the model.
        if (f.d_type == 13 && (f.gu_type == 8 || f.gu_type == 13)) needs_coverage = true;
        if (!dec_moe_layer_ok(f, peers || split)) why = "an expert format the kernels do not cover";
        // a split stage with no peer keeps the 640-wide tail: its slot table covers its own cache. NVFP4 2048 x 512
        // joins when a peer card is present.
        else if (split && !peers && f.n_ff != 640) why = "an expert format the kernels do not cover";
        // mixed-rate EXL3/STQ layers (v8 descriptors) have no peer device product yet
        else if (peers && f.gu_act == basalt::kernels::cpu::kNativeActF32 &&
                 (lay.has_per_expert(l) || !basalt::kernels::exl3_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)))
            why = "mixed-rate EXL3/STQ layers stay on the host-planned tail";
    }
    if (why == nullptr && needs_coverage) {
        if (basalt::models::qwen4exp::shape_index() != basalt::models::qwen4exp::kA3bShape ||
            split || all_resident_ || peer_ == nullptr || !xpeers_.empty() || route_prior_ > 0.0f || route_tail_skip_ > 0 ||
            !peer_coverage(hits_.h_res, peer_->residency(), (size_t) g.n_layers * g.n_expert)) {
            why = "these Q5_K down pairs require full two-card residency with standard routing";
            fine = true;
        } else if (kv_loan_expected_) {
            // Even after a fallback the graph allocations change how many expert slots a KV grow takes.
            // Keep the host plan from the start when the configured context already needs a loan.
            why = "the configured KV needs room from the expert cache";
            fine = true;
        } else {
            peer_only_tail_ = true;
        }
    }
    if (why != nullptr) {
        if (fine) basalt::log::info("basalt verify", "the device-planned MoE tail is not needed: %s", why);
        else if (all_resident_ && lay.native) basalt::log::info("basalt verify", "the device-planned MoE tail is off: %s (every expert is resident)", why);
        else basalt::log::warn("basalt verify", "the device-planned MoE tail is off: %s", why);
        if (route_tail_skip_ > 0) basalt::log::info("basalt verify", "route-tail-skip is off: it needs the device-planned MoE tail");
        if (route_prior_ > 0.0f) basalt::log::info("basalt verify", "route-prior is off: it needs the device-planned MoE tail");
        route_tail_skip_ = 0;
        route_prior_ = 0.0f;
        return true;
    }
    DecMoe* d = new DecMoe;
    dm_ = d;
    // the counts of the kernels that leave out light experts (can_pick), now: a full card has no room for them later
    if (has_modes() && ss_->k == kTrimOwn && !route_trim_ready(err)) return false;
    // the tail holds every row of the windows this verifier takes (max_t_), up to its own cap; a window of more rows
    // than the tail holds stays host-planned (stage_batch), and the mixer split stays whole on CUDA0 instead of
    // cutting its rows below kDmMixMaxT (gs_init)
    dm_rows_ = std::min(max_t_, rows);
    if (allow_series_) series_rows_ = basalt::models::qwen4exp::series::rows(dm_rows_, solo_max_t());
    const int64_t LE = g.n_layers * g.n_expert, N = g.n_embd, T = dm_rows_, K = ss_->k;
    // the entries' rows the peer and the CPU write: a max-thinking window's wide layers fill kDmCap of them
    const int64_t KR = wide_k_ > 0 ? std::max<int64_t>(K, (kDmCap + T - 1) / T) : K;
    d->rings = le_ - lb_;
    d->x_stride = (size_t) (T * N);
    d->xq_stride = (size_t) (T * (N / 32) * 36);
    d->xh_stride = basalt::kernels::dec_moe_xh_bytes((int) N) / (size_t) kVerifyDmMaxRows * (size_t) T;
    // --exp dm_numa=1: what the peer polls and reads on its node, the rows CUDA0's combine reads on CUDA0's; a buffer
    // that cannot be placed so is allocated as before (mapped below sees it set and keeps it)
    if (basalt::core::exp_flag("dm_numa", 0) != 0 && peer_ != nullptr && peer_->valid()) {
        const int n0 = device_numa_node(device_), n1 = device_numa_node(peer_->device());
        (void) mapped_node((size_t) d->rings * sizeof(DmRing), n1, (void**) &d->h_ring, (void**) &d->m_ring, &d->numa_ring);
        (void) mapped_node((size_t) d->rings * d->xq_stride, n1, (void**) &d->h_xq, (void**) &d->m_xq, &d->numa_xq);
        (void) mapped_node(256, n1, (void**) &d->h_w, (void**) &d->m_w, &d->numa_w);
        (void) mapped_node((size_t) (T * KR * N) * 4, n0, (void**) &d->h_rows, (void**) &d->m_rows, &d->numa_rows);
        basalt::log::info("basalt verify", "dm_numa: peer rows on node %d (%s), rings/q8 rows/doorbells on node %d (%s %s %s)",
                          n0, d->numa_rows ? "bound" : "default", n1, d->numa_ring ? "bound" : "default",
                          d->numa_xq ? "bound" : "default", d->numa_w ? "bound" : "default");
    }
    bool ok = cudaMalloc((void**) &d->res0, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->res1, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->plan, sizeof(DmPlan)) == cudaSuccess &&
              cudaMalloc((void**) &d->ctr, 64) == cudaSuccess && cudaMemset(d->ctr, 0, 64) == cudaSuccess &&
              cudaMemset(d->res1, 0xff, (size_t) LE * 4) == cudaSuccess &&
              (d->numa_ring || mapped((size_t) d->rings * sizeof(DmRing), (void**) &d->h_ring, (void**) &d->m_ring)) &&
              mapped((size_t) d->rings * d->x_stride * 4, (void**) &d->h_x, (void**) &d->m_x) &&
              (!has_modes() || mapped((size_t) d->rings * kDmCap * 4, (void**) &d->h_wish, (void**) &d->m_wish)) &&
              (!pick_weights_ || mapped((size_t) d->rings * kDmCap * 4, (void**) &d->h_pw, (void**) &d->m_pw)) &&
              (d->numa_xq || mapped((size_t) d->rings * d->xq_stride, (void**) &d->h_xq, (void**) &d->m_xq)) &&
              (d->numa_w || mapped(256, (void**) &d->h_w, (void**) &d->m_w)) &&
              (d->numa_rows || mapped((size_t) (T * KR * N) * 4, (void**) &d->h_rows, (void**) &d->m_rows)) &&
              cudaMalloc(&d->vscr, dec_moe_vram_scratch_bytes((int) lay.fmt[0].n_ff)) == cudaSuccess &&
              cudaMalloc((void**) &d->vsync, (kDmCap + 1) * 4) == cudaSuccess &&
              cudaMemset(d->vsync, 0, (kDmCap + 1) * 4) == cudaSuccess &&
              cudaMalloc(&d->xq_pub, d->xq_stride) == cudaSuccess &&
              cudaMalloc((void**) &d->pub, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMemset(d->pub, 0, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMalloc((void**) &d->cseen, kDmSeenWords * 4) == cudaSuccess && cudaMemset(d->cseen, 0, kDmSeenWords * 4) == cudaSuccess &&
              mapped((size_t) kVerifyDmMaxRows * kDmWordStride * 4, (void**) &d->h_cw, (void**) &d->m_cw) &&
              cudaMalloc((void**) &d->landed, (size_t) (d->rings + 1) * 4) == cudaSuccess &&
              cudaMemset(d->landed, 0, (size_t) (d->rings + 1) * 4) == cudaSuccess;
    if (ok && cudaHostAlloc((void**) &d->landed_pin, DecMoe::kPinSlots * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->landed_pin = nullptr;
    }
    d->vram = -1;
    if (ok && hits_.slot_off != nullptr && hits_.n_slots > 0)
        ok = cudaMalloc((void**) &d->slot_off, (size_t) hits_.n_slots * 8) == cudaSuccess &&
             basalt::core::device_copy(d->slot_off, hits_.slot_off, (size_t) hits_.n_slots * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok)
        ok = cudaMalloc((void**) &d->ptab0, (size_t) LE * 8) == cudaSuccess &&
             cudaMemset(d->ptab0, 0, (size_t) LE * 8) == cudaSuccess &&
             basalt::kernels::dec_moe_table_load(cs_);   // dm_sync's table puts on the window's stream
    if (ok && diagnostics().wait_stats)
        ok = cudaMalloc((void**) &d->wstat, kDmStatWords * 8) == cudaSuccess &&
             cudaMemset(d->wstat, 0, kDmStatWords * 8) == cudaSuccess;
    if (ok && (route_tail_skip_ > 0 || route_prior_ > 0.0f))
        ok = cudaMalloc((void**) &d->route_counts, 8 * 8) == cudaSuccess && cudaMemset(d->route_counts, 0, 8 * 8) == cudaSuccess;
    if (!ok) { err = "verify: device-planned MoE buffers"; return false; }
    d->rows_words = (size_t) (T * KR * N);
    d->tags = d->wstat == nullptr;
    d->pexl = float_rows && peers;
    d->shadow0.assign((size_t) LE, INT32_MIN);
    d->shadow1.assign((size_t) LE, -1);
    d->pin_stride = (size_t) LE * 24;   // [res0 | ptab0 | res1 | ptab1] per slot
    if (cudaHostAlloc((void**) &d->pin, d->pin_stride * DecMoe::kPinSlots, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->pin = nullptr;
    }
    // the warm-ups' predictors, quantized once: every layer's router in int8 for the peer's, in 4-bit for the CPU pool's
    // the CPU warm-up is for layers with q8 activation rows
    const bool cpu_warm = warm_pool_ != nullptr && warm_src_ != nullptr && K <= 16 && !float_rows &&
                          std::all_of(lay.fmt.begin(), lay.fmt.end(), [&](const basalt::kernels::cpu::NativeFmt& f) {
                              return f.bytes == lay.fmt[0].bytes && f.down_off == lay.fmt[0].down_off;
                          });
    std::vector<int8_t> rq_h;
    std::vector<float> rs_h;
    std::vector<uint8_t> rq4_h;
    std::vector<float> rs4_h;
    const bool peer_on = peer_ != nullptr && peer_->valid();
    const bool codes_ok = (cpu_warm || peer_on) &&
                          router_codes(*wt_, g, peer_on ? &rq_h : nullptr, peer_on ? &rs_h : nullptr,
                                       cpu_warm ? &rq4_h : nullptr, cpu_warm ? &rs4_h : nullptr);
    const bool router_ok = peer_on && codes_ok;
    if (peer_ != nullptr && peer_->valid()) {
        const OnDevice on(peer_->device());
        d->pdev = peer_->device();
        std::vector<NativeExpertLayout> ls((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            ls[(size_t) l] = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
            d->pq2 |= f.gu_type == 42;
        }
        // the tensor-core experts: every layer NVFP4 2048 x 512 on the tiles (the main card's tile format), on every peer card
        // that holds their kernel; the rows are then f16 for all of them
        bool tile_all = !d->pq2 && dec_moe_peer_tile_ok();
        for (int64_t l = 0; tile_all && l < g.n_layers; ++l) tile_all = tile_format(l) == 40;
        for (PeerExperts* xpe : xpeers_) {
            if (!tile_all || xpe == nullptr || !xpe->valid()) continue;
            const OnDevice onx(xpe->device());
            tile_all = dec_moe_peer_tile_ok();
        }
        d->ptile = tile_all;
        d->pblocks = dec_moe_peer_blocks(d->pq2, d->ptile, false, d->pexl);
        if (d->ptile && !mapped((size_t) d->rings * d->xh_stride, (void**) &d->h_xh, (void**) &d->m_xh)) {
            err = "verify: device-planned MoE f16 rows";
            return false;
        }
        ok = d->pblocks > 0 && cudaStreamCreateWithFlags(&d->ps, cudaStreamNonBlocking) == cudaSuccess &&
             basalt::kernels::dec_moe_table_load(d->ps) &&
             cudaMalloc((void**) &d->ptab, (size_t) LE * 8) == cudaSuccess &&
             cudaMemset(d->ptab, 0, (size_t) LE * 8) == cudaSuccess &&
             cudaMalloc((void**) &d->lay, ls.size() * sizeof(NativeExpertLayout)) == cudaSuccess &&
             basalt::core::device_copy(d->lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMalloc(&d->pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
             cudaMemset(d->pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
             cudaMalloc((void**) &d->parr, 64) == cudaSuccess;
        d->tag = true;
        if (basalt::core::exp_flag("peer_stamps", 0) != 0 &&
            !mapped((size_t) d->rings * 2 * 8 * sizeof(unsigned long long), (void**) &d->h_st, (void**) &d->m_st))
            d->h_st = d->m_st = nullptr;
        d->st_log = d->h_st != nullptr;
        for (size_t i = 0; i < d->rows_words; ++i) ((volatile uint32_t*) d->h_rows)[i] = basalt::kernels::dec_moe_tag_word();
        if (!ok) { err = "verify: device-planned MoE peer buffers"; return false; }
        d->shadow1.assign((size_t) LE, INT32_MIN);
        // the EXL3 peer product runs on float rows: the ring's q8_1 rows are not published, so no L2 warm-up
        if (!d->pexl && (!router_ok || !warm_router(rq_h, rs_h, &d->rq, &d->rs)))
            basalt::log::warn("basalt verify", "the peer's L2 warm-up is off (a router the predictor does not cover)");
        // further peers: a window, ring and doorbell each; cards that hold several peers split their blocks
        std::vector<int> devs = {d->pdev};
        for (PeerExperts* xpe : xpeers_)
            if (xpe != nullptr && xpe->valid()) devs.push_back(xpe->device());
        auto sharing = [&](int dev) { return (int) std::count(devs.begin(), devs.end(), dev); };
        d->pblocks = std::max(1, d->pblocks / sharing(d->pdev));
        for (PeerExperts* xpe : xpeers_) {
            if (xpe == nullptr || !xpe->valid()) continue;
            if ((int) d->xp.size() == kDmMaxX) {
                basalt::log::warn("basalt verify", "the device plan serves %d further peers; the others' experts run on the CPU",
                                  kDmMaxX);
                break;
            }
            d->xp.emplace_back();
            DecMoe::XPeer& x = d->xp.back();
            x.peer = xpe;
            x.dev = xpe->device();
            {   // CUDA0 reads its residency
                const OnDevice on0(device_);
                ok = cudaMalloc((void**) &x.res, (size_t) LE * 4) == cudaSuccess &&
                     cudaMemset(x.res, 0xff, (size_t) LE * 4) == cudaSuccess &&
                     mapped((size_t) d->rings * sizeof(DmRing), (void**) &x.h_ring, (void**) &x.m_ring) &&
                     mapped(256, (void**) &x.h_w, (void**) &x.m_w);
            }
            {
                const OnDevice onx(x.dev);
                x.pblocks = std::max(1, dec_moe_peer_blocks(d->pq2, d->ptile, false, d->pexl) / sharing(x.dev));
                ok = ok && cudaStreamCreateWithFlags(&x.ps, cudaStreamNonBlocking) == cudaSuccess &&
                     basalt::kernels::dec_moe_table_load(x.ps) &&
                     cudaMalloc((void**) &x.ptab, (size_t) LE * 8) == cudaSuccess &&
                     cudaMemset(x.ptab, 0, (size_t) LE * 8) == cudaSuccess &&
                     cudaMalloc((void**) &x.lay, ls.size() * sizeof(NativeExpertLayout)) == cudaSuccess &&
                     basalt::core::device_copy(x.lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMalloc(&x.pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
                     cudaMemset(x.pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
                     cudaMalloc((void**) &x.parr, 64) == cudaSuccess;
                if (ok && router_ok && d->rq != nullptr) (void) warm_router(rq_h, rs_h, &x.rq, &x.rs);
            }
            x.shadow.assign((size_t) LE, INT32_MIN);
            if (!ok) { err = "verify: device-planned MoE buffers of a further peer"; return false; }
        }
    }
    if (d->pdev >= 0) {
        hs_init();
        if (!peer_only_tail_) gs_init();   // keep the recurrent state on the main card across planner changes
    }
    if (cpu_warm && codes_ok) {
        CpuWarm* w = new CpuWarm;
        w->rq = std::move(rq4_h);
        w->rs = std::move(rs4_h);
        w->n_expert = (int) g.n_expert; w->n_embd = (int) N; w->k = (int) K; w->src = warm_src_;
        w->pool = warm_pool_;
        w->bytes = lay.fmt[0].bytes;
        w->down_off = lay.fmt[0].down_off;
        w->logits.assign((size_t) kVerifyDmMaxRows * g.n_expert, 0.0f);
        d->warm = w;
    }
    std::string served;
    if (d->pdev >= 0) {
        served = ", the peer card served by a persistent kernel (" + std::to_string(d->pblocks) + " blocks";
        for (const DecMoe::XPeer& x : d->xp) served += ", then " + std::to_string(x.pblocks) + " on CUDA" + std::to_string(x.dev);
        served += ")";
        if (d->ptile) served += " on the 16-bit tiles";
    }
    basalt::log::info("basalt verify", "the MoE tail planned on the device%s%s", served.c_str(),
                 all_resident_ ? ", for the windows with experts out of VRAM" : "");
    if (d->warm != nullptr)
        basalt::log::info("basalt verify", "the CPU pool warms its likeliest next-layer expert between doorbells");
    return true;
}

void Verifier::dm_free() {
    DecMoe* d = dm_;
    if (d == nullptr) return;
    hs_free();
    gs_free();
    if (d->warm != nullptr) {
        warm_pool_->idle_stop();
        delete d->warm;
    }
    if (d->pdev >= 0) {
        const OnDevice on(d->pdev);
        if (d->ps) { cudaStreamSynchronize(d->ps); cudaStreamDestroy(d->ps); }
        for (void* p : {(void*) d->ptab, (void*) d->lay, d->pscr, (void*) d->parr, (void*) d->rq, (void*) d->rs})
            if (p) cudaFree(p);
    }
    for (DecMoe::XPeer& x : d->xp) {
        {
            const OnDevice on(x.dev);
            if (x.ps) { cudaStreamSynchronize(x.ps); cudaStreamDestroy(x.ps); }
            for (void* p : {(void*) x.ptab, (void*) x.lay, x.pscr, (void*) x.parr, (void*) x.rq, (void*) x.rs})
                if (p) cudaFree(p);
        }
        if (x.res) cudaFree(x.res);
        for (void* h : {(void*) x.h_ring, (void*) x.h_w})
            if (h) cudaFreeHost(h);
    }
    for (void* p : {(void*) d->res0, (void*) d->res1, (void*) d->plan, (void*) d->ctr, (void*) d->slot_off, d->vscr,
                    (void*) d->vsync, d->xq_pub, (void*) d->wstat,
                    (void*) d->ptab0, (void*) d->pub, (void*) d->cseen, (void*) d->landed,
                    (void*) d->route_counts})
        if (p) cudaFree(p);
    if (d->pin) cudaFreeHost(d->pin);
    if (d->landed_pin) cudaFreeHost(d->landed_pin);
    for (void* p : {(void*) d->xl_dy0, (void*) d->xl_zh0, (void*) d->xl_zhp})
        if (p) cudaFree(p);
    for (const DecMoe::XPeer& x : d->xp)
        if (x.xl_zh) cudaFree(x.xl_zh);
    if (d->h_xl_dy) cudaFreeHost(d->h_xl_dy);
    mapped_node_free(d->h_ring, d->numa_ring);
    mapped_node_free(d->h_xq, d->numa_xq);
    mapped_node_free(d->h_w, d->numa_w);
    mapped_node_free(d->h_rows, d->numa_rows);
    for (void* h : {d->numa_ring ? nullptr : (void*) d->h_ring, (void*) d->h_x, d->numa_xq ? nullptr : (void*) d->h_xq,
                    (void*) d->h_xh, d->numa_w ? nullptr : (void*) d->h_w, d->numa_rows ? nullptr : (void*) d->h_rows,
                    (void*) d->h_st, (void*) d->h_cw})
        if (h) cudaFreeHost(h);
    delete d;
    dm_ = nullptr;
}

// The routed-expert LoRA buffers (DecMoe::xl_*), once, at the first expert adapter: CUDA0's dy rows and every computing card's scratch
// (z: kDmCap * kDmXlMaxRank floats, then xh: kDmCap * n_ff), and the mapped dy rows the peer cards and the CPU pool write.  The adapter
// is registered (lora_xl_args) on each card here, outside any capture, and its geometry checked against the model's.
bool Verifier::dm_xl_alloc(std::string& err) {
    using namespace basalt::kernels;
    if (dm_ == nullptr) { err = "the stage has no device-planned MoE tail"; return false; }
    DecMoe& d = *dm_;
    const size_t H = (size_t) g_->n_embd, I = (size_t) basalt::kernels::cpu::expert_layout().fmt[0].n_ff, cap = (size_t) kDmCap;
    const size_t zh = cap * ((size_t) kDmXlMaxRank + I) * sizeof(float);
    size_t n_heat = 0;   // the heat counters of one adapter on a card: n_layers * n_expert (XlTables)
    auto geometry = [&](int dev) {
        XlTables t;
        try {
            if (!lora_xl_args(dev, t)) { err = "verify: no expert adapter is registered on CUDA" + std::to_string(dev); return false; }
        } catch (const std::exception& e) { err = "verify: expert adapter tables on CUDA" + std::to_string(dev) + ": " + e.what(); return false; }
        if (t.n_tab != 1) { err = "verify: one expert adapter at a time (CUDA" + std::to_string(dev) + " has " + std::to_string(t.n_tab) + ")"; return false; }
        if ((size_t) t.H != H || (size_t) t.I != I || t.rank <= 0 || t.rank % 16 != 0 || t.rank > kDmXlMaxRank) {
            err = "verify: the expert adapter's geometry (H " + std::to_string(t.H) + ", I " + std::to_string(t.I) + ", rank " +
                  std::to_string(t.rank) + ") does not fit the model's";
            return false;
        }
        n_heat = (size_t) t.n_layers * (size_t) t.n_expert;
        return true;
    };
    bool ok = geometry(device_) && (d.pdev < 0 || geometry(d.pdev));
    for (const DecMoe::XPeer& x : d.xp) ok = ok && geometry(x.dev);
    if (!ok) return false;              // (also on a later ADD: a second expert adapter is refused)
    if (d.xl_dy0 != nullptr) return true;
    void* dev_ptr = nullptr;
    {
        const OnDevice on0(device_);
        ok = cudaMalloc((void**) &d.xl_dy0, cap * H * sizeof(float)) == cudaSuccess &&
             cudaMemset(d.xl_dy0, 0, cap * H * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &d.xl_zh0, zh) == cudaSuccess && cudaMemset(d.xl_zh0, 0, zh) == cudaSuccess &&
             mapped(cap * H * sizeof(float), (void**) &d.h_xl_dy, &dev_ptr);
    }
    if (ok && d.pdev >= 0) {
        const OnDevice onp(d.pdev);
        ok = cudaMalloc((void**) &d.xl_zhp, zh) == cudaSuccess && cudaMemset(d.xl_zhp, 0, zh) == cudaSuccess;
    }
    for (DecMoe::XPeer& x : d.xp) {
        if (!ok) break;
        const OnDevice onx(x.dev);
        ok = cudaMalloc((void**) &x.xl_zh, zh) == cudaSuccess && cudaMemset(x.xl_zh, 0, zh) == cudaSuccess;
    }
    if (ok && d.xl_aux == nullptr && basalt::core::exp_flag("xl_fork", 1) != 0) {   // the split hook's fork stream and events (CUDA0)
        const OnDevice on0(device_);
        ok = cudaStreamCreateWithFlags(&d.xl_aux, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.xl_ev_fork, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.xl_ev_join, cudaEventDisableTiming) == cudaSuccess;
    }
    // the options: --exp xl_group=0 (one block an entry, the first form), xl_heat=0|1|2 (none | mapped host atomics | device counters, the
    // default), xl_ablate=<bits 1 hook, 2 combine add, 4 peer group> (timing attribution only: the window's output is then wrong)
    {
        const int abl = basalt::core::exp_flag("xl_ablate", 0), heat = basalt::core::exp_flag("xl_heat", 2);
        d.xl_flags = (basalt::core::exp_flag("xl_group", 1) == 0 ? basalt::kernels::kXlPerEntry : 0u) |
                     ((abl & 1) ? basalt::kernels::kXlSkipHook : 0u) | ((abl & 2) ? basalt::kernels::kXlSkipAdd : 0u) |
                     ((abl & 4) ? basalt::kernels::kXlSkipPeer : 0u) | (heat == 0 ? basalt::kernels::kXlNoHeat : 0u);
        if (ok && heat == 2 && n_heat > 0) {
            std::vector<int> devs{device_};
            if (d.pdev >= 0) devs.push_back(d.pdev);
            for (const DecMoe::XPeer& x : d.xp) devs.push_back(x.dev);
            for (const int dev : devs) {
                DecMoe::XlHeat hs;
                hs.dev = dev;
                hs.n = n_heat;
                const OnDevice on(dev);
                ok = ok && cudaMalloc((void**) &hs.d, n_heat * 4) == cudaSuccess && cudaMemset(hs.d, 0, n_heat * 4) == cudaSuccess &&
                     cudaHostAlloc((void**) &hs.h, n_heat * 4, cudaHostAllocPortable) == cudaSuccess &&
                     cudaEventCreateWithFlags(&hs.ev, cudaEventDisableTiming) == cudaSuccess;
                d.xl_heat.push_back(hs);
                if (!ok) break;
            }
        }
    }
    if (!ok) {
        if (err.empty()) err = "verify: expert-LoRA buffers allocation failed";
        dm_xl_free();
        return false;
    }
    return true;
}

void Verifier::dm_xl_free() {
    DecMoe& d = *dm_;
    for (float** p : {&d.xl_dy0, &d.xl_zh0, &d.xl_zhp})
        if (*p) { cudaFree(*p); *p = nullptr; }
    for (DecMoe::XPeer& x : d.xp)
        if (x.xl_zh) { cudaFree(x.xl_zh); x.xl_zh = nullptr; }
    if (d.h_xl_dy) { cudaFreeHost(d.h_xl_dy); d.h_xl_dy = nullptr; }
    for (DecMoe::XlHeat& hs : d.xl_heat) {
        const OnDevice on(hs.dev);
        if (hs.ev) cudaEventDestroy(hs.ev);
        if (hs.d) cudaFree(hs.d);
        if (hs.h) cudaFreeHost(hs.h);
    }
    d.xl_heat.clear();
    {
        const OnDevice on0(device_);
        if (d.xl_ev_fork) cudaEventDestroy(d.xl_ev_fork);
        if (d.xl_ev_join) cudaEventDestroy(d.xl_ev_join);
        if (d.xl_aux) cudaStreamDestroy(d.xl_aux);
        d.xl_ev_fork = d.xl_ev_join = nullptr;
        d.xl_aux = nullptr;
    }
}

// The slice heat of the expert-adapter windows: the kernels count in device memory of their card (DmXl::hdev); every 16 windows the counters
// are copied to pinned memory on the card's window stream (and zeroed there: stream order puts the copy between two windows), and the copy
// is added to the pool's mapped counters (lora_xl_args' xhit: what the promoter reads) when its event has completed.  A window that is not an
// expert-adapter window drops what is pending (the adapter may have been unloaded in between).  Called at the start of every window
// (dm_begin), before the window's launches.
void Verifier::xl_heat_tick(bool xl_win) {
    if (dm_ == nullptr) return;
    DecMoe& d = *dm_;
    bool any = xl_win;   // a base window with nothing pending or dirty (the common case, adapter loaded or not) costs this test only
    for (const DecMoe::XlHeat& hs : d.xl_heat) any = any || hs.pending || hs.dirty;
    if (!any) return;
    for (size_t i = 0; i < d.xl_heat.size(); ++i) {
        DecMoe::XlHeat& hs = d.xl_heat[i];
        const OnDevice on(hs.dev);
        cudaStream_t st = i == 0 ? cs_ : (i == 1 && d.pdev >= 0) ? d.ps : d.xp[i - (d.pdev >= 0 ? 2 : 1)].ps;
        if (hs.pending && cudaEventQuery(hs.ev) == cudaSuccess) {
            hs.pending = false;
            basalt::kernels::DmXl t;
            if (xl_win && xl_build(hs.dev, nullptr, nullptr, nullptr, nullptr, t) && t.xhit != nullptr)
                for (size_t k = 0; k < hs.n; ++k)
                    if (hs.h[k] != 0) __atomic_fetch_add(t.xhit + k, hs.h[k], __ATOMIC_RELAXED);
        }
        if (!xl_win) {
            if (hs.dirty && !hs.pending) {
                (void) cudaMemsetAsync(hs.d, 0, hs.n * 4, st);
                hs.dirty = false;
                hs.since = 0;
            }
            continue;
        }
        hs.dirty = true;
        if (!hs.pending && ++hs.since >= 16) {
            hs.since = 0;
            if (cudaMemcpyAsync(hs.h, hs.d, hs.n * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                cudaMemsetAsync(hs.d, 0, hs.n * 4, st) == cudaSuccess && cudaEventRecord(hs.ev, st) == cudaSuccess)
                hs.pending = true;
            else
                (void) cudaGetLastError();
        }
    }
}

bool Verifier::xl_build(int dev, float* zh, float* dy, const uint32_t* row_mask, const uint32_t* row_slot,
                        basalt::kernels::DmXl& out, basalt::kernels::cpu::ExpertXl* cpu) const {
    using namespace basalt::kernels;
    XlTables t;
    try {
        if (!lora_xl_args(dev, t) || t.n_tab != 1) return false;
    } catch (const std::exception&) { return false; }
    out = DmXl{};
    out.xtab = t.xtab[0]; out.row_mask = row_mask; out.mask = t.mask[0]; out.s_gu = t.s_gu[0]; out.s_dn = t.s_dn[0];
    out.row_slot = row_slot; out.weight = basalt::kernels::lora_weight_table(dev);
    out.n_expert = t.n_expert; out.rank = t.rank;
    out.dy = dy; out.z = zh; out.xh = zh != nullptr ? zh + (size_t) kDmCap * kDmXlMaxRank : nullptr;
    out.xhit = t.xhit + (size_t) __builtin_ctz(t.mask[0]) * (size_t) t.n_layers * (size_t) t.n_expert;
    out.n_layers = t.n_layers;
    if (dm_ != nullptr) {
        out.flags = dm_->xl_flags;
        if (dev == device_ && dm_->xl_aux != nullptr) { out.fork_stream = dm_->xl_aux; out.fork_ev = dm_->xl_ev_fork; out.join_ev = dm_->xl_ev_join; }
        for (const DecMoe::XlHeat& hs : dm_->xl_heat)
            if (hs.dev == dev) out.hdev = hs.d;
    }
    if (cpu != nullptr) {   // the CPU tier: the slices' host addresses, its function pointers, this card's heat counters
        *cpu = {};
        cpu->gu_fn = &xl_gu_entry_cpu; cpu->dn_fn = &xl_dy_entry_cpu;
        cpu->xtab = t.xtab_host[0]; cpu->row_mask = row_mask; cpu->mask = t.mask[0]; cpu->s_gu = t.s_gu[0]; cpu->s_dn = t.s_dn[0];
        cpu->row_slot = row_slot; cpu->weight = basalt::kernels::lora_weight_host();
        cpu->n_expert = t.n_expert; cpu->rank = t.rank; cpu->H = t.H; cpu->xhit = out.xhit;
    }
    return true;
}

bool Verifier::xl_grouped_ok(int64_t l) const {
    using namespace basalt::kernels;
    if (g_ == nullptr || dm_ == nullptr || dm_->vram >= 0 || l < 0 || l >= g_->n_layers) return false;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const auto& f = lay.fmt[(size_t) l];
    if (lay.has_per_expert(l) || tile_type(l) != 0 || f.gu_act == basalt::kernels::cpu::kNativeActF32) return false;
    const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    return !L.gelu && L.gate_softcap <= 0.0f && L.up_softcap <= 0.0f && L.swiglu_limit <= 0.0f && f.n_ff % 32 == 0 &&
           native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type);
}

bool Verifier::xlora_accepts(std::string& err) const {
    using namespace basalt::kernels;
    if (g_ == nullptr) return true;
    if (dm_ == nullptr) { err = "the stage has no device-planned MoE tail"; return false; }
    if (dm_->vram >= 0) { err = "the stage runs the VRAM share's pair kernels (dm vram " + std::to_string(dm_->vram) + ")"; return false; }
    if (dm_->ptile) { err = "the peer card runs the tensor-core expert tiles"; return false; }
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (int64_t l = lb_; l < le_ && l < g_->n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (lay.has_per_expert(l)) { err = "layer " + std::to_string(l) + " has per-expert formats"; return false; }
        if (tile_type(l) != 0) { err = "layer " + std::to_string(l) + " runs the MXFP8 / NVFP4 tiles"; return false; }
        if (!dec_moe_glue_ok(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type)) && !xl_grouped_ok(l)) {
            err = "layer " + std::to_string(l) + " runs neither the glue chain nor native_expert_grouped's plain SwiGLU (its expert formats)";
            return false;
        }
        if (!basalt::kernels::cpu::native_gu_xl_supported(f)) {
            err = "layer " + std::to_string(l) + ": the CPU tier's gate/up format has no adapter path";
            return false;
        }
    }
    return true;
}

std::vector<std::string> Verifier::route_report() const {
    if (dm_ == nullptr || dm_->route_counts == nullptr) return {};
    const OnDevice on(device_);
    unsigned long long c[8] = {};
    if (basalt::core::device_copy(c, dm_->route_counts, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    return ::basalt::core::route_report(c, route_tail_skip_, route_prior_);
}

}  // namespace basalt::core
