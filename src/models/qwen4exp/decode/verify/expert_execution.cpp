#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The device-planned tail's window start: residency tables, the flag words, and the peer card's persistent window.
bool Verifier::dm_begin(std::string& err, DecodeGaps* gm, int64_t steps) {
    if (steps <= 0) steps = dm_->rings;
    if (!dm_sync(err)) return false;
    decode_events().stamp(4);
    if (gm) gm->mark(13);
    // An expert-adapter window (kLwExperts): every tier applies the adapter's slices of the entries it computes (dec_moe.hpp DmXl).  The
    // CPU tier's jobs (expert_dispatch.cpp) read their view from here; each peer card gets its own tables.
    const bool xl_win = (lora_win_ & kLwExperts) != 0;
    xl_heat_tick(xl_win);
    if (xl_win) {
        basalt::kernels::DmXl cu;
        basalt::kernels::cpu::ExpertXl cx;
        if (!xl_build(device_, nullptr, nullptr, lora_rows_h_, lora_slots_h_, cu, &cx)) {
            err = "verify: expert adapter window without a registered expert adapter";
            return false;
        }
        cx.H = (int) g_->n_embd; cx.dy = dm_->h_xl_dy;
        basalt::kernels::cpu::set_expert_xl(cx);
    } else {
        basalt::kernels::cpu::set_expert_xl({});
    }
    *(volatile uint32_t*) (dm_->h_w + 0) = 0;
    *(volatile uint32_t*) (dm_->h_w + 16) = 0;
    *(volatile uint32_t*) (dm_->h_w + 32) = 0;
    *(volatile uint32_t*) (dm_->h_w + 48) = 0;
    *(volatile uint32_t*) (dm_->h_w + 52) = 0;
    *(volatile uint32_t*) (dm_->h_w + 60) = 0;
    if (dm_->tag && dm_->tag_dirty) {   // a released window left rows written: back to unwritten
        for (size_t i = 0; i < dm_->rows_words; ++i)
            ((volatile uint32_t*) dm_->h_rows)[i] = basalt::kernels::dec_moe_tag_word();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        dm_->tag_dirty = false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // a lent tier holds no expert, so every plan's peer count is 0 and nothing waits for the card: it gets no kernel, which
    // would hold it against the process that has it
    if (dm_->pdev >= 0 && !peer_->asleep()) {
        const OnDevice on(dm_->pdev);
        basalt::kernels::DmPeerArgs pa;
        pa.rings_m = dm_->h_ring; pa.xq_m = dm_->h_xq; pa.xq_stride = dm_->xq_stride;
        pa.xh_m = dm_->h_xh; pa.xh_stride = dm_->xh_stride;
        pa.xf_m = (const uint8_t*) dm_->h_x; pa.xf_stride = dm_->x_stride * sizeof(float);
        pa.seq_m = dm_->h_w + 0; pa.done_m = dm_->h_w + 16; pa.rows_m = dm_->h_rows;
        pa.ptr = dm_->ptab; pa.lay = dm_->lay; pa.n_expert = (int) g_->n_expert; pa.k = (int) ss_->k;
        pa.k_wide = wide_win_ ? wide_k_ : 0; pa.first_wide = (int) wide_from_;
        pa.n_embd = (int) g_->n_embd; pa.n_ff = (int) basalt::kernels::cpu::expert_layout().fmt[0].n_ff;
        pa.steps = (int) steps; pa.scratch = dm_->pscr; pa.arrive = dm_->parr; pa.diag_m = dm_->h_w + 32;
        pa.rq = dm_->rq; pa.rs = dm_->rs;
        basalt::kernels::DmXl pxl;
        if (xl_win && !xl_build(dm_->pdev, dm_->xl_zhp, dm_->h_xl_dy, lora_rows_h_, lora_slots_h_, pxl)) {
            err = "verify: expert adapter window: the peer card has no tables";
            return false;
        }
        if (dm_->h_st != nullptr && (dm_->st_log || stamping_)) {
            std::memset(dm_->h_st, 0, (size_t) dm_->rings * 2 * 8 * sizeof(unsigned long long));
            pa.stamps_m = dm_->m_st;
        }
        if (gs_nk0_ > 0) {
            pa.mix = gs_mix_; pa.mseq_m = dm_->h_w + 48; pa.mdone_m = dm_->h_w + 52;
            pa.mxq_m = gs_h_xq_; pa.mxq = gs_pxq_;
            pa.mx_m = gs_h_x_; pa.mixl = gs_mixl_; pa.part_m = gs_h_part_;
        }
        if (!basalt::kernels::dec_moe_zero_words(dm_->parr, 16, dm_->ps) ||
            !basalt::kernels::dec_moe_peer_launch(pa, dm_->pblocks, dm_->ps, dm_->pq2, dm_->ptile, dm_->pexl, xl_win ? &pxl : nullptr)) {
            err = "verify: the peer window did not launch";
            return false;
        }
        dm_->peer_live = true;
    }
    for (DecMoe::XPeer& x : dm_->xp) {   // further peers: the same window on their own ring
        for (int w : {0, 16, 32}) *(volatile uint32_t*) (x.h_w + w) = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const OnDevice on(x.dev);
        basalt::kernels::DmPeerArgs pa;
        pa.rings_m = x.h_ring; pa.xq_m = dm_->h_xq; pa.xq_stride = dm_->xq_stride;
        pa.xh_m = dm_->h_xh; pa.xh_stride = dm_->xh_stride;
        pa.xf_m = (const uint8_t*) dm_->h_x; pa.xf_stride = dm_->x_stride * sizeof(float);
        pa.seq_m = x.h_w + 0; pa.done_m = x.h_w + 16; pa.rows_m = dm_->h_rows;
        pa.ptr = x.ptab; pa.lay = x.lay; pa.n_expert = (int) g_->n_expert; pa.k = (int) ss_->k;
        pa.k_wide = wide_win_ ? wide_k_ : 0; pa.first_wide = (int) wide_from_;
        pa.n_embd = (int) g_->n_embd; pa.n_ff = (int) basalt::kernels::cpu::expert_layout().fmt[0].n_ff;
        pa.steps = (int) steps; pa.scratch = x.pscr; pa.arrive = x.parr; pa.diag_m = x.h_w + 32;
        pa.rq = x.rq; pa.rs = x.rs;
        basalt::kernels::DmXl pxl;
        if (xl_win && !xl_build(x.dev, x.xl_zh, dm_->h_xl_dy, lora_rows_h_, lora_slots_h_, pxl)) {
            release_gpu_waits(5000);
            (void) peer_released();
            err = "verify: expert adapter window: a further peer card has no tables";
            return false;
        }
        if (!basalt::kernels::dec_moe_zero_words(x.parr, 16, x.ps) ||
            !basalt::kernels::dec_moe_peer_launch(pa, x.pblocks, x.ps, dm_->pq2, dm_->ptile, dm_->pexl, xl_win ? &pxl : nullptr)) {
            release_gpu_waits(5000);
            (void) peer_released();
            err = "verify: a further peer's window did not launch";
            return false;
        }
        x.live = true;
    }
    if (gm) gm->mark(14);
    return true;
}

// The peer window ends with CUDA0's last ring.
bool Verifier::dm_end(std::string& err) {
    if (dm_ == nullptr) return true;
    for (DecMoe::XPeer& x : dm_->xp) {
        if (!x.live) continue;
        const OnDevice on(x.dev);
        x.live = false;
        const cudaError_t pe = cudaStreamSynchronize(x.ps);
        if (pe != cudaSuccess) { err = std::string("verify: a further peer's window: ") + cudaGetErrorString(pe); return false; }
        const std::string ab = basalt::kernels::dec_moe_peer_diag(x.h_w + 32);
        if (!ab.empty()) { err = "verify: a further peer's window " + ab; return false; }
    }
    if (!dm_->peer_live) return true;
    const OnDevice on(dm_->pdev);
    dm_->peer_live = false;
    const cudaError_t pe = cudaStreamSynchronize(dm_->ps);
    if (pe != cudaSuccess) { err = std::string("verify: the peer window: ") + cudaGetErrorString(pe); return false; }
    const std::string ab = basalt::kernels::dec_moe_peer_diag(dm_->h_w + 32);
    if (!ab.empty()) { err = "verify: the peer window " + ab; return false; }
    if (dm_->st_log) dm_stamps();
    return true;
}

// --exp peer_stamps=1: the window's peer stamps into the sums; a log line every 128 windows (ms per window).  Block 0's
// stamps a ring: [0] the doorbell seen, [1] the rows in (after the grid barrier), [2] grouped, [3] its own items done,
// [4] done raised (the last block).  A ring with no peer entry has [0] and [1] only.
void Verifier::dm_stamps() {
    DecMoe& d = *dm_;
    const volatile unsigned long long* st = d.h_st;
    unsigned long long prev = 0;
    for (int64_t s = 0; s < d.rings; ++s) {
        const unsigned long long t0 = st[s * 8 + 0], t1 = st[s * 8 + 1], t2 = st[s * 8 + 2], t3 = st[s * 8 + 3],
                                 t4 = st[s * 8 + 4];
        if (t0 == 0) continue;
        ++d.st_rings;
        if (prev != 0 && t0 > prev) d.st_ns[0] += (double) (t0 - prev);
        if (t1 > t0) d.st_ns[1] += (double) (t1 - t0);
        prev = t1 > t0 ? t1 : t0;
        if (t2 > t1 && t3 > t2) {
            const unsigned long long e = t4 > t3 ? t4 : t3;
            d.st_ns[2] += (double) (t2 - t1);
            d.st_ns[3] += (double) (e - t2);
            prev = e;
            ++d.st_served;
            d.st_tok += d.h_ring[s].n_tok;
            d.st_peer += d.h_ring[s].n_peer;
        }
    }
    if (++d.st_windows < 128) return;
    const double w = (double) d.st_windows, sv = std::max<double>(1.0, (double) d.st_served);
    basalt::log::info("basalt verify",
                      "peer stamps over %lld windows (ms a window): idle %.3f fetch %.3f group %.3f experts %.3f; "
                      "%.1f rings, %.1f served a window; a served ring %.1f tok %.1f peer entries, experts %.1f us",
                      (long long) d.st_windows, d.st_ns[0] / w / 1e6, d.st_ns[1] / w / 1e6, d.st_ns[2] / w / 1e6,
                      d.st_ns[3] / w / 1e6, d.st_rings / w, d.st_served / w, d.st_tok / sv, d.st_peer / sv,
                      d.st_ns[3] / sv / 1e3);
    for (double& x : d.st_ns) x = 0.0;
    d.st_windows = d.st_rings = d.st_served = d.st_tok = d.st_peer = 0;
}

}  // namespace basalt::core
