#include "common.hpp"
#include "peer_coverage.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Choose the next graph. The zero-doorbell graph applies only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    if (tp_sync_ != nullptr) return true;
    if (peer_only_tail_) {
        const bool was_off = ar_off_;
        if (!refresh_peer_tail(hits_.h_res, peer_->residency(), (size_t) g_->n_layers * g_->n_expert, ar_off_,
                               [&] { return settle_commit(err); })) return false;
        if (was_off == ar_off_) return true;
        basalt::log::info("basalt verify", "peer coverage: %s",
                          ar_off_ ? "a GPU copy is missing, plan on the host" : "both cards cover every expert, plan on the device");
        return true;
    }
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    const OnDevice on_device(device_);
    pick_ple_dev();
    cudaGraphExec_t& exec_t = solo_exec(T);
    bool& stale_t = solo_stale(T);
    if (exec_t != nullptr && !stale_t) return true;
    if (lora_win_ && exec_t == nullptr && lora_graph_room) {   // an adapter window's graph takes device memory nothing else counts
        std::string room_err;
        while (!lora_graph_room(kLoraWindowGraphBytes, room_err)) {
            if (!evict_lw_graph(solo_class(), ar_off_, T)) {
                basalt::log::warn("basalt verify", "adapter window graph (classes %u, %d tokens) is captured outside the LoRA arena: %s", (unsigned) lora_win_, T,
                                  room_err.c_str());
                break;
            }
            room_err.clear();
        }
    }
    if (lora_win_) lw_used_[solo_class()][ar_off_][T] = ++lw_tick_;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    size_t free0 = 0, free1 = 0, total_b = 0;
    if (lora_win_) (void) basalt::core::gpu_mem_info(&free0, &total_b);   // (an adapter window's graph is counted nowhere: its size is logged)
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (mode_refused_) (void) cudaGetLastError();   // (a recording left half way: its error is not the next call's)
        if (pdl_try && !mode_refused_) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool updated = exec_t != nullptr && stale_t;
    const cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        if (room_after(err, 0)) return capture(T, err);
        if (pdl_try && ie != cudaErrorMemoryAllocation) return retry_plain(cudaGetErrorString(ie));   // (a full card is not what it is turned off for)
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (lora_win_ && basalt::core::gpu_mem_info(&free1, &total_b) == cudaSuccess) {
        const double took = (double) free0 - (double) free1;
        basalt::log::info("basalt verify", "adapter window graph (classes %u, %d tokens): %.1f MiB of VRAM", (unsigned) lora_win_, T, took / 1048576.0);
        lw_bytes_[solo_class()][ar_off_][T] = took > 0 ? (uint64_t) took : 0;
        if (lora_graph_done) lora_graph_done();
    }
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::evict_lw_graph(int keep_cls, int keep_ar, int keep_t) {
    int vc = -1, va = 0, vt = 0;
    uint64_t at = UINT64_MAX;
    for (int c = 1; c < kLwClasses; ++c)   // (the wide windows', the quality modes' and the expert sets' own are base graphs)
        for (int a = 0; a < 2; ++a)
            for (int t = 0; t <= basalt::kernels::kVerifySegMaxT; ++t) {
                if (!lw_adapter(c) || exec_lw_[c][a][t] == nullptr || (c == keep_cls && a == keep_ar && t == keep_t) || lw_used_[c][a][t] >= at) continue;
                at = lw_used_[c][a][t];
                vc = c; va = a; vt = t;
            }
    if (vc < 0) return false;
    (void) cudaDeviceSynchronize();
    cudaGraphExecDestroy(exec_lw_[vc][va][vt]);
    exec_lw_[vc][va][vt] = nullptr;
    stale_lw_[vc][va][vt] = false;
    basalt::log::info("basalt verify", "adapter window graph (classes %d, %d tokens) given up for the room of another", vc, vt);
    return true;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    if (cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess) return true;
    ex = nullptr;
    return false;
}

}  // namespace basalt::core
