#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "gdn_fold.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// ---- the routed-expert counts of the zero-doorbell windows (Verifier::tally_), for the server's expert map
namespace {
struct TallyBuf {
    int device;
    uint32_t* d;
    int64_t n;
};
std::mutex g_tally_mu;
std::vector<TallyBuf> g_tally;
cudaStream_t g_tally_stream[16] = {};
uint32_t* g_tally_host = nullptr;
int64_t g_tally_host_n = 0;

void tally_add(int device, uint32_t* d, int64_t n) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.push_back({device, d, n});
}
void tally_drop(uint32_t* d) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.erase(std::remove_if(g_tally.begin(), g_tally.end(), [d](const TallyBuf& b) { return b.d == d; }), g_tally.end());
}
}  // namespace

bool route_tally_read(int64_t n, std::vector<uint32_t>& out) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    if (g_tally.empty() || n <= 0) return false;
    if (g_tally_host_n < n) {
        if (g_tally_host) cudaFreeHost(g_tally_host);
        g_tally_host = nullptr;
        g_tally_host_n = 0;
        if (cudaMallocHost((void**) &g_tally_host, (size_t) n * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            g_tally_host = nullptr;
            return false;
        }
        g_tally_host_n = n;
    }
    out.assign((size_t) n, 0u);
    bool any = false;
    for (const TallyBuf& b : g_tally) {
        if (b.n != n || b.device < 0 || b.device >= 16) continue;
        const OnDevice on_device(b.device);
        cudaStream_t& s = g_tally_stream[b.device];
        if (s == nullptr && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            s = nullptr;
            continue;
        }
        // a stream of its own: the copy runs beside a window in flight and reads its counts as they are
        if (cudaMemcpyAsync(g_tally_host, b.d, (size_t) n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] += g_tally_host[i];
        any = true;
    }
    return any;
}


Verifier::~Verifier() {
    ov_log("shutdown");
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    ple_async_stop();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    if (lz_s_) cudaStreamSynchronize(lz_s_);
    if (ple_s_) cudaStreamSynchronize(ple_s_);
    if (ple_s2_) cudaStreamSynchronize(ple_s2_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (sh_hi_) cudaStreamSynchronize(sh_hi_);
    if (sh_hi2_) cudaStreamSynchronize(sh_hi2_);
    if (ring_hi_) cudaStreamSynchronize(ring_hi_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamSynchronize(q);
    dm_free();
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& cls : exec_lw_)
        for (auto& row : cls)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
    for (auto& f : commit_exec_)
        for (auto& e : f)
            if (e) cudaGraphExecDestroy(e);
    for (auto& kv : solo_sets_) destroy_graphs(kv.second);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    loop_release();
    for (auto& kv : commit_gm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    fold_free();   // after the graphs that captured its buffers
    if (arena_b_) cudaFree(arena_b_);
    if (row_bias_device_) cudaFree(row_bias_device_);
    if (row_mask_device_) cudaFree(row_mask_device_);
    if (lp_buf_) cudaFree(lp_buf_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (h_ad_) cudaFreeHost(h_ad_);
    if (h_loop_gate_) cudaFreeHost(h_loop_gate_);
    if (h_segb_) cudaFreeHost(h_segb_);
    if (h_segf_) cudaFreeHost(h_segf_);
    if (h_qseg_) cudaFreeHost(h_qseg_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cm_) cudaStreamDestroy(cm_);
    if (ev_commit_go_) cudaEventDestroy(ev_commit_go_);
    if (commit_ctl_) cudaFree(commit_ctl_);
    if (lz_s_) cudaStreamDestroy(lz_s_);
    if (lz_fork_) cudaEventDestroy(lz_fork_);
    if (lz_join_) cudaEventDestroy(lz_join_);
    if (df_taps_ev_) cudaEventDestroy(df_taps_ev_);
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (sh_hi_) cudaStreamDestroy(sh_hi_);
    if (sh_hi2_) cudaStreamDestroy(sh_hi2_);
    if (ev_sh2_) cudaEventDestroy(ev_sh2_);
    if (ring_hi_) cudaStreamDestroy(ring_hi_);
    if (ple_s_) cudaStreamDestroy(ple_s_);
    if (ple_s2_) cudaStreamDestroy(ple_s2_);
    if (ev_ple_fork_) cudaEventDestroy(ev_ple_fork_);
    if (ev_ple_join_) cudaEventDestroy(ev_ple_join_);
    if (ev_ple_val_) cudaEventDestroy(ev_ple_val_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamDestroy(q);
    for (cudaEvent_t e : qev_)
        if (e) cudaEventDestroy(e);
    if (ev_ring_) cudaEventDestroy(ev_ring_);
    if (ev_ring_join_) cudaEventDestroy(ev_ring_join_);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_rg_) cudaEventDestroy(ev_rg_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_opt_) cudaEventDestroy(ev_opt_);
    if (fence_ev_) cudaEventDestroy(fence_ev_);
    if (prof_) cudaFree(prof_);
    if (link_st_) cudaFree(link_st_);
    if (skip_) cudaFree(skip_);
    if (slot_off_d_) cudaFree(slot_off_d_);
    if (tally_) {
        tally_drop(tally_);
        cudaFree(tally_);
    }
    if (arena_) cudaFree(arena_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_seq_, h_flag_, h_ymiss_, h_pend_,
                     h_flagA_, h_plan_, h_flagB_, h_q_, h_qp_, h_top_, h_head_from_, h_plan_err_, h_pprev_, run_rows_h_, wide_rows_h_, mode_rows_h_, set_rows_h_, trim_rows_h_, prior_rows_h_, lora_rows_h_, lora_slots_h_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::give_back() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_nr_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& f : commit_exec_)
        for (auto& e : f)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    commit_bm_.clear();
    bm_used_.clear();
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
}

// ---- the LoRA pool's hot ADD
bool Verifier::lora_accepts(const std::vector<int64_t>& layers, std::string& err, bool experts) const {
    if (g_ == nullptr) return true;
    for (const int64_t l : layers)
        if (l >= lb_ && l < le_ && lora_rows_d_ == nullptr) {
            err = "the stage of layers [" + std::to_string(lb_) + ", " + std::to_string(le_) + ") started without adapters (no row masks)";
            return false;
        }
    if (experts)
        for (const int64_t l : layers)
            if (l >= lb_ && l < le_) {
                std::string why;
                if (xlora_accepts(why)) break;
                err = "expert adapter on the stage of layers [" + std::to_string(lb_) + ", " + std::to_string(le_) + "): " + why;
                return false;
            }
    return true;
}

void Verifier::lora_refresh() {
    if (g_ == nullptr) return;
    lora_layers_ = lora_rows_d_ != nullptr ? basalt::kernels::lora_layer_mask(lb_, le_) : 0u;
    static const int gdn[] = {5, 6, 7, 8, 9}, qsa[] = {1, 2, 3, 4}, sh[] = {10, 11, 12, 13}, xl[] = {14, 15};
    lora_cls_[0] = basalt::kernels::lora_kind_mask(gdn, 5, lb_, le_);
    lora_cls_[1] = basalt::kernels::lora_kind_mask(qsa, 4, lb_, le_);
    lora_cls_[2] = basalt::kernels::lora_kind_mask(sh, 4, lb_, le_);
    lora_cls_[3] = basalt::kernels::lora_kind_mask(xl, 2, lb_, le_);
    std::string xerr;   // an adapter with expert modules is in: the tail's buffers, and whether this stage can run them (its windows refuse otherwise)
    if (lora_cls_[3] != 0 && (!xlora_accepts(xerr) || !dm_xl_alloc(xerr)))
        basalt::log::error("basalt verify", "expert adapter on layers [%lld, %lld): %s", (long long) lb_, (long long) le_, xerr.c_str());
}

uint64_t Verifier::lora_graph_bytes() const {
    uint64_t n = 0;
    for (int c = 1; c < kLwClasses; ++c)
        for (int a = 0; a < 2; ++a)
            for (int t = 0; t < basalt::kernels::kVerifySegMaxT + 1; ++t)
                if (lw_adapter(c) && exec_lw_[c][a][t] != nullptr) n += lw_bytes_[c][a][t] != 0 ? lw_bytes_[c][a][t] : kLoraWindowGraphBytes;
    return n;
}

bool Verifier::lora_give_graph() {
    if (g_ == nullptr) return false;
    const OnDevice on_device(device_);
    return evict_lw_graph(-1, -1, -1);
}

void Verifier::destroy_graphs(SoloGraphs& s) {
    auto kill = [](auto& row) { for (cudaGraphExec_t& e : row) { if (e) cudaGraphExecDestroy(e); e = nullptr; } };
    kill(s.exec);
    kill(s.exec_nr);
    for (auto& cls : s.exec_lw)
        for (auto& row : cls) kill(row);
    for (auto& row : s.commit) kill(row);
}

int Verifier::runs_computed(int runs, bool adapted) const {
    static const bool on = basalt::core::exp_flag("skip_runs", 1) != 0;
    const ModelGeometry& g = *g_;
    if (!on || runs <= 0 || runs >= g.runs_made || g.run_first < 2 || lb_ != 0 || le_ != g.n_layers || tp_sync_ != nullptr || tp_peer_ != nullptr ||
        gs_mixl_ != nullptr || (ss_ != nullptr && ss_->kv_disk != nullptr) || adapted)
        return 0;
    for (int64_t l = g.run_first + g.run_len * runs - 1; l < g.run_first + g.run_len * g.runs_made; ++l)
        if (basalt::kernels::cvec().covers(l) || std::find(df_layers_.begin(), df_layers_.end(), (int) l) != df_layers_.end()) return 0;
    return runs;
}

// The bound slot's solo graphs are all of one kind, with the repeated runs' gains and the layers left out or without: another kind captures them anew.
void Verifier::pick_solo_runs() {
    const int kept = runs_computed(ss_->runs, ss_->adapter >= 0);
    if (solo_runs_ == (ss_->runs != 0) && solo_kept_ == kept) return;
    solo_runs_ = ss_->runs != 0;
    solo_kept_ = kept;
    (void) cudaDeviceSynchronize();
    auto drop = [](auto& row) { for (cudaGraphExec_t& e : row) { if (e) cudaGraphExecDestroy(e); e = nullptr; } };
    drop(exec_);
    drop(exec_nr_);
    for (auto& cls : exec_lw_)
        for (auto& row : cls) drop(row);
    for (auto& row : commit_exec_) drop(row);
}

void Verifier::lora_drop_graphs() {
    if (g_ == nullptr) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    (void) cudaDeviceSynchronize();
    auto kill = [](cudaGraphExec_t& e) {
        if (e) cudaGraphExecDestroy(e);
        e = nullptr;
    };
    for (auto& e : exec_) kill(e);
    for (auto& e : exec_nr_) kill(e);
    for (auto& f : commit_exec_)
        for (auto& e : f) kill(e);
    for (auto& cls : exec_lw_)
        for (auto& row : cls)
            for (auto& e : row) kill(e);
    for (auto& kv : solo_sets_) destroy_graphs(kv.second);
    solo_sets_.clear();
    for (auto* m : {&exec_lp_, &commit_lp_, &exec_bm_}) {
        for (auto& kv : *m) kill(kv.second);
        m->clear();
    }
    for (auto* m : {&commit_bm_, &commit_gm_}) {
        for (auto& kv : *m) kill(kv.second);
        m->clear();
    }
    bm_used_.clear();
    std::fill(std::begin(stale_), std::end(stale_), false);
    std::fill(std::begin(stale_nr_), std::end(stale_nr_), false);
    for (auto& row : stale_commit_) std::fill(std::begin(row), std::end(row), false);
    for (auto& cls : stale_lw_)
        for (auto& row : cls) std::fill(std::begin(row), std::end(row), false);
}

void Verifier::size_window(int64_t n_vocab, const ModelGeometry& g, int64_t max_cells, int64_t k, int max_t) {
    n_vocab_ = n_vocab;
    const basalt::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    max_blocks_ = max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    // the GPU plan's words: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    const int64_t cap = (int64_t) max_t * std::max<int64_t>(k, wide_k_);   // (max thinking's wide layers route wide_k_ picks a row)
    plan_i32_ = ((4 + (cap + 1) + cap + cap + 1) & ~1ll) + 4 * cap + (cap + 1) + 1;
}

uint64_t Verifier::carve(uint8_t* base, const ModelGeometry& g, int64_t k, int max_t) {
    const basalt::kernels::QsaShapes s = shapes_of(g);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) std::max<int64_t>(k, wide_k_);
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD),
                                                g.dense() ? (uint64_t) g.n_ff : 0);   // a dense feed-forward's down projection reads its width
    Bump b;
    b.base = base;
    tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * basalt::kernels::kStepCount);
    pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T + nG);
    ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
    mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
    inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
    lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
    xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    sh_xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
    gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
    z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); gab_ = b.take<float>(2 * T * HV);
    qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
    kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
    idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
    // The block scores are dead once the top-k has written sel_, and the head writes its logits after the last layer: one
    // buffer holds both. The screened Q6_K head may leave a row's logits unwritten, so there the scores keep their own.
    const bool scores_in_logits = tp_rank_ != 1 && !(head_on_ && head_form_.vproxy_bytes > 0);
    if (!scores_in_logits) scores_ = b.take<float>(T * (uint64_t) max_blocks_);
    sel_ = b.take<int32_t>(T * (uint64_t) cap_);
    attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
    attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
    tail_snap_ = b.take<float>(nQ * TS);
    logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
    shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
    hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
    plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
    staging_ = !no_staging_ ? b.take<uint8_t>((uint64_t) kStagingHost * basalt::kernels::cpu::expert_layout().max_blob)
                            : nullptr;   // (a zero take would still return the next buffer's address)
    hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
    uint64_t nat_act = (N / 32) * 36, nat_scratch = basalt::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff);
    for (const auto& f : basalt::kernels::cpu::expert_layout().fmt) {   // the EXL3 types need more of both
        nat_act = std::max<uint64_t>(nat_act, basalt::kernels::native_expert_act_bytes(f));
        nat_scratch = std::max<uint64_t>(nat_scratch, basalt::kernels::native_expert_scratch_bytes(
            basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) (T * K)));
    }
    nat_xq_ = b.take<uint8_t>(T * nat_act);
    xh16_ = b.take<uint16_t>(T * N);
    hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
        basalt::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff), nat_scratch));
    head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
    sh_gate_ = b.take<float>(T * (uint64_t) g.ffn_width());
    sh_up_ = b.take<float>(T * (uint64_t) g.ffn_width()); sh_g_ = b.take<float>(T + 4);
    if (tp_rank_ != 1)
        head_logits_ = b.take<float>(T * (uint64_t) (scores_in_logits ? std::max(n_vocab_, max_blocks_) : n_vocab_));
    if (scores_in_logits) scores_ = head_logits_;
    if (lora_rows_d_ != nullptr) lora_scratch_ = b.take<float>((uint64_t) basalt::kernels::lora_head_scratch_floats((int) T));
    if (lora_layers_ != 0) lora_sh_scratch_ = b.take<float>((uint64_t) basalt::kernels::lora_head_scratch_floats((int) T));
    if (head_on_ && head_form_.vproxy_bytes > 0) {
        vhead_scratch_ = b.take<uint8_t>(basalt::kernels::q6k_vhead_scratch_bytes());
        head_from_d_ = b.take<int32_t>(4);
    }
    if (head_on_ && head_form_.screened()) {
        vhead_scratch_ = b.take<uint8_t>(head_form_.i8 ? basalt::kernels::i8p_vhead_scratch_bytes()
                                                                   : basalt::kernels::q80p_vhead_scratch_bytes());
        head_keep_d_ = b.take<int32_t>(1);
    } else if (tp_sync_ != nullptr) {
        vhead_scratch_ = b.take<uint8_t>(basalt::kernels::i8p_vhead_scratch_bytes());
        head_keep_d_ = b.take<int32_t>(1);
    }
    hist_snap_ = b.take<float>(T * HS);
    ple_win_ = b.take<float>(2 * T * HC * N);
    ple_key_ = b.take<float>(T * HC * N); ple_val_ = b.take<float>(T * N);
    ple_q8_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, (int) T));
    if (g.adapter_rank > 0) {
        ad_ = b.take<int32_t>(T); ad_y_ = b.take<float>(T * ZV); ad_ab_ = b.take<float>(2 * T * HV);
        for (float*& z : ad_z_) z = b.take<float>(basalt::kernels::adapter::scratch_floats((int) HC, (int64_t) T, g.adapter_rank));
    }
    {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        bool need_v8 = false;
        for (int64_t l = 0; lay.native && l < lay.n_layers; ++l) {
            if (lay.has_per_expert(l) && basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) {
                need_v8 = true;
                break;
            }
        }
        if (need_v8)
            v8_descs_ = b.take<basalt::kernels::Exl3ExpertDesc>((uint64_t) g.n_layers * (uint64_t) g.n_expert);
    }
    return b.used;
}

int Verifier::plan_rows(const ModelGeometry& g, int64_t k, int max_t) {
    if (!g.dense() && k > 0 && (int64_t) max_t * k > basalt::kernels::kResidentPlanEntries)
        return std::max(2, basalt::kernels::kResidentPlanEntries / (int) k);
    return max_t;
}

uint64_t Verifier::arena_bytes(const ModelGeometry& g, const NativeHead::Form* head, int64_t n_vocab, int64_t k,
                               int64_t max_cells, int max_t) {
    max_t = plan_rows(g, k, max_t);
    Verifier v;
    v.head_on_ = head != nullptr;
    if (head != nullptr) v.head_form_ = *head;
    v.size_window(n_vocab, g, max_cells, k, max_t);
    return v.carve(nullptr, g, k, max_t);
}

void Verifier::prepare_device() {
    basalt::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    basalt::kernels::hc_fused_init();
    basalt::kernels::wait_abort_init();
    basalt::kernels::mid_chain_init();
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err, int max_seg, int max_solo, Dflash2Drafter* drafter) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    prepare_device();
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    home_ss_ = &ss;
    hits_ = hits;
    head_ = head;
    head_on_ = head != nullptr;
    head_form_ = head != nullptr ? head->form() : NativeHead::Form{};
    max_t = plan_rows(g, ss.k, max_t);
    if (!g.dense() && wide_k_ > ss.k && (int64_t) max_t * wide_k_ > basalt::kernels::kResidentPlanEntries)
        max_t = std::max(2, basalt::kernels::kResidentPlanEntries / (int) wide_k_);   // (max thinking's wide layers route wide_k_ picks a row, padded on the others)
    max_t_ = max_t;
    batch_seg_max_ = std::clamp(max_seg, 1, (int) basalt::kernels::kSegMaxT);
    solo_max_t_ = std::clamp(max_solo, 1, (int) basalt::kernels::kVerifySegMaxT);
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > basalt::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(basalt::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (!g.dense() && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (the model file's profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv nvfp4, a smaller draft vocabulary, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!basalt::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    size_window(wo->ne1, g, ss.qsa_states[ss.qsa_primary()].max_cells, ss.k, max_t);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, K = (uint64_t) std::max<int64_t>(ss.k, wide_k_);
    const uint64_t NH = (uint64_t) g.n_head, NKV = (uint64_t) g.n_head_kv, IQ = (uint64_t) g.idx_q_heads;
    const uint64_t nG = (uint64_t) g.n_gdn_layers();

    q2_rows_.assign((size_t) T, 0);
    // ---- mapped staging
    const auto mapped = [&](size_t n, void** h, void** d, const char* name = nullptr, std::string* why = nullptr) {
        bool pin_oom = false;
        if (verify_detail::mapped(n, h, d, name, why, &pin_oom)) return true;
        if (!pin_oom || !drafter) return false;
        (void) cudaGetLastError();
        if (!drafter->release_selector_pins()) return false;
        if (why) why->clear();
        return verify_detail::mapped(n, h, d, name, why);
    };
    bool ok = (!basalt::kernels::ucen_loaded() || mapped(T, (void**) &ucen_rows_h_, (void**) &ucen_rows_d_, "ucen", &err)) &&
              (g.runs_made == 0 || mapped(T * ModelGeometry::kMaxRuns * 4, (void**) &run_rows_h_, (void**) &run_rows_d_, "runs", &err)) &&
              (wide_k_ <= 0 || mapped(T, (void**) &wide_rows_h_, (void**) &wide_rows_d_, "wide", &err)) &&
              mapped(T, (void**) &mode_rows_h_, (void**) &mode_rows_d_, "mode", &err) &&
              mapped(T, (void**) &prior_rows_h_, (void**) &prior_rows_d_, "prior", &err) &&
              mapped(T, (void**) &set_rows_h_, (void**) &set_rows_d_, "set", &err) &&
              mapped(T * 2, (void**) &trim_rows_h_, (void**) &trim_rows_d_, "trim", &err) &&
              mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_, "tok", &err) &&
              mapped(T * basalt::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_, "step", &err) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_, "pos", &err) &&
              mapped((3 + T + nG) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_, "commit", &err) &&
              mapped(64, (void**) &h_pend_, (void**) &m_pend_, "pend", &err) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_, "ple", &err) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_, "out", &err) &&
              mapped(T * 4 + 16, (void**) &h_q_, (void**) &m_q_, "q", &err) &&
              mapped(T * 4 + 16, (void**) &h_qp_, (void**) &m_qp_, "qp", &err) &&
              mapped(T * kTopIds * 4 + 16, (void**) &h_top_, (void**) &m_top_, "top", &err) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_, "x", &err) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_, "ids", &err) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_, "seq", &err) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_, "flag", &err) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_, "flagA", &err) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_, "flagB", &err) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_, "plan_err", &err) &&
              mapped(64, (void**) &h_head_from_, (void**) &m_head_from_, "head_from", &err) &&
              mapped(64, (void**) &h_pprev_, (void**) &m_pprev_, "pprev", &err) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_, "ymiss", &err) &&
              (g.adapters == nullptr || mapped(T * 4, (void**) &h_ad_, (void**) &m_ad_, "ad", &err));
    if (!ok) return false;
    // the head adapters, where the head is, and the layer modules of [lb_, le_): their tables on this device and the
    // rows' masks
    lora_head_on_ = head_ != nullptr && le_ >= g.n_layers && basalt::kernels::lora_head_mask() != 0;
    lora_layers_ = basalt::kernels::lora_layer_mask(lb_, le_);
    lora_win_ = 0;
    {
        // (lora_file.hpp's kinds; the router, kind 13, is of the feed-forward's class with the shared expert)
        static const int gdn[] = {5, 6, 7, 8, 9}, qsa[] = {1, 2, 3, 4}, sh[] = {10, 11, 12, 13}, xl[] = {14, 15};
        lora_cls_[0] = basalt::kernels::lora_kind_mask(gdn, 5, lb_, le_);
        lora_cls_[1] = basalt::kernels::lora_kind_mask(qsa, 4, lb_, le_);
        lora_cls_[2] = basalt::kernels::lora_kind_mask(sh, 4, lb_, le_);
        lora_cls_[3] = basalt::kernels::lora_kind_mask(xl, 2, lb_, le_);
    }
    if (lora_head_on_ && !basalt::kernels::lora_head_replicate(g.n_embd, n_vocab_, err)) return false;
    if (lora_layers_ != 0) {
        uint64_t bytes = 0;
        if (!basalt::kernels::lora_layer_replicate(lb_, le_, err, &bytes)) return false;
        basalt::log::info("basalt verify", "LoRA layer modules of layers [%lld, %lld): %.1f MiB on this card", (long long) lb_,
                          (long long) le_, bytes / 1048576.0);
    }
    if (lora_head_on_ || lora_layers_ != 0) {
        if (!mapped(T * 4, (void**) &lora_rows_h_, (void**) &lora_rows_d_, "lora_rows", &err) ||
            !mapped(T * 4, (void**) &lora_slots_h_, (void**) &lora_slots_d_, "lora_slots", &err)) {
            err = "verify: mapped staging allocation failed";
            return false;
        }
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        if (!mapped((size_t) plan_i32_ * 4 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.staged = &Verifier::raise_flag_b;
        sink_.ctx = this;
    }

    // The host-planned windows' PCIe staging (kStagingHost blobs) is read only by the host-planned tail.  A peer-served device tail
    // (dm_: dm_init, expert_resources.cpp) plans every window of up to kVerifyDmMaxRows rows (kDmCap / k at wide picks) on the device, so
    // no window reaches the host-planned PCIe groups: leave the buffer out.
    // If dm_ ends up off anyway, staging_cap 0 below keeps the host planner from staging (no PCIe share, no stray write).
    const bool dm_covers = !g.dense() && ((peer_ != nullptr && peer_->valid()) || !xpeers_.empty()) &&
                           max_t <= std::min<int>(basalt::kernels::kVerifyDmMaxRows,
                                                  basalt::kernels::kDmCap / (int) std::max<int64_t>(1, std::max<int64_t>(ss.k, wide_k_)));
    no_staging_ = dm_covers;
    if (no_staging_)
        basalt::log::info("basalt verify", "no PCIe staging buffer: the peer-served device-planned tail plans every window of up to "
                          "%d rows (%.1f MiB not allocated)", max_t,
                          (double) ((uint64_t) kStagingHost * basalt::kernels::cpu::expert_layout().max_blob) / 1048576.0);
    // ---- the device arena: the same sequence counted, then carved
    const uint64_t arena_b = carve(nullptr, g, ss.k, max_t);
    arena_held_ = arena_b;
    if (cudaMalloc(&arena_, arena_b) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(arena_b >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, arena_b);
    {   // two stamps a layer around the staged copies of a batch window (read between windows to measure the link under load)
        const size_t nst = (size_t) g.n_layers * 2;
        if (cudaMalloc((void**) &link_st_, nst * 8) != cudaSuccess) { link_st_ = nullptr; (void) cudaGetLastError(); }
        else cudaMemset(link_st_, 0, nst * 8);
    }
    pw_on_ = exp_flag("phase_log", 0) != 0;   // --exp phase_log=1 needs the --profile stamps: it turns them on
    prof_on_ = prof_base_ = diagnostics().profile || pw_on_;
    if (prof_on_) decode_gaps().host_on = true;
    if (next_ == nullptr && exp_flag("host_ev", 0) != 0) decode_events().enable(4000);
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 8;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    carve((uint8_t*) arena_, g, ss.k, max_t);
    if (v8_descs_ != nullptr) {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        std::vector<basalt::kernels::Exl3ExpertDesc> hd((size_t) g.n_layers * (size_t) g.n_expert);
        for (int64_t l = 0; lay.native && l < g.n_layers && l < lay.n_layers; ++l) {
            if (!lay.has_per_expert(l) || !basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) continue;
            const auto& f = lay.fmt[(size_t) l];
            for (int64_t e = 0; e < g.n_expert; ++e) {
                hd[(size_t) l * (size_t) g.n_expert + (size_t) e] =
                    basalt::kernels::exl3_expert_desc_pair1(lay.gu_type(l, e), lay.d_type(l, e), f.n_embd, f.n_ff);
            }
        }
        if (cudaMemcpy(v8_descs_, hd.data(), hd.size() * sizeof(basalt::kernels::Exl3ExpertDesc),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: v8 STQ expert descriptor upload failed";
            return false;
        }
    }
    sink_.staging_cap = staging_ != nullptr ? kStagingHost : 0;   // 0: the host planner sends no expert over the bus
    // `--exp ovl_prio=1` (q4n-overlap): the windows' main streams at the greatest priority, so their kernels take the SMs
    // ahead of a prompt chunk read beside them (the prompt path's streams are at the least)
    int main_prio = 0;
    if (basalt::core::exp_flag("ovl_prio", 0) != 0) {
        int least = 0;
        (void) cudaDeviceGetStreamPriorityRange(&least, &main_prio);
    }
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, main_prio) != cudaSuccess ||
        cudaStreamCreateWithPriority(&sh_cs_, cudaStreamNonBlocking, main_prio) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi2_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh2_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithPriority(&ring_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s2_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_val_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: side stream create failed";
            return false;
        }
        basalt::log::info("basalt verify", "side branches at stream priority %d", greatest);
    }
    if (cudaStreamCreateWithPriority(&cm_, cudaStreamNonBlocking, main_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_commit_go_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void**) &commit_ctl_, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess ||
        cudaMemset(commit_ctl_, 0, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess) {
        err = "verify: commit stream create failed";
        return false;
    }
    {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_ >= 0 ? device_ : 0);
        fin_blocks_ = sms;
        // Qwen4-35B-A3B's windows of five to eight rows take the mid chain on every card (bitwise the three kernels it
        // replaces there, and faster); Flash-Next's keep them at 160 SMs or more
        mid_max_t_ = sms < 160 || basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape
                         ? basalt::kernels::kMidChainMaxT : 4;
        gdn_in_place_ = basalt::core::exp_flag("gdn_in_place", 1) != 0;
        mid_rec_flags_ = basalt::core::exp_flag("mid_rec_flags", 0) != 0;
        // the mid chain's kernels for this stage's GDN projection types, loaded here: outside any capture, and only those
        for (int64_t l = lb_; l < le_; ++l) {
            if (is_qsa_layer(g, l)) continue;
            const LayerView v(wt, l);
            const WeightRef *wqkv = v.get("attn_qkv.weight"), *wg = v.get("attn_gate.weight"), *wout = v.get("ssm_out.weight");
            if (wqkv != nullptr && wg != nullptr && wout != nullptr && wqkv->native_data && wg->native_data && wout->native_data)
                basalt::kernels::mid_chain_ready((int) g.n_embd, wqkv->native_type, wg->native_type, wout->native_type);
        }
    }
    if (!basalt::kernels::gdn_commit_lazy_none(commit_ctl_) ||
        cudaStreamCreateWithPriority(&lz_s_, cudaStreamNonBlocking, main_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: lazy commit stream create failed";
        return false;
    }
    *(volatile uint32_t*) h_pend_ = 0;
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_rg_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        bool qok = cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
        for (auto& q : qs_) qok = qok && cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, greatest) == cudaSuccess;
        for (auto& e : qev_) qok = qok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!qok) { err = "verify: QSA branch stream create failed"; return false; }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (tp_sync_ != nullptr) {
        all_resident_ = true;
    } else if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            ar_forced_ = diagnostics().zero_doorbell;
            all_resident_ = all_ok || ar_forced_;
        }
    }
    device_plan_ = false;
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  basalt::core::device_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    // the expert map's routed counts: the zero-doorbell graph plans on the device, so its plan kernels count them
    // (a few atomics a layer in a kernel that runs anyway); without the buffer they count nothing
    if (all_resident_ && tally_ == nullptr && g.n_layers > 0 && g.n_expert > 0) {
        const size_t tb = (size_t) g.n_layers * (size_t) g.n_expert * sizeof(uint32_t);
        if (cudaMalloc((void**) &tally_, tb) == cudaSuccess && cudaMemset(tally_, 0, tb) == cudaSuccess) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
            tally_add(dev, tally_, g.n_layers * g.n_expert);
        } else {
            cudaGetLastError();
            if (tally_) cudaFree(tally_);
            tally_ = nullptr;
        }
    }
    if (tp_sync_ == nullptr && !dm_init(err)) return false;
    if (lora_cls_[3] != 0) {   // an adapter with routed-expert modules: this stage must run them on every tier, or the start fails
        std::string why;
        if (!xlora_accepts(why)) { err = "verify: expert adapter on layers [" + std::to_string(lb_) + ", " + std::to_string(le_) + "): " + why; return false; }
        if (!dm_xl_alloc(err)) return false;
    }
    // max thinking widens the zero-doorbell graph's rows per row (record.hpp wide_at), and on a stage that serves experts from
    // host RAM a window whose rows all think (pick_wide_window) through the device-planned tail; the host plan is laid out
    // for the model's picks, so without that tail every row would route narrow: refuse that instead of running without the setting
    if (wide_k_ > 0 && !g.dense() && le_ > wide_from_ && !all_resident_ && dm_ == nullptr) {
        err = "verify: max thinking (--target-k-thinking-num) needs every expert of layers " + std::to_string(std::max(lb_, wide_from_)) +
              "-" + std::to_string(le_ - 1) + " resident in VRAM or the device-planned MoE tail; this stage has neither";
        return false;
    }
    basalt::log::info("basalt verify", "window up to %d tokens, %.1f MiB of device buffers%s", max_t,
                 (double) arena_b / 1048576.0,
                 tp_sync_ != nullptr ? (tp_rank_ == 0 ? " (TP=2 rank 0: zero-doorbell graph)" : " (TP=2 rank 1: zero-doorbell graph)")
                                     : (all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : ""));
    return true;
}

}  // namespace basalt::core
