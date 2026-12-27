// include/basalt/models/qwen4exp/decode/verify.hpp - the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU.
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include "basalt/core/decode_host_timing.hpp"
#include <functional>
#include <cstdio>

#include "basalt/core/expert_source.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <map>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu { class ExpertPool; struct ExpertXl; }
namespace basalt::kernels { struct DmMixLayer; struct LoopDev; struct DmXl; }

namespace basalt::core {
class LoadPlan;

class NativeHead;
class PeerExperts;
struct DecMoe;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   // host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;   // how many (for the device copy)
    int64_t blob = 0;
};

/// --profile: the GPU's idle time between a verify window and the draft round after it, and back (from globaltimer
/// stamps of the window's first and last kernels and the drafter's), summed for profile_report.
struct DecodeGaps {
    unsigned long long verify_end = 0, draft_end = 0, verify_prev_end = 0;
    double v2d = 0, d2v = 0, draft_gpu = 0;
    long long n_v2d = 0, n_d2v = 0;
    // host time between marks on the decode loop's path (mark(i) adds the time since the last mark to hms[i])
    bool host_on = false;
    double hms[32] = {};
    std::chrono::steady_clock::time_point hlast{};
    void mark(int i) {
        DecodeHostTiming::mark(i);
        if (!host_on) return;
        const auto n = std::chrono::steady_clock::now();
        if (i >= 0) hms[i] += std::chrono::duration<double, std::milli>(n - hlast).count();
        hlast = n;
    }
};
DecodeGaps& decode_gaps();

/// --exp host_ev=1: stream events at the decode loop's graph launches (verify, commit, draft), resolved into GPU-side
/// spans and idle gaps per window at the end of a request.
struct DecodeEvents {
    enum Kind { kVerifyPre, kVerifyPost, kCommitPre, kCommitPost, kDraftPre, kDraftPost, kRunEntry, kKinds };
    bool on = false;
    std::vector<cudaEvent_t> ev;     // [window * kKinds + kind]
    std::vector<char> set;
    size_t window = 0;
    cudaEvent_t cal = nullptr;       // clock alignment: the host time of GPU time zero (ms)
    double cal_host = 0;
    std::vector<unsigned> tags;      // per window: what the host did around it (bit per kind of work)
    void tag(unsigned bits) { if (on && window < tags.size()) tags[window] |= bits; }
    std::vector<std::array<double, 10>> hs;   // per window: host times (ms) of the loop's stations
    void stamp(int i) {
        if (!on || window >= hs.size()) return;
        hs[window][(size_t) i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void enable(size_t max_windows);
    void next_window() { if (on) ++window; }
    void record(Kind k, cudaStream_t s, size_t ahead = 0);
    /// per-window medians and means (ms) of the spans and gaps; clears the trace
    std::string report();
};
DecodeEvents& decode_events();

/// The routed-expert counts of every verifier's zero-doorbell windows, summed into `out` ([n] counts, n = n_layers *
/// n_expert; they only grow, wrapping at 2^32: a reader takes differences). False when no verifier keeps them. Copied
/// on a stream of its own, beside any window in flight.
bool route_tally_read(int64_t n, std::vector<uint32_t>& out);

class Verifier {
public:
    static constexpr uint64_t kBatchGraphBytes = 28ull << 20;   ///< room budget for one row count's window and commit graphs
    static constexpr int kBatchGraphDense = 32;                 ///< exact batch graphs for R = 1..32
    static constexpr int kBatchGraphMid = 64, kBatchGraphMidStep = 8;   ///< step 8 for R = 33..64 (40..64)
    static constexpr int kBatchGraphStep = 16;                  ///< step 16 for R > 64 (80..max_t)
    /// Bucketed graph row count for an R-row zero-doorbell batch window: exact up to 32, step 8 up to 64, step 16 past 64.
    static constexpr int batch_graph_bucket(int R, int max_t) {
        if (R <= kBatchGraphDense) return R;
        const int step = R <= kBatchGraphMid ? kBatchGraphMidStep : kBatchGraphStep;
        const int rounded = ((R + step - 1) / step) * step;
        return rounded < max_t ? rounded : max_t;
    }
    /// Number of distinct bucketed batch graph row counts in [1, max_t].
    static constexpr int batch_graph_count(int max_t) {
        if (max_t <= 0) return 0;
        int n = 0, prev = 0;
        for (int r = 1; r <= max_t; ++r) {
            const int b = batch_graph_bucket(r, max_t);
            if (b != prev) { ++n; prev = b; }
        }
        return n;
    }
    /// Graph row count for an R-row batch window: zero-doorbell windows round up to a bucketed count (padded with masked
    /// rows) so un-trimmed counts reuse the warmed graphs; doorbell windows stay exact so CPU experts never run on padding.
    int batch_graph_rows(int R) const {
        return ar_on() ? batch_graph_bucket(R, max_t_) : R;
    }
    uint64_t batch_graph_charge() const;
    /// Called before a batch window's graphs are captured (they take device memory): the engine makes `bytes` of room above
    /// its reserve, as the elastic KV does, or says why not. Null: no room is made.
    std::function<bool(uint64_t bytes, std::string& err)> graph_room;
    /// The same for an adapter window's solo graph (counted nowhere else; it holds device memory with or without the KV floor).
    /// Short of room, `capture` gives up the least lately used adapter-window graphs (never a base graph). Null: no room is made.
    std::function<bool(uint64_t bytes, std::string& err)> lora_graph_room;
    /// commit_p1 (the lazy loop): set, a looped piece's graphs take their room here (the LoRA arena: charged once per graph, given back by
    /// loop_graph_release when they are destroyed) instead of graph_room
    std::function<bool(uint64_t bytes, std::string& err)> loop_graph_room;
    std::function<void(uint64_t bytes)> loop_graph_release;
    /// the charge of the looped graphs loop_release destroyed, kept (a destroyed graph's pages stay with the driver; giving the charge back
    /// would rebuild the arena's granules from fresh memory): the next captures use it first; lp_drop_kept gives it back (the arena's reclaim)
    uint64_t lp_drop_kept();
    static constexpr uint64_t kLoraWindowGraphBytes = 8ull << 20;   ///< budget for one adapter window graph (measured in window 2: 2-6 MiB each)
    Verifier() = default;
    ~Verifier();
    /// Frees the window's device graphs and arenas, so the card's room is back. The window cannot run again after it.
    /// Each card's memory is freed on that card.
    void give_back();
    /// The LoRA pool's hot ADD (serve/lora_pool.cpp): whether this stage can take an adapter with modules in `layers` (it has the row
    /// masks and scratch of a stage that had adapters at the start), the adapter sets again from the changed layouts, and every captured
    /// graph dropped (they carry the old tables' kernel parameters; they capture again on use).  Between windows, nothing in flight.
    /// `experts`: `layers` carry routed-expert modules (kinds 14 / 15): a stage that runs one of them must also pass xlora_accepts.
    bool lora_accepts(const std::vector<int64_t>& layers, std::string& err, bool experts = false) const;

    void lora_refresh();
    void lora_drop_graphs();
    /// Whether this stage runs expert-adapter windows (kLwExperts): the device-planned tail with its glue chain on every layer's
    /// experts, no MXFP8 / NVFP4 tiles, no peer tile build, and gate/up formats the CPU tier's xl path takes.  err: why not.
    bool xlora_accepts(std::string& err) const;
    /// Whether layer `l`'s experts run native_expert_grouped with the adapter's gu hook (the glue chain's alternative): the plain SwiGLU on
    /// q8_1 rows, no per-expert formats, no tiles, no VRAM share's pair kernels.
    bool xl_grouped_ok(int64_t l) const;
    /// The device memory the live adapter-window solo graphs (classes >= 1) took, as measured at their captures (the arena's charge).
    uint64_t lora_graph_bytes() const;
    bool lora_give_graph();   ///< destroys the least lately used adapter-window graph (the arena's room for a table load); false when none; nothing in flight
    /// Called after an adapter window's graph is captured and its size is known: the engine charges it to the LoRA arena.
    std::function<void()> lora_graph_done;
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    /// The peer expert tier the window drives itself (persistent kernel, mapped rings) instead of the pool launching it
    /// per layer.  Before init.
    void set_peer(PeerExperts* peer) { peer_ = peer; }
    /// A further peer card's expert tier, served like the first by a persistent kernel of its own (its own ring,
    /// doorbell and done word); only with the device-planned MoE tail.  Before init, after set_peer.
    void add_peer(PeerExperts* peer) { xpeers_.push_back(peer); }
    /// The CPU pool and the expert source the window's CPU tier runs on: between doorbells the parked workers predict
    /// the next layer's CPU experts (its router on this layer's FFN input) and read the likeliest into their caches.
    /// Before init; only with the device-planned MoE tail.
    void set_cpu_warm(basalt::kernels::cpu::ExpertPool* pool, ExpertSource* src) { warm_pool_ = pool; warm_src_ = src; }
    /// The host gets each ring's picks with their weights (GpuPlanSink::ext_w): it computes light misses from Q2_0 copies. Before init.
    void set_pick_weights() { pick_weights_ = true; }
    /// Stops the warm-up batch if one is live.
    void stop_cpu_warm() { if (warm_pool_ != nullptr) warm_pool_->idle_stop(); }
    /// Opt-in routing changes, each of which changes the output; before init, and only with the device-planned MoE
    /// tail (otherwise init switches them off).  Route tail skip: see `kernels::route_tail_skip` (0 = off).
    void set_route_tail_skip(int rank) { route_tail_skip_ = rank; }
    /// Residency-biased routing: see `kernels::route_prior_top10` (0 = off).
    void set_route_prior(float lambda) { route_prior_ = lambda; }
    /// What the routing changes did since the start, one line each; empty when none applied.
    std::vector<std::string> route_report() const;

    /// The watchdog's view of the window in flight: the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// the device plan's words while a window is stalled - the ring CUDA0 last published and its tiers, and on the peer
    /// card the ring it was rung for, the ring it finished and whether its kernel still runs.  Empty without the
    /// device plan.
    std::string dm_note() const;

    /// raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU cannot finish
    /// drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the paths that give up on
    /// the engine (a timed-out window, the serve watchdog): the window then ran on whatever the flags guarded, so this
    /// verifier refuses every later window.  True when the streams finished.
    bool release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyMaxT (a batch window's rows; a solo window and a segment hold at most kVerifySegMaxT).  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);
    /// The device arena init carves for windows of up to max_t rows over a session of `max_cells` cells and `k` routed
    /// experts a token, with a head of this form (null: none) and `n_vocab` rows: what a start sizes its expert cache
    /// beside, and what --gpu-plan counts, from the pack and the flags alone.
    static uint64_t arena_bytes(const ModelGeometry& g, const NativeHead::Form* head, int64_t n_vocab, int64_t k,
                                int64_t max_cells, int max_t);
    /// The bytes of the device arena `init_slots` allocates for `slots` sessions (0: none) under windows of up to `max_t`
    /// rows with `k` routed experts a token.
    static uint64_t slots_arena_bytes(const ModelGeometry& g, int64_t k, int slots, int max_t);
    /// The current card's one-time kernel checks and tables (and the kernel modules they load), which `init` needs: a
    /// start runs it before the expert cache is sized, so the free memory the cache is sized from has them out.
    static void prepare_device();
    /// The window capacity in rows given to init.  A batch planner must never build a window with more rows than this;
    /// kVerifyMaxT only bounds the graphs, not this verifier.
    int max_t() const { return max_t_; }
    /// The bytes of the device arena init carved.
    uint64_t arena_held() const { return arena_held_; }
    /// The rows of one solo window (a single sequence's): the graphs of those are captured for 1..solo_max_t().
    int solo_max_t() const { return max_t_ < basalt::kernels::kVerifySegMaxT ? max_t_ : basalt::kernels::kVerifySegMaxT; }
    /// The rows of a batch window the device-planned MoE tail holds (0: the tail is off; a window of more rows plans its
    /// experts on the host).
    int dm_rows() const { return dm_ != nullptr ? dm_rows_ : 0; }
    /// Max thinking through the device-planned tail (experts in host RAM): windows of thinking rows only, at most this many
    /// rows (0: the stage widens per row, or max thinking is off)
    int wide_rows_cap() const;
    /// The last window was refused for the quality mode of its rows, before anything ran, and `s` has one: its request ends,
    /// the other slots go on.
    bool mode_refused(const SessionState& s) const { return mode_refused_ && s.quality != 0; }
    bool mode_refused() const { return mode_refused_; }
    /// Whether its windows can hold rows of a lossy quality mode (route_mode.hpp): 512 experts planned on the device.
    bool has_modes() const { return dm_ != nullptr && g_ != nullptr && g_->n_expert == 512; }
    // Without a peer, this path sends nonresident experts to the CPU. Residency-dependent routing is excluded.
    // Solo uses the device MoE at every valid width; segmented windows also have a device row limit.
    bool loan_cpu_misses(int segmented_rows = 0) const {
        return tail_on() && route_prior_ <= 0 && route_tail_skip_ <= 0 &&
               (segmented_rows == 0 || (batch_dm_ && segmented_rows <= dm_rows_));
    }
    bool zero_doorbell() const { return ar_on(); }   // every window plans its experts on the device (no host-planned rows)
    /// The R-row batch window's graphs (this doorbell variant) and its commit's are captured: such a window captures nothing.
    bool batch_rows_held(int R) const {
        const int rb = batch_graph_rows(R);
        const auto x = exec_bm_.find(bkey(rb));
        const auto c = commit_bm_.find(rb);
        return x != exec_bm_.end() && x->second != nullptr && c != commit_bm_.end() && c->second != nullptr;
    }
    /// A slot's QSA K/V is streamed from RAM (batch windows resolve it before they attend).
    bool batch_streamed() const { return batch_stream_; }
    /// The batch window's and its commit's graphs for R rows captured now (a start's warm-up), as its first window would.
    bool capture_batch_rows(int R, std::string& err) {
        return refresh_ar(err) && capture_batch(R, err) && capture_commit_batch(R, err);
    }
    /// The stream its windows and commits run on.
    cudaStream_t stream() const { return cs_; }

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Row `t` of the last window's head logits (n_vocab floats) to the host, every one exact. Valid after run().
    bool copy_logits(int t, float* host) const;
    /// Rows t0..t0+n of the last window's head: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to `host` (basalt/kernels/logprobs.hpp). Valid after run().
    /// `bounded`: a screened head's rows outside its exact list stay at their upper bounds (no exact pass again), so
    /// the log-sum-exp reads a little high: for an estimate, such as the draft rule's confidence of the target.
    bool row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded = false);
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const basalt::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        phase_.reset(sp.think_temperature, sp.think_close_id, sp.think_close_seq, sp.think_close_seq_n);
        if (next_) next_->set_sampling(sp);
    }
    /// The sampler's buffers for a list longer than its top_k kernels keep (top_k 0, or above 64), on the stream the
    /// head samples on (the last stage's); false with `err` when the memory cannot be had.
    bool reserve_wide_sampler(std::string& err);
    /// A wide list or a logit bias needs every logit: a two-stage head (exact only near the top,
    /// q6k_vhead, or a Q8_0 head's screened window, q80p_vhead) is run again exactly over the window's T columns, the
    /// plain kernel's bits.  Other heads, or a window whose head was exact: nothing.
    bool exact_head_rows(int T, std::string& err);
    /// Draws row `t` of the window just run again under optional packed allow bitmask `allow_mask` (`n_words` uint32_t
    /// words; bit 0 bans) and optional per-token `bias` (`n_vocab` floats, overriding the request's logit_bias for this
    /// draw when non-null), keeping penalties, filters and position draw. `pos0` is the window's first position; a
    /// batch window's row ignores it and draws with its own slot's sampling and position. The token is in `token`; the
    /// window's other rows are untouched.
    bool resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& token,
                      std::string& err);

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len` int32
    /// slots at that stride (`basalt::kernels::penalty_rows` builds them), most recent token LAST, unused front slots
    /// -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t.  Null disables the
    /// penalties entirely - the neutral run's sampling call is byte-for-byte the plain one.  The engine re-uploads the
    /// rows before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose picks are
    /// discarded - a prompt read through windows commits every token - so they cost no sampler launch or sync and
    /// never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }
    /// Skip exact head scoring below this row for the next window.
    void set_head_from(int t) { head_from_ = t; if (next_) next_->set_head_from(t); }
    /// On: a sampled window also leaves draft_prob(t), the probability row t's final distribution gives the window's
    /// token t + 1 (t < T - 1), for relaxed acceptance.  The picks are unchanged.  Off by default; set per request.
    void set_draft_probe(bool on) { draft_probe_ = on; if (next_) next_->set_draft_probe(on); }
    /// Valid after a sampled run() with the probe on.
    float draft_prob(int t) const { return next_ ? next_->draft_prob(t) : ((volatile float*) h_qp_)[t]; }
    /// After a sampled run(): row t's kept list at [t * kTopIds, (t + 1) * kTopIds), best first, -1 after it.
    /// nullptr after a window that did not sample.
    static constexpr int kTopIds = 8;
    const int32_t* top_ids() const { return next_ ? next_->top_ids() : (top_valid_ ? h_top_ : nullptr); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R_all` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// Max thinking (before init): the rows of a slot whose SessionState::wide is set route `k` experts in the layers
    /// from `first_layer` on, every other row the model's own count. 0 = off.
    void set_wide(int k, int64_t first_layer) { wide_k_ = k; wide_from_ = first_layer; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }
    /// The 8-bit copies of every layer's hyper-connection matrices (and the head's) on the current device, from the
    /// model file's table, their bytes copied in `reads`' pass; called before the expert cache takes the free memory.
    /// False with `err` when a matrix this device holds has no copy in the table or no VRAM for it.
    static bool prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err);
    /// The CUDA0 bytes the GDN mixer split by key head loads after the expert cache is sized (CUDA0's packed rows and
    /// columns of its key heads), for CUDA0 on dev0 and the peer on dev1; 0 when the split is not taken.
    static int64_t gs_cuda0_bytes(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1);
    /// The peer bytes the split loads after the peer's expert tier is filled (its key heads' rows, columns, gates,
    /// state slices and the mixer's rows); 0 when the split is not taken.
    static int64_t gs_peer_bytes(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1);
    /// Prices the GDN mixer split at start and keeps it only when its modelled decode saving beats its cost: the
    /// `displaced` expert bytes its peer reserve pushes off the peer.  Windows of up to max_t tokens.  Call before
    /// gs_cuda0_bytes / gs_peer_bytes; true when the split is taken.
    static bool gs_decide(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1, int max_t, int64_t displaced);
    /// The peer bytes the head split by vocabulary loads after the peer's expert tier is filled, for a head of
    /// `row_bytes` per row and native `type`, windows of up to max_t tokens; 0 when the split is not taken.
    static int64_t hs_peer_bytes(size_t row_bytes, int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1);
    /// The head is split for its two-stage screen (a Q8_0 head, a peer slower than CUDA0): the peer's bytes are taken
    /// before its expert tier is filled.
    static bool hs_two_stage(int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1);
    /// The bytes prepare_hc8 will place when `has` names the tensors the model holds (0 with the copies off).
    static uint64_t hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g);

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.  `parts`: 1 launches
    /// the commit graph, 2 advances `ss.ple_prev` (3: both, in that order).
    bool commit(int n_keep, std::string& err, int parts = 3);
    /// The commit with its graph launched later: `ss.ple_prev` advances now, the graph at commit_flush (the drafter's
    /// launch hook, so the draft's kernels go first), or before anything that needs it (a window, wait_commit, a commit)
    bool commit_defer(int n_keep, std::string& err);
    bool commit_flush(std::string& err);
    /// --exp commit_early: a one-row window's commit graph goes out right behind the window, before its results are
    /// read (its only row is always kept); the window's commit call then advances only the host's side.
    bool commit_early(std::string& err);
    /// the residency tables uploaded now (between windows) rather than at the next run()
    bool dm_presync(std::string& err) { return !tail_on() || dm_sync(err); }
    /// Work queued on `s` after this call starts only once the window stream has run everything queued on it so far (the
    /// residency uploads of dm_presync), so a large copy on `s` cannot hold the small uploads back in the copy queue.
    bool dm_fence(cudaStream_t s);
    /// The adaptive tier's landed words (DmGlueArgs::landed): device, one per layer, null without the device-planned
    /// tail.  A round's copies into the slots write the round's number into a layer's word once that layer's are in.
    unsigned int* landed_words() const;
    /// Every window's gate/up launch waits for its layer's word (each window size captured, each layer's routed experts
    /// through dec_moe_glue): a round's incoming experts may be resident before their copies are done.
    bool landed_ok() const;
    /// The windows from the next on wait for `round`'s copies (queued on the window stream).
    bool landed_need(uint32_t round, std::string& err);
    /// `f` runs on the calling thread of the next `run`, right after the window's graph is launched.
    void set_post_launch(std::function<void()> f) { post_launch_ = std::move(f); }
    /// hands it over (empty if none) to run elsewhere: the next `run` no longer sees it
    std::function<void()> take_post_launch() {
        std::function<void()> f = std::move(post_launch_);
        post_launch_ = nullptr;
        return f;
    }
    /// runs it now if no window has since (a request ending)
    void flush_post_launch() { if (auto f = take_post_launch()) f(); }
    /// `f` runs on the calling thread of the next `run`, once the host has served the last layer's ring (every routed
    /// entry of the window has been counted) and before the window's end is awaited.
    void set_served_hook(std::function<void()> f) { served_hook_ = std::move(f); }

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds the SEGMENTS of several INDEPENDENT sequences: segment s is `lens[s]` consecutive tokens
    // of slot s at the slot's own positions, reading and writing slot s's own state (GDN recurrence and conv
    // history, QSA K/V and indexer, PLE history), which lives in `slots[s]` - a session carved like this
    // verifier's own (same layer range, same max_cells).  Everything that is per row (hyper-connections, dense
    // projections, router, shared expert, the routed experts on the GPU and the CPU, the head) runs once over the
    // window's rows, so the weights are read once per window for all the sequences.  A segment's rows are a solo
    // window of that slot, so a slot's greedy tokens are its solo greedy tokens (modulo the multi-token CPU kernel
    // choice).  The window graph is keyed by the row count alone; the split into segments is data.  Each segment
    // then keeps its own number of rows (commit_slots), as a solo commit does.
    //
    // No drafting here: the caller supplies the tokens of every segment.  `init_slots` once after `init` (S <= max_t); a layer
    // split's stages each get their own sessions, and run_slot_segs/commit_slots continue into the next stage.
    ///
    /// `n_loop` > 0 (Looped-Qwen4, set_loop first): the LAST n_loop sessions are loop sessions, carved over this stage's part of the
    /// core, [max(lb_, core_lb), min(le_, core_le)) (their gdn_ord0 / qsa_ord0 are that range's); their QSA tables exist only
    /// for those layers and they have no PLE history.  They are run only by run_loop_segs.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err, int n_loop = 0);
    int n_slots() const { return (int) slots_.size(); }
    /// Captures every window width's graph now (the solo windows, and the batch windows when slots exist), so no
    /// request pays a capture while others decode.  After the verifier is configured.
    bool warm_graphs(std::string& err);
    /// A window of S segments: segment s feeds lens[s] tokens (concatenated in `tokens`, at most max_t in all) of
    /// slot slots[s] (distinct slots in any order) from position pos0[s]; out[r] = the pick after row r.  The slots
    /// not listed are not touched, so an idle slot keeps its state (a finished conversation it may continue later).
    bool run_slot_segs(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                       PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Looped-Qwen4: this stage's loop weights (kernels/loop.hpp, uploaded on this verifier's device), the core [core_lb, core_le)
    /// (12, 28) and the shared mapped "loop back" rows (max_t rows: [R][bo][inj], cudaHostAllocMapped|Portable, the engine owns it).
    /// Allocates this stage's anchor / s0 / s_prev rows, loop scratch and per-pass commit replay rows for its core layers.
    /// Call after init (and set_stage/set_next) and before init_slots, on every stage, with the same back buffer.
    bool set_loop(const basalt::kernels::LoopDev* dev, int64_t core_lb, int64_t core_le, float* back, std::string& err);
    /// commit_p1 (--exp loop_p1) is lazy: set_loop takes no device memory; loop_mem puts the loop's buffers (loop_mem_bytes) over `mem`
    /// (null: allocated here) before the first looped window, loop_unload drops them and the looped pieces' graphs (between windows).
    bool loop_mem(void* mem, std::string& err);
    uint64_t loop_mem_bytes() const { return loop_bytes_; }
    void loop_unload() { loop_release(); }
    /// Looped FN: the hidden LoRA adapters' bits (lora.hpp row-mask bits) a looped window's rows carry on top of the real slot's: pass_bits[p - 1]
    /// on the rows of pass p's pieces (p = 1..passes - 1, null or 0 = none), coda_bit on the tail's.  Call after set_loop; the plain pieces and
    /// plain windows are untouched.  A bit that no layer module of this stage uses changes no window class.
    void set_loop_adapters(const uint32_t* pass_bits, int n_passes, uint32_t coda_bit);
    /// A looped window (call on stage 0; it drives every stage through next_, piece by piece - see loop_window.cpp): rows / lens / S /
    /// tokens / pos / pool / user / out as run_slot_segs.  The first S_loop (1..S) segments are the looped ones, the rest plain: every
    /// segment runs the pass-0 pieces and the tail on its real slot, only the looped prefix runs the passes >= 1;
    /// loop_slots[(p - 1) * S_loop + s] = the slot index of looped segment s's pass-p loop session (the same index on every stage).
    /// The slots' sampling, ucen, LoRA mask and max thinking apply to every pass.  The window's commit is commit_slots /
    /// commit_slots_begin / commit_slots_end as for a plain window, every piece committed with the caller's n_keep, where
    /// keep_of[s] = the index in n_keep of window segment s (nullptr: s itself).
    bool run_loop_segs(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                       const int* loop_slots, int S_loop, const int* keep_of, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// --profile: host-measured ms per window of each piece of the looped windows since the last call (launch to sync, the
    /// CPU experts' service included), one line per piece; empty before any looped window.  Stage 0 reports the chain.
    std::string loop_report();
    /// This stage's part of run_slot_segs only: its window, no next stage.  `out` is filled when this is the last stage.
    bool run_slot_segs_one(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Keep the first n_keep[s] (1..lens[s]) rows of segment s: its slot's state advances by those tokens only and
    /// is exactly what a solo commit of that many leaves.
    bool commit_slots(const int* n_keep, std::string& err);
    /// The same in two halves: `begin` stages the counts and launches the commit graph, `end` waits for it.  What
    /// does not read the committed state (the draft layer from the window's rows) can run between them.
    bool commit_slots_begin(const int* n_keep, std::string& err);
    bool commit_slots_end(std::string& err);
    /// A slot's sampling (temperature / top_p / top_k / min_p / seed / penalties, the histories by set_batch_history):
    /// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
    /// default.  Set on the first stage, it reaches the last.
    /// A slot's rows of the image position table (mrope.hpp): its rows' rotary positions are staged as table rows
    /// `offset + cell`, so slots with different image layouts rotate by their own table rows (0: the identity rows).
    void set_slot_rope_offset(int slot, int32_t offset) {
        if (slot >= 0) {
            if ((size_t) slot >= slot_rope_off_.size()) slot_rope_off_.resize((size_t) slot + 1, 0);
            slot_rope_off_[(size_t) slot] = offset;
        }
        if (next_) next_->set_slot_rope_offset(slot, offset);
    }
    /// The solo windows' offset into the same table (the bound slot's): their rows rotate by table rows `offset + cell`.
    void set_solo_rope_offset(int32_t offset) {
        solo_rope_off_ = offset;
        if (next_) next_->set_solo_rope_offset(offset);
    }
    /// The engine slot a solo window belongs to (its weight-table row): per case, not per row.
    void set_solo_slot(int slot) {
        solo_slot_ = slot;
        if (next_) next_->set_solo_slot(slot);
    }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        // a phased request runs one slot (the loop adapter does too): the last request's split is the active one
        phase_.reset(sp.think_temperature, sp.think_close_id, sp.think_close_seq, sp.think_close_seq_n);
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    /// The next batch window's penalty histories: one row of `len` int32 per window row (penalty_rows), on the last
    /// stage's device; a row of a slot with a penalty window is drawn with its tail.  Null: the window has no penalties.
    void set_batch_history(const int32_t* rows, int len) {
        bh_d_ = rows;
        bh_len_ = len;
        if (next_) next_->set_batch_history(rows, len);
    }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);
    /// The solo windows (run, commit) work on session `s` from here on: a session carved like init's, kept at one
    /// address (its graphs are keyed by it).  Back to init's session: bind_session(&ss).  No copy of any state; a
    /// session's graphs are captured on its first use, or ahead of it by warm_session.
    /// A session without graphs of its own takes a new set when `fresh` (its own instances, captured for it), else the
    /// least recently bound other session's set, pointed at it on each graph's next capture.
    bool bind_session(SessionState* s, std::string& err, bool fresh = false);
    /// Captures every solo window width's graph and the commit for session `s` now (a new set when `fresh`, else another
    /// session's, pointed at `s`); free when `s` holds a set of its own already.
    bool warm_session(SessionState* s, std::string& err, bool fresh = false);
    /// Whether session `s` holds a set of solo graphs (bound now, or kept for it).
    bool has_solo_set(SessionState* s) const {
        return s == ss_ ? exec_[1] != nullptr || commit_exec_[0] != nullptr || commit_exec_[1] != nullptr : solo_sets_.count(s) > 0;
    }
    /// The sets of solo graphs held for sessions other than init's.
    int solo_set_count() const;
    /// The last batch window's staged-copy stamps (ns, two a layer: start, end; 0: no copy that layer); false before any.
    bool link_stamps(std::vector<unsigned long long>& out);

    // ---- PIPELINED WINDOWS (a layer split of two stages with two chains of verifiers over the same sessions, A and B).
    /// The next window's graph on this verifier waits for `e` (then it forgets it): work on the same card it must not
    /// overlap, such as the drafter's chain.
    void set_wait_event(cudaEvent_t e) { wait_ev_ = e; }
    /// The block drafter's taps: once the attention read of layer l + 1 has completed layer l (one of `layers`, slot k),
    /// the mean of each window row's streams goes to taps + r * ld + k * n_embd.  Set before the windows are captured.
    /// The last layer of `layers` (the model's last) reads the final norm's mix instead (the head's read).
    void set_dflash2_taps(float* taps, int64_t ld, std::vector<int> layers) {
        df_taps_ = taps;
        df_ld_ = ld;
        df_layers_ = std::move(layers);
        if (lb_ == 0 && next_ == nullptr && df_taps_ev_ == nullptr)
            (void) cudaEventCreateWithFlags(&df_taps_ev_, cudaEventDisableTiming);
    }
    /// A solo window's graph records this once its layers (so its taps) are done (a one-card chain of one stage, its
    /// windows without the device-planned MoE tail), else null: the block drafter's commit of the window's rows may
    /// start there, beside the window's head.
    cudaEvent_t df_taps_event() const { return lb_ == 0 && next_ == nullptr && !tail_on() ? df_taps_ev_ : nullptr; }
    /// `f` runs on the calling thread of the next solo `run`, right after its graph is launched (once), when that graph
    /// records the taps event: a window that leaves the zero-doorbell graph drops it, and nothing ran early.
    void set_taps_hook(std::function<void()> f) { taps_hook_ = std::move(f); }
    /// The DMTP drafter's taps: the same rows for its target layers, in place of the dflash2 drafter's.
    void set_dmtp_taps(float* taps, int64_t ld, std::vector<int> layers) { set_dflash2_taps(taps, ld, std::move(layers)); }

    Verifier* next_stage() const { return next_; }
    /// run_slot_segs goes on into next_stage() after this stage's window (not the last stage).
    bool continues() const { return next_ != nullptr && le_ < g_->n_layers; }
    /// The user pointer next_stage()'s pool calls get.
    void* next_user() const { return next_user_; }
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    double ms_launch = 0;   ///< host time inside the window graph's launch
    double ms_stage_run = 0;   ///< host time from the window graph's launch to the end of its sync (run_slot_segs)
    int64_t windows = 0;
    /// --profile: GPU stage times of the windows since the last call (ms per window), as one line; empty when off.
    std::string profile_report();
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    /// --exp phase_log=1 (which turns the --profile stamps on): the stage times (ns, [GDN / QSA layers][stamp index], as
    /// prof_sum_ holds them) and the first-to-last stamp span of the runs since the last `pw_take`.
    struct PwStages {
        double s[2][kProfPer] = {};
        double gpu = 0;
        int runs = 0;
        static constexpr int kPieces = 4;
        double piece_gpu[kPieces] = {};   ///< looped windows: the first-to-last stamp span (ns) of each piece's run (gp<i> on the PW line)
    };
    /// The Engine page's Profile (serve/profile_run.cpp): stage stamps in the window graphs on or off, between windows and with nothing in
    /// flight.  The graphs go (the stamps are part of them) and capture again on their next use.
    bool stamp_windows(bool on, std::string& err);
    /// One plain window's stamps: the main card's (kProfPer a layer, then the head's), the host's per layer (steady clock, us: the doorbell
    /// seen, its experts done, how many) and for the table's rows, and the second card's (8 a layer, DmPeerArgs::stamps_m).
    struct WindowStamps {
        struct Host { double seen = 0, done = 0; int experts = 0; };
        std::vector<unsigned long long> gpu, peer;
        std::vector<Host> host;
        double ple_end = 0;
        bool full = false;
    };
    /// The last window's, once; null when none was stamped since the last call.  Valid until the next window.
    const WindowStamps* take_stamps() { return std::exchange(stamps_.full, false) ? &stamps_ : nullptr; }
    PwStages pw_take() {
        PwStages r = pw_;
        pw_ = PwStages{};
        return r;
    }

private:
    struct WindowRecorder;
    PeerExperts* peer_ = nullptr;
    std::vector<PeerExperts*> xpeers_;
    basalt::kernels::cpu::ExpertPool* warm_pool_ = nullptr;
    ExpertSource* warm_src_ = nullptr;
    DecMoe* dm_ = nullptr;   // the device-planned MoE tail (null: off)
    int dm_rows_ = 0;        // the rows of a window it holds
    /// The rows a window holds when `init` is asked for `max_t`: at most as many as fit their entries in the device plan.
    static int plan_rows(const ModelGeometry& g, int64_t k, int max_t);
    // the window's sizes that the arena's layout reads: the vocabulary, the selection width, the index blocks, the plan
    void size_window(int64_t n_vocab, const ModelGeometry& g, int64_t max_cells, int64_t k, int max_t);
    // lays the arena out from `base` (null: counts only) for the head of form `head_form_`; its bytes
    uint64_t carve(uint8_t* base, const ModelGeometry& g, int64_t k, int max_t);
    /// The windows run the tail now: always when the stage started with experts out of VRAM, and on a stage that started
    /// with every expert resident only while some are out (ar_off_); its zero-doorbell windows use nothing of the tail.
    bool tail_on() const { return dm_ != nullptr && !ar_on(); }
    bool dm_init(std::string& err);
    /// The routed-expert LoRA buffers of the device-planned tail (DecMoe::xl_*), once, and the adapter's tables checked on every card that
    /// computes experts (one expert adapter at a time, its geometry the model's); false (err) when the tail is off, the adapter does not fit
    /// or the buffers cannot be allocated.
    bool dm_xl_alloc(std::string& err);
    void dm_xl_free();
    /// The expert adapter's slice heat counted in device memory: copied out and added to the pool's counters every few windows (dm_begin).
    void xl_heat_tick(bool xl_win);
    /// The routed-expert LoRA of this window on device `dev`, from the pool's tables (lora_xl_args) with the card's scratch `zh` and the dy
    /// rows `dy`: false without exactly one registered expert adapter.  `cpu` (optional): the CPU tier's view of the same.
    bool xl_build(int dev, float* zh, float* dy, const uint32_t* row_mask, const uint32_t* row_slot,
                  basalt::kernels::DmXl& out, basalt::kernels::cpu::ExpertXl* cpu = nullptr) const;
    // the head split by vocabulary with the peer card, when the peer streams its rows faster than CUDA0 does
    void hs_init();
    void hs_free();
    /// The peer's share of this window's head (T columns), queued behind its persistent window: a no-op without the
    /// two-stage split or for an exact head.
    bool hs_launch(int T, std::string& err);
    // the GDN mixer split by key head with the peer card, when the peer streams the mixer's bytes faster than CUDA0
    void gs_init();
    void gs_free();
    // the peer's heads of every GDN layer between CUDA0's full state and gs_state_: to the peer before the first split
    // window, back before anything reads the whole state (wait_commit, a batch window); between windows only
    bool gs_move(bool to_peer, std::string& err);
    bool dm_sync(std::string& err);        ///< the residency tables to the devices, before a window
    /// the tail's window start (tables, flags, the peer window); `steps` rings for the peer window (0: all of the stage's layers' rings)
    bool dm_begin(std::string& err, DecodeGaps* gm, int64_t steps = 0);
    bool dm_end(std::string& err);         ///< the peer window's end
    void dm_stamps();                      ///< --exp peer_stamps=1: the window's peer stamps summed and logged
    void dm_free();
    std::string peer_released();           ///< after a release: whether the peer window ended (see dm_note)
    bool capture(int T, std::string& err);
    // run(), in three parts: the launch, the host's serving of the rings, the finish
    bool run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after = nullptr);
    bool run_serve(PoolMultiFn pool, void* user, std::string& err);
    bool run_end(int32_t* out, std::string& err);
    /// A Q8_0 head in bit planes runs two-stage in the window (q80p_vhead) with the exact list this long: the top_k of
    /// a sampled request (64 at most), 1 for a greedy pick; 0 (every row exact) for a request whose sampling reads more
    /// than that list: a longer list, a logit bias, non-neutral penalties.
    int head_keep() const;
    /// The list length for the next launched window (stream-ordered, written only when it changes).
    void set_head_keep(int keep);
    /// After a two-stage window: the head again over its columns, every row exact (the plain kernel's bits).
    bool head_exact_again() const;
    bool window_intact(std::string& err);   // after a window's sync: false when a bounded device wait of it timed out
    void ar_handoff();                      // the zero-doorbell window's one hand-off (its rows are staged)
    bool ar_plan_intact(std::string& err);  // after a zero-doorbell window: false when its plan met an expert out of VRAM
    /// One step of the host's service of the window's rings: 1 = every ring served, 0 = the GPU has not reached the next
    /// one, -1 = an error.
    int serve_poll(PoolMultiFn pool, void* user, std::string& err);
    struct WindowFlight {
        int T = 0;
        int64_t pos0 = 0;
        bool do_ple = false, ple_early = false, sampled = false, biased = false, early_sample = false, probe = false;
        std::vector<uint32_t> ple_rows;
        int64_t k = 0;                      ///< the next ring to serve
        bool waiting = false;               ///< the wait for ring k has started
        uint32_t spins = 0;
        std::chrono::steady_clock::time_point wait_t0, last_flush;
    } fl_;
    float* df_taps_ = nullptr;   ///< set_dflash2_taps
    int64_t df_ld_ = 0;
    std::vector<int> df_layers_;
    cudaEvent_t wait_ev_ = nullptr;
    cudaEvent_t ev_opt_ = nullptr;         ///< recorded behind an optimistic commit
    bool pdl_rec_ = false;   // record_window may use programmatic dependent launch
    bool pdl_off_ = false;                 ///< ... a window failed to capture with it: the later ones go without
    // batch windows (see init_slots)
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
    /// One window graph per (hand-off base, row count, doorbell variant) and one commit graph per row count.  Which
    /// slots the rows are is data (the staged segment tables), so a membership change re-records nothing.
    std::map<uint64_t, cudaGraphExec_t> exec_bm_;
    std::map<int, cudaGraphExec_t> commit_bm_;   // the indexer, PLE and table commits, on the window's stream
    std::map<int, cudaGraphExec_t> commit_gm_;   // the GDN commit, on the commit stream
    std::map<int, uint64_t> bm_used_;     ///< the window counter of each row count's last window (the graphs the least lately used go first)
    uint64_t bm_tick_ = 0;
    /// Destroys the graphs of the row count whose last window is the oldest (not `keep`, not the last window's): the device
    /// cannot hold another row count's. False when none is left to give up.
    bool evict_batch_graph(int keep);
    int last_rows_[basalt::kernels::kVerifyMaxT] = {};                ///< the slot of each row of the last batch window
    const int32_t* bh_d_ = nullptr;        ///< set_batch_history
    int bh_len_ = 0;
    int last_nseg_ = 0, last_seg_slot_[basalt::kernels::kVerifyMaxT] = {}, last_seg_len_[basalt::kernels::kVerifyMaxT] = {};   ///< its segments
    std::chrono::steady_clock::time_point commit_t0_;   ///< commit_slots_begin
    std::vector<int> commit_next_keep_;                 ///< its counts, for the next stage
    uint64_t bkey(int S) const {
        return (uint64_t) S << 32 | (ar_off_ ? (1ull << 63) : 0ull) | (wide_win_ ? (1ull << 62) : 0ull) | ((uint64_t) (lora_win_ & 7) << 59) | ((uint64_t) (lora_win_ >> 3) << 58) |
               (mode_win_ ? (1ull << 57) : 0ull) | (set_win_ ? (1ull << 56) : 0ull) | (trim_win_ ? (1ull << 55) : 0ull);   // (classes: bits 59-61 and the experts' bit 58, a wide window bit 62, one with a quality mode bit 57, one with an expert set bit 56, one with adaptive K bit 55)
    }
    /// Instantiates a finished batch capture as the executable of a new key.
    bool instantiate_batch(cudaGraphExec_t& ex, cudaGraph_t graph, std::string& err, bool priority = false);
    std::vector<basalt::kernels::SamplerParams> slot_sp_;
    std::vector<int32_t> slot_rope_off_;
    int32_t solo_rope_off_ = 0;
    /// The sampled slots' rows of the last batch window.  `sync` false queues the sampling and leaves the wait to the caller
    /// (the window's own wait covers it when it is queued before that wait).
    bool sample_rows(int S, std::string& err, bool sync = true);
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    /// The window's segment table, one entry per row: staged from the host (mapped) at the start of the window and of
    /// the commit, so the GDN kernels take slot identity as data.
    basalt::kernels::SegRow* h_segb_ = nullptr; basalt::kernels::SegRow* m_segb_ = nullptr;
    basalt::kernels::SegRow* segb_ = nullptr;
    // each segment's first row alone (entries past the window's segments carry j = 1): the segment kernels launch one
    // block row a segment instead of one a window row
    basalt::kernels::SegRow* h_segf_ = nullptr; basalt::kernels::SegRow* m_segf_ = nullptr; basalt::kernels::SegRow* segf_ = nullptr;
    int segf_cap_ = 0;
    /// The QSA chain's segment tables (qsa_seg.hpp): one entry per row and per segment, staged with the segment table;
    /// the per-layer, per-slot pointers are uploaded once.
    basalt::kernels::QsaSeg* h_qseg_ = nullptr; basalt::kernels::QsaSeg* m_qseg_ = nullptr;
    basalt::kernels::QsaSeg* d_qrows_ = nullptr;   ///< kQsaSegMaxRows row entries, then the segment entries
    basalt::kernels::QsaSeg* d_qsegs_ = nullptr;
    std::vector<basalt::kernels::QsaSegSlot*> d_qslots_;   ///< per QSA layer ordinal: [slot] (null outside the stage)
    float** d_ple_slots_ = nullptr;        ///< each slot's PLE history
    float* ple_work_ = nullptr;            ///< each row's PLE history while the window runs
    bool batch_dm_ = false;                ///< a batch window runs the device-planned tail
    bool batch_stream_ = false;            ///< a slot's QSA K/V is streamed: batch windows resolve before attending
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[basalt::kernels::kVerifyMaxT] = {};
    struct LoopPiece;
    bool capture_batch(int R, std::string& err, const LoopPiece* pc = nullptr);
    void collect_profile(const LoopPiece* pc = nullptr);   // --profile: add the last run's stamps to prof_sum_ (a looped piece: its own layers only)
    bool capture_commit_batch(int R, std::string& err, const LoopPiece* pc = nullptr);
    bool capture_commit_piece(int R, std::string& err, const LoopPiece* pc);   ///< a looped piece: GDN and side commit in one graph
    bool capture_commit_side_batch(int R, std::string& err);
    bool capture_commit_gdn_batch(int R, std::string& err);
    /// The window's graph key inputs (lora_win_, wide_win_) and the room its graph and commit need, taken before the rows are
    /// staged: a looped plan takes every piece's room before any piece runs (run_loop_segs), so a refusal leaves every slot's
    /// state as the window found it.  stage_batch calls it (twice, as the room can change the graph's variant).
    bool batch_room(const int* slots, const int* flag_slots, int S, int R, const LoopPiece* pc, std::string& err);
    /// `flag_slots` (looped pieces): the REAL slot of each segment, whose ucen / LoRA mask / max thinking / rope offset / sampling the
    /// rows carry while `slots` names the sessions (loop sessions) whose state the rows use; null: the same.
    bool stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0, std::string& err,
                     const int* flag_slots = nullptr, const LoopPiece* pc = nullptr);
    /// The launch of a staged batch window's graph `ex` over layers [a, b) of this stage and the wait for it (the host serves the
    /// rings of those layers, with the device-planned tail's begin / end around it), the window checks and the counters.
    bool batch_launch(cudaGraphExec_t ex, int64_t a, int64_t b, PoolMultiFn pool, void* user, std::string& err,
                      const LoopPiece* pc = nullptr);

    // ---- Looped-Qwen4 windows (loop_window.cpp): a window is a sequence of PIECES, each one captured batch graph on one stage
    // over a layer sub-range, whose rows are bound to the real slots or to the pass-p loop sessions.
    enum LoopIn { kLpEmbed, kLpHandIn, kLpBack, kLpKeep };
    enum LoopOut { kLpHandOut, kLpBackOut, kLpKeepOut, kLpHead };
    struct LoopPiece {
        Verifier* v = nullptr;     ///< the stage that runs it
        int idx = 0;               ///< its number in the window's list (the graph key)
        int64_t a = 0, b = 0;      ///< its layers [a, b) (physical ids)
        int64_t ring0 = 0;         ///< the ring ordinal of layer a: layer l rings at ordinal ring0 + (l - a) (ring number + 1); a plain window: l - lb_
        int pass = 0;              ///< 0: the real slots' rows (the model's own layers, the tail); p >= 1: pass p's loop sessions
        bool tail = false;         ///< layers past the core, after the last pass
        LoopIn in = kLpEmbed;
        LoopOut out = kLpHead;
    };
    const basalt::kernels::LoopDev* loop_dev_ = nullptr;
    int64_t loop_cl_ = 0, loop_ch_ = 0;   ///< the core [loop_cl_, loop_ch_)
    int loop_n_sess_ = 0;                 ///< the loop sessions at the end of slots_
    float* loop_back_ = nullptr;          ///< the shared loop-back rows
    float *loop_anchor_ = nullptr, *loop_s0_ = nullptr, *loop_sp_ = nullptr;   ///< [max_t][hc][n] each (null where this stage has no use)
    void* loop_scratch_ = nullptr;
    float* loop_deltas_ = nullptr;        ///< semantics 2: the pass's mixer deltas, loop_mix_deltas' [n_mix][T][hc*n] (null for semantics 1)
    void* loop_arena_ = nullptr;
    bool loop_arena_owned_ = false;       ///< loop_mem allocated loop_arena_ itself (loop_release frees it)
    uint64_t loop_bytes_ = 0;             ///< the loop buffers' bytes (loop_carve)
    uint64_t loop_carve(void* base);
    std::unordered_map<uint64_t, uint64_t> lp_charge_;   ///< loop_graph_room's charge per looped piece graph (exec_lp_'s key)
    void lp_uncharge(uint64_t key);                      ///< UINT64_MAX: every one
    uint64_t lp_kept_ = 0;                               ///< see lp_drop_kept
    uint32_t loop_pass_bits_[8] = {}, loop_coda_bit_ = 0;   ///< set_loop_adapters
    struct LoopRep { float *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *idx = nullptr; };
    bool loop_p1_ = false;                ///< --exp loop_p1 (commit_p1): no loop sessions; passes >= 1 on the real slots, their state writes undone
    float* loop_kv_save_ = nullptr;       ///< loop_p1: pass 0's raw K, V rows of this stage's core QSA layers ([qi - loop_q0_][K, V][max_t_][NKV * HD])
    std::vector<LoopRep> loop_rep_;       ///< pass p >= 1's replay rows of this stage's core GDN / QSA layers ([p - 1])
    int64_t loop_g0_ = 0, loop_ng_ = 0, loop_q0_ = 0, loop_nq_ = 0;   ///< those layers' first ordinals and counts
    /// The replay rows of the layer with ordinal `gi` / `qi` of pass `pass` (0: the window's own, indexed by ordinal).
    float* rep_qkv(int pass, int64_t gi) const;
    float* rep_h(int pass, int64_t gi) const;
    float* rep_gate(int pass, int64_t gi) const;
    float* rep_beta(int pass, int64_t gi) const;
    float* rep_idx(int pass, int64_t qi) const;
    static uint64_t lkey_of(uint64_t bk, int idx) { return bk | ((uint64_t) idx << 48); }   ///< a piece's graph key (bits 48-52)
    std::map<uint64_t, cudaGraphExec_t> exec_lp_;   ///< a piece's window graph, by lkey_of(bkey(R), idx)
    std::map<uint64_t, cudaGraphExec_t> commit_lp_; ///< its commit graph, by lkey_of(R, idx)
    // stage 0 only: the plan and the window just run, for its commit
    std::vector<LoopPiece> loop_plan_;
    /// One piece's run: its own rows (all S segments for pass 0 and the tail, the looped prefix for a pass >= 1) and each segment's index in the commit's n_keep.
    struct LoopRun { int piece = 0; int R = 0, S = 0; std::vector<int> slots, lens, keep_of; std::vector<int64_t> pos0; std::vector<int32_t> tokens; };
    std::vector<LoopRun> loop_runs_;
    bool loop_commit_pending_ = false;    ///< a looped window ran and is not committed
    bool loop_commit_done_ = false;       ///< commit_slots_begin launched every piece's commit: commit_slots_end waits for them (loop_commit_end)
    bool loop_commit_open_ = false;       ///< this verifier has a looped commit graph in flight (the host tables it reads must stay as they are)
    std::chrono::steady_clock::time_point loop_commit_t0_;   ///< its first launch
    std::vector<double> loop_ms_;         ///< per piece: host ms summed since loop_report
    struct LoopBd { double begin = 0, launch = 0, sync = 0, end = 0; };   ///< host ms of a piece's boundary: dm_begin + places, launch, the wait after the last ring, dm_end
    std::vector<LoopBd> loop_bd_;         ///< per piece, summed since loop_report
    int64_t loop_windows_ = 0;
    bool loop_plan(std::string& err);     ///< builds loop_plan_ from the chain (once)
    bool loop_run_piece(const LoopPiece& pc, const int* slot_ids, const int* flag_slots, const int* lens, int S,
                        const int32_t* tokens, const int64_t* pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    bool loop_commit(const int* n_keep, std::string& err);
    bool loop_commit_piece(const LoopRun& run, const LoopPiece& pc, const int* n_keep, bool restage, std::string& err);
    bool loop_commit_end(std::string& err);   ///< waits for every verifier's looped commit graphs
    void loop_syn_dump(const std::vector<Verifier*>& st);   ///< --exp loop_exit with BASALT_LOOP_SYN_DUMP: the syndrome counts (loop_window.cpp)
    void loop_release();
    /// --exp loop_overlap=1 (off by default; loop_overlap_every=N sets the log period in looped windows, default 200): per core layer, how
    /// much of a pass's routed experts a row shares with the previous pass's picks for the same token (host side, in batch_launch's
    /// ring service), and per piece the CPU pool's entries and waits.  Logged every N looped windows and when the verifier is destroyed.
    struct LoopOverlap {
        static constexpr int kK = 16;   ///< picks per row kept (a looped window is never wide: K = the model's)
        bool on = false;
        int every = 200;
        int64_t windows = 0;            ///< looped windows seen since the start
        struct Acc { double n = 0, shared = 0, valid = 0, jac = 0, uni = 0; };
        std::vector<Acc> layer;         ///< per core layer
        std::vector<int32_t> prev;      ///< [core layer][max_t][kK]: the last pass's picks
        std::vector<int> prev_rows;     ///< per core layer: the rows stored this window (0: none yet)
        struct Piece { int64_t a = 0, b = 0; int pass = 0; bool tail = false; double steps = 0, cpu = 0, wait_ms = 0, pool_ms = 0; };
        std::vector<Piece> piece;       ///< by piece index
    } ov_;
    void ov_window_begin();
    void ov_step(const LoopPiece& pc, int64_t l, const int32_t* ids, int rows, int K, int n_cpu, double wait_ms, double pool_ms);
    void ov_log(const char* why);
    /// A zero-doorbell batch window's PLE rows are gathered after its graph is launched (the graph reads them behind the hand-off's
    /// flag): stage_batch leaves their keys here and run_slot_segs gathers them before ar_handoff.
    std::vector<uint32_t> ple_defer_keys_;
    /// The knowledge packs of each row of a staged batch window (its slot's, null: the stock table), and whether any row has some.
    const basalt::kernels::PlePackSet* ple_row_packs_[basalt::kernels::kVerifyMaxT] = {};
    bool ple_any_packs_ = false;
    bool gather_window_ple(const uint32_t* rows, size_t n, std::string& err);
    size_t ple_defer_n_ = 0;
    basalt::kernels::SamplerParams sampling_ = [] {
        basalt::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    basalt::models::qwen4exp::PhaseSampler phase_;   ///< per-phase sampling (thinking temperature until the `</think>` token)
    const int32_t* hist_d_ = nullptr;   // penalty-history row (set_history); null = no penalties apply
    int hist_len_ = 0;
    int head_from_ = 0;
    int32_t* h_head_from_ = nullptr; int32_t* m_head_from_ = nullptr;
    int32_t* h_pprev_ = nullptr; int32_t* m_pprev_ = nullptr;   ///< the window's two PLE predecessors (device gather)
    /// --exp ple_dev: a solo window's PLE rows are hashed and decoded on the GPU from the RAM table (ple_dev.hpp)
    const basalt::kernels::PleDev* ple_dev_ = nullptr;
    bool ple_dev_tried_ = false;
    void pick_ple_dev();
    bool head_sampling_ = true;          ///< set_head_sampling
    bool draft_probe_ = false;           ///< set_draft_probe
    float* row_bias_device_ = nullptr;      ///< resample_row's per-row bias override (e.g. ScriptGuard)
    uint32_t* row_mask_device_ = nullptr;   ///< resample_row's packed allow bitmask
    float* lp_buf_ = nullptr;            ///< row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    size_t lp_cap_ = 0;                  ///< its rows
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    std::atomic<bool> released_{false};   // release_gpu_waits ran (maybe on the watchdog thread): no more windows
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// The zero-doorbell graph plans from the device residency table alone, so it is right only while every expert of
    /// the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1: the windows then run the
    /// doorbell graph (exec_nr_ / the batch key's top bit), its MoE tail planned on the device when the stage has one
    /// (tail_on).  refresh_ar() reads the host table before each window; false with `err` when the last commit could
    /// not be settled before the windows change graphs (settle_commit).
    bool ar_off_ = false;
    bool ar_forced_ = false;   ///< --force-zero-doorbell: all_resident_ whatever the residency table says
    bool ar_on() const { return (all_resident_ && !ar_off_) || (g_ != nullptr && g_->dense()); }   // (a dense model has no experts to plan: its windows ring no layer)
    bool refresh_ar(std::string& err);
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (zero-doorbell graph)
    bool device_plan_ = false;   // resident-only layers planned on the device
    uint32_t* skip_ = nullptr;   // per group, the ring whose plan the device built (0: the host's)
    unsigned long long* slot_off_d_ = nullptr;   // the slot offsets on the device
    /// The zero-doorbell graph's routed-expert counts [n_layers * n_expert] (device, ever growing): the plan kernels add
    /// one per routed entry, the server's expert map reads them (route_tally_read) since the host never sees the routing.
    uint32_t* tally_ = nullptr;
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err, const LoopPiece* pc = nullptr);
    double prof_graph0_ = 0;                        // the graph's start to layer 0's first stamp (ns, summed)
    bool prof_on_ = false;
    bool prof_base_ = false;                        ///< ... for the whole run (--profile, --exp phase_log=1)
    bool stamping_ = false;                         ///< stamp_windows
    WindowStamps stamps_;
    void stamp_host(int64_t layer, std::chrono::steady_clock::time_point seen, int experts);
    void stamp_ple();
    bool pw_on_ = false;
    PwStages pw_{};
    /// Batch windows' staged copies timed on the GPU (two stamps a layer, written around the copy when it runs inline) and the link rate they imply.
    unsigned long long* link_st_ = nullptr;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    NativeHead::Form head_form_;   // head_'s form, which the arena's layout reads (no head: none of its buffers)
    bool head_on_ = false;
    int max_t_ = 0;
    int last_t_ = 0;
    int last_cap_ = 0;   // captured row count of the last batch window (may round up from last_t_)
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[basalt::kernels::kVerifyMaxT] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaStream_t sh_hi_ = nullptr;   // the shared expert's side stream at the greatest priority
    cudaStream_t sh_hi2_ = nullptr;  // its up projection's, beside the gate projection
    cudaEvent_t ev_sh2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_rg_ = nullptr;   ///< the router's launch, which also dotted the shared expert's gate input
    cudaStream_t qs_[3] = {nullptr, nullptr, nullptr};   // a QSA layer's branches
    cudaEvent_t qev_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStream_t ring_hi_ = nullptr;   // the MoE ring's stream at the greatest priority
    cudaEvent_t ev_ring_ = nullptr, ev_ring_join_ = nullptr;
    cudaStream_t ple_s_ = nullptr;   // layer 1's PLE projections, from the window's start
    cudaStream_t ple_s2_ = nullptr;  // the value projection's, beside the key's
    cudaEvent_t ev_ple_fork_ = nullptr, ev_ple_join_ = nullptr, ev_ple_val_ = nullptr;
    bool ple_side_[2] = {};          // the window's graph computes them there (the host raises h_flag_[8] with the rows), per graph variant (exec_, exec_nr_)
    cudaGraphExec_t exec_[9] = {};
    cudaGraphExec_t exec_nr_[9] = {};   // the doorbell variant of a stage that is all-resident otherwise
    static constexpr int kLwAdapters = 16;  // the adapter class combinations (exec_lw_'s first index)
    static constexpr int kLwPlain = 2 * (kLwAdapters + 1);   // the solo windows with an expert set and nothing else
    static constexpr int kLwTrim = kLwPlain + 1;   // behind them, the same again with adaptive K, and the class of the one with nothing else
    static constexpr int kLwClasses = 2 * kLwTrim + 1;   // the adapters' and the solo windows with a quality mode, each again with an expert set (solo_class)
    static constexpr bool lw_adapter(int c) { c %= kLwTrim; return c < kLwPlain && c % (kLwAdapters + 1) > 0 && c % (kLwAdapters + 1) < kLwAdapters; }   // an adapter window's class
    cudaGraphExec_t exec_lw_[kLwClasses][2][9] = {};   // adapter windows, [lora_win_ (the classes)][ar_off_][T]
    uint64_t lw_used_[kLwClasses][2][9] = {}, lw_tick_ = 0;   // the window counter of each adapter graph's last use (the least lately used go first)
    uint64_t lw_bytes_[kLwClasses][2][9] = {};   // the device memory each adapter graph took at its capture (0: not measured)
    bool evict_lw_graph(int keep_cls, int keep_ar, int keep_t);   ///< destroys the oldest adapter-window graph but the one asked for; false when none
    cudaGraphExec_t commit_exec_[2] = {};   // the commit by its form: every GDN layer, or the first with the later ones lazy (lazy_on)
    struct SoloGraphs {
        cudaGraphExec_t exec[9] = {}, exec_nr[9] = {}, exec_lw[kLwClasses][2][9] = {}, commit[2] = {};
        bool stale[9] = {}, stale_nr[9] = {}, stale_lw[kLwClasses][2][9] = {}, stale_commit[2] = {};   // still pointed at an earlier session
        uint64_t bound = 0;   // when its session was last bound (bind_tick_)
    };
    uint64_t bind_tick_ = 0;
    std::map<SessionState*, SoloGraphs> solo_sets_;   // the solo graphs of the sessions not bound now
    // The slots' sessions keep sets of their own (each its own instances, so a slot that runs alone again finds its graphs
    // captured); a session bound without one and not given a new one takes the least recently bound slot's set, and each
    // graph is pointed at it on its next capture (cudaGraphExecUpdate of the same work, no new memory).
    SessionState* home_ss_ = nullptr;
    bool stale_[9] = {}, stale_nr_[9] = {}, stale_lw_[kLwClasses][2][9] = {}, stale_commit_[2] = {};
    /// The solo graph of a T-row window as the next window runs it (adapter / doorbell / zero-doorbell).
    // (a wide window, never a lora one, keeps its graphs at class 0 of the adapter table, which no adapter window uses)
    // (a window with a quality mode, which a solo window never has beside an adapter or a wide row, at the last class)
    // (a window with an expert set: the same again behind them, and a class for the one that has nothing else)
    bool solo_own() const { return lora_win_ || wide_win_ || mode_win_ || set_win_ || trim_win_; }
    int solo_class() const {
        const int c = mode_win_ ? kLwAdapters : (int) lora_win_;
        const bool more = lora_win_ || wide_win_ || mode_win_;
        if (trim_win_ && !more && !set_win_) return 2 * kLwTrim;
        return (trim_win_ ? kLwTrim : 0) + (!set_win_ ? c : more ? kLwAdapters + 1 + c : kLwPlain);
    }
    cudaGraphExec_t& solo_exec(int T) { return solo_own() ? exec_lw_[solo_class()][ar_off_][T] : ar_off_ ? exec_nr_[T] : exec_[T]; }
    bool& solo_stale(int T) { return solo_own() ? stale_lw_[solo_class()][ar_off_][T] : ar_off_ ? stale_nr_[T] : stale_[T]; }
    cudaGraphExec_t solo_exec(int T) const {
        return solo_own() ? exec_lw_[solo_class()][ar_off_][T] : ar_off_ ? exec_nr_[T] : exec_[T];
    }
    bool solo_stale(int T) const { return solo_own() ? stale_lw_[solo_class()][ar_off_][T] : ar_off_ ? stale_nr_[T] : stale_[T]; }
    /// `graph` into `ex`: an update of a graph that points at another session's state, else a new instance.
    bool place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags);

    // mapped staging (host pointer, device alias)
    uint8_t* ucen_rows_h_ = nullptr;
    uint8_t* wide_rows_h_ = nullptr;   // per row: its slot thinks (set_wide), mapped
    uint8_t* wide_rows_d_ = nullptr;
    /// Quality modes (kernels/route_mode.hpp): the window has a row whose slot asks for less than the model's routing (SessionState::
    /// quality). Its graphs are their own variants, with one launch a layer after the router; a wide layer never has it (max
    /// thinking is a mechanism of its own, its rows are of mode 0), nor does a window with an expert adapter, a looped piece, or one outside the device-planned tail.
    bool mode_win_ = false;
    uint8_t* mode_rows_h_ = nullptr;   // per row: its slot's mode, mapped
    bool pick_weights_ = false;        // (set_pick_weights)
    std::vector<uint8_t> q2_rows_;     // per row: its light misses may come from Q2_0 copies (2: all its misses)
    uint8_t* mode_rows_d_ = nullptr;
    /// Expert sets (kernels/expert_set.hpp): the window has a row whose slot picks among a part of the experts (SessionState::experts). Its
    /// graphs are their own: every layer routes with the GEMV and the router kernels, as an adapter window does, the mask between them.
    /// Every kind of window can have it (wide, adapters, looped pieces), and none leaves it out.
    bool set_win_ = false;
    uint8_t* set_rows_h_ = nullptr;   // per row: its slot's set, mapped
    uint8_t* set_rows_d_ = nullptr;
    /// Adaptive K (kernels/route_trim.hpp): the window has a row whose slot asks for it (SessionState::adapt); one launch a layer after the router, before
    /// the quality modes'. Not in a looped piece, in a window with an expert adapter, or outside the device-planned tail: those rows keep the router's number.
    bool trim_win_ = false;
    uint16_t* trim_rows_h_ = nullptr;   // per row: trim_word of its slot, mapped
    uint16_t* trim_rows_d_ = nullptr;
    void pick_trim_window(int rows, bool any, bool batch);
    bool mode_refused_ = false;   // the window's quality mode could not be recorded: nothing ran
    void pick_mode_window(int rows, bool any, bool batch);
    int wide_k_ = 0;
    int64_t wide_from_ = 1ll << 40;
    /// Max thinking on a device-planned tail (experts in host RAM): the window is a WIDE window when any row thinks (`mixed`: some row does not).
    /// Its layers from wide_from_ on have the wide stride (wide_k_ entries a row) through the same device-planned tail (the
    /// rings, the peer's window, the pool's calls and the combine take the layer's stride); a thinking row routes wide_k_
    /// picks there and every other row (wide_rows_d_ 0) its model's picks, the rest padded (id -1, weight 0: no entry, no
    /// fetch). Its graphs are their own variants (one for any mix), and it holds at most kDmCap / wide_k_ rows. A window
    /// that does not fit, or a lora window, routes narrow.
    bool wide_win_ = false;
    bool wide_warned_ = false;
    void pick_wide_window(int rows, bool any, bool mixed, bool batch);
    /// the entry stride (picks a row routes, padded) in layer `l` of the window being run
    int layer_k(int64_t l) const { return wide_win_ && l >= wide_from_ ? wide_k_ : (int) ss_->k; }
    /// The picks the pool calls carried (max thinking's evidence in the engine log, at most one line every few seconds):
    /// layers from wide_from_ on with the wide count / the model's, the earlier layers with the model's / another count.
    struct WideStat {
        uint64_t late_wide = 0, late_narrow = 0, early_narrow = 0, early_other = 0, wide_windows = 0, mixed_windows = 0;
        std::chrono::steady_clock::time_point last{};
    } wstat_;
    void note_pool_k(int64_t l);
    uint8_t* ucen_rows_d_ = nullptr;
    // LoRA adapters (kernels/lora.hpp).  A window with a row whose slot names an adapter with layer modules in
    // [lb_, le_) is an "adapter window".  Its classes (the module groups its adapters have on this stage: GDN, QSA,
    // shared expert) pick its own graphs (exec_lw_[classes], the batch key's bits 59-61 and 58): the masked hooks of those
    // groups after each adapted projection, and, for those groups only, the paths that never materialize a
    // projection's output off (GDN: the mid chain, the key-head split, the forked z; QSA: the wide prelude).  Other
    // windows keep their graphs, untouched.
    uint32_t* lora_rows_h_ = nullptr;   // per row: its slot's LoRA mask (stages with head or layer modules), mapped
    uint32_t* lora_rows_d_ = nullptr;
    uint32_t* lora_slots_h_ = nullptr;  // per row: its engine slot (the weight table's row), mapped
    uint32_t* lora_slots_d_ = nullptr;
    int solo_slot_ = 0;                 // the slot of the solo windows (set_solo_slot)
    float* lora_scratch_ = nullptr;      // the head's and the mixers' hooks
    float* lora_sh_scratch_ = nullptr;   // the shared expert's hooks (its side stream)
    bool lora_head_on_ = false;          // the head's stage, with head adapters
    uint32_t lora_layers_ = 0;           // the adapters with layer modules in [lb_, le_)
    static constexpr uint8_t kLwGdn = 1, kLwQsa = 2, kLwShared = 4, kLwExperts = 8;
    uint32_t lora_cls_[4] = {};          // the adapters with GDN / QSA / shared-expert / routed-expert modules in [lb_, le_)
    uint8_t lora_win_ = 0;               // the next window's classes (kLw*); 0: not an adapter window
    /// A layer module kind's class (lora_file.hpp's kinds: q/k/v/o 1-4, GDN 5-9, shared expert 10-13, routed experts 14-15).
    static uint8_t lora_class_of(int kind) { return kind >= 14 ? kLwExperts : kind >= 10 ? kLwShared : kind >= 5 ? kLwGdn : kLwQsa; }
    /// The classes of the adapters `m` on this stage.
    uint8_t lora_classes(uint32_t m) const {
        return (uint8_t) ((m & lora_cls_[0] ? kLwGdn : 0) | (m & lora_cls_[1] ? kLwQsa : 0) | (m & lora_cls_[2] ? kLwShared : 0) | (m & lora_cls_[3] ? kLwExperts : 0));
    }
    /// y (T rows) += layer l's module `kind` of each row's adapters (an adapter window's hook; throws on a launch error).
    void lora_layer(int kind, int64_t l, const void* x, const float* x2, int input, float* y, int T, cudaStream_t s,
                    bool side = false) const;
    /// lora_layer of two modules that read the same FP32 rows x (k + v, GDN qkv + z, shared gate + up), one launch pair.
    void lora_pair(int kind0, float* y0, int kind1, float* y1, int64_t l, const float* x, int T, cudaStream_t s,
                   bool side = false) const;
    /// The head adapters' delta on the window's logits, for rows [0, T) (none without head adapters).
    void lora_head(int T, cudaStream_t s) const;
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    // [n_keep, n_keep-1, pos_0 .. pos_{T-1}, the GDN layers' in-place words (GdnCommitLayers::in_place), epoch]
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr;
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    int32_t* h_q_ = nullptr;     int32_t* m_q_ = nullptr;       // the probe's tokens: the window's drafts
    float* h_qp_ = nullptr;      float* m_qp_ = nullptr;        // the probe's probabilities
    int32_t* h_top_ = nullptr;   int32_t* m_top_ = nullptr;     // T * kTopIds: the sampled rows' kept lists
    bool top_valid_ = false;                                    // the last window wrote them
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    std::function<void()> post_launch_;
    std::function<void()> served_hook_;
    std::function<void()> taps_hook_;   ///< set_taps_hook
    cudaEvent_t df_taps_ev_ = nullptr;  ///< df_taps_event
    cudaEvent_t fence_ev_ = nullptr;      // dm_fence
    bool landed_glue_ = true;             // every device-planned layer captured so far ran dec_moe_glue
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    int commit_deferred_ = 0;   ///< commit_defer's kept rows, its graph not launched yet
    bool go_recorded_ = false;  ///< ev_commit_go_ already marks the window the deferred commit follows
    bool early_ = false;        ///< commit_early launched the last window's commit graph
    // The async commit's own stream, after an event on cs_.  The next window's first node (the finisher) takes what the
    // commit has not claimed and returns once it is complete; h_pend_ is the epoch whose begin kernel has run.
    cudaStream_t cm_ = nullptr;
    cudaEvent_t ev_commit_go_ = nullptr;
    basalt::kernels::CommitCtl* commit_ctl_ = nullptr;
    uint32_t* h_pend_ = nullptr; uint32_t* m_pend_ = nullptr;   // the epoch the commit's begin kernel last started
    uint32_t commit_epoch_ = 0;
    // the one-row window's GDN layers whose mid chain writes them in place, per graph variant (exec_[1], exec_nr_[1]),
    // by GDN index; in_place_run_: the variant the last window ran (-1: a wider window)
    std::vector<uint8_t> in_place_[2];
    int in_place_run_ = -1;
    /// h_commit_ for a commit of `n_keep` rows of the last window, the epoch advanced.
    void stage_commit(int n_keep);
    bool commit_in_window() const;   // the last window wrote its own commit (a one-row window, every GDN layer in place)
    int fin_blocks_ = 0;
    int mid_max_t_ = 4;
    bool gdn_in_place_ = true;   // a one-row window's mid chain writes the GDN state in place (--exp gdn_in_place=0: the commit replays it)
    bool mid_rec_flags_ = false;   // --exp mid_rec_flags=1: the mid chain's rec heads wait on per-tile flags
    // Lazy GDN layers (lazy_on): the commit graph and the finisher take only the first GDN layer; the later ones are
    // committed inside the next solo window, on lz_s_ from the previous layer's FFN read (that layer's own items and,
    // until the previous layer's combine has its CPU rows, later ones), joined before the layer's GDN kernels.  The
    // same launches (and one before each QSA layer) read the next layer's projection weights into L2 while the
    // previous layer's combine waits for the CPU pool or the peer's rows.
    cudaStream_t lz_s_ = nullptr;
    cudaEvent_t lz_fork_ = nullptr, lz_join_ = nullptr;
    bool lz_pending_ = false;                       ///< a commit whose lazy layers no window has applied yet
    bool finisher_on() const;                        ///< solo windows start with the finisher
    bool lazy_on() const;                            ///< the GDN layers after the first are committed lazily
    /// A commit takes its GDN layers in the form of the graphs that ran its window (lazy_on follows tail_on), and the next
    /// window's finisher and lazy launches claim in that same form.  Before the windows change graphs the last commit ends
    /// whole in its own form, its epoch marked finished and no lazy layer owed.
    bool settle_commit(std::string& err);
    bool commit_begun() const;                       ///< the begin kernel of the last async commit has run
    /// a launch on cs_ outside the solo windows follows the async commit (and its lazy layers, unless `solo`)
    void order_after_commit(bool solo = false);
    void apply_lazy();                               ///< the pending lazy layers on cm_, before commit_done_
    basalt::kernels::GdnCommitLayers commit_gdn_args() const;
    basalt::kernels::GdnCommitLayers commit_gdn_layer(int64_t gdn_index) const;   ///< one GDN layer's commit
    basalt::kernels::GdnCommitLayers commit_gdn_lazy_args() const;              ///< the lazy layers' commit
    static void raise_flag_b(void* ctx);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    int route_tail_skip_ = 0;
    float route_prior_ = 0.0f;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot();
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    uint64_t arena_held_ = 0;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr;
    float* gab_ = nullptr;                                    // a batch window's GDN gates: alpha [T][HV], then beta
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    bool no_staging_ = false;                                     // init left it out: a peer-served device tail plans every window (carve)
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kStagingHost = 48;                   // staging blobs the host-planned windows' bus share holds (the device tail's stay kStagingBlobs)
    static constexpr int64_t kPcieGroupRowsHost = 16;             // the host-planned windows' PCIe groups side by side
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // q8_1 activations for a native pack's grouped experts
    uint16_t* xh16_ = nullptr;    // f16 (NVFP4) or bf16 (MXFP8) activation rows for the tensor-core experts (tile_type)
    // the format of layer l's routed experts when this card runs them on tensor cores (kernels/moe_ffn.hpp's tiles, 2048 x
    // 512), 0 when it does not: NVFP4 (40) in the zero-doorbell graph; MXFP8 (46) in every window, the tiles being its
    // decode kernels (the device-planned tail's and the host-planned windows' groups too)
    int tile_type(int64_t l) const;
    int tile_format(int64_t l) const;   // the layer's tile format whatever the residency (tile_type's, before the all-resident gate)
    // the zero-doorbell graph's routed experts of layer l on the tiles
    bool tile_layer(int64_t l) const { return ar_on() && tile_type(l) != 0; }
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    void* v8_descs_ = nullptr;    // Exl3ExpertDesc[n_layers * n_expert] for v8 per-expert PAIR1 layers (null when uniform)
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    // head split: CUDA0 computes rows [0, hs_rows_), the peer the rest; hs_rows_ 0 means no split
    int hs_rows_ = 0, hs_dev_ = -1;
    void* hs_w_ = nullptr;           // peer: head rows [hs_rows_, n_vocab_)
    void* hs_xq_ = nullptr;          // peer: the head's q8_1 input
    float* hs_y_ = nullptr;          // peer: its logits, T rows of n_vocab_ - hs_rows_
    float* hs_y0_ = nullptr;         // CUDA0: its logits, T rows of hs_rows_
    void* hs_hxq_ = nullptr;         // pinned staging of the input
    float* hs_hy_ = nullptr;         // pinned staging of the peer's logits
    cudaStream_t hs_s_ = nullptr;    // peer
    cudaEvent_t hs_in_ = nullptr;    // CUDA0: the input is staged
    cudaEvent_t hs_out_ = nullptr;   // peer: its logits are staged
    // the two-stage head's split (hs_two_): the peer screens its rows on its copy against CUDA0's published thresholds
    // and lists its scored entries; CUDA0 screens the rest and writes the list into its columns.  The cards meet in
    // host memory (the link, the input and the list blocks), the peer's part queued behind its persistent window.
    bool hs_two_ = false;
    // --exp head_split_eq: a batch window beside the two-stage split takes the exact split at hs_rows_b_ (0: none); the
    // peer's rows are the tail of hs_w_, its input and logits in hs_bxq_ / hs_by_ (the staging as the exact split's)
    int hs_rows_b_ = 0;
    void* hs_bxq_ = nullptr;
    float* hs_by_ = nullptr;
    uint32_t hs_seq_ = 0;             // the last window number written to the link
    int* hs_k_ = nullptr;             // peer: the list length fetched with the input
    void* hs_scr_ = nullptr;          // peer: its two-stage scratch
    void* hs_link_ = nullptr;         // pinned, both cards: the window number and each card's words
    void* hs_input_ = nullptr;        // pinned, both cards: CUDA0's q8_1 columns and list length
    void* hs_list_ = nullptr;         // pinned, both cards: the peer's listed entries
    // GDN mixer split by key head: CUDA0 owns key heads [0, gs_nk0_), the peer the rest; gs_nk0_ 0 means no split
    struct GsLayer {   // peer: one GDN layer's weights for its heads (gdn_head_split.hpp layout)
        void *wqkv = nullptr, *wz = nullptr, *wo = nullptr;
        void *wqkv0 = nullptr, *wz0 = nullptr, *wo0 = nullptr;   // CUDA0: its heads' packed qkv/z rows, out columns
        float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *gamma = nullptr;
        uint16_t *wa = nullptr, *wb = nullptr;
        int tq = -1, tz = -1, to = -1;
    };
    int gs_nk0_ = 0, gs_dev_ = -1;
    std::vector<GsLayer> gs_layers_;   // by GDN layer index
    float* gs_state_ = nullptr;        // peer: its heads' recurrent state and conv history, per GDN layer
    // the mixer doorbell (DmPeerArgs::mix): mapped q8_1 rows per ring; peer: which rings have one, the rows' copy
    uint8_t *gs_h_xq_ = nullptr, *gs_m_xq_ = nullptr;
    uint8_t* gs_mix_ = nullptr;
    void* gs_pxq_ = nullptr;
    // mapped: the fp32 rows per ring and the peer's out-projection partial; peer: the layer table and its scratch;
    // CUDA0: its heads' packed qkv / z
    float *gs_h_x_ = nullptr, *gs_m_x_ = nullptr, *gs_h_part_ = nullptr, *gs_m_part_ = nullptr;
    basalt::kernels::DmMixLayer* gs_mixl_ = nullptr;
    float* gs_pscr_ = nullptr;
    float *gs_qkv0_ = nullptr, *gs_z0_ = nullptr;
    // the peer's commit of its heads (the window's rows in gs_pscr_); live: gs_state_ holds the truth of its heads for
    // session gs_ss_ (CUDA0's copies of them are stale); split: the last window ran split
    basalt::kernels::GdnCommitLayers gs_ca_;
    bool gs_live_ = false, gs_split_ = false;
    bool gs_commit_pending_ = false;
    cudaEvent_t gs_commit_done_ = nullptr;
    SessionState* gs_ss_ = nullptr;
    float *gs_h_full_ = nullptr, *gs_h_slice_ = nullptr;   // pinned staging for gs_move: CUDA0's whole layers, the slice
    uint8_t* vhead_scratch_ = nullptr;   // the two-stage head's histogram and row list (q6k_vhead, q80p_vhead)
    int32_t* head_from_d_ = nullptr;
    int32_t* head_keep_d_ = nullptr;     // q80p_vhead's list length, read by the captured head (null: no such head)
    int head_keep_set_ = 0;              // the value last written to head_keep_d_ (the arena starts it at 0)
    mutable bool head_screened_ = false;   // the last window's head was two-stage: only its top rows are exact
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * hc_dim
    float* ple_win_ = nullptr;   // 2 * T * hc_dim
    float *ple_key_ = nullptr, *ple_val_ = nullptr;   // the PLE key / value projections: T * HC * N, T * N
    void* ple_q8_ = nullptr;     // a native PLE key's q8_1 rows: native_q8_1_bytes(N, T)
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

static_assert(Verifier::batch_graph_bucket(1, 256) == 1 && Verifier::batch_graph_bucket(32, 256) == 32);
static_assert(Verifier::batch_graph_bucket(33, 256) == 40 && Verifier::batch_graph_bucket(64, 256) == 64);
static_assert(Verifier::batch_graph_bucket(65, 256) == 80 && Verifier::batch_graph_bucket(255, 256) == 256);
static_assert(Verifier::batch_graph_bucket(65, 70) == 70 && Verifier::batch_graph_count(16) == 16);
static_assert(Verifier::batch_graph_count(64) == 36 && Verifier::batch_graph_count(128) == 40 && Verifier::batch_graph_count(256) == 48);

/// Registers the table's copy of `name` on the current device, keyed by the bf16 matrix `w` or, with w == nullptr, by
/// the copy itself (the key is returned); its bytes are copied from the table in `reads`' pass.  nullptr: no such
/// copy, or no VRAM.
const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads);
/// The pack's hc_fp8 matrices (the 2048-wide shape's only form of the hyper-connection down and up matrices): the
/// device bytes of the copies a card holding the layers [lb, le) places (those layers' and the head's, not the draft
/// layer's).
uint64_t hc_fp8_bytes(int64_t lb, int64_t le);
/// Adds every such matrix to `wt` as an FP8 row (WeightTable::add_fp8), the layers [lb, le)'s and the head's on the
/// current device at `at` (null: an allocation of its own) and registered with hc_fp8; the others not resident.  The
/// bytes are read from the file in `reads`' pass.
bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err);
/// The draft layer's copy of `name` ("mtp." + its mtp/dense name) on the current device, registered with hc_fp8: its
/// codes (the key its reads pass as the matrix), or nullptr (no such copy, or no VRAM).
const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads);

}  // namespace basalt::core
