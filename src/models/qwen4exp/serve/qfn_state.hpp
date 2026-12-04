// src/models/qwen4exp/serve/qfn_state.hpp - Flash-Next's serving state, ordered by resource lifetime.
#pragma once

#include <deque>
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/models/qwen4exp/atomic_lora.hpp"
#include "basalt/models/qwen4exp/swift_lora.hpp"
#include "../../../program/serve/state.hpp"
#include "qfn_runtime.hpp"
#include "basalt/models/qwen4exp/decode/shared_kv_table.hpp"
#include "basalt/model/adapter.hpp"
#include "../../../program/cli/tokens.hpp"
#include "loans.hpp"
#include "prefill_chunk.hpp"
#include "decode_budget.hpp"
#include "../decode/expert_refresh.hpp"
#include "loan_moves.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/core/logit_bias.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/program/image_loan.hpp"
#include "basalt/program/multi_gpu_plan.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/program/probe_rates.hpp"
namespace basalt::models::qwen4exp { std::shared_ptr<basalt::program::ProbePeerPath> make_probe_peer_path(); }
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include <cerrno>
#include <cstddef>   // std::ptrdiff_t

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <set>
#include <tuple>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::models::qwen4exp::serve {
namespace serve_loans = basalt::models::qwen4exp::serve;
using engine_local::Drive;
using engine_local::GpuStage;
using engine_local::JobRunner;
using engine_local::PromptStage;
using engine_local::SplitDrive;
using engine_local::biggest_chunk;
using engine_local::drive_pool_multi;
using engine_local::drive_pool_split;
using engine_local::kSatBoost;
using engine_local::peer_hot_share_order;

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again would make a long session wait for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * positional state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * running state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold its tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ConvStateSizes = basalt::core::ConversationStateSizes;

// A round that found at least kSatRatio times --adapt-swaps misses to swap (the pipeline is saturated) lets the next
// round swap kSatBoost times --adapt-swaps into the main card; the free RAM places are sized for it.  Fewer misses than
// that are not worth the extra copies.
inline constexpr int kSatRatio = 2;
/// Pipelined windows: the least chance (the cumulative draft rule's product up to the guess) a window's successor is
/// launched on, and how far below the window threshold the chain runs on past its window so there are drafts for it.
inline constexpr float kPairTheta = 0.50f;
inline constexpr float kPairChainScale = 0.25f;
inline constexpr double kPairFull = 0.70;   ///< the share of windows accepted whole from which the chain runs on

ConvStateSizes conv_state_sizes(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss);
bool checkpoint_save(ConvCheckpoint& c, const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
bool checkpoint_restore(const ConvCheckpoint& c, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
uint64_t conversation_identity(const Options& o, const basalt::core::ModelGeometry& g);
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, int64_t n_expert, const basalt::core::PeerExperts& peer);


class QfnRequest;

// Flash-Next's serving state over the shared one.
class QfnRuntime final : public Runtime, private Context {
public:
    explicit QfnRuntime(Context& context)
        : Runtime(context.o, context.model_file, context.err, context.n_vocab, context.grammar_vocab), Context(context) {}
    ~QfnRuntime() override;
    int init_before_input() override;
    int init_after_input() override;
    void after_input_start() override;
    void print_info() override;
    void at_exit() override;
    bool windows_in_flight() override;
    bool next_batch_window() override;
    bool drain_windows() override;
    int grow_batch_slot() override;
    void script_command(const std::string& line) override;
    void probe_command(const std::string& line, std::string& e) override;
    void sleep_command(bool down, std::string& e) override;
    bool before_command() override;
    void between_requests(const std::string& line) override;
    Flow run_request() override;
    bool slot0_solo() const override { return slot0_is_solo; }
    bool supports_solo_slot(int slot, bool image) const override;
    bool shared_solo_any_slot() const;
    bool pipelined() const override { return piped; }
    int64_t slot_context(int slot) const override { return slot_cap[(size_t) slot]; }

private:
    friend class QfnRequest;
    using Context::o;
    using Context::model_file;
    using Context::err;
    using Context::n_vocab;
    using Context::grammar_vocab;
    friend class Request;
    std::unique_ptr<basalt::qwen4exp::AtomicLora> lora_host;
    std::unique_ptr<basalt::qwen4exp::AtomicLoraDevice> lora_main;
    std::unique_ptr<basalt::qwen4exp::AtomicLoraDevice> lora_peer;
    static constexpr float atomic_lora_scale = 1.25f;
    static constexpr float swift_lora_scale = 1.0f;
    static constexpr unsigned adapter_count = 4;
    static constexpr unsigned cache_count = 2 * adapter_count;
    bool rope_context_profiles{};
    unsigned active_adapter{};
    unsigned active_cache{};
    unsigned configured_adapters() const { return (lora_main ? 1u : 0u) | (swift_main ? 2u : 0u); }
    static unsigned cache_key(unsigned adapter, basalt::kernels::RopeContext context) {
        return adapter + (context == basalt::kernels::RopeContext::YaRN2 ? adapter_count : 0);
    }
    bool cache_configured(unsigned key) const {
        const unsigned mode = key % adapter_count;
        return !(mode & ~configured_adapters()) &&
               (rope_context_profiles ? mode != 3 : key < adapter_count);
    }
    std::array<std::optional<basalt::core::ConversationCache>, cache_count> parked_conversations;
    std::array<basalt::core::ConversationStore, cache_count - 1> profile_disk;
    basalt::core::ConversationStore& disk_store() override { return disk_store(active_cache); }
    basalt::core::ConversationStore& disk_store(unsigned key) { return key ? profile_disk[key - 1] : disk; }
    std::array<basalt::core::ConversationStore, cache_count> recovery_stores;
    std::future<basalt::core::ConversationSharedSnapshot> frozen_recovery;
    size_t frozen_recovery_bytes = 0;
    unsigned frozen_recovery_cache = 0;
    bool has_cold_profile_source();
    bool defer_profile_park(int slot, int64_t cells);
    void finish_frozen_recovery();
    std::future<basalt::core::SavedConversation> rewind_park;
    unsigned rewind_park_cache = 0;
    int64_t rewind_park_prefix = 0;
    bool defer_rewind_park(int64_t kept, size_t bytes);
    void finish_rewind_park();
    std::array<Clock::time_point, 2> idle_spill_retry{};  // disk and RAM recovery admission backoff
    basalt::core::ConversationStore* ram_checkpoint_store() override {
        auto& store = recovery_stores[active_cache];
        return store.enabled() ? &store : nullptr;
    }
    uint64_t adapter_cache_identity(unsigned mode, uint64_t seed) const;
    size_t checkpoint_for_recovery() override;
    size_t spill_conversations(bool at_exit, size_t limit, bool ram_recovery);
    unsigned cached_adapter(int slot) const;
    unsigned cached_context_key(int slot) const;
    int init_atomic_lora();
    void bind_lora_ple(basalt::core::SessionState& session, const basalt::qwen4exp::AtomicLoraDevice* device);
    basalt::prefill::Prefill sp{};
    void* borrow{};
    uint64_t borrow_bytes{};
    int32_t lend_first{};
    // ---- who borrows, and from whose cache.  One entry per prompt path: CUDA0's (layers [0, split_at[0]), which is
    // the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage borrowing the tail
    // of its own cache.  A loan is sized by the exact `Prefill::bytes_needed` for the chunk, is laid out by
    // `Prefill::relayout`, and is refilled before any window reads - so outside the prompt the whole cache is
    // expert cache.  A stage may only lend the rows for its own layers: `host_res` is one table whose slot values
    // are indices into whichever cache owns the layer, so a loan that marked rows by slot number alone would hand
    // CUDA0 a slot belonging to another stage's cache.
    struct PfPart {
        basalt::core::ExpertCache* cache = nullptr;
        const basalt::core::SessionState* ses = nullptr;
        basalt::prefill::Prefill* sp = nullptr;
        int dev = -1;                  // -1: leave the device alone (CUDA0)
        int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
        int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
        int32_t first_now = -1;        // where its buffers are laid out now
        int64_t lent_chunk = 0;
        std::vector<std::pair<int32_t, int32_t>> lent;
    };
    std::vector<PfPart> pf_parts{};
    // A prompt read beside decoding slots lends at most this many cache slots, so their experts stay in the
    // cache, and its streamed ring is this deep (the loan shrinks with it); otherwise the ring is full depth.
    static constexpr int64_t kLendCapDecoding = 1216;
    static constexpr int kRingDecoding = 64;
    // A read of at most this many tokens runs alone even while slots decode: they wait for it (a few seconds at
    // most) and it lends and reads as on an idle engine.  A longer read goes beside them, within the limits above,
    // and so does the rest of one that gave way to a shorter request (in its chunk).
    static constexpr int64_t kReadAlone = 16384;
    // Separate costs by adapter and whether attention has crossed the resident KV span.
    std::array<ShortPrefillTiming, 2 * cache_count> short_prefill_timings;
    bool any_loan{};
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
    int64_t split_chunk_max{};
    bool split_ready{};
    std::vector<uint32_t> split_hist{};   // the routed entries the stages counted in the last split read
    int64_t split_hist_tokens{};
    // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last `penalty_last_n`
    // tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for the widest window; a
    // request without penalties gets a null buffer and takes the byte-for-byte neutral path (no upload, no buffer
    // handed to the sampler).
    static constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap* (size_t) basalt::kernels::kVerifyMaxT;
    int32_t* d_hist{};
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    basalt::core::Verifier ver{};
    std::unique_ptr<basalt::core::Verifier> thinking_ver;
    basalt::core::VerifyHits vh{};
    // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
    // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
    basalt::core::Verifier ver_same{};
    SplitDrive split_drive{};
    SplitDrive split_drive_b{};
    basalt::core::Verifier ver_b{};   // pipelined windows: the second chain over the same sessions (stage 0)
    void* pair_snap{};
    int n_stages{};
    bool pipe_on{};
    basalt::core::PoolMultiFn win_pool_fn{};
    void* win_pool_user{};
    // A turn-boundary checkpoint's GDN bytes reach the host after the first token (see the deferral class); this
    // is declared after `checks` so it is destroyed, and its copy finished, before the checkpoints are.
    basalt::core::ConversationCheckpointDeferral ckd{};
    std::deque<basalt::core::SessionState> rviews{};
    basalt::core::SessionState* rsp{};
    // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
    // the next, so each stage saves its own part when it reaches a checkpoint position (the same rule as the main card's:
    // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
    std::mutex part_mu{};
    std::map<int64_t, std::vector<ConvCheckpoint>> part_at{};   // position -> one part per stage
    std::vector<int64_t> part_next{};
    bool all_experts_resident{};
    // --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays empty
    // and nothing below runs).  It needs the adaptive tier's counts and the residency table.
    std::vector<double> heat{};
    Clock::time_point profile_saved_at{};
    cudaStream_t adapt_stream{};
    // swaps in flight - (residency index, slot) admitted when adapt_ev has completed
    std::vector<std::pair<int32_t, int32_t>> pending{};
    std::vector<std::array<int32_t, 3>> promoted{};   // (layer, in, out) of swaps from the peer
    cudaEvent_t adapt_ev{};
    bool peer_landing{};
    std::vector<uint8_t> xlanding{};
    std::vector<std::pair<int32_t, int32_t>> pending_spare{};   // the RAM places the incoming experts free once resident
    // the VRAM tier follows the conversation
    // the peer's experts are candidates too, so the ones a workload routes most move to
    // CUDA0 (from their RAM copy, as any other swap) and its coldest go to the CPU
    // routings a peer expert needs above CUDA0's victim before it moves
    static constexpr float promote_margin = 10.0f;
    // the count at which a CPU-tier expert routed about once lately takes a slot the round leaves unused
    static constexpr float once_bar = 1.0f;
    // at most this many of them a round: more copies cost the CPU tier host memory bandwidth on routing that rarely
    // comes back (JSON output)
    static constexpr size_t kOnceSwaps = 16;
    // the round's swaps, best first: the most-routed missing experts against the least-routed resident ones, per
    // layer, or over all layers (`across`: the incoming expert takes a slot of the outgoing one's layer `lout`)
    struct Swap { float gain; int32_t layer, in, out, lout; };
    // a layer whose peer experts take more than this share of its 10 routed entries per token promotes them without
    // the margin (a layer's peer share, not the step's, sets how late the peer is)
    static constexpr float promote_load = 0.0f;
    std::vector<int32_t> prof_rank{};
    bool adapt_fast{};
    const bool refresh_enabled = basalt::core::exp_flag("decode_expert_refresh") == 1;
    basalt::qwen4exp::ExpertRefresh refresh;
    bool refresh_solo_round{}, refresh_solo_sample{};
    bool refresh_safe() const;
    void rank_refresh(std::vector<Swap>& ranked);
    float fast_decay{};
    struct XSwap { int32_t layer, in, out, lout, slot; uint64_t off; bool xchg, promo, p2p; };
    bool peer_excl{};
    bool xq_across{};
    std::vector<XSwap> xq{};
    int xq_stage{};
    bool xq_saturated{};
    // since the start: the swaps the rounds queued, and those a round left for a later one (no free RAM place)
    int64_t xq_swapped{};
    int64_t xq_noplace{};
    // The landed words (Verifier::landed_words): a round's incoming copies are queued in layer order, each layer's
    // followed by a 4-byte copy of the round's number into the layer's word.  The copies' sources are a pinned
    // ring of rounds (every layer's word, then the round's number).
    static constexpr int kXqPinRounds = 4;
    uint32_t xq_no{};
    bool xq_words{};
    uint32_t* xq_pin{};
    cudaEvent_t p2p_ev{};
    bool xq_unsettled{};
    std::vector<std::pair<int32_t, int32_t>> xq_released{};
    int S{};
    int S_mtp{};
    std::vector<int32_t> res_at_start{};
    std::vector<int32_t> peer_at_start{};
    std::vector<int32_t> prof_rank_start{};
    int64_t rounds{};
    std::optional<basalt::spec::SuffixDrafter> sfx;
    std::optional<basalt::spec::DraftPolicy> policy;
    bool mrope_identity{};
    std::vector<float> img_rows{};
    std::vector<const float*> row_ptr{};
    std::vector<std::pair<int32_t, int32_t>> vram_evicted{};   // (residency index, slot) the shrinks took
    int64_t chunk_full{};
    int64_t kKvGrowCells{};
    static constexpr int64_t kKvWindowCells = 2* basalt::kernels::kVerifyMaxT + 64;   // a decoding session's next window
    static constexpr int64_t kPeerTakeCells = 32768;   // a fit backing this many new cells hands its experts to the peer
    int64_t kv_moves{};
    int64_t kv_ceiling_sent = -1;   // the elastic KV's ceiling the server was last told (INFO elastic_kv_ceiling)
    bool kv_short{};
    bool kv_keep_routed{};   // an admission while slots decode: a shrink keeps their routed experts
    // a solo request's fits before its prompt read leave their handoffs to the peer to that read: (peer slot, its
    // expert, the expert it takes), done by the split's loan of the slot or else before the first window
    bool peer_defer{};
    std::vector<std::array<int32_t, 3>> peer_due{};
    int64_t peer_due_off{}, peer_due_lent_n{};
    bool batch_spec{};
    /// the solo conversation's draft K/V waits in slot 0's store while a request in another slot holds the main one
    bool solo_draft_in0{};
    int S_all{};
    bool tune_decode_rows{};
    DecodeRowBudget<basalt::kernels::kVerifyMaxT> decode_rows;
    enum class SchedulerPhase { idle, prefill, overlap, solo_decode, batch_decode };
    const bool scheduler_enabled = basalt::core::exp_flag("adaptive_engine_scheduler");
    bool overlap_learning_enabled = false;
    uint64_t overlap_episode = 0;
    std::map<uint64_t, std::pair<int64_t, int64_t>> overlap_learned;   // scope -> chunk, expiry
    std::map<uint64_t, int64_t> overlap_rejected;
    struct OverlapSettlement {
        struct Decoder {
            size_t slot;
            Clock::time_point started, last_emit;
            int64_t context;
            unsigned cache_key;
            bool seen = false;
        };
        uint64_t scope;
        int64_t chunk;
        double gap_limit_ms;
        uint64_t trace_request;
        unsigned trace_part;
        std::vector<Decoder> decoders;
    };
    std::optional<OverlapSettlement> overlap_settlement;
    void observe_overlap_emission(size_t slot, Clock::time_point emitted);
    void reject_overlap_learning(uint64_t scope, int64_t chunk);
    void report_overlap_learning(const char* outcome, uint64_t scope, int64_t chunk);
    uint64_t overlap_hint_scope = 0;
    int64_t overlap_hint_chunk = 0;
    int64_t overlap_hint_gap_ms = 0;
    int64_t overlap_hint_expires = 0;
    const bool scheduler_warm_start = scheduler_enabled && basalt::core::exp_flag("adaptive_scheduler_warm_start");
    SchedulerPhase scheduler_phase = SchedulerPhase::idle;
    uint64_t scheduler_epoch = 0;
    Clock::time_point scheduler_reported{}, scheduler_checked{};
    SchedulerQueue scheduler_pressure{};
    int64_t scheduler_prompt_left = 0, scheduler_chunk = 0;
    int scheduler_hard_rows = 0, scheduler_rows = 0, scheduler_trial_rows = 0;
    double scheduler_quantum_ms = 0.0;
    double scheduler_output_gap_ms = -1.0;
    uint64_t scheduler_batch_windows = 0, scheduler_limited_windows = 0;
    double scheduler_batch_ms = 0.0, scheduler_limited_ms = 0.0;
    const char* scheduler_decision = "none";
    void observe_scheduler(SchedulerPhase phase, int64_t prompt_left = -1);
    int scheduler_pressure_class(bool require_fresh = false);
    std::optional<basalt::spec::DraftPolicy> bpolicy;
    double bt_draft{};
    double bt_draft_last{};
    int64_t bt_slotwin{};
    int64_t bt_dr_off{};
    int64_t bt_dr_acc{};
    std::vector<std::pair<std::vector<int32_t>, uint64_t>> bscript{};
    bool bdigest{};
    bool logit_hash{};
    std::vector<float> lh_buf{};
    bool batch_adapt{};
    int64_t ba_win{};
    int64_t ba_swaps{};
    int64_t ba_rounds{};
    int64_t ba_swaps_l{};
    int64_t ba_rounds_l{};
    int64_t ba_h_l{};
    int64_t ba_m_l{};
    int64_t ba_noplace{};   // the batch rounds' swaps deferred for want of a free RAM place
    double ba_ms{};
    JobRunner ba_thr{};   // queues the adaptive copies beside the windows
    bool ba_job{};
    double bt_run{};
    double bt_commit{};
    double bt_emit{};
    double bt_wait0{};
    double bt_pool0{};
    int64_t bt_miss0{};
    int64_t bt_hits0{};
    int64_t bt_pcie0{};
    size_t batch_cursor = 0;
    int64_t bt_windows{}, bt_mixed_adapters{};
    int64_t bt_rows{};
    int64_t bt_tokens{};
    Clock::time_point bt_start{};
    bool ov_active{};
    std::function<bool ()> ov_post{};   // what the overlapped read's thread does right after its last chunk
    bool ov_post_done{};
    int n_pipe{};
    bool piped{};
    int GS{};
    struct PGroup {
        bool inflight = false;
        int stage = 0;                  ///< the stage it runs on or waits for
        int32_t tok[basalt::kernels::kVerifyMaxT] = {};
        int64_t pos[basalt::kernels::kVerifyMaxT] = {};
        int64_t since = 0;              ///< tick it started waiting (fairness)
    };
    std::vector<PGroup> pg{};
    std::vector<int> stage_group{};
    int64_t pipe_tick{};
    int64_t rr{};

    int64_t part_slots(const PfPart& p, int64_t c, int64_t stage_end = 0);
    uint64_t part_bytes(const PfPart& p, int32_t first);
    int init_prompt_paths();
    bool split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at);
    basalt::core::Verifier& stage_ver(int st);
    int pcie_num_of(double f);
    basalt::core::Verifier& stage_verb(int st);
    void ckd_finish() override;
    bool capture_admit(uint64_t need, uint64_t floor) override;
    bool ram_prefix_retention_fits(uint64_t new_heap, uint64_t new_recovery = 0) const;
    bool ram_prefix_retention_fits(uint64_t new_heap, uint64_t new_recovery, bool* measured) const;
    bool park_current(size_t held, int64_t kept) override { return park_current(held, kept, false); }
    bool park_current(size_t held, int64_t kept, bool profile_switch);
    bool gpu_sync_ok();
    bool checkpoint_at(int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool defer = false,
                       ConvCheckpoint::Source source = ConvCheckpoint::kPeriodic);
    void res_upload();
    bool adapt_peers(const std::vector<int32_t>& r0, std::string& perr);
    void apply_pending(bool wait, bool exchanges = true);
    void rank_swaps(std::vector<Swap>& swaps, bool across);
    void rank_once(std::vector<Swap>& swaps, size_t room);
    bool adapt();
    void xq_settle();
    bool xq_round(std::vector<Swap>* ranked = nullptr, bool recent = false);
    bool xq_advance(bool wait);
    bool xq_drain();
    void save_profile(const char* why);
    // Indexed by logical sequence; backing and tables are installed by startup.
    struct SharedSequence {
        basalt::core::SharedKvPages::Lease lease;
        unsigned adapter = 0;
        basalt::kernels::RopeContext rope_context = basalt::kernels::RopeContext::Startup;
        std::vector<basalt::core::SharedKvTable::Stage> stages;
        std::vector<int32_t> image_rope;
    };
    std::unique_ptr<basalt::core::SharedKvPages> shared_pages;
    std::vector<std::unique_ptr<SharedSequence>> shared_sequences;
    Flow publish_shared_request(int slot, uint32_t pages, unsigned adapter);
    bool supports_shared_prefix_pages() const;
    bool cross_slot_write_has_aliases(int slot) const;
    bool prepare_shared_writes(int slot, int64_t first_write, int peer, int64_t peer_tokens);
    bool settle_shared_slot(int slot, bool retain, int64_t solo_cells = -1);
    bool append_shared_session(std::string& error);
    void make_view(basalt::core::SessionState& v, int b);
    int32_t loan_plan(int64_t live, int64_t& chunk);
    void relend();
    bool home_given_up(int64_t live, std::string& e);
    bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) override;
    int64_t cache_floor_slots();
    int64_t kv_ceiling();
    void kv_ceiling_note() override;
    bool move_routed_below(int64_t first, const char* why, std::string& e,
                           const std::vector<serve_loans::LentEntry>* lent_out = nullptr);
    bool kv_drain(std::string& e);
    bool cache_regrow(std::string& e);
    bool shared_expert_room(uint64_t bytes, std::string& e, bool lend_another_segment = false);
    bool peer_take(const std::vector<int32_t>& off, std::string& e);
    void peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent);
    bool peer_due_apply(std::string& e);
    bool kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e);
    uint64_t row_hash(int t);
    bool trace_first_row(int slot, int64_t pos, int rows) const;
    void trace_first_row_state(const char* route, int slot, int64_t pos, const basalt::core::SessionState& state);
    void trace_first_row_residual(const char* route, int slot, int64_t pos);
    bool kv_give_back(int64_t ss_keep, const basalt::core::SessionState* skip, int skip_slot, const std::function<bool()>& enough, int64_t& given, std::string& e);
    std::vector<std::pair<double, int>> idle_list(const basalt::core::SessionState* s, bool any);
    int64_t park_idle(const basalt::core::SessionState* s, int64_t need, bool any, std::string& e);
    bool capture_slot_image(basalt::core::SavedConversation& image, const basalt::core::ConversationView& view,
                            const basalt::core::SessionState& session, int store, std::string& error);
    size_t park_shared_idle_prefix(int slot);
    bool park_one(int b, std::string& e, bool reclaim = false);
    bool park_idle_engine(std::string& e) override;
    void enc_command(const std::string& cmd) override;
    bool submit_async_image(const std::string& cmd) override;
    bool async_image_active() const override { return vision_decode_lease.load(); }
    bool tick_async_image() override { return service_vision(); }
    bool service_vision(bool finish = false);
    int64_t vision_tail_first(const basalt::core::PeerExperts& tier) const;
    size_t vision_stage_bytes(const basalt::core::PeerExperts& tier) const;
    void offer_vision_tail(void* arena, size_t bytes);
    bool close_vision_tail(std::string& error);
    void start_image_locked();
    const bool vision_overlap = o.peer_device > 0 && o.vision_in_engine && peer.valid() && !peer.exclusive() &&
                                stages.empty() && std::getenv("BASALT_ADAPTIVE_VISION") != nullptr &&
                                [] { const char* v = std::getenv("BASALT_GPU1_VISION_OVERLAP"); return v && v[0]=='1' && !v[1]; }();
    std::mutex vision_mutex;
    std::string vision_pending;
    std::atomic<bool> vision_queued{false};
    std::future<void> image_job;
    std::atomic<bool> vision_fence_ok{true};
    void* vision_tail = nullptr;   // published only after the expert lease drains
    size_t vision_tail_bytes = 0;
    std::atomic<bool> vision_decode_lease{false};
    std::vector<std::pair<int32_t, int32_t>> vision_decode_experts;
    bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) override;
    bool hold_slot(int b, const ConvCheckpoint* at, std::string& e);
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override;
    void solo_draft_back(bool keep) override;
    bool slot_digest(int b, int64_t upto, uint64_t* part);
    bool session_digest(const basalt::core::SessionState& state, int64_t upto, uint64_t* part);
    bool batch_step(bool beside_prefill = false);
    bool batch_step(bool beside_prefill, int seal_donor);
    bool batch_rows(int slots, int row_budget, int* rows, int64_t* pos, bool tune, int seal_donor, bool beside_prefill);
    bool batch_prompt_rows(int slots, int row_budget, const int* rows, const int64_t* pos);
    bool next_batch_prefers_decode = false;
    const char* pcie_state = "idle";
    int pcie_applied_q8 = 0;
    long long pcie_window_payload_mbps = 0;
    uint64_t pcie_tuner_windows = 0, pcie_tuner_bytes = 0;
    basalt::core::Verifier::PcieWindow pcie_last_window{};
    basalt::core::Verifier& stage_verifier(int k);
    bool pipe_inflight();
    bool group_active(int gi);
    bool pump(bool may_start);
    bool pipe_drain();
    size_t spill_to_disk(bool at_exit, size_t limit) override;
    int64_t disk_min_tokens() const override { return 8192; }
    bool probe_adapt(const std::string& cmd, std::string& e);
    int init_prompt();
    int init_verify();
    int init_conversations();
    int init_tiers();
    int init_memory();
    int capture_windows();
    int init_batch();
};

}  // namespace basalt::models::qwen4exp::serve
