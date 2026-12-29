// src/models/qwen4exp/serve/engine.hpp - Flash-Next's serving state, ordered by resource lifetime.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "runtime_figures.hpp"
#include "basalt/adapter/apply.hpp"
#include "basalt/model/adapter.hpp"
#include "../../../program/cli/tokens.hpp"
#include "loans.hpp"
#include "loan_moves.hpp"
#include "lora_borrow.hpp"
#include "lora_pool.hpp"
#include "expert_sets.hpp"
#include "expert_keep.hpp"
#include "ple_packs.hpp"
#include "window_profile.hpp"
#include "qfn_decision.hpp"
#include "pipe_gate.hpp"
#include "reading_claims.hpp"
#include "tier_rank.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/core/window_parts.hpp"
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
#include "basalt/core/q2_experts.hpp"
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
#include "basalt/program/tokenizer.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/model/batch_driver.hpp"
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
                            const std::vector<int32_t>& host_res, const std::vector<uint8_t>& loan_experts,
                            int64_t n_expert, const basalt::core::PeerExperts& peer);


class Session;
class Engine;

bool shared_device_current(int expected);   ///< slots.cpp: the current CUDA device is `expected`

// Flash-Next's engine: the verifier, the expert tiers, the elastic KV, the prompt path and the drafter over the objects
// startup loaded.  The shared server (program/serve/session_engine.cpp) schedules; Session (session.cpp) is the
// model's side of its hooks, one per slot, over this.
class Engine final : private Context {
public:
    explicit Engine(Context& context) : Context(context) {}
    ~Engine();
    /// The draft-length rule's bins: those of the drafter the pack carries (the block drafter in place of the MTP).
    basalt::core::DraftCumTable draft_table() const {
        return (df_on || dm_on) ? basalt::core::DraftCumTable::Dflash2 : basalt::core::DraftCumTable::Mtp;
    }
    int init_before_input();
    int init_after_input();
    /// The experts every card's cache and tier hold now: the engine's expert slots.
    int64_t gpu_slots() const;
    std::string peer_slots_sent;
    void at_exit();
    basalt::program::serve::LookupCounts lookup_counts();
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    std::vector<uint32_t> tally_now_, tally_prev_;   ///< count_routed: the zero-doorbell windows' routed counts, now and before
    std::vector<uint32_t> map_lookups_;              ///< expert_map: the lookups since its last sample
    basalt::core::ExpertUseWindow heat_;             ///< expert_matrix: the lookups of the last minute or two
    void count_routed();                             ///< the pairs' lookups since the last call, into both
    bool expert_matrix(basalt::core::ExpertMatrix& out);
    int serve();
    int init();
    int init_slots();
    int batch_check(basalt::model::Started& started);

    // ---- Looped-Qwen4 (--loop-depth 2 or 3).  A looped slot (profile `loop=1`) holds one of the engine's loop seats while its conversation
    // lives; a seat is depth - 1 extra sessions per stage after the real slots' (load/sessions.cpp), which carry the extra passes'
    // GDN rows and K/V over the core layers.  The seat table and the per-slot operations over the loop sessions are in slots.cpp,
    // the upload of the loop file and the verifiers' setup in verify.cpp.
    int loop_depth = 1;                                          ///< --loop-depth (1 = off)
    std::vector<const basalt::kernels::LoopDev*> loop_dev;       ///< per stage k (0 = CUDA0's), uploaded on that stage's device; empty when off
    /// The engine slot index of real slot b's pass-p (1 .. depth - 1) loop session, the same on every stage; -1 when b holds no seat.
    int loop_index(int b, int p) const;
    /// Slot b's current profile is looped: it holds a seat.
    bool slot_looped(int b) const;

private:
    friend class Session;
    friend class PromptRead;
    using Context::o;
    using Context::model_file;
    using Context::err;
    using Context::n_vocab;
    using Context::grammar_vocab;
    basalt::prefill::Prefill sp{};
    void* borrow{};
    uint64_t borrow_bytes{};
    int32_t lend_first{};
    // ---- who borrows, and from whose cache.  One entry per prompt path: CUDA0's (layers [0, split_at[0]), which is
    // the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage borrowing the tail
    // of its own cache.  A loan is sized by the exact `Prefill::bytes_needed` for the chunk, is laid out by
    // `Prefill::relayout`. An expert stays nonresident until its slot is refilled. A stage may only lend the rows
    // for its own layers: `host_res` is one table whose slot values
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
        // A read beside the decoding slots lays its buffers in memory of its own when the card has room for them:
        // then no cache slot is lent, no table entry changes, and every window computes the experts where they lie.
        void* own = nullptr;             // the buffers of a read beside decoding slots, null when the card had no room
        uint64_t own_bytes = 0;          // the bytes `own` holds
        bool own_now = false;            // the prompt path's layout sits in `own` now
        // --exp stage_cells=N: the KV staging pool holds the pages of the read's end rounded up to N cells, not every page
        int64_t stage_end = 0;           // what this read's layout must stage (0: every page)
        int64_t stage_now = 0;           // what the current layout stages (0: every page)
        bool stage_covers() const { return stage_now <= 0 || (stage_end > 0 && stage_now >= stage_end); }
    };
    std::vector<PfPart> pf_parts{};
    // The worker feeds copies; the serving thread alone publishes residency.
    struct LoanReturn {
        serve_loans::LoanReturnState state;
        std::vector<cudaEvent_t> events;
        std::atomic<size_t> recorded{0};
        std::atomic<bool> done{false};
        std::atomic<bool> cancel{false};   // the worker stops after the batch it is on (a read takes the rest over)
        size_t windows = 0;
        std::string copy_error;
        cudaStream_t stream = nullptr;
        cudaEvent_t tail = nullptr;   // drain fence for an incompletely submitted batch
        bool residency_pending = false;   // reload from the host table before the next consumer
        std::string failed;   // a copy failure, kept observable: multi-slot barriers keep failing on it
        std::thread worker;

        bool reserves(size_t expert) const { return state.reserves(expert); }
    } loan_return_;
    struct LoanEvents;
    bool loan_return_ready_ = false;
    bool loan_part_complete_ = false;   // the batched read and its side consumers drained
    bool begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist);
    void copy_loan_batches(const std::vector<const uint8_t*>& blobs);
    bool finish_loan_return(bool wait, std::string& e);
    /// A read about to lend while an async return is still copying: the worker stops after its current batch, the batches
    /// that landed are published, and the entries not copied yet join `p`'s loan (their slots hold no expert) - the new
    /// loan takes again the ones in its layout and refills only the others, instead of waiting for the whole return.
    bool take_over_loan_return(PfPart& p, std::string& e);
    // A prompt read beside decoding slots lends at most this many cache slots, so their experts stay in the
    // cache, and its streamed ring is this deep (the loan shrinks with it); otherwise the ring is full depth.
    static constexpr int64_t kLendCapDecoding = 1216;
    static constexpr int kRingDecoding = 64;
    // The free VRAM a read beside the decoding slots leaves above the reserve when it takes memory of its own: the
    // cells the slots back while it runs (beside a read the elastic KV grows only out of free memory) and whatever
    // else allocates meanwhile.
    static constexpr uint64_t kOwnHeadroom = 1ull << 30;
    /// The headroom of a read that runs alone (no slot decodes beside it, so no slot's cells grow while it runs):
    /// `--exp own_headroom_alone_mib=N`, else kOwnHeadroom.
    static uint64_t own_headroom(bool beside) {
        static const double alone = basalt::core::exp_flag("own_headroom_alone_mib", -1);
        return !beside && alone >= 0 ? (uint64_t) alone << 20 : kOwnHeadroom;
    }
    // A read of at most this many tokens runs alone even while slots decode: they wait for it (a few seconds at
    // most) and it lends and reads as on an idle engine.  A longer read goes beside them, within the limits above,
    // and so does the rest of one that gave way to a shorter request (in its chunk).
    static constexpr int64_t kReadAlone = 16384;
    // A read beside the slots whose loan holds fewer tokens than this streams a chunk's experts again for too few
    // tokens, slower than the slots' own windows: it runs alone instead, in the full ring, and they wait for the
    // whole part.
    static constexpr int64_t kBesideChunkFloor = 4096;
    bool any_loan{};
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512, 256};
    int64_t split_chunk_max{};
    bool split_ready{};
    std::vector<uint32_t> split_hist{};   // the routed entries the stages counted in the last split read
    int64_t split_hist_tokens{};
    std::vector<uint32_t> read_hist_;     // the same of every split part of the running read, until its slot's end_prompt
    int64_t read_hist_tokens_{};
    uint64_t shared_counts_ = 0;          // a bit a slot: rows of its prompt were read together with other prompts, whose picks are in the same counts
    // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last `penalty_last_n`
    // tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for the widest window; a
    // request without penalties gets a null buffer and takes the byte-for-byte neutral path (no upload, no buffer
    // handed to the sampler).
    static constexpr int kPenaltyWindowCap = basalt::program::serve::Runtime::kPenaltyWindowCap;
    int32_t* d_hist{};
    int32_t* d_hist_b{};   ///< chain B's penalty histories (pipe_batch_on): chain B's sampler reads them while chain A's next window stages its own
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    basalt::core::Verifier ver{};
    basalt::core::VerifyHits vh{};
    // --diag-fixed-experts: the windows' residency tables, no expert in VRAM (the host's, and one per card), so the CPU
    // pool computes every row of a window whatever the cards hold
    std::vector<int32_t> fixed_res{};
    std::vector<std::pair<int, int32_t*>> fixed_res_d{};
    // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
    // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
    basalt::core::Verifier ver_same{};
    SplitDrive split_drive{};
    SplitDrive split_drive_b{};
    basalt::core::Verifier ver_b{};   // pipelined windows: the second chain over the same sessions (stage 0)
    std::vector<float*> hand_hosts{};
    float* hb_host{};
    std::vector<std::pair<int, float*>> link_vram{};   ///< (device, rows) of the card-to-card rows held in a reader's VRAM (link_rows)
    float* link_rows(int writer, int reader, size_t bytes, float*& host);
    std::vector<float*> df_tap_hosts{};
    float* df_tap_dev[2]{};
    std::vector<float*> df_pf_tap_dev{};
    int n_stages{};
    bool pipe_batch_on{};   ///< chain B for batch windows: ver_b and stages[0]->ver_b, no pair (the batch excludes the solo pipe)
    bool pipe_reserve_held_{};   ///< true while o.vram_reserve_mib still holds the startup kPipeReserveMib bump
    basalt::core::PoolMultiFn win_pool_fn{};
    void* win_pool_user{};
    std::vector<basalt::core::SessionState> rviews{};   ///< a slot's state under the solo path, then with adapters the same slots' for adapted requests (graphs are keyed by it)
    basalt::core::SessionState& rview(int b) { return rviews[(size_t) (adapter_of(b) >= 0 ? b + std::max(o.batch, 1) : b)]; }
    std::vector<basalt::core::SessionState> tp_rviews{};
    std::vector<std::vector<basalt::core::SessionState>> sviews{};   ///< a layer split's later stages' views of a slot's state, per stage and slot
    basalt::core::SessionState* rsp{};
    // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
    // the next, so each stage saves its own part when it reaches a checkpoint position, and the last stage puts them together.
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
    // a layer whose peer experts take more than this share of its 10 routed entries per token promotes them without
    // the margin (a layer's peer share, not the step's, sets how late the peer is)
    static constexpr float promote_load = 0.0f;
    std::vector<int32_t> prof_rank{};
    SwapRanker swap_ranker_;
    // --light-expert-cpu: each layer's factor on the routing counts where the tiers choose by them (empty: off)
    std::vector<float> layer_demand_{}, demand_{};
    std::span<const float> demand() { return weigh_usage(drive.d.usage, layer_demand_, g.n_expert, demand_); }
    void report_light_experts() const;
    std::vector<Swap> ranked_swaps_;
    // the next round's ranking, made while the lone slot's drafts run, with what it read and its arguments
    SwapRankSnapshot ahead_in_;
    std::vector<Swap> ahead_swaps_;
    bool ahead_ready_{}, ahead_across_{}, ahead_sat_{};
    size_t ahead_base_{}, ahead_cap_{}, ahead_satn_{};
    std::vector<uint8_t> xq_taken_;
    bool adapt_fast{};
    float fast_decay{};
    struct XSwap { int32_t layer, in, out, lout, slot; uint64_t off; bool xchg, promo, p2p; };
    bool peer_excl{};
    bool xq_across{};
    std::vector<XSwap> xq{};
    int xq_stage{};
    int xq_hold{};   // the batch rounds the swap round's current step still lets its copies run before its next step
    int64_t ba_unlanded{}, ba_unlanded_l{};   // the windows a swap step waited out for its copies (no --reproducible)
    bool xq_saturated{};
    // since the start: the swaps the rounds queued, and those a round left for a later one (no free RAM place)
    std::atomic<uint64_t> adapt_in_bytes{}, adapt_out_bytes{}, adapt_worker_ns{};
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
    std::vector<std::pair<int32_t, int32_t>> xq_spare_released{};
    std::vector<uint8_t> xq_copy_ok{};
    bool xq_word_failed{};
    int S{};
    int S_mtp{};
    bool think_wide_off = false;   ///< SET target-k-thinking-num 0: thinking rows take the model's count (the wide graphs stay)
    int pd_share = -1;             ///< SET prompt-decode-share; -1: --exp pd_share's
    int joint_rows = 0;            ///< SET prompt-joint-rows: the most rows several chats' reads have together in one run (0: each reads alone)
    int turn_ms = 0;               ///< SET prompt-turn-ms: a short read beside windows gives way every so many ms (0: it overlaps them)
    int alone_max = -1;            ///< SET prompt-alone-rows; -1: --exp pd_alone's
    int64_t rounds{};
    std::optional<basalt::spec::SuffixDrafter> sfx;
    std::optional<basalt::spec::DraftPolicy> policy;
    bool mrope_identity{};
    std::vector<const float*> row_ptr{};   ///< the prompt path's rows of a picture, by position

    // ---- the vision path: pictures' rows, and each slot's rows of the image position table
    struct VisImg {   ///< a picture's rows [start, start + n) and their grid
        int32_t start = 0, n = 0, nx = 0, ny = 0;
        bool grid() const { return nx > 0 && ny > 0 && (int64_t) nx * ny == n; }
    };
    struct SlotVision {
        int range = 0;                 ///< the table's rows this slot's rotary positions read (0: the identity rows)
        int32_t off = 0;               ///< its rotary offset: range * cells with a range, else its pictures' shift
        std::vector<VisImg> imgs;      ///< the pictures in its conversation, by position
        int64_t dirty_from = 0;        ///< earliest cell in [0, cells) needing host fill and upload for `range`
        int64_t uploaded_to = 0;       ///< cells [0, uploaded_to) of `range` are already valid on device (up to dirty_from)
        bool needs_sync = false;       ///< true after acquiring or rewinding `range`: sync once before overwriting device rows
    };
    static constexpr int kVisMaxImages = basalt::core::kRunningMaxImages;   ///< pictures a slot's running state names
    static constexpr size_t kHeadBytes = basalt::core::kRunningHeadBytes;
    static_assert(kHeadBytes == 3 * sizeof(int32_t) + (size_t) kVisMaxImages * sizeof(VisImg), "the running state's head");
    std::vector<SlotVision> vis_slot{};
    bool embedding_read_ = false;      ///< the read in hand is a picture's rows (its picture is already in the slot's list)
    void release_kept_own();
    bool keep_own_ = false;            ///< another admission's read follows at once: a read keeps its own buffers for it (round_begin gives them back)
    int64_t mrope_cells() const { return o.max_context + 64; }
    /// slot b's rotary offset into the image position table (SlotVision::off; 0: the identity rows)
    int32_t vis_rope_offset(int b) const { return mrope_host.empty() ? 0 : vis_slot[(size_t) b].off; }
    /// The slot's pictures as given. `rows`: a read of picture rows is ahead, so the slot takes a range of the table; else
    /// it gives its range back and reads the identity rows shifted by its pictures (the rows of every text cell past them).
    bool vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e);
    /// Fill and upload [min(dirty_from, uploaded_to), need_end) of slot b's M-RoPE range.
    bool vis_ensure(int b, int64_t need_end, bool sync_upload, std::string& e);
    void vis_select(int b);            ///< the prompt path reads the table rows of slot b (CUDA0, every layer-split and prompt-split stage)
    void vis_unselect();
    /// Moves every device's table pointer by `off` rows: the body of vis_select/vis_unselect, and the way the drafter's
    /// prefill puts the base back while it captures (a capture bakes the pointer the kernels are given).
    void vis_table_shift(int32_t off);
    int32_t vis_sel_off_ = 0;          ///< the rows vis_select has moved the table by (0: the identity rows)
    std::vector<VisImg> vis_head_imgs(int b, int64_t pos) const;
    void size_tp_vision();   ///< tensor mode: vis_max_tokens from the second card's free VRAM
    bool vis_attach(int64_t tokens, std::string& e);
    void vis_detach();
    bool vis_attach_tier(int64_t tokens, std::string& e);   ///< vis_card != 0: the encoder takes the tier card's last slots
    void vis_detach_tier();
    bool aux_vis_attach(int64_t tokens, std::string& e);
    void aux_vis_detach();
    bool vis_encode(const std::vector<float>& patches, basalt::vision::Size sz, std::vector<float>& rows, std::string& e);
    basalt::model::Result slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid);
    int64_t vis_attached_tokens = 0;
    PfPart vis_part_{};   // a layer split without prompt loans: CUDA0's cache (layers [0, split_at[0])) lends the encoder its tail
    PfPart* vis_lender();
    std::vector<std::pair<int32_t, int32_t>> vis_lent_{};   // on a tier card: the tier slots the encoder holds, (expert, slot) as PeerExperts::lend gives them
    int vis_max_tokens = 0;   ///< tensor mode: the merged tokens an image is scaled down to (0: the model's own limit)
    void* vis_tp_buf = nullptr;   // TP=2 dynamic vision: on-demand arena on tp.dev, freed on vis_detach()
    void* aux_vis_buf = nullptr;  // CUDA0's paired encoder arena, retained only across one ENC command
    size_t aux_vis_bytes = 0;
    int64_t aux_vis_attached_tokens = 0;
    bool aux_vis_command = false;
    bool aux_vis_failed = false;   // do not reuse or retry a pointer after an indeterminate CUDA release
    std::vector<basalt::model::ModelSession::ImageKvHold> vis_kv_holds;
    std::vector<std::pair<int32_t, int32_t>> vram_evicted{};   // (residency index, slot) the shrinks took
    // the stage sides' counterpart of vram_evicted, one per stage (stages[k - 1]); sized in init_verify (kv_side() guards it)
    std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_evicted{};
    // CUDA0's ordinal (the engine's own card, which need not be 0), read once on the engine's thread
    int home_dev_ = -1;
    void* rows_host_ = nullptr;      // a layer split: pinned host bounce of the last stage's rows to the MTP drafter on CUDA0
    size_t rows_host_bytes_ = 0;
    int home_dev() { if (home_dev_ < 0 && cudaGetDevice(&home_dev_) != cudaSuccess) home_dev_ = -1; return home_dev_; }
    int64_t chunk_full{};
    int64_t kKvGrowCells{};
    static constexpr int64_t kKvWindowCells = 2* basalt::kernels::kVerifySegMaxT + 64;   // a decoding session's next window
    static constexpr int64_t kReadCells = 32768;   // a fit backing this many new cells is a prompt read's, not a window's growth
    int64_t kv_moves{};
    std::optional<int64_t> repro_kv_budget_;
    std::atomic<uint64_t> repro_prompt_bytes_{0};   // own scratch can be allocated by a prompt worker
    // a layer split: each stage's card has its own plan (side k is index k - 1), set once by init_repro_stage_budgets
    // before the first request
    std::vector<std::optional<int64_t>> stage_repro_kv_budget_;
    std::unique_ptr<std::atomic<uint64_t>[]> stage_repro_prompt_bytes_;
    mutable std::atomic<bool> repro_kv_pressure_noted_{false};
    void init_repro_kv_budget();
    void init_repro_stage_budgets();
    /// side: 0 is CUDA0, k >= 1 is stages[k - 1] (KvSide::idx)
    std::optional<int64_t> repro_budget(int side) const;
    void repro_prompt_note(const basalt::core::ExpertCache* cache, uint64_t bytes);
    int64_t tracked_kv_vram(int side = 0) const;
    int64_t kv_vram_room(int side, int64_t live_free, int64_t reserve) const;
    int64_t read_kv_vram_room(int side, int64_t reserve) const;
    std::chrono::steady_clock::time_point kv_mapped_at{};   // last session_kv_map timestamp (paged-driver telemetry settles after)
    int64_t kv_ceiling_sent = -1;   // the elastic KV's ceiling the server was last told (INFO elastic_kv_ceiling)
    std::string kv_room_info;       // the elastic KV's ceiling as the start stated it (state_kv_ceiling), for the INFO facts
    /// the last kv_fit, graph_room or df_rings refused for want of room (it waits or is refused), not for an error
    bool kv_short{};
    /// the last looped allocation (loop_wake's weights/buffers, the snapshot scratch) or looped graph room was refused: the
    /// request ends with `loop_short_why` as its ERR, the engine serves on (cleared at the start of a read or a window)
    bool loop_short{};
    std::string loop_short_why;
    void loop_refuse(const std::string& why) { loop_short = true; loop_short_why = why; }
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
    // the batch slots' sessions (the shared rounds run them), their driver state, the last window's picks and rows, its
    // commit while it runs beside the drafts, and the slots whose next cells wait for a prompt read beside them
    basalt::model::BatchShared slot_shared{};
    /// One window chain: its verifier pair (v0 runs the window, v1 its stage-1 partner), the last window's picks and rows,
    /// and its commit while it runs beside the other chain's drafts.
    struct Chain {
        basalt::core::Verifier* v0{nullptr};
        basalt::core::Verifier* v1{nullptr};
        int32_t out[basalt::kernels::kVerifyMaxT] = {};
        int rows{};
        int segs{};
        uint64_t ticket{};   ///< the GDN fold's ticket of the last window (Verifier::fold_ticket)
        bool commit_open{};
        bool unkept{};   ///< a staged window of this chain is not kept yet (decode_kept): its verifiers and picks are still read
    };
    Chain chains_[2]{};
    Chain& chain(int c) { return chains_[c & 1]; }
    int64_t stage_calls_{};
    bool stage_alt_{};   ///< the staged batch windows alternate the two chains (staged call k runs chain k%2)
    /// The chain the next staged batch window takes (batch_reserve_stage0 and batch_forward_stage0 agree on it).
    int stage_chain() const { return stage_alt_ ? (int) (stage_calls_ & 1) : 0; }
    // serve's two-group pipeline (chain B on, pipe_batch_on): the standing conditions as round_begin last found them, the pipelined
    // jobs since that round_begin, and the counters of the `basalt batch:` line. The windows' thread owns all of them but
    // bt_s1, which the stage-1 thread adds to and round_begin reads with nothing in flight. The upkeep (round_begin: the
    // batch line, room_take, the adaptive round, the gate check) runs once per kPipeUpkeepJobs pipelined jobs, and at once
    // after a KV move, which clears pipe_ok_.
    static constexpr int kPipeUpkeepJobs = 256;
    /// Waits for the open stage-1 work (a KV move needs the pipe quiet); the limit breaks the gate, see PipeGate::land.
    static constexpr int kPipeLandMs = 30000;
    PipeGate pipe_gate_;
    bool pipe_ok_{};
    int pipe_why_{-1};
    int pipe_since_upkeep_{};
    double bt_s0{}, bt_s1{};
    int64_t bt_pipe{};
    int64_t bt_drain{}, bt_drain_upkeep{};   ///< pipeline drains since the last batch line, and those that ran the upkeep
    int64_t bt_chain[2]{};
    std::vector<uint8_t> kv_wait{};
    /// One batch window's arguments, handed from slot_windows_s0 to slot_windows_s1.
    struct WinArgs {
        int slots[basalt::kernels::kVerifyMaxT] = {}, lens[basalt::kernels::kVerifyMaxT] = {};
        int64_t pos[basalt::kernels::kVerifyMaxT] = {};
        int32_t tok[basalt::kernels::kVerifyMaxT] = {};
        int R = 0, n = 0;
        int chain = 0;
        bool whole = false;   ///< a looped window: run_loop_segs ran every stage of it already
        bool piped = false;   ///< a staged window (stage 0 and stage 1 may run on two threads): it leaves the host dispatch's state alone
        Clock::time_point w0{};
    };
    bool slot_windows(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e);
    bool slot_windows_s0(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e);
    bool slot_windows_s1(WinArgs& w, std::string& e);
    WinArgs split_w_[2]{};   ///< the staged windows' arguments, one per chain (batch_forward_stage0 -> batch_forward_stage1)
    bool commit_settle(std::string& e);
    bool commit_settle(int c, std::string& e);
    /// After a batch window: the rate the staged copies reached beside the pool (the GPU's own stamps and the host planner's copy counts),
    /// a running mean that sets the bus share of both planners.
    void measure_link(int c);
    double link_gbps_ = 0.0;
    int64_t link_n_ = 0;
    double bt_draft{};
    int64_t bt_slotwin{};
    int64_t bt_dr_off{};
    int64_t bt_dr_acc{};
    bool logit_hash{};
    std::vector<float> lh_buf{};
    bool batch_adapt{};
    int64_t ba_win{};
    int64_t ba_swaps{};
    int64_t ba_rounds{};
    int64_t ba_swaps_l{};
    int64_t ba_rounds_l{};
    int64_t ba_ahead{};     // the batch rounds that took the ranking made during the drafts
    int64_t ba_ahead_l{};
    int64_t ba_h_l{};
    int64_t ba_m_l{};
    int64_t ba_noplace{};   // the batch rounds' swaps deferred for want of a free RAM place
    double ba_ms{};
    JobRunner ba_thr{};   // queues the adaptive copies beside the windows
    bool ba_job{};
    bool round_ran_{};   ///< the session hook ran a round since the last solo window: a window without slots runs no other
    /// waits for the adaptive copies the worker is queuing: they read the round (xq) and write its results (xq_copy_ok)
    void ba_join() {
        if (ba_job) ba_thr.join();
        ba_job = false;
    }
    double bt_run{};
    double bt_commit{};
    double bt_wait0{};
    double bt_pool0{};
    int64_t bt_miss0{};
    int64_t bt_hits0{};
    int64_t bt_pcie0{};
    int64_t bt_windows{};
    int64_t bt_rows{};
    int64_t bt_tokens{};
    Clock::time_point bt_start{};
    bool ov_active{};
    std::function<bool ()> ov_post{};   // what the overlapped read's thread does right after its last chunk

    int64_t part_slots(const PfPart& p, int64_t c, int64_t cells = 0);   ///< `cells` > 0: a staging pool for a read ending there
    uint64_t part_bytes(const PfPart& p, int32_t first);
    int init_prompt_paths();
    bool split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at);
    basalt::core::Verifier& stage_ver(int st);
    int pcie_num_of(double f);
    basalt::core::Verifier& stage_verb(int st);
    bool fixed_experts(basalt::core::VerifyHits& h, int dev);
    void res_upload();
    // --exp res_audit=1 (diagnostic): compares every resident expert's slot bytes (three probes) with its host copy and CUDA0's
    // device residency table with host_res, on both cards; one INFO line per call, a WARN with the first mismatches
    void res_audit(const char* where);
    std::vector<std::array<int64_t, 4>> audit_lay_;   // res_audit: the prompt layouts laid in the cache (first slot, live slots, chunk, seq), newest last
    int64_t audit_seq_ = 0;
    bool adapt_peers(const std::vector<int32_t>& r0, std::string& perr);
    void apply_pending(bool wait, bool exchanges = true);
    SwapRankInput rank_input();
    bool rank_swaps(const SwapRankInput& input, bool across, size_t base, size_t cap, size_t saturation,
                    std::vector<Swap>& swaps);
    void rank_ahead();
    bool adapt();
    void xq_settle();
    bool xq_round();
    bool xq_advance(bool wait);
    bool xq_drain();
    void save_profile(const char* why);
    /// Back to --expert-profile as shipped, between requests (caches.cpp).  Empty, or why it is refused.
    std::string reset_profile();
    void set_profile_rank(const std::vector<std::pair<int32_t, int32_t>>& profile);
    void place_by_rank();
    bool swaps_land();   ///< every swap under way, the peer's too, is done
    bool profile_reset{};   ///< the experts on the cards are not what was learned: a save ranks by the counts alone
    void make_view(basalt::core::SessionState& v, int b, size_t stage = 0);
    basalt::core::SessionState& tp_slot_state(int b);
    void make_tp_view(basalt::core::SessionState& v, int b);
    bool tp_regions(int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e);
    int32_t loan_plan(const PfPart& p, int64_t live, int64_t& chunk);
    void relend();
    bool home_given_up(int64_t live, std::string& e);
    bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr,
                      const std::function<bool(std::string&)>& before_reclaim = {});
    int64_t min_loan_chunk() const;   // the smallest chunk a prompt loan is planned for
    int64_t cache_floor_slots();
    int64_t lend_floor_slots(const PfPart& p, int64_t chunk, const basalt::core::ExpertCache& cache);
    int64_t split_floor_slots();
    basalt::program::KvCeiling kv_ceiling_fit();
    int64_t kv_ceiling();
    void kv_ceiling_note();
    bool move_routed_below(int64_t first, const char* why, std::string& e,
                           const std::vector<serve_loans::LentEntry>* lent_out = nullptr);
    bool kv_drain(std::string& e);
    /// A prompt read's loan lies in the cache's tail: the tail cannot give memory until it is back. Sets kv_short and
    /// kv_read_holds (the caller waits, as for any refused fit); false, nothing set, without a loan.
    bool kv_loan_refuses(std::string& e);
    bool kv_read_holds = false;   ///< the last fit was refused for a read's loan
    void sparse_cells_ahead();    ///< before a read borrows the tail: cells for what the running slots write meanwhile
    /// Waits until no staged window is open (see pipe_gate_). On the serving thread it also clears pipe_ok_.
    bool pipe_land(std::string& e);
    /// Releases the startup kPipeReserveMib headroom bump once chain B's buffers and graphs are allocated (or given back).
    void release_pipe_reserve();
    /// The batch's second chain gives its device memory and its reserve back, so the elastic KV takes it (one-way: the
    /// pipeline stays off until a restart). False, changing nothing, when there is no chain B to give or the KV cannot drain.
    bool pipe_give_back(std::string& e);
    /// The device the batch windows of a card with host-planned experts take at the start (see warm_host_planned_graphs).
    static constexpr uint64_t kHostPlannedWarmBytes = 64ull << 20;
    void warm_host_planned_graphs();
    void warm_solo_graphs();
    /// The block drafter's commit kernels' first launch inside a live window wedges a turns/solo start: under the
    /// default lazy module loading (cli/startup.cpp) that launch loads the window_gemm module — the commit's kernels
    /// are the commit's — this engine's first use of the module on a turns/solo start — and a first launch synchronizes with the context behind the window just launched (the
    /// hazard startup.cpp works around with EAGER for the batch reader, mtp/graphs.cpp with explicit uploads at
    /// capture), while the window waits for this same host to serve it.  One throwaway commit at startup, on an idle
    /// device, makes the first in-window launch an ordinary one.
    void warm_dflash2_commit();
    /// Set when the warm above failed: the taps early-commit would then be the commit kernels' first launch
    /// beside a live window - the wedge this warm exists to prevent - so solo_window leaves it unset and every
    /// commit takes the post-window fallback instead.
    bool df_early_off = false;
    /// `self`: the slot whose own allocation this is; beside slots that keep every expert resident it is refused (kv_short)
    /// instead of shrinking the cache
    bool graph_room(uint64_t bytes, std::string& e, const char* what = "batch window graphs",
                    const basalt::core::SessionState* self = nullptr);
    /// Slots running together keep every expert resident (several slots on the zero-doorbell windows, every expert in
    /// VRAM): then the slots other than `self` that hold cells, else 0
    int resident_peers(const basalt::core::SessionState& self);
    /// Slot b's drafter ring set, on its first use (its admission, else a read or a window): room for it out of the expert
    /// cache's budget first, at the bytes the allocation takes on the device.
    bool df_rings(int b, std::string& e);
    /// Land any open pipelined stage-1 work and wait for commits on all verifier chains.
    /// Tensor mode, before a window (`prompt` false: the windows' and the drafter's links) or a prompt read (the prompt
    /// link): a link whose all-reduce timed out in an earlier one (that one failed its requests) is reset; when the
    /// cards do not finish their work after it, the engine ends.
    void tp_recover(bool prompt);
    /// The batch windows' bucketed graphs captured at the start (Verifier::batch_graph_bucket: 1..32, step 8 to 64,
    /// step 16 past 64), while the VRAM left stays above the reserve.
    bool batch_graphs_warm = false;
    void warm_batch_graphs();
    void warm_pipe_graphs();
    /// Slot 0 reads two prompts through the real read path to warm the prompt kernels before READY.
    /// Oversized auto chunks are bounded, so their larger shapes may still need first-use setup. The slot, its cells and the
    /// loan end as after any request.
    void warm_prompt_path(Session& s);
    /// The start states the elastic KV's ceiling once everything is loaded, warmed and reserved: the log line, and the word
    /// the INFO facts carry for the server's KV line.
    void state_kv_ceiling();
    bool cache_regrow(std::string& e, int64_t max_bytes = -1);   ///< `max_bytes` >= 0: map at most that many more
    bool peer_take(const std::vector<int32_t>& off, std::string& e);
    void peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent);
    bool peer_due_apply(std::string& e);
    // ---- elastic KV per side.  A side is one expert cache whose tail the KV takes: its device (-1: CUDA0, left alone),
    // the layers whose rows it holds (`host_res` is one table, so a side only touches rows [lb, le) x n_expert), and the
    // entries its shrinks evicted.  Side 0 is the CUDA0 cache, the whole model without a split; the stage sides follow.
    struct KvSide {
        basalt::core::ExpertCache* cache = nullptr;
        int dev = -1;
        int64_t lb = 0, le = 0;
        std::vector<std::pair<int32_t, int32_t>>* evicted = nullptr;
        int idx = 0;   ///< the side's number: 0 is CUDA0, k >= 1 is stages[k - 1]
    };
    KvSide kv_side(int k);
    int64_t cache_floor_slots_side(const KvSide& sd);
    /// the side's own version: its cache holds every expert of its layers and its verifier runs the zero-doorbell windows
    bool side_all_resident(const KvSide& sd);
    /// every expert of every side's layers is in a slot of its cache (the pipeline's gate, see batch.cpp round_begin)
    bool pipe_experts_home();
    int resident_peers_side(const KvSide& sd, const basalt::core::SessionState& self);
    int peers_with_cells(const KvSide& sd, const basalt::core::SessionState& self);
    bool kv_fit_side(const KvSide& sd, basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release_side(const KvSide& sd, basalt::core::SessionState& s, int64_t cells, std::string& e, bool regrow = true, bool to_zero = false);
    bool cache_regrow_side(const KvSide& sd, std::string& e, int64_t max_bytes = -1);
    /// `keep_free`: device bytes that stay free beside `bytes` above the reserve (a KV grow's headroom for window graphs).
    /// `cut`: where the cache is cut when this reading of the free memory lacks `bytes`, as the caller planned it from its
    /// own reading (the KV floor's cut, pool_floor_cut); -1: at the bytes this reading lacks.
    bool cache_tail_gone(const KvSide& sd, std::string& e);
    bool graph_room_side(const KvSide& sd, uint64_t bytes, std::string& e, const char* what = "batch window graphs",
                         const basalt::core::SessionState* self = nullptr, int64_t keep_free = 0, int64_t cut = -1);
    basalt::program::KvCeiling kv_ceiling_side(const KvSide& sd, int64_t cap = -1);
    bool kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e, bool regrow = true, bool to_zero = false);
    int64_t slot_cells(const basalt::core::SessionState& u, int64_t positions) const;
    /// The cells slot state `u` needs for `positions`: the positions and the next window.
    static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions);
    // ---- the KV floor (--kv-pool full|N; kv_pool_floor.cpp): each side's sessions take their pages from that card's pool
    // (kv_pools[side]), which holds the floor from the end of the start
    /// Holds the floor on every side once the start has placed everything else: the pages it lacks beyond the cells backed
    /// by then come out of the side's free memory and, past that, its expert cache's tail, as a conversation's would.
    /// False with `e` when a side cannot hold it: the refusal, with the largest count of tokens every side holds.
    bool hold_pool_floor(std::string& e);
    /// The device bytes of the side's floor no session backs now: a grow takes them before any new device memory.
    int64_t pool_floor_free(int side) const;
    /// The new device memory that backing `cells` cells of `s` takes on the side: its grow less the floor's free pages.
    int64_t kv_fresh_bytes(const KvSide& sd, const basalt::core::SessionState& s, int64_t cells) const;
    /// Whether an idle conversation that leaves VRAM gives the side's card memory back. With a floor held and no page
    /// out above it, its cells go back to the floor: the card gets nothing.
    bool park_frees_vram(int side) const;
    uint64_t row_hash(int c, int t);
    void enc_command(const std::string& cmd);
    // ---- the solo path: a start without slots runs the verifier's solo windows (solo.cpp)
    int64_t pool_headroom() const { return (int64_t) pool_graph_headroom(!bslot_ss.empty(), !turns); }   ///< device memory a pool keeps free for window graphs
    bool turns{};   ///< the slots exist but their K/V has no batch kernels: each slot's window is a solo window, in turn
    bool solo() const { return bslot_ss.empty(); }
    std::vector<int> slot_adapter;   ///< each slot's adapter (an index into the bank); empty without adapters
    std::vector<int32_t> row_adapter;   ///< the window's rows' (ExpertDispatch::row_adapter)
    int adapter_of(int b) const { return b >= 0 && b < (int) slot_adapter.size() ? slot_adapter[(size_t) b] : -1; }
    bool draft_cells() const { return mtp_on && (batch_spec || solo()); }
    int mtp_store_for_slot(int b) const;
    int df_read_sess = 0;   ///< the block drafter's session a prompt read commits to (its slot)
    basalt::model::Result solo_window(const Session& slot, const basalt::model::DecodeRequest& r);
    /// A lone running slot's window on the solo path: binds the slot's view, its draft K/V; false: take a batch window
    const std::function<void()>* solo_hook_ = nullptr;   ///< run once the lone slot's draft kernels are launched
    bool wide_lookup() const {
        return df_on && o.suffix_draft > 0 && o.gpus.mode == basalt::program::GpuMode::One && o.kv_disk.empty() && !o.kv_resident;
    }
    bool solo_allowed() const {
        return !solo_off_ && !solo() && stages.empty() && (turns || (slots_running_ <= 1 && !read_others_));
    }
    bool solo_enter(int b, int64_t pos);
    std::string solo_err_{};   ///< why solo_enter refused with an error (a settle failed) rather than a routing decision
    void solo_leave(std::string& e);
    basalt::core::SessionState* solo_bound_ = nullptr;
    basalt::core::SessionState* tp_solo_bound_ = nullptr;
    int solo_b_ = -1;
    int solo_rule_slot_ = -1;   // owner of the sequence history, including while unbound
    void reset_solo_rule(int slot) {
        solo_rule_.reset_sequence();
        solo_rule_now_ = {};
        solo_dpos_ = -1;
        solo_rule_slot_ = slot;
    }
    std::atomic<bool> read_others_{false};   ///< the prompt read now is a slot's while other slots decode: its windows are batch windows
    bool solo_off_ = false;
    int solo_retry_ = 0;   ///< windows before solo_enter tries a first solo graph set again (no room the last time)
    bool solo_short_noted_ = false;   ///< the first solo graph set found no room, said once
    basalt::model::Result solo_kept(int keep);
    basalt::model::Result solo_draft(int32_t anchor, int64_t pos, int n);
    basalt::model::Result solo_draft_block(int32_t anchor, int64_t pos);
    basalt::model::Result solo_draft_dmtp(int32_t anchor, int64_t pos);
    basalt::model::Result solo_draft_end(int32_t* ids, float* conf, int max_n, int& n);
    int32_t solo_out[basalt::kernels::kVerifySegMaxT] = {};
    int solo_rows_ = 0, solo_T_ = 0;
    int64_t solo_pos_ = 0;
    int32_t solo_draft_[basalt::core::kMtpChainMax + 16] = {};
    float solo_conf_[basalt::core::kMtpChainMax + 16] = {};
    int solo_n_ = 0, solo_chain_ = 0, solo_kept_ = 1;
    bool solo_early_ = false;   // the block drafter committed the window's rows from its taps (Dflash2Drafter::commit_after)
    std::string solo_early_err_;
    bool solo_own_ = false;
    basalt::kernels::SamplerParams solo_sp_{};
    int64_t solo_drawn_pos_ = -1;
    int32_t solo_drawn_anchor_ = -1;
    int solo_drawn_n_ = 0, solo_drawn_slot_ = -1;
    uint64_t df_settle_failed_gen_ = 0;
    void clear_solo_proposal() {
        solo_n_ = solo_drawn_n_ = 0;
        solo_drawn_slot_ = solo_drawn_anchor_ = -1;
        solo_drawn_pos_ = -1;
    }
    basalt::core::DraftCumAdapt solo_cum_{draft_table()};
    // --exp mtp_rule=1: the cost-aware draft rule (DraftRule) for the solo windows' chains and windows
    bool solo_rule_on_ = false;
    bool solo_skip_on_ = false;   // mtp_skip: a round makes no drafts when the rule expects none to pay
    bool solo_skipped_ = false;   // the last solo round made none (its rows wait in the drafter's store)
    basalt::core::DraftRuleAdapt solo_rule_{};
    // replies whose light misses come from Q2_0 copies pay another price for a row: the same rule on times of their own, one a setting (q2miss 1, 2)
    basalt::core::DraftRuleAdapt q2_rules_[2]{};
    int solo_q2_ = 0;          // the setting the running solo reply drafts by (0: not by a measured cost)
    double q2_tokens_[2] = {}, q2_ms_[2] = {};   // the same rounds' kept tokens and time, decayed
    float q2_th_ = 0.0f;       // the running solo reply's threshold by that price
    bool solo_longer_ = false; // this round's window takes one draft more than the rule, so that longer windows stay measured
    int64_t solo_rounds_ = 0;
    static constexpr int kLongerEvery = 64;
    int q2_priced(int b) {   // (3: a prompt's rows, which draft nothing)
        const int own = o.q2_draft_cost != 0 && q2_.on() ? stage_state(0, b >= 0 ? b : 0).q2miss : 0;
        return own < 3 ? own : 0;
    }
    basalt::core::DraftRuleAdapt& rule_now() { return solo_q2_ > 0 ? q2_rules_[solo_q2_ - 1] : solo_rule_; }
    struct Q2Windows { int64_t windows = 0, drafts = 0, kept = 0; basalt::core::Q2Experts::Stats at; } q2w_{};   // since the last log line
    void q2_note(int b, int drafts, int kept, float threshold);
    /// Performance mode for short prompts, around the prompt path's read of one part: its missed experts come from their Q2_0 copies, which stay as
    /// they are meanwhile. At its end a log line says how many did.
    class CopiesRead {
    public:
        CopiesRead(Engine& e, bool asked, int slot);
        ~CopiesRead();
        CopiesRead(const CopiesRead&) = delete;
        CopiesRead& operator=(const CopiesRead&) = delete;
    private:
        Engine& e_;
        std::optional<basalt::core::Q2Read> read_;
    };
    FILE* draft_trace_ = nullptr;   // --exp draft_trace=1: every chain runs to its end, a line a solo window to $BASALT_DRAFT_TRACE
    basalt::core::DraftRule solo_rule_now_{};   // the rule the last chain ran by
    std::chrono::steady_clock::time_point solo_w0_{};
    int64_t solo_dpos_ = -1;   // where the last timed draft started (the window after it starts there)
    // ---- Looped-Qwen4 seats (slots.cpp; the loop file's upload and the verifiers' setup are in verify.cpp)
    std::vector<basalt::kernels::LoopDev> loop_devs_{};   ///< the uploaded loop file, one per stage (freed with the engine)
    float* loop_back_host_ = nullptr;                    ///< the loop-back rows when they are in mapped host memory (else in link_vram)
    std::string loop_identity_{};                        ///< depth, the loop file's size and hash (the disk store's identity)
    std::vector<int> seat_holder_{};                     ///< per seat, the real slot that holds it (-1: free)
    std::vector<int> seat_of_{};                         ///< per real slot, its seat (-1: none); under loop_p1 0 = the slot is looped
    std::vector<uint8_t> loop_file_{};                   ///< the lazy loop: the loop file's bytes, uploaded by loop_wake
    std::vector<void*> loop_mem_{};                      ///< loop_p1: the device memory loop_wake took (weights, verifier buffers)
    bool loop_mem_arena_ = false;                        ///< loop_p1: loop_mem_ came from the LoRA arena (else cudaMalloc: no arena on)
    bool loop_awake_ = false;                            ///< the lazy loop: its device memory is taken
    Clock::time_point loop_used_{};                      ///< the lazy loop: the last looped bind / window (loop_tick unloads after --exp loop_idle_s)
    /// The loop seats with slot lending on: the loop sessions are lent ranges (load/sessions.cpp), the loop file and the verifier's loop buffers
    /// two more (`loop_range_`, held by `loop_room_` so that kv_fit and kv_release move it).  Asleep, the expert cache holds all of their VRAM.
    bool loop_lent_ = false;
    bool loop_session(int b) const { return loop_lent_ && b >= o.batch && b < (int) bslot_ss[0].size(); }   ///< engine index `b` is a loop session's
    basalt::core::KvArena loop_range_{};
    basalt::core::SessionState loop_room_{};
    bool loop_held() const { return loop_awake_ || (loop_range_.valid() && basalt::core::session_kv_cells(loop_room_) > 0); }   ///< also after a loop_lend that stopped half way
    bool loop_wake_lent(std::string& e);
    bool loop_lend(std::string& e);                      ///< shelves the seats' loop sessions, unmaps all; false: something stays mapped
    bool loop_wake(std::string& e);
    void loop_sleep(const char* why);
    void loop_tick();                                    ///< the lazy loop: between windows (in the LoRA tick): unload after --exp loop_idle_s
    bool loop_p1_ = false;                               ///< --exp loop_p1=1: no loop sessions or seats, any slot may be looped (loop_index is -1)
    struct LoopSet {                                     ///< the engine slot indices of one slot's loop sessions
        int n = 0;
        int v[2] = {-1, -1};
    };
    LoopSet loop_of(int b) const;                        ///< empty for a slot without a seat and for a loop session itself
    bool loop_bind(int b, bool on);                      ///< on: the slot holds a seat (its own, else a free one); off: it gives its seat back
    void loop_unbind(int b);                             ///< the slot gives its seat back, its loop sessions' cells go back to the pool
    void loop_flags(int b);                              ///< the slot's ucen / LoRA / max-thinking flags onto its loop sessions
    void loop_free();                                    ///< the loop file's device copies and the loop-back rows
    bool loop_setup(std::string& e);                     ///< uploads the loop file per stage, the loop-back rows, the seat table (init_verify)
    float* loop_back_ = nullptr;                         ///< the loop-back rows as the devices address them
    struct Shard {                                       ///< one session of a slot on one stage: the real slot's, then each loop session's
        size_t k;
        basalt::core::SessionState* s;
        bool real;
    };
    std::vector<Shard> slot_shards(int b);

    // ---- what a slot's session asks of the engine (slots.cpp)
    basalt::core::SessionState& slot_state(int b);
    basalt::core::SessionState& stage_state(size_t k, int b);
    int stage_device(size_t k) const;
    bool fence_slot_devices(std::string& e);
    bool cards_idle(const char* what, std::string& e);   ///< every card's device synchronized
    bool update_shared_table(size_t k, int b, size_t offset, size_t count, const int32_t* ids, bool invalidate);
    basalt::model::Result remap_shared_slot(int b, size_t first, std::span<const int32_t> replacement);
    bool shared_write(int b, int64_t first, int64_t end, std::string& e);   ///< the slot's and its loop sessions'
    bool shared_write_one(int b, int64_t first, int64_t end, std::string& e);
    bool copy_shared_edge(int b, int32_t from, int32_t to, int cells, std::string& e);
    basalt::model::Result fork_shared_prefix(int b, int donor, int64_t cells, int64_t committed, bool ucen);
    basalt::model::Result fork_shared_core(int b, int donor, int64_t cells, int64_t committed, bool ucen, bool real);
    bool slot_kv_usable_all(int b, std::string& e);
    int64_t slot_backed_cells(int b);
    basalt::model::Result ensure_slot_backed(int b, int64_t end_pos);
    basalt::model::Result privatize_slot(int b, int64_t pos, bool trim_tail = false);
    bool drop_shared_slot(int b, std::string& e);
    basalt::model::Result zero_slot(int b, int64_t keep_cells = -1);
    basalt::model::Result slot_kv_back_floor(int b, int64_t positions, int64_t min_backed_cells);
    /// The slot's GDN state current before another path reads (`writes` false) or writes it (the GDN fold): its pending
    /// rows replayed; refused while the state is indeterminate or being restored.
    bool gdn_current(int b, const char* why, bool writes, std::string& e);
    bool slot_restore_begin(int b, std::string& e);
    int fold_selftest(const std::vector<Session*>& ss);   ///< slot check build (fold_selftest.cpp)
    basalt::model::Result slot_kv_back(int b, int64_t positions);   ///< the slot's and its loop sessions'
    basalt::model::Result slot_kv_back_one(int b, int64_t positions, int64_t min_backed_cells);
    void slot_kv_trim(int b, int64_t positions);
    void slot_kv_trim_one(int b, int64_t positions);
    bool trims_due() const;
    void trims_due_apply();
    void room_take(int64_t step = -1);
    /// a request's room_take right before its read (release_room): `--exp defer_room=1` leaves a borrowing read's regrow to
    /// the rounds after it, so the read does not wait for a refill of the slots it lends at once
    void room_take_before_read();
    uint64_t slot_room_wanted(int b, int64_t positions);
    PromptHead prompt_head(bool beside) const;
    uint64_t read_room_wanted(int64_t tokens);   ///< prompt_read.cpp: what a read of `tokens` lacks for buffers of its own
    uint64_t slot_preempt_room_wanted(int b, int64_t positions, int64_t prompt_tokens,
                                      const basalt::model::ModelSession* const* idle, int n_idle);
    std::optional<uint64_t> own_chunk_shortfall(int64_t chunk);   ///< no result if the prompt cannot use owned buffers
    int64_t room_above_reserve(int side = 0) const;   ///< side's free device memory past the reserve and the window graphs' room
    std::vector<basalt::model::ModelSession::CardKv> slot_kv_by_card(int b);
    /// each card's KV floor pages no session maps (its reservoir's free pages)
    std::vector<basalt::model::ModelSession::CardKv> kv_unmapped_by_card();
    std::string kv_line(int b);
    size_t snapshot_stages() const { return ss.host_lease ? stages.size() + 1 : 1; }
    int64_t kv_spare_bytes(const KvSide& sd, int64_t floor_slots = -1);
    int slot_kv_fits_after(int b, int64_t positions, int freed_b);
    size_t running_bytes(int b);
    bool slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e);
    basalt::model::Result slot_running_restored(int b, int64_t pos, const uint8_t* head);
    size_t slot_cells_bytes(int b, int64_t positions, size_t* full_segments = nullptr, std::vector<size_t>* segments = nullptr);
    /// PROBE state <slot> <positions>: FNV-1a 64 fingerprints of the slot's cells and running state (qfn_probe_state.cpp), one line.
    bool probe_state(int b, int64_t positions, std::string& line, std::string& e);
    basalt::model::Result probe_command(const std::string& line);
    bool slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e,
                         basalt::core::ConversationSegmentPool* pool = nullptr,
                         basalt::core::ConversationKvReuse* reuse = nullptr, size_t* reused_bytes = nullptr);
    basalt::model::Result slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions);
    basalt::model::Result slot_copy_cells(int from, int to, int64_t positions);
    bool slot_cells_source(int b, std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions, std::string& e);
    basalt::model::Result slot_restore_cells_read(int b, const std::vector<basalt::core::ConversationKv>& shapes,
                                                  basalt::core::ConversationKvRead& kv, int64_t positions);
    void slot_set_history(int b, const int32_t* tokens, int64_t n);
    /// `self`: the slot's session (a short part is read through its windows: solo when the slot runs alone, else a one-segment batch window); null: the prompt path only
    int64_t slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, Session* self = nullptr);
    /// A read with `r.extra`: the sequences' sessions on every stage, the rows' layout and the one token array (`tok`), set on the
    /// prompt paths (Prefill::set_segments).  False with `e` when this engine cannot read them together.
    bool multi_read_setup(int b, const basalt::model::PrefillRequest& r, std::vector<int64_t>& tok, std::string& e);
    bool read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e);
    bool read_back(int b, int64_t positions, std::string& e);   // the cells a prompt read writes; false with kv_short: no room
    bool read_pause(std::string& e);   // between two chunks: the loan back and the slot's view let go, the read still open
    bool read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e);
    // ---- decisions read slotless (qfn_decision.cpp)
    std::vector<std::unique_ptr<DecisionRoot>> dec_roots_;   ///< the stored roots (host memory); the least recently used goes first when full
    RootSeen dec_seen_;                                      ///< the prefixes decisions showed lately: a root is captured the second time
    mutable uint64_t dec_clock_ = 0;                         ///< stamps the roots' use
    bool running_blob(const basalt::core::RunningState& rs, basalt::core::CheckpointBytes& blob, std::string& e);   ///< head + regions, one buffer
    bool decision_capture_root(int b, const int32_t* ids, int64_t n, bool cards, std::string& e);
    const DecisionRoot* decision_root_for(const int32_t* ids, int64_t n, int64_t mark, bool ucen, uint32_t lora,
                                           const float* lora_w, bool cards) const;   ///< (`cards`: a decision in performance mode)
    bool decision_ready(const int32_t* ids, int64_t n, int64_t mark, bool ucen, uint32_t lora,
                        const float* lora_w, bool cards) const;   ///< pockets made, a root for the first `mark` tokens, the prompt fits one
    int64_t decision_rows() const;                                           ///< the rows one pass takes in all
    std::unique_ptr<DecisionKit> dec_;                       ///< the pockets (--decision-batch), made at the start
    bool decision_init(std::string& e);
    static bool decision_pocket_ok(const basalt::core::SessionState& p, std::string& e);
    static void decision_release(DecisionKit& kit);
    void decision_free();                                    ///< the pockets and the roots, before the devices go
    bool decision_restore(const DecisionRoot& r, size_t k, int i, int copy_from, std::string& e);
    void decision_view(basalt::core::SessionState& v, const basalt::core::SessionState& p, size_t k, const int32_t* prev, bool ucen, uint32_t lora,
                       const basalt::model::LoraWeights& lora_w);
    /// The rows of the prompts' parts after their roots in one pass over the pockets, the head over each prompt's last row (`out`).
    bool decision_read(const std::vector<DecisionRead>& reads, const std::function<bool()>& stop, std::vector<DecisionOut>& out,
                       std::string& e);
    bool decision_head(const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, std::string& err);
    /// The pass both the decisions and EMB run (qfn_decision.cpp): the reads' rows after their roots (none: from an empty sequence, base weights) over
    /// the pockets, the last stage's chunk hook `on_pass` over the final rows.  `cut` > 0: the chain ends after layer cut - 1 (EMB at an inner layer).
    /// `det_moe` (decisions: true) = Prefill::set_decision_moe, the MoE bits do not follow the run's size and the CPU/peer expert shares are off; EMB passes
    /// false and reads the prompt path's normal MoE (CPU and peer shares as a chat prompt read: the experts do not all stream over PCIe).
    using PocketRows = std::function<bool(const float*, int64_t, const std::vector<basalt::model::RowSegment>&, std::string&)>;
    bool pocket_read(const std::vector<DecisionRead>& reads, const std::function<bool()>& stop, int64_t cut, bool det_moe, const PocketRows& on_pass,
                     std::string& e);
    // ---- EMB: prefill-only embeddings on the pockets (qfn_embed.cpp)
    float* emb_gdn0_ = nullptr;                              ///< pinned zeros, the GDN rows of an empty sequence (stage 0's size); null: EMB off
    std::string emb_tag_;                                    ///< the pack's identity (16 hex), reported in INFO embed= and every reply
    bool embed_init(std::string& e);
    int64_t embed_rows() const;                              ///< the rows one EMB pass takes in all: one routed-only chunk of the prompt path
    bool decision_zero(size_t k, int i, std::string& e);     ///< pocket i of stage k to the engine's empty-sequence state
    bool embed_head(const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, bool mean, std::vector<int64_t>& used, std::string& err);
    /// `texts` (token ids) to one L2-normalized vector each (`out`: n x n_embd floats): layer 0 or n_layers = after the last layer, else the state
    /// after `layer` layers; `mean` pools every row, else the last; `copies`: performance mode (CopiesRead).  Nothing is kept.
    bool embed_read(const std::vector<std::vector<int32_t>>& texts, int64_t layer, bool mean, bool copies, const std::function<bool()>& stop,
                    std::vector<float>& out, std::string& e);
    bool read_windows_ok(int64_t a, int64_t b) const;
    /// ModelSession::warm_prompt: the PLE rows of ids[2..n) into the table's row cache (any thread; nothing is kept but the cache)
    void warm_prompt(const int32_t* ids, int64_t n);
    basalt::model::Result read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r);
    bool round_begin(int running, std::string& e);
    bool adapt_step(std::string& e);
    /// The running totals behind a window's time (core/window_parts.hpp), over both verifier chains.
    bool window_parts(basalt::core::WindowParts& p) const;
    bool sleep_cache(bool down, int64_t& slots, std::string& e);
    /// ModelSession::tier_loan (tier_loan.cpp): the peer tier asleep while the engine answers from CUDA0
    bool tier_loan(basalt::model::LoanAsk ask, basalt::model::TierLoan& now, std::string& e);
    bool tier_lendable() const;
    bool tier_lend(std::string& e);
    bool tier_land(std::string& e);
    bool tier_returning_ = false;   ///< its refill runs; false with an asleep tier: lent
    Clock::time_point tier_home_at_{};
    /// A deep SLEEP after sleep_cache(true): the experts' RAM copy, the prompt split's hand-off buffers and the free pages of
    /// the host KV pool go back to the OS (the bytes); before the WAKE's sleep_cache(false) all of it comes back, the copy read from the model file.
    uint64_t release_host();
    bool restore_host(std::string& e);
    std::vector<std::pair<basalt::prefill::Prefill*, int64_t>> hand_released_;   ///< the rows restore_host reserves again
    bool vram_reserve(int64_t mib, int64_t& slots, std::string& e);
    basalt::program::serve::LookupCounts lookup_counts_now() { return lookup_counts(); }
    std::vector<basalt::model::ModelSession::CardExperts> cards_experts();
    std::string info_words();
    std::vector<int64_t> read_ids_{};   ///< the prompt being read (the PLE warm-up thread reads it)
    ReadingClaims reading_claims{};    ///< the slots whose prompt read is open: a read claims its slot, the serving round reclaims the kept regions only when none is open
    std::string vram_line_;            ///< the last VRAM, SLEEP or WAKE reply line, for the session to write once
    bool regrow_due_ = false;          ///< the cells gave room back that the expert cache has not mapped again
    // ---- slot lending (--exp slot_lend=1, the live streamed config; load/sessions.cpp): a batch slot past the first is one lazy range that is
    // unmapped while its conversation is idle, and the expert cache holds the VRAM.  The slot's K/V is in the shared host pool and its lease
    // stays; the part of its VRAM state that is authoritative waits in a `Shelf` of page-locked RAM (slots.cpp).
    static constexpr int64_t kLendRegrowBytes = 32ll << 20;   ///< the most a round maps back into the cache after a lend while a slot decodes
    /// Slot lending: the free VRAM the engine as started keeps with every slot lent, read once at the first wake (before anything maps).  In the
    /// live config the reserve is spent by the allocations after the cache, so the reserve and the graphs' headroom are not free; a wake, a regrow
    /// and room_above_reserve keep this much free instead.  -1: not read yet (the reserve and the headroom, as the elastic KV).
    int64_t lend_free_ = -1;
    /// The free VRAM a KV grow or the cache's regrow keeps: the reserve and the graphs' headroom, or in slot-lend mode what the start left.
    int64_t free_kept(int side = 0) const { return side == 0 && slot_lend_on && lend_free_ >= 0 ? lend_free_ : ((int64_t) o.vram_reserve_mib << 20) + pool_headroom(); }
    /// The VRAM comes from and goes back to the expert cache's tail: the elastic KV, or lent slots (the solo session never is).
    bool slot_lent(int b);                       ///< slot b's range is unmapped (with a shelf, or a slot that keeps nothing)
    bool slot_lendable(int b);                   ///< slot b can be lent now: lending is on, it is backed, it holds no loop seat
    bool slot_lend(int b, int64_t positions, std::string& e);   ///< shelf (when `positions` > 0), unmap, the cache regrows; false: stays backed
    bool slot_wake(int b, std::string& e);       ///< maps the range (kv_fit) and restores the shelf; a no-op unless lent
    bool slot_shelve(int b, int64_t positions, std::string& e);
    bool slot_unshelve(int b, std::string& e);
    bool restore_spare_row(int b, int64_t pos, std::string& e);   ///< the indexer's spare pooled row is a copy of the partial block's dead keys
    bool running_regions(int b, basalt::core::RunningState& s, std::string& e);   ///< slot_running_state's regions
    void running_head(int b, int64_t pos, const int32_t prev[2], uint8_t* head) const;   ///< its head: the two tokens before `pos`, the pictures below it
    /// A read's taps (PrefillRequest::taps) set on the prompt paths, each piece where running_regions puts it in the bytes
    bool set_read_taps(int b, const basalt::model::PrefillRequest& r, std::string& e);
    void slot_trimmed(int b, int64_t positions);
    struct Shelf {
        basalt::core::CheckpointBytes bytes;   ///< the running state (head, regions as slot_running_state lists them), then each QSA layer's pooled rows
        size_t running = 0;                    ///< the first part's size
        int64_t pos = 0;
        bool pinned = false;
        bool held() const { return !bytes.empty(); }
        void release() {
            if (pinned) (void) cudaHostUnregister(bytes.data());
            pinned = false;
            basalt::core::CheckpointBytes().swap(bytes);
        }
        Shelf() = default;
        Shelf(const Shelf&) = delete;
        Shelf& operator=(const Shelf&) = delete;
        ~Shelf() { release(); }
    };
    std::unique_ptr<Shelf[]> shelves_;           ///< per slot
    // Retry a single card's incomplete cache regrow periodically while evicted experts wait for slots.
    static constexpr int kRegrowRetryRounds = 256;
    bool regrow_short_ = false;        ///< one card: the last regrow left evicted experts without their slots
    int regrow_wait_ = 0;              ///< rounds left until room_take tries that regrow again
    /// per slot: the positions a trim refused while a prompt's loan was out keeps (-1: none); applied once the loan is
    /// back, dropped when the slot backs cells again
    std::vector<int64_t> trim_due_;
    bool give_back_due_ = false;   ///< chain B's give-back waits for round_begin (a window of it was not kept)
    Clock::time_point last_window_end_{};
    double bt_gap{}, bt_up{};
    // --exp phase_log=1 (phase_log.cpp): one `PW` line per decode window, written when the next window begins
    struct PwSnap {   // counters since the engine started (what the window's line differences)
        double wait = 0, pool = 0, host = 0, plan = 0, actq = 0, jobs = 0, mrun = 0, peerw = 0, strag = 0, peerb = 0;
        double v2d = 0, d2v = 0, dgpu = 0, cgpu = 0;
        int64_t cpu_jobs = 0, cpu_ent = 0, vram = 0, peer = 0, off = 0, pcie_ex = 0, cpu_layers = 0, layers = 0;
    };
    struct PwRec {
        bool open = false, solo = false;
        Clock::time_point t0{};
        int slots = 0, rows = 0, kept = 0, drafted = 0, accepted = 0;
        double run = 0, commit = 0, draft = 0;   // host ms
        PwSnap s0{};
        struct Host { WindowProfile::Stage stage; Clock::time_point from, to; };
        std::vector<Host> host;                  // the same as spans, while a profile runs
    };
    struct PwSpan {   // adds the host ms of its scope to `x` when the windows are timed
        Engine& e;
        double* d;
        WindowProfile::Stage stage;
        Clock::time_point t0;
        PwSpan(Engine& en, double& x, WindowProfile::Stage s) : e(en), d(en.pw_on_ ? &x : nullptr), stage(s), t0(en.pw_on_ ? Clock::now() : Clock::time_point{}) {}
        PwSpan(const PwSpan&) = delete;
        PwSpan& operator=(const PwSpan&) = delete;
        ~PwSpan() { if (d) { *d += std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); e.pw_host(stage, t0); } }
    };
    bool pw_on_ = false;    // the windows are timed: for the log (pw_log_) or for the page's Profile (stamping_)
    bool pw_log_ = false;
    bool stamping_ = false;
    WindowProfile profile_;                    // (profile_run.cpp, with the four below)
    uint64_t profile_copies_ = 0;              // the expert copies read when the last window ended
    bool window_profile(int windows, std::string& json);
    bool profile_turn(std::string& e);
    void profile_window(Clock::time_point now);
    void pw_host(WindowProfile::Stage s, Clock::time_point from) {
        if (stamping_ && pw_.open) pw_.host.push_back({s, from, Clock::now()});
    }
    PwRec pw_{};
    double pw_up_ = 0;   // round_begin's host ms since the last window began
    PwSnap pw_snap() const;
    void pw_begin(bool solo, int slots, int rows);
    void pw_run_done();
    void pw_emit(Clock::time_point now, const PwSnap& s1);
    struct DispSnap { double wait = 0, pool = 0, host = 0, plan = 0, actq = 0, jobs = 0, run = 0; int64_t misses = 0, entries = 0, hits = 0, pcie = 0, peer = 0; } bt_ds{};   ///< the dispatch counters at the last window report
    int preload_list_ = 64, preload_all_ = 0;   ///< tokens of expected use that bring a lone reply's experts to the cards ahead: with a chosen list, with all experts
    int slots_running_ = 1;            ///< the slots of the last round

    // ---- the knowledge packs (ple_packs.cpp); engine thread
    PlePacks ple_packs_;
    ExpertSets expert_sets_;   // (expert_sets.cpp)
    basalt::core::Q2Experts q2_;   // --q2-experts: copies of missed experts (the dispatch uses them, tiers.cpp opens them)
    ExpertKeep keep_;          // what chooses a reply's experts from its prompt (there too)
    std::vector<std::shared_ptr<const void>> ple_slot_sets_;   ///< by slot: the set its views name, kept alive

    // ---- the LoRA adapter pool (--lora-lazy; lora_pool.cpp, decisions in lora_pool.hpp); engine thread, between windows
    LoraPool lora_pool_;
    bool lora_pool_on_ = false, lora_arena_done_ = false; std::vector<uint64_t> lora_arena_cfg_; std::string lora_arena_head_; uint32_t lora_busy_ = 0;   // (the arena: carved once before the first wake reads lend_free_; cfg = --lora-arena-mib bytes per CUDA card)
    Clock::time_point lora_t0_{}, lora_tick_at_{};
    uint64_t lora_graph_drops_ = 0;
    int init_lora_pool();
    double lora_now() const { return std::chrono::duration<double>(Clock::now() - lora_t0_).count(); }
    basalt::model::Result lora_admit(uint32_t want, uint32_t busy);
    bool lora_load_bit(int bit, uint32_t busy, uint32_t protect, Clock::time_point since, std::string& e);
    bool lora_unload_bit(int bit, const char* why, std::string& e);
    void lora_publish();                                  ///< the kernels' name table: what a request may name
    void lora_retire_end(int bit, basalt::model::ModelSession::LoraRetired& done);
    void lora_tick(uint32_t busy, basalt::model::ModelSession::LoraRetired& done);
    basalt::model::Result lora_command(const std::string& args, uint32_t busy, std::string& reply,
                                       basalt::model::ModelSession::LoraRetired& done);
    basalt::model::Result lora_add(const std::string& name, const std::string& file, bool pin, std::string& reply);
    std::string lora_status();
    std::string lora_devices(int bit); void lora_arena_carve_once(); uint64_t lora_arena_limit(int dev) const; void lora_arena_refuse_oversize(); bool lora_graph_room_side(int side, uint64_t bytes, std::string& e); void lora_graph_sync(int side = -1); std::vector<basalt::core::Verifier*> lora_side_verifiers(int side); uint64_t lora_graph_alive(int side); bool lora_arena_evict(int dev); int lora_victim_on(int dev, uint32_t busy, uint32_t protect); bool lora_graph_give(int dev, uint64_t need_free, std::string& e); std::string lora_arena_json();   // (lora_pool.cpp: the arena, its graph charge)
    std::vector<basalt::core::Verifier*> lora_verifiers();
    uint64_t lora_xl_reclaim(int dev, uint64_t bytes); void lora_xl_resize(uint32_t busy);   // the routed experts' slice pools in the arena
    BorrowHold lora_borrow_hold_; bool lora_borrow(int dev, uint64_t bytes); void lora_give_back(uint32_t busy);   // (lora_borrow.cpp)

    int init_prompt();
    int init_verify();
    int init_tiers();
    int init_memory();
    int capture_windows();
};


}  // namespace basalt::models::qwen4exp::serve
