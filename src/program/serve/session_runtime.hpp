// src/program/serve/session_runtime.hpp - the shared server over a model's ModelSession: one token per window.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "media_cache.hpp"
#include "prompt_parts.hpp"
#include "prompt_window.hpp"
#include "sfx_sync_task.hpp"
#include "decode_loop.hpp"
#include "basalt_version.h"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>

namespace basalt::program::serve {

constexpr int32_t kEmbeddingsMagic = 0x31455653;
constexpr int32_t kMediaMagic = 0x31495653;
constexpr int32_t kMediaHandle = 0x31485653;

/// What a request's embeddings file has ahead of a picture's record or a video's `parts` records: its identity, which
/// stands for the rows in the conversation's picture keys. With `rows` > 0 no records follow: each part is `rows` rows
/// that a conversation held here has read (rows_needed names the media it does not).
struct MediaHead {
    int32_t magic = 0, parts = 0, rows = 0, zero = 0;
    uint64_t id = 0;
};

class SessionRuntime;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid. No rows: the request
/// named the picture only (MediaHead); `item` is its place among the request's pictures and videos.
struct Block {
    int64_t at = 0;
    int item = 0;
    std::shared_ptr<const std::vector<float>> rows;
    uint64_t hash = 0;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, basalt::core::ModelFile& file, std::string& error, basalt::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)) {}

    /// Joins the split-pipeline worker before any member is destroyed. Its stage 1 runs against the raw
    /// ModelSession* of sessions_ (make_job captures slot_session's pointers at launch), and every exit
    /// from execute() — run_requests' error return, an unwinding exception — destroys the members before
    /// ~Runtime's own stop_split_pipeline would join it: a use-after-free window on the error path.
    ~SessionRuntime() override { stop_split_pipeline(); }

    // session_engine.cpp
    int init_before_input() override;
    std::string identity_words() const;
    int init_after_input() override;
    void at_exit() override { sessions_[0]->end_serving(); }
    void print_info() override;
    bool prompt_window_ready();
    bool read_window_ready();
    bool batch_can_run();   ///< a running slot does not wait for the KV pool
    bool next_batch_window() override;
    // settings.cpp
    void live_settings(std::vector<basalt::model::LiveSetting>& out) override;
    void caches(std::vector<basalt::model::CacheRow>& out) override;   // cache_command.cpp
    void drop_idle_slots();
    void set_sfx_min(int tokens);
    void set_conversation_cache(int64_t mib, int slots);
    bool swap_out(int b);
    bool swap_in(int b);
    basalt::model::Result preempt_for(int b, int64_t positions, basalt::model::Result refused);
    void sched_note();
    int sched_running_ = -1, sched_swapped_ = -1;
    int64_t preempted_total_ = 0, sched_preemptions_ = 0;   // preemptions since the start; as the last INFO line said
    std::string sched_which_;                                // the preempted slots the last INFO line named
    Clock::time_point swapped_room_since_{};                 // every active slot swapped with no room: grace before `room`
    bool slot_ready(int b) override { return !bs[(size_t) b].held && ((size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]); }
    basalt::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override;
    void sleep_command(bool down, std::string& e, std::string& reply) override;
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    MediaCache<Block> media_cache;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    // session_park.cpp
    size_t spill_to_disk(bool at_exit, size_t limit) override;
    /// Writes the conversation in the active session to the disk tier, from its session when RAM does not admit the image.
    /// Whether it is there or on its way.
    bool store_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks,
                       uint32_t cvec, uint32_t wtag, bool at_exit);
    void pin_to_disk(uint64_t name, int slot) override;
    void conversations_to_disk() override;
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const;
    bool park_idle_slot(int b);
    void park_idle_for(int exclude_session, int64_t kv_need);
    bool park_idle_engine(std::string&) override;
    double next_park_due() const override;
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override;
    bool slot_logit_bias() override { return sessions_[0]->slot_logit_bias(); }
    void warm_prompt(const int32_t* ids, int64_t n) override { sessions_[0]->warm_prompt(ids, n); }
    uint64_t adapter_id(const std::string& name, bool& known) override { return sessions_[0]->adapter_id(name, known); }
    bool adapter_decode_only(uint64_t id) const override { return sessions_[0]->adapter_decode_only(id); }
    bool restore_slot_checkpoint(int b, const ConvCheckpoint& c) override;
    LookupCounts lookup_counts() override;
    bool table_rows(basalt::model::ModelSession::TableRows& out) override { return sessions_[0]->table_rows(out); }
    bool expert_copies(basalt::model::ModelSession::ExpertCopies& out) override { return sessions_[0]->expert_copies(out); }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    bool expert_matrix(basalt::core::ExpertMatrix& out) override { return sessions_[0]->expert_matrix(out); }
    bool window_profile(int windows, std::string& json) override { return sessions_[0]->window_profile(windows, json); }
    bool tier_loan(basalt::model::LoanAsk ask, basalt::model::TierLoan& now, std::string& err) override {
        return sessions_[0]->tier_loan(ask, now, err);
    }
    basalt::model::ModelSession::KvPoolCells physical_kv_pool() override {
        return sessions_[0]->physical_kv_pool();
    }
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->weight_map(total, homes, routed);
    }
    // session_write.cpp
    std::vector<CardFacts> card_facts() override;
    bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, uint32_t cvec, uint32_t wtag, std::string& e,
                 basalt::core::ConversationSegmentPool* pool = nullptr, bool reuse_restored = false);
    bool slot_park_fits(size_t bytes, std::vector<ConvCheckpoint>& cks, bool merge_solo, size_t warm_credit = 0);
    bool write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                            const std::vector<ConvCheckpoint>& cks, uint32_t cvec, uint32_t wtag, std::string& e,
                            bool* failed = nullptr);
    bool writes_beside(const basalt::core::ConversationSource& src) const;
    /// Writing between the slots' windows (write_beside): the most the write goes on before they run.
    static constexpr std::chrono::milliseconds kBesideWriteGap{100};
    static constexpr const char* kBesideFailed = "a batch window beside a disk-tier write failed";
    bool write_beside(basalt::core::ConversationSource& src, std::string& e, bool& failed);
    /// The least such a write puts on disk, for the disk tier's checks before anything makes room for it: the running
    /// state and the cells, the checkpoints' states counted out (the store keeps only some of them).
    size_t least_written(int64_t positions) { return session().running_bytes() + session().cells_bytes(positions); }
    /// `refused_before`, when asked for, says whether the write was refused before it began - nothing written, no
    /// admission spent - which is what lets a park ask the route it did not take (park_asks_other_route).
    bool write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<ConvCheckpoint>& cks, uint32_t cvec, uint32_t wtag, basalt::core::ConversationFloor floor,
                        const char* what, std::string& e, bool say = true, bool* failed = nullptr, bool* refused_before = nullptr);
    bool park_current(size_t held, int64_t kept, bool leaves) override;
    bool park_untiered(bool handoff);
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override;
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override;
    bool slots_share_cells() const override { return false; }
    int64_t idle_copy_limit() const override { return sessions_[0]->idle_copy_limit(); }
    bool slots_copy_checkpoints() const override {
        return sessions_[0]->copies_cells() || (conversations && conversations->enabled());
    }
    bool slots_share_prefixes() const override {
        return slots_copy_checkpoints() && sessions_[0]->shares_prompt_prefixes();
    }
    bool slot_copy_possible(int b, int64_t positions) override;
    bool checkpoint_copies(int b, int64_t positions) const override {
        if (b < 0 || (size_t) b >= bs.size() || bs.size() <= 1 || bs[(size_t) b].swapped || positions <= 0) return false;
        const auto& src = *sessions_[(size_t) b];
        return sessions_[b == 0 ? 1 : 0]->can_copy_cells_from(src, positions) ||
               (conversations && conversations->enabled() && src.cells_bytes(positions) > 0);
    }
    int64_t slot_context(int b) const override {
        // (rope context profiles: a slot reaches the cells of the profile its conversation runs)
        const basalt::model::ModelSession& s = *sessions_[(size_t) b];
        return s.has_rope_profiles() ? std::min<int64_t>(o.max_context, s.rope_profile_context(s.rope_profile())) : o.max_context;
    }
    bool slot0_solo() const override { return o.batch > 0; }
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt);
    basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos);
    size_t running_bytes_at(int64_t pos);
    bool running_state_fits(int64_t pos, size_t saved);
    // session_pool.cpp
    basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos);
    bool reserve_checkpoints();
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const;
    /// True when idle conversation `b` (a batch slot, -1: the solo session's) stayed in VRAM in its current idle spell because
    /// neither RAM nor the disk tier keeps it (pool_park's yield, park_idle_slot): the pool's yields do not offer it again
    /// there - their wish comes back at every window, and a capture refused once is not tried, nor RAM shed for it, at each.
    bool park_refused(int b) const {
        return b >= 0 ? bs[(size_t) b].park_noted == bs[(size_t) b].idle_busy : solo_park_noted == solo_idle_busy;
    }
    uint64_t idle_kv_bytes(int slot) const;
    bool pool_park(int b, bool yield, bool* failed = nullptr, int requester = -1);
    /// Whether a tier may take idle conversation `b` (a batch slot, -1: the solo session's), see BSlot::keep.
    bool kept(int b) const { return b >= 0 ? bs[(size_t) b].keep : solo_out != nullptr ? solo_out->keep : live_keep; }
    bool pool_trim_partials(int b);
    bool release_partials(int b);
    basalt::model::Result pool_admit(int b, int64_t positions, int64_t prompt_tokens = 0);
    basalt::model::Result pool_back(int b, int64_t positions, bool solo, bool force_yield = false, int64_t prompt_tokens = 0);
    bool pool_yield(int b, int64_t positions, bool solo, bool& failed, int64_t prompt_tokens = 0);
    bool expire_idle_conversations() override;
    void drop_unused_conversations() override;   ///< the RAM tier's part of conversation-cache-idle-hours
    bool pool_yield_read(int b, int64_t tokens);
    int pool_waiting() const;
    bool batch_running() const;

    basalt::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const basalt::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (basalt/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<basalt::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    /// The model's lookup fill cap (ModelSession::lookup_fill_cap): the proposals a wide window's prompt lookup may
    /// carry to replace a drafter's launch.
    int lookup_fill_cap() const { return sessions_[0]->lookup_fill_cap(); }
    std::optional<basalt::spec::SuffixDrafter> sfx;
    int cache_idle_hours_ = 24, cache_start_days_ = 7;   ///< how long an unused conversation, and a prompt's start, stay cached (0: no end)
    Clock::time_point unused_look_{};
    int sfx_min_ = 1;   ///< the drafters' shortest match: --suffix-draft, or what SET made it
    FILE* draft_log();
private:
    bool model_reply(long long reserve, int64_t slots, std::string* reply);
    bool memory_reply(long long reserve, int64_t slots, std::string* reply);

    std::optional<basalt::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    Clock::time_point room_beat_{};     // when the last bounded `WAIT` heartbeat went out while no slot could run
    basalt::model::LoadedModel& model_;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions_;
    int active_ = 0;
    bool in_window_ = false;   ///< next_batch_window runs: a write from a session in it holds every slot (no window nests)
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// Before each decode window, the model's upkeep a batch round runs before its windows (an adaptive expert tier follows
    /// what the windows route), outside the window's time. The prompt's last window is a read, as a batch admission's is,
    /// and while slots decode their rounds run it.
    struct TierStep {
        explicit TierStep(SessionRequest& q) : q_(q) {}
        void before_window(int, int, bool) {
            q_.round_ = {};
            if (!q_.first_window && !q_.rt_.batch_running()) q_.round_ = q_.rt_.session().round_begin(1);
        }
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
        SessionRequest& q_;
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    // session_request.cpp
    void decode_state_begin();
    void decode_stats_begin();
    int max_window() const { return rt_.session().max_window(); }
    int max_lookup_window() const { return rt_.session().max_lookup_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window();
    int64_t most_rows() const;
    void lookup_window(int& T, bool& from_sfx, int& sfx_match);
    /// Its copies count as sampled ones in the policy.
    bool sampled_copies() const { return !req_sp.greedy; }
    void fill_drafts(int T, bool from_sfx);
    bool window_held() const { return false; }
    bool is_tree_draft() const { return n_draft_ > 0 && conf_[0] > 1.5f; }
    int grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const;
    // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
    bool can_grammar_draft() const { return rt_.session().copy_drafts(); }
    void note_grammar_draft(bool pruned, bool added);
    bool can_continue_after_redraw(bool greedy) const { return tree_acc_ < 0 && (!own_drafts_ || greedy); }
    int before_window(int T, int64_t at);
    int32_t* history_stage();
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0, int&);
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T);
    int tree_acc_ = -1;
    bool grammar_mutated_ = false;
    bool resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e);
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold);
    void note_draft_probs(bool from_sfx, int n_neural);
    void stamp_before_commit() {}
    bool commit(int keep, std::string& e, int phase);
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    bool has_think_wide() const { return rt_.session().has_think_wide(); }
    void set_think_wide(bool on) { rt_.session().set_think_wide(on); }
    void set_quality_mode(int mode) { rt_.session().set_quality_mode(mode); }
    void set_adapt_k(int ceiling) { rt_.session().set_adapt_k(ceiling); }
    void set_q2_misses(int rows) { rt_.session().set_q2_misses(rows); }
    void experts_step(int64_t pos) { runtime_.experts_step(rt_.active_slot(), rt_.session(), pos); }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, bool series, bool grammar_window, bool will_draft, bool seed_slot, After& after_launch) {
        n_draft_ = 0;
        hybrid_drafts_ = false;
        drafter_before_ = drafter_after_;
        drafter_after_ = false;
        if (max_window() < 2 || ppl != nullptr) return true;
        if (!will_draft && !(seed_slot && rt_.session().draft_on_admission())) return true;
        if (!rt_.policy->draft_next()) return true;   // drafting does not pay now: a plain round
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        // (the token test is the window's own room up to the drafter's fill cap: a lookup proposal never holds more
        // than max_window() - 1 tokens, so a window of 8 skips on the 7 it can carry; above that the cap decides)
        if (rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) (a - e0 + 1), max_window() - 1, sbuf_.data(), &pre_match);
            if (rt_.sfx->replaces_launch(pre_match, pre_k, max_window(),
                                         rt_.policy->lookup_rate(pre_match, sampled_copies()) >= 0.90, grammar_window)) {
                if (draft_log_ != nullptr) {   // --draft-log: one line per skipped drafter launch (the K counter)
                    std::fprintf(draft_log_, "K %d %d %d\n", pre_match, pre_k, max_window());
                }
                after_launch();
                return true;
            }
        }
        bool hooked = false;
        const std::function<void()> hook = [&] {
            if (!hooked) after_launch();
            hooked = true;
        };
        if (seed_slot) hook();   // emit the first token before starting the slot's drafts
        // Append the accepted tokens before looking for the next series, as the slot path already does.
        if (series && rt_.sfx && !grammar_window && e0 == 0 && a + 1 == T && rt_.session().skip_draft_for_series(T)) {
            hook();
            const int64_t pos = p + T;
            if (runtime_.series_continues(rt_.session(), *rt_.sfx, (size_t) produced_n, T, pos,
                                          std::min<int64_t>(runtime_.o.max_context - pos, max_new - produced_n), sbuf_.data()))
                return true;
        }
        const int n = drafts_ahead(T - e0, max_window());   // forced prompt rows are not drafts the window used
        rt_.session().set_draft_launch_hook(&hook);
        const basalt::model::Result dr = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        rt_.session().set_draft_launch_hook(nullptr);
        drafter_after_ = dr.ok();
        if (!dr.ok()) {
            if (dr.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = dr.message;
            return false;
        }
        hook();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        // Hybrid drafter -> suffix continuation: when confident drafts re-enter verbatim prompt text after an edit,
        // extend the window up to max_window() - 1 using the suffix index.
        if (rt_.sfx && ppl == nullptr && n_draft_ >= 4 && n_draft_ < max_window() - 1) {
            double joint = 1.0;
            for (int i = 0; i < n_draft_; ++i) joint *= (double) conf_[(size_t) i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) n_draft_, max_window() - 1 - n_draft_,
                                                       drafts_.data() + n_draft_, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match, sampled_copies());
                    for (int j = 0; j < ext; ++j) conf_[(size_t) (n_draft_ + j)] = q;
                    n_draft_ += ext;
                    hybrid_drafts_ = true;
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2);
    bool window_parts(basalt::core::WindowParts& p) const { return rt_.session().window_parts(p); }
    bool window_cold() const { return rt_.session().window_cold(); }
    void observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0);
    void mark_after_window() {}
    void mark_loop_end() {
        if (ppl == nullptr && !batch_first) rt_.prefault_during_decode((int64_t) consumed.size(), rt_.active_slot());
    }
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {
        if (draft_log_ != nullptr) std::fflush(draft_log_);   // the lines of this request reach the file when it ends
    }

private:
    Flow prepare_image() override;
    // The conversation profile: bit 0 the optional ucen projection (always set without one), bits 1.. the request's
    // adapters that change the K/V (their cells are another model's: reused only by the same set).
    uint32_t wtag_wanted() const override { return basalt::core::mode_tag(basalt::core::experts_tag(basalt::model::ple_pack_tag(basalt::model::lora_weight_tag(req_lora, req_lora_w), req_packs), basalt::core::experts_name(req_experts, req_expreads, req_expkeep.name())), quality.mode, req_pmode); }
    uint32_t cvec_wanted() const override {
        if (const uint64_t a = adapter_wanted(); a != 0) return adapter_cvec(a);   // a model with upstream's adapters: the adapter is the profile
        return (!rt_.session().has_ucen() || req_ucen ? 1u : 0u) | (req_lora & rt_.session().lora_kv_mask()) << 1 |
               (req_loop && rt_.session().has_loop() ? kLoopProfileBit : 0u) |
               (req_rope != 0 && rt_.session().has_rope_profiles() ? kRopeProfileBit : 0u);
    }
    int64_t limit_context(int64_t context) const override {
        if (!rt_.session().has_rope_profiles()) return context;
        return std::min(context, rt_.session().rope_profile_context(req_rope != 0 ? 1 : 0));
    }
    void set_cvec() override {
        rt_.session().set_control_vector(req_cvec != 0);   // cvec=0|1: the loaded control vector (the profile mask above is the conversation's)
        rt_.session().set_ucen(req_ucen);
        rt_.session().set_lora(req_lora, req_lora_w.w.data());
        rt_.session().set_ple_packs(pack_set_);
        rt_.session().set_experts_kept(req_expkeep);
        (void) rt_.session().set_expert_set(req_experts, req_expreads);   // (there: asked for with the packs below)
        rt_.session().set_loop(req_loop && rt_.session().has_loop());   // (the seat was bound by profile_bind: this only confirms)
        rt_.session().set_rope_profile(req_rope != 0 ? 1 : 0);
    }
    // ---- Looped-Qwen4: a looped slot holds a loop seat (the extra passes' state) for as long as its conversation does.  A
    // request takes its own seat, a free one, or the one of an idle slot, whose conversation then leaves the card with it.
    int loop_slot() const {
        return runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    }
    /// -1: slot b has its seat or one is free; -2: every seat is held by a running slot; else the idle holder to take it from
    /// (the one that went idle first).
    int loop_victim(int b) {
        int victim = -2;
        for (const int h : runtime_.slot_session(b).loop_seats()) {
            if (h == b || h < 0) return -1;
            if (!runtime_.bs[(size_t) h].active &&
                (victim < 0 || runtime_.bs[(size_t) h].idle_busy < runtime_.bs[(size_t) victim].idle_busy))
                victim = h;
        }
        return victim;
    }
    Flow loop_admit() override {
        if (req_rope != 0 && !rt_.session().has_rope_profiles()) {
            std::printf("ERR rope_profile=1: this engine was started without rope context profiles (--exp rope_context_profiles=1)\n");
            return Flow::next;
        }
        if (!req_loop) return Flow::proceed;
        const int b = loop_slot();
        if (!runtime_.slot_session(b).has_loop()) {
            std::printf("ERR loop: this engine was started without --loop-depth >= 2\n");
            return Flow::next;
        }
        // (lazy loop: the loop's device memory is taken before anything moves for the request; refused, it waits for a running slot's end)
        if (std::string le; !runtime_.slot_session(b).loop_wake(le)) {
            if (runtime_.admit_slot >= 0 && rt_.slots_taken()) {
                basalt::log::info("basalt serve", "a looped request waits for slot %d: %s", b, le.c_str());
                std::printf("BWAIT %d\n", b);
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            std::printf("ERR %s\n", le.c_str());
            return Flow::next;
        }
        if (loop_victim(b) != -2) return Flow::proceed;
        if (runtime_.admit_slot >= 0 && rt_.slots_taken()) {   // a slot's end gives a seat back: the request waits for it
            basalt::log::info("basalt serve", "a looped request waits for slot %d: every loop seat is held by a running slot", b);
            std::printf("BWAIT %d\n", b);
            runtime_.admit_slot = -1;
        } else {
            std::printf("ERR loop: every loop seat is held by a running slot\n");
        }
        return Flow::next;
    }
    bool profile_bind() override {
        basalt::model::ModelSession& s = rt_.session();
        const int b = rt_.active_slot();
        const bool on = req_loop && s.has_loop();
        if (on) {
            const int v = loop_victim(b);
            if (v == -2) {
                runtime_.err = "loop: every loop seat is held by a running slot";
                return false;
            }
            if (v >= 0) {
                // the idle holder's conversation is parked (its loop passes with it) when RAM or disk takes it, else dropped
                if (!rt_.park_idle_slot(v)) runtime_.slot_session(v).kv_trim(0);   // (kept in VRAM: its cells go back too)
                BSlot& sl = runtime_.bs[(size_t) v];
                sl.cached = false;
                sl.partial = false;
                sl.ids.clear();
                sl.imgs.clear();
                sl.checks.clear();
                sl.partial_prompt.clear();
                sl.partial_imgs.clear();
                if (v == 0 && runtime_.slot0_solo()) runtime_.clear_solo_book();
                runtime_.slot_session(v).loop_release();
                basalt::log::info("basalt serve", "loop seat: slot %d takes the seat of idle slot %d, whose conversation leaves the card", b, v);
            }
        }
        if (const basalt::model::Result r = s.set_loop(on); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        if (on) {
            // admit_room backed the slot's K/V before the seat was bound: back the loop sessions to the same extent now
            const int cap = ppl != nullptr ? max_verify_window() : max_window();
            const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
            if (const basalt::model::Result r = s.kv_back(want); !r.ok()) {
                runtime_.err = "loop: the loop passes' K/V could not be backed: " + r.message;
                s.set_loop(false);
                return false;
            }
            const std::vector<int> held = s.loop_seats();
            const auto seat = std::find(held.begin(), held.end(), b);
            basalt::log::info("basalt serve", "looped request: slot %d on loop seat %d of %zu", b,
                              seat == held.end() ? -1 : (int) (seat - held.begin()), held.size());
        }
        return true;
    }
    bool restore_begin() override {
        if ((req_lora & ~rt_.session().lora_runnable()) != 0) {
            runtime_.err = "lora: the request names an adapter this engine has not loaded";
            return false;
        }
        if (req_lora != 0 && rt_.session().lora_pool()) {   // --lora-lazy: load what is not loaded (the slot waits for it here)
            if (const basalt::model::Result r = rt_.session().lora_admit(req_lora, runtime_.lora_busy()); !r.ok()) {
                runtime_.err = r.message;
                return false;
            }
        }
        pack_set_.reset();
        if (!req_packs.empty()) {
            if (const basalt::model::Result r = rt_.session().ple_pack_set(req_packs, pack_set_); !r.ok()) {
                runtime_.err = r.message;
                return false;
            }
        }
        if (!rt_.session().has_expert_set(req_experts)) {
            runtime_.err = "experts: the set is not loaded";
            return false;
        }
        if (!rt_.session().can_choose_experts(req_expkeep)) {
            runtime_.err = "expkeep: no predictor is loaded, or it is no number of experts for this model";
            return false;
        }
        if (req_q2miss != 0 && !rt_.session().has_q2_misses()) {
            runtime_.err = "q2miss: the engine has no Q2_0 copies (--q2-experts)";
            return false;
        }
        if (req_pmode && rt_.session().prompt_copies_rows() <= 0) {
            runtime_.err = "pmode: the engine has no Q2_0 copies (--q2-experts)";
            return false;
        }
        if (!rt_.session().can_adapt_k(req_adaptk)) {
            runtime_.err = "adaptk: 10 to the engine's wide count (--target-k-thinking-num), on a model with experts in RAM";
            return false;
        }
        if (!req_ucen || rt_.session().has_ucen()) return true;
        runtime_.err = "ucen projection is not loaded";
        return false;
    }
    void place_media() override {
        for (size_t i = 0; i < blocks_.size(); ++i) blocks_[i].at = runtime_.req_imgs[i].start;
    }
    int64_t held_tokens(int* source = nullptr);
    std::string rows_needed(int64_t from) const;
    void pass_blocks(bool rows);
    Flow admit_room() override;
    Flow decode() override;
    Flow complete_begin() override;
    Flow make_room() override;
    bool release_room() override;
    void set_adapter(uint64_t id) override { rt_.session().set_adapter(id); }
    bool capture_neutral_snap(int64_t to, ConvCheckpoint& out) override;
    bool checkpoint_mount(const ConvCheckpoint& c) override;
    Flow set_sampling() override;
    Flow read_to(int64_t to) override;
    bool stop_inside(int64_t to) override;
    bool ride() override;
    void take_riders(basalt::model::PrefillRequest& pr);   ///< the waiting slots' rows that fit beside the request's
    void riders_read(const basalt::model::PrefillRequest& pr);
    void keep_inside(int64_t reached);   ///< the checkpoints of `inside_` the read has passed go to the chain
    void limit_parts() override;
    Flow read_windows(int64_t to, int fw);
    Flow read_failed(const basalt::model::Result& r);
    basalt::model::Result read_beside(basalt::model::PrefillRequest& pr, bool& failed);
    bool yield_admission();
    bool riders_first() override;
    void park_admission();   ///< the slot keeps the prompt read up to `at`, marked partial
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    void slot_init(BSlot& sl) override;
    bool disk_kv_in_files(bool whole) const override { return !whole && rt_.session().streams_cells(); }
    Flow restore_image() override;
    void retain_image() override;
    void drop_stale_reuse() override { rt_.conversations->drop_reuse_unless(&rt_.session()); }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    // a decision that resumes at its mark (the slot holds its shared system prompt's state): the model may keep it as a root
    void prompt_parts_begin() override {
        if (req_mark >= 2 && read_from == req_mark && !req_lpids.empty() && req_wread == 0 && req_turn == 0 && req_keep == 0 && ppl == nullptr)
            rt_.session().capture_root(ids32.data(), req_mark, quality.mode == 2);
    }
    void turn_begins() override { rt_.session().prompt_turn_begins(); }
    void prompt_sfx_begin() override;
    void prompt_sfx_end() override;
    Flow prompt_end() override;
    bool turn_checkpoint_at_last_token() const override { return true; }
    int64_t prompt_checkpoint_rows() const override { return rt_.check_pool > 0 ? rt_.session().prompt_checkpoint_rows() : 0; }
    DoneCounts done_counts() override;
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }
    void progress_line(const char* tag, int64_t at_pos);

    basalt::core::DecodeHostTiming host_timing_{};
    basalt::core::DecodeHostTiming::AdaptStats adapt0_{};
    int64_t timing_rows_{};
    double timing_verify_{}, timing_commit_{}, timing_commit_draft_emit_{};
    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<ConvCheckpoint> inside_;   ///< stop_inside's checkpoints, ascending, their bytes written by the read
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    int forced_ = 0;   // the window's forced prompt rows before its emitted row
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    bool drafter_before_ = false, drafter_after_ = false;   // the drafter ran before this round's window, after it
    std::vector<int32_t> drafts_, sbuf_;
    basalt::spec::WideCopy wide_copy_;   // how wide the request's copies go while it samples or a grammar holds it
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    FILE* draft_log_ = nullptr;
    basalt::model::ModelSession::ExpertCounts counts0_;
    basalt::model::Result round_;   // the round TierStep ran before the window
    std::string error_;
    std::shared_ptr<const void> pack_set_;   // the request's knowledge packs (req_packs), null: none
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    int64_t late_media_[2] = {-1, -1};   ///< media checkpoints the read goes past and saves behind its end, ascending
    double live_ms_ = -1e9;
    SfxSyncTask sfx_sync_{};
};

}  // namespace basalt::program::serve
