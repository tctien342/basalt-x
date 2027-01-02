// src/models/qwen4exp/serve/session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "engine.hpp"
#include <algorithm>
#include "fixed_prefix.hpp"
#include "basalt/core/head_draws.hpp"
#include <limits>
#include "basalt/core/diag.hpp"

namespace basalt::models::qwen4exp::serve {

class Session final : public basalt::model::BatchSession {
public:
    Session(Engine& e, int b);
    ~Session() override;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    int slot() const { return b_; }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override;
    void end_prompt() override;
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    // While other slots decode, a prompt is read in slices of kPromptGridChunks chunks (several, so a layer split's pipeline still
    // overlaps its cards) and the slots' windows run between them for at most kPromptDecodePct of a slice's time (one window
    // always runs). Measured on 94K beside a decoding slot (plan 28): max gap 16 s, B 1423 tok/s. A read with no slot decoding is one part.
    // (Upstream's own between-rounds chunks of 8192 rows are not used here: they stay off with a peer card.)
    // `--exp pd_chunks=N` / `--exp pd_share=P` (q4n-overlap measurement knobs) replace the two constants.
    static constexpr int kPromptGridChunks = 2;
    static constexpr int kPromptDecodePct = 15;
    static int grid_chunks() {
        static const int n = std::max(1, (int) basalt::core::exp_flag("pd_chunks", kPromptGridChunks));
        return n;
    }
    int prefill_window_rows() const override {
        return (int) std::min<int64_t>(std::numeric_limits<int>::max(), e_.o.prefill_chunk * (int64_t) grid_chunks());
    }
    int prefill_decode_share_pct() const override {
        static const int p = std::max(0, (int) basalt::core::exp_flag("pd_share", kPromptDecodePct));
        return e_.pd_share >= 0 ? e_.pd_share : p;
    }
    void live_settings(std::vector<basalt::model::LiveSetting>& out) override;   // settings.cpp
    void caches(std::vector<basalt::model::CacheRow>& out) override;             // caches.cpp
    int prefill_alone_rows() const override { return 0; }
    // `--exp ovl_beside=1` (q4n-overlap): a slice of at least one chunk reads on read_beside's worker while the windows run
    // (Session::prefill_beside), when the prompt path keeps buffers of its own (no loans), with no layer split and not for a
    // looped slot; otherwise slices with the windows between them as above.
    bool beside_ok() const;
    int prefill_beside_rows() const override {
        // any slice the prompt path reads (past --short-read, whose rows run as verify windows on the serving thread): the
        // short pieces before a checkpoint position too, which read between the windows would stall them (W3: 2-3.4 s)
        return beside_ok() ? (int) std::max<int64_t>(e_.o.short_read + 1, 512) : std::numeric_limits<int>::max();
    }
    int64_t prefill_alone_max() const override {
        static const int n = std::max(0, (int) basalt::core::exp_flag("pd_alone", 0));
        return e_.alone_max >= 0 ? e_.alone_max : n;
    }
    basalt::model::Result prefill_beside(const basalt::model::PrefillRequest& r);
    int64_t prompt_checkpoint_rows() const override;
    std::optional<int64_t> fixed_prompt_prefix_cut(int64_t from, int64_t before) const override {
        if (!e_.tp.active || !e_.pf_parts.empty() || e_.o.prompt_cache_every != 0) return std::nullopt;
        return fixed_prefix_cut(from, before, e_.sp.chunk(), e_.tp.sp.chunk(), e_.o.short_read,
                                prefill_mixed_images());
    }
    bool shares_prompt_prefixes() const override;
    bool prefill_mixed_images() const override { return !e_.mrope_host.empty(); }
    int prefill_mixed_chunk_rows() const override { return (int) std::max<int64_t>(e_.o.prefill_chunk, 0); }
    basalt::model::Result prepare() override;
    void between_requests() override;
    bool idle_step() override;
    int batch_rows() const override;
    int batch_capacity() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override { return false; }   // one group a round (batch_groups): no split from measured times
    bool full_draft_windows(int) const override { return true; }
    std::pair<int, int> routed_experts() const override;
    basalt::model::Result round_begin(int running) override;
    basalt::model::Result decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int max_lookup_window() const override;
    int solo_series_rows(const SeriesHistory& h) const override;
    int window_limit(int64_t pos) const override;
    bool skip_draft_for_series(int rows) const override;
    int prompt_fold_window() const override;
    int64_t prompt_fold_turn_limit() const override { return e_.o.short_read; }
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    // the model's PLE table: its lookup fills its window's whole room
    bool owns_side_table() const override { return true; }   // the PLE table: its lookup fills the window
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    basalt::model::Result draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    basalt::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    basalt::model::Result copy_logits(int row, float* out) override;
    basalt::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    basalt::model::Result set_logit_bias(const float* bias) override;
    basalt::core::DecodeHostTiming::AdaptStats decode_adapt_stats() const override;
    void set_control_vector(bool on) override { basalt::kernels::cvec_set_enabled(on); }
    uint64_t adapter_id(const std::string& name, bool& known) const override;
    bool adapter_decode_only(uint64_t id) const override;
    void set_adapter(uint64_t id) override;
    bool window_parts(basalt::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return true; }
    void warm_prompt(const int32_t* ids, int64_t n) override { e_.warm_prompt(ids, n); }
    void capture_root(const int32_t* ids, int64_t n, bool cards) override;
    int decision_batch() const override;
    int64_t decision_rows() const override;
    bool embed_info(EmbedInfo& info) const override;
    basalt::model::Result embed(const std::vector<std::vector<int32_t>>& texts, int layer, bool mean, bool copies, const std::function<bool()>& stop,
                 std::vector<float>& out) override;
    int64_t decision_cap() const override;
    int64_t decision_ready(const int32_t* ids, int64_t n, int64_t mark, bool ucen, uint32_t lora,
                           const float* lora_w = nullptr, bool cards = false, int runs = 0) const override;
    basalt::model::Result decision_grow(const DecisionPrompt& prompt, const std::function<bool()>& stop, int64_t& have) override;
    basalt::model::Result decide(const std::vector<DecisionPrompt>& prompts, const std::function<bool()>& stop,
                                 std::vector<DecisionPick>& out) override;
    bool split_pipeline_overlap_check() const override;

    // the cells and the running state
    basalt::model::Result kv_back(int64_t positions) override;
    bool kv_held_by_read() const override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    KvPoolCells physical_kv_pool() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle = nullptr, int n_idle = 0) override {
        return e_.slot_preempt_room_wanted(b_, positions, prompt_tokens, idle, n_idle);
    }
    void kv_room_take() override;
    void kv_room_take_before_read() override;
    int64_t kv_ceiling() override;
    bool kv_lendable() const override;
    bool cells_in_ram() const override { return e_.slot_state(b_).host_lease != nullptr; }
    bool kv_lend(int64_t positions) override;
    std::string take_vram_line() override;
    size_t running_bytes() const override;
    bool prefill_taps() const override;
    int64_t prefill_joint_rows() const override;
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override;
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    bool supports_prefix_fork() const override;
    basalt::model::Result fork_prefix_from(basalt::model::ModelSession& donor, int64_t cells,
                                           int64_t committed, bool ucen) override;
    basalt::model::Result running_restore_begin(int64_t pos) override;
    size_t cells_bytes(int64_t positions) const override;
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const override;
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    basalt::model::Result save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                         basalt::core::ConversationSegmentPool* pool) override;
    basalt::model::Result save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                              basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override;
    int64_t idle_copy_limit() const override;
    basalt::model::Result copy_idle_end(basalt::model::ModelSession& from, int64_t positions) override;
    bool can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const override;
    basalt::model::Result copy_cells_from(basalt::model::ModelSession& from, int64_t positions) override;
    bool streams_cells() const override;
    basalt::model::Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override;
    basalt::model::Result restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                             basalt::core::ConversationKvRead& kv, int64_t positions) override;
    int64_t disk_row_cells() const override { return basalt::kernels::qsa_real_shapes().idx_block; }
    basalt::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    void images_begin(const std::vector<ImageKvHold>& holds) override;
    basalt::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override;
    basalt::model::Result encode_image_pair(const uint8_t* first_data, size_t first_bytes, const uint8_t* second_data,
                                            size_t second_bytes, basalt::model::ImageEncoding& first,
                                            basalt::model::ImageEncoding& second) override;
    bool pairs_images() const override {
        return e_.o.vision_in_engine && e_.tp.active && e_.aux_vis_enc != nullptr && e_.aux_vis_command;
    }
    basalt::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid,
                                             const basalt::model::PrefillCallbacks&) override;

    // Looped-Qwen4: the engine's seats (slots.cpp)
    bool has_loop() const override { return e_.loop_depth > 1; }
    bool loop_wake(std::string& err) override { return e_.loop_wake(err); }
    int loop_passes(int asked) const override { return e_.o.loop_passes(asked); }
    uint32_t loop_profile_bits(int passes) const override { return e_.o.loop_all_depths && passes > 1 ? e_.o.loop_depth_bits(passes) : 0u; }
    basalt::model::Result set_loop(int passes) override {
        if (e_.loop_bind(b_, passes)) return {};
        // (the loop's device memory could not be taken: a refusal of this request; the engine serves on)
        return {basalt::model::Status::Refused,
                e_.loop_short_why.empty() ? std::string("loop: model_busy: the loop's device memory could not be taken") : e_.loop_short_why};
    }
    bool looped() const override { return e_.slot_looped(b_); }
    bool loop_refused() const override { return e_.loop_short; }
    bool mode_refused() const override;
    // (loop_p1 has no loop sessions: the slot reports itself as the holder of all it can need, so the program layer never waits or refuses)
    std::vector<int> loop_holders() const override { return e_.loop_p1_ ? std::vector<int>((size_t) e_.loop_depth - 1, b_) : e_.loop_holder_; }
    void loop_release() override { e_.loop_unbind(b_); }
    // (commit_p1: none, so the disk store stays the one without the loop: plain conversations keep theirs; a looped conversation carries
    // the loop's identity in its own content digest, profile_content)
    std::string loop_identity() const override { return e_.loop_p1_ ? std::string() : e_.loop_identity_; }

    /// The n-gram table of another pack (--ple-pack): conversations computed with it and with the model's own never meet.
    bool disk_identity_extra(std::string& out) const override;

    // the engine's facts
    basalt::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    uint64_t release_host_memory() override { return e_.release_host(); }
    basalt::model::Result restore_host_memory() override;
    basalt::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    bool table_rows(TableRows& out) const override;
    bool expert_copies(ExpertCopies& out) const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    bool expert_matrix(basalt::core::ExpertMatrix& out) override;
    bool window_profile(int windows, std::string& json) override;
    bool tier_loan(basalt::model::LoanAsk ask, basalt::model::TierLoan& now, std::string& err) override {
        return e_.tier_loan(ask, now, err);
    }
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    basalt::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const basalt::model::BatchView&, basalt::model::GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    bool batch_refused() const override { return e_.loop_short || e_.ver.mode_refused(); }
    void batch_take(const basalt::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const basalt::model::BatchView& v, int i, std::string& err) override;
    // the 2-card split-pipeline hooks: the batch check's staged passes, and serve's two-group pipeline (chain B on, pipe_batch_on)
    bool batch_stage0_capable() const override;
    cudaStream_t batch_stream_stage0() const override;
    cudaStream_t batch_stream_stage1() const override;
    bool batch_reserve_stage0(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_forward_stage0(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const basalt::model::BatchView& v, std::string& err) override;

private:
    friend class Engine;
    bool has_ucen() const override;
    void set_ucen(bool enabled) override;
    int runs_made() const override { return e_.g.runs_made; }
    void set_runs(int runs, float scale) override;
    int rope_profile_count() const override { return basalt::kernels::rope_profile_count(); }
    int64_t rope_profile_context(int profile) const override { return basalt::kernels::rope_profile_context(profile); }
    void set_rope_profile(int profile) override;
    int rope_profile() const override { return e_.stage_state(0, b_).rope_prof; }
    uint32_t lora_kv_mask() const override;
    uint64_t profile_content(bool ucen, uint32_t lora, bool loop) const override;
    uint32_t lora_runnable() const override;
    void set_lora(uint32_t mask, const float* weights = nullptr) override;
    // the adapter pool (lora_pool.cpp)
    uint32_t lora_mask() const override;
    bool lora_pool() const override;
    basalt::model::Result lora_admit(uint32_t want, uint32_t busy) override;
    bool lora_tick_due() override;
    void lora_tick(uint32_t busy, LoraRetired& done) override;
    basalt::model::Result lora_command(const std::string& args, uint32_t busy, std::string& reply, LoraRetired& done) override;
    // the knowledge packs (ple_packs.cpp)
    basalt::model::Result ple_pack_set(const std::vector<basalt::model::PlePackUse>& uses, std::shared_ptr<const void>& set) override;
    void set_ple_packs(std::shared_ptr<const void> set) override;
    basalt::model::Result ple_pack_command(const std::string& args, std::string& reply) override;
    // the expert sets (expert_sets.cpp)
    basalt::model::Result set_expert_set(uint64_t digest, bool reads) override;
    bool has_expert_set(uint64_t digest) const override;
    void set_experts_kept(const ExpertsKept& kept) override;
    bool can_choose_experts(const ExpertsKept& kept) const override;
    bool experts_step(int64_t pos, ExpertsNow& now) override;
    int settings_left_out() override;
    /// Lets the cards' swaps begin with the experts this reply is expected to pick; -> how many of `table` (empty: of all) no card holds now.
    int64_t expect_experts(const std::vector<uint8_t>& table, const std::vector<float>& share, float picks);
    bool can_adapt_k(int ceiling) const override;
    void set_adapt_k(int ceiling) override;
    bool has_q2_misses() const override { return e_.q2_.started(); }
    void set_q2_misses(int rows) override;
    int64_t prompt_copies_rows() const override;
    void choose_experts(const int32_t* ids, int64_t n, int64_t turn) override;
    void prompt_turn_begins() override;
    /// Around a prompt part that decode windows read: its `rows` rows' picks join the prompt's counts, for choose_experts.
    void count_prompt_windows(bool begin, int64_t rows);
    basalt::model::Result expert_set_command(const std::string& args, std::string& reply) override;
    bool has_think_wide() const override;
    int wide_rows_cap() const override;
    int batch_class() const override;
    void set_think_wide(bool enabled) override;
    void set_quality_mode(int mode) override;
    bool has_quality_modes() const override;
    Engine& e_;
    const int b_;
    // the GDN fold's generation of the slot's state when this session took it (a zero at position 0 or a restore): a keep
    // names it, and the verifier refuses one whose slot changed hands since
    uint32_t gen_ = 0;
    void bind_gen();
    basalt::core::HeadDraws draws_;
    void* bias_buffer_ = nullptr;   // draws_ takes this slot's buffer on the head card at its first biased request
    basalt::kernels::SamplerParams sampling(const basalt::model::DecodeRequest& r) const {
        basalt::kernels::SamplerParams sp;
        if (r.sampling != nullptr) sp = *r.sampling;
        else sp.greedy = true;
        sp.logit_bias = draws_.bias();
        return sp;
    }
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    bool reading_win_ = false;   ///< the last batch window was a forced prompt-fold read (not speculative drafts)
    void use_expert_place(int i);
    bool counts_windows_ = false;          // count_prompt_windows
    ExpertsKept kept_ask_;                 // set_experts_kept
    float reply_kept_ = 0;                 // experts a layer the reply began with, 0: no list was asked for
    ExpertList list_;                      // the list of a reply whose number moves
    std::vector<float> asked_;             // experts_step's
    int left_was_ = 0, left_run_ = 0, left_said_ = 0;   // settings_left_out: the last window's, for how many windows, and what was told
    float k_told_ = 0;                     // the experts a token it told last, 0: none
    int64_t looked_ = -1;                  // the position of its last look, -1: none yet in this reply
    std::vector<uint32_t> prompt_hist_;    // what the prompt read last picked, for choose_experts
    int64_t prompt_hist_tokens_ = 0;
    std::vector<uint32_t> turn_hist_;      // the part of it before the last user turn (prompt_turn_begins)
    int64_t turn_hist_tokens_ = 0;
    int chain_ = 0;   ///< the window chain (Engine::chain) its last batch window ran on: every hook after the window reads this one
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    basalt::core::DraftCumAdapt cum_{e_.draft_table()};
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp_[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    basalt::kernels::SamplerParams last_sp_{};
    int64_t drawn_pos_ = -1;
    int32_t drawn_anchor_ = -1;
    uint64_t take_gen_ = 0;
    bool drawn_pending_ = false, drawn_valid_ = false;
    int drawn_n_ = 0;
    int drawn_bank_ = 0;
    void clear_drawn() {
        take_i_ = -1;
        take_gen_ = 0;
        drawn_pending_ = drawn_valid_ = false;
        drawn_pos_ = drawn_anchor_ = -1;
        drawn_n_ = 0;
        drawn_bank_ = 0;
    }
    bool solo_now() const { return e_.solo() || solo_win_; }
    /// Every expert of every layer has a slot on the main card, which plans each window's experts on the device: the
    /// batch rounds can draft their slots in one pass.
    bool experts_all_resident() const;
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    float batch_scale_ = 1.0f;   ///< the factor on the slot's draft threshold in its last batch round
    int64_t prior_rounds_ = 0;   ///< adaptive rankings before this slot started decoding
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
    static constexpr int kTurnTokens = 2000;   ///< the longest prompt read that takes turns with the windows
    bool turns_ = false;     ///< the open read does (prefill_beside)
};

}  // namespace basalt::models::qwen4exp::serve
