// src/program/serve/request_base.hpp - one request's state and the phases every model shares.
#pragma once

#include "prefix_anchor.hpp"
#include "state.hpp"
#include "basalt/model/lora_weights.hpp"
#include "basalt/model/ple_packs.hpp"

namespace basalt::program::serve {

class Request {
public:
    explicit Request(Runtime& runtime) : runtime_(runtime) {}
    virtual ~Request();
    Flow execute();

protected:
    Runtime& runtime_;
    using BSlot = Runtime::BSlot;
    using SlotHeld = Runtime::SlotHeld;
    bool geni{};
    char* endp{};
    long long max_new{};
    float req_temperature{};
    float req_think_temperature{-1.0f};   // think_temp=F: the thinking block's temperature (<0 disables the phase)
    int32_t req_think_close{-1};          // think_close=N: the `</think>` token id (<0 disables the phase)
    int32_t req_think_close_seq[4]{-1, -1, -1, -1};   // think_close_seq=a,b,c: the tag spelled as ordinary tokens
    int32_t req_think_close_seq_n{0};
    float req_top_p{};
    int req_top_k{};
    unsigned long long req_seed{};
    bool req_seed_given{};
    float req_min_p{};
    float req_penalty_repeat{};
    float req_penalty_freq{};
    float req_penalty_present{};
    int req_penalty_last_n{};
    // the horde/koboldcpp truncation filters and the temperature stage's dynamic temperature + smoothing
    // (SamplerParams in basalt/kernels/sampler.hpp has the semantics); request_parse refuses the filters
    // on the wide path (top_k 0 or over 64)
    float req_tfs{};
    float req_typical{};
    float req_top_a{};
    float req_xtc_prob{};
    float req_xtc_thresh{};
    float req_dyna_low{};
    float req_dyna_high{};
    float req_dyna_exp{};
    float req_smooth_factor{};
    float req_smooth_curve{};
    std::string req_bias_text{};   // logit_bias=id:value,...: added to the verifier's logits (see ver.set_logit_bias)
    bool req_bias_present{};
    int64_t req_gprompt{};
    int64_t req_reply{};   ///< reply=N: the first N ids are the prompt, the rest the reply being written (no turn begins there)
    /// The tokens of the reply that come before this run (past reply=N): a seeded draw counts on from them, so a reply
    /// that continues in a new run (a batch slot, the solo path again) draws what it would have drawn without the move.
    int64_t reply_drawn() const { return req_reply > 0 && req_reply < n ? n - req_reply : 0; }
    std::string req_grammar_text{};   // grammar=<compact ASCII JSON, spaces as \u0020>: the request's grammar (--grammar on)
    int req_cvec{};
    bool req_ucen = false;
    uint32_t req_lora = 0;   ///< lora=<hex>: the request's LoRA adapters, one bit per --lora
    basalt::model::LoraWeights req_lora_w;   ///< lweights=<bit>:<w>,...: per-request adapter factors (default 1.0)
    std::vector<basalt::model::PlePackUse> req_packs;   ///< packs=<digest>:<strength>,...: the request's knowledge packs
    std::string req_packs_text;                         ///< the raw key (parsed after the whole line)
    basalt::model::ModelSession::ExpertsKept req_expkeep;   ///< expkeep=<n>[:<least>:<most>]: the reply's experts are chosen from the prompt, n a layer (0: not), then between the bounds as it writes
    int req_q2miss = 0;         ///< q2miss=1|2: missed experts from their Q2_0 copies, in drafted tokens' rows or all, in windows shared with other replies; 0: not
    bool req_q2alone = false;   ///< q2alone=1: ... and in those the reply has for itself (the alias closeness test, benchmarks)
    bool req_pmode = false;     ///< pmode=1: performance mode for short prompts, missed experts from their Q2_0 copies
    int req_adaptk = 0;         ///< adaptk=<ceiling + 32 x rule>: adaptive K (kernels/route_trim.hpp), 0: not
    uint64_t req_experts = 0;   ///< experts=<digest>: the request's expert set (EXPSET ADD), 0: all experts
    std::vector<int32_t> req_given;   ///< given=<id>,<id>,...: with --exp given=1, a benchmark's reply: these tokens stand for the picks
    bool req_expreads = true;   ///< expreads=0: with a set, the prompt is read with all experts and only the reply is held to it
    std::string req_lweights_text;           ///< the raw key (parsed after the whole line)
    int req_rope = 0;        ///< rope_profile=0|1|2: the RoPE context profile (part of the conversation identity)
    int req_runs = 0;        ///< runs=N: fewer repeated runs than the model was made with (ModelSession::runs_made), 0: all
    float req_run_scale = 0; ///< rscale=F, with --exp given=1: a test's factor on the runs kept, 0: the engine's
    int req_loop = 0;        ///< loop=N: Looped-Qwen4, the rows run the core layers N times (1: --loop-depth times; request_restore.cpp puts the number here); its own conversation profile
    uint64_t req_adapter{};        ///< the adapter it runs with (ModelSession::adapter_id)
    bool req_decode_only{};        ///< adapter applies only during decode (prompts run neutrally on base)
    bool decode_adapter_on{};      ///< true while req_adapter is active on the session for decode
    std::optional<ConvCheckpoint> neutral_snap{};   ///< neutral prompt snapshot at n - 1 for decode-only restore
    float req_relax{};
    int req_ppl{};
    int req_ppl_t{};
    int req_ppl_score{};   ///< ppl_score=0: force the same windows without scoring or writing rows (a timing mode)
    int req_ppl_force{};   ///< ppl_force=1: draft and size windows as decode does, judged against the chunk's tokens
    long long req_score{};
    int req_score_top{};
    int req_clip{};
    int req_logprobs{};   // logprobs=K: a P line ahead of every sent pick, with the K likeliest tokens (-1: off)
    std::vector<int32_t> req_lpids{};   // lpids=: the P line's alternatives are these tokens, in this order (req_logprobs is then 0)
    int req_wread{};   // wread=0: the prompt's tail is never read as decode windows, it all goes through the prompt path (1: as before)
    int req_turn{};   // turn=0: no turn checkpoint and no near-tail stops for this request (1: as before)
    int req_aside{};  // aside=1: the limit for comparisons holds for it while another request runs (row_budget.hpp)
    int req_keep{};   // keep=0: no tier takes the conversation; it stays in its slot while that is free (BSlot::keep)
    uint64_t req_pin{};   // pin=<16 hex digits>: the conversation goes to the disk tier under this name whatever its length (0: none)
    bool req_ride{};      // ride=1: another request waits too - this one restores its start and leaves its rows to that one's read (BSlot::ride_to)
    int64_t req_mark{};   // mark=<token index>: the prompt read stops here with a checkpoint the slot keeps (-1: none)
    std::vector<float> req_bias{};
    std::string emb_path{};
    std::vector<int64_t> ids{};
    std::string pe{};
    bool ids_ok{};
    bool from_text{};
    uint64_t held_handle{};   ///< the held prompt the ids start with (`#<handle>`; 0: none)
    int64_t n{};
    std::unique_ptr<basalt::program::grammar::Guard> gguard{};
    basalt::program::ScriptGuard script_guard{};
    bool grammar_dead{};   // the grammar allowed no token: the reply ends as an error
    int64_t grammar_resamples{};
    basalt::program::PplGate::Session* ppl{};
    std::unique_ptr<basalt::program::PplGate::Session> ppl_own{};
    bool bad{};
    std::vector<int32_t> ids32{};
    Clock::time_point r0{};
    uint32_t want_cvec{};
    uint32_t want_wtag{};   ///< identity tag of the request's adapter weights (0: all 1.0)
    uint64_t want_adapter{};
    int slot_b{};
    bool in_slot{};
    bool slot_swapped{};
    bool slot_bound{};
    bool solo_req{};
    bool batch_first{};   // the batch windows give this request its first token (it reads in its slot, or slot 0 defers its prompt's tail)
    using SoloBook = Runtime::SoloBook;
    SoloBook solo_book{};
    bool solo_moved{};
    bool own_partial{};
    bool own_partial_from0{};
    int64_t own_partial_chunk{};
    int64_t resume{};
    bool from_live{};
    int slot_source{};
    int64_t slot_tokens{};
    bool resumed_partial{};
    bool resumed_from0{};
    int64_t resumed_chunk{};
    const ConvCheckpoint* slot_ck{};
    const std::vector<ConvCheckpoint>* slot_chain{};   ///< the chain slot_ck (or the slot's root) comes from
    int own_slot{};
    basalt::core::ConversationCache::Match parked{};
    std::optional<basalt::core::SavedConversation> incoming{};
    bool incoming_lent{};   ///< the incoming RAM image remains available to other requests
    void return_incoming();
    /// The incoming image's K/V while a disk read has left it in its files (see disk_kv_in_files).
    std::unique_ptr<basalt::core::ConversationKvRead> incoming_kv{};
    /// The incoming image goes, with what holds its K/V.
    void drop_incoming() {
        incoming.reset();
        incoming_kv.reset();
    }
    int64_t in_tokens{};
    bool in_live{};
    basalt::core::ConversationStore::Match on_disk{};
    bool from_disk{};
    bool room_admitted_{true};
    int64_t admit_reused_{-1};   ///< prefix tokens already known reused when admit_room() runs (-1: query held_tokens)
    Clock::time_point restore_t0{};
    int64_t read_from{};

    // per-request sampling (greedy when temperature is absent)
    basalt::kernels::SamplerParams req_sp{};
    bool cancelled{};
    std::vector<int32_t> window{};
    std::vector<int32_t> outv{};
    bool first_window{};
    int hist_n{};
    int64_t p{};
    int32_t x{};
    // what the session holds once this request is done: the prompt read so far, then every committed token
    std::vector<int32_t> consumed{};
    const char* finish{};
    std::string kv_stop{};   // the next window could not be backed: the request ends on this error
    int64_t produced_n{};
    int64_t draft_offered{};
    int64_t draft_accepted{};
    int64_t windows{};   ///< the decode windows this run took, for DONE (the server's tokens per window)
    /// --decode-timing: this pass's time to its first token, by phase; it goes to the batch slot that writes that token.
    std::optional<FirstTokenTiming> first_token_timing{};
    /// The time since the last mark goes to `phase`, until the first token is out.
    void mark_first_phase(FirstTokenTiming::Phase phase) {
        if (first_token_timing && !first_token_timing->emitted) first_token_timing->mark(phase, Clock::now());
    }
    double decode_ms{};
    Clock::time_point d0{};
    int64_t fresh{};
    int64_t read_n{};
    bool ram_out{};
    // "12288 of 98179" when cancelled mid-read, the rate from what was read
    char read_txt[64]{};
    /// DONE's tier fields.
    struct DoneCounts { int64_t hits = 0, lookups = 0, ram_blobs = 0, file_blobs = 0; double file_mb = 0; int64_t offloaded = 0; };
    int64_t yielded_at{};
    bool yielded_to_riders{};   ///< it gave way before its first row for prompts that wait for company
    int yielded_slot{};
    int64_t turn_at{};
    /// The turn checkpoint at `turn_at` becomes the chain's anchor (ConversationCheckpoint::anchor): this request did
    /// not continue the conversation it found token for token (it resumed from a checkpoint, or read from the start).
    bool turn_anchor{};
    int64_t root_at{};
    int64_t document_at{-1};
    int64_t media_at{};
    int64_t ask_at{-1};    ///< with expkeep=: where the last user turn begins, -1 for not known
    int64_t mark_at{-1};   ///< mark=: the client's shared-prefix stop (req_mark when it is a stop of this read), -1 for none
    /// near-tail stops of a long read (tail_stops), -1 for none
    int64_t tail_at[2]{-1, -1};
    int64_t media_prefix_at{};
    std::vector<int64_t> shared_at;
    /// Whether the read stops at `to` to save a conversation checkpoint: the root, either edge of the last picture, a
    /// near-tail stop, the client's mark, the turn, a repeated document's end, a stride.
    bool part_checkpoint(int64_t to) const {
        return to == turn_at || to == root_at || to == document_at || to == media_at || to == media_prefix_at ||
               to == tail_at[0] || to == tail_at[1] || to == mark_at || stride_checkpoint(to) ||
               std::binary_search(shared_at.begin(), shared_at.end(), to);
    }
    /// The read's stops inside its long text parts (stride_stops), ascending.
    std::vector<int64_t> stride_at{};
    /// The part being read, between two stops that are no strides.
    int64_t part_from{};
    int64_t part_end{};
    bool stride_checkpoint(int64_t to) const { return std::binary_search(stride_at.begin(), stride_at.end(), to); }
    int64_t at{};
    int64_t fold_p0{};
    /// A batch admission's short prompt part that its slot reads in the batch windows (BSlot::pend): its first position,
    /// or -1 (read here)
    int64_t defer_read{-1};
    /// A text part this short before the prompt's last token is read as decode windows (both the solo request and a batch
    /// slot, so their replies are the same): many slots' prompts then share one pass over the weights.
    static constexpr int64_t kWindowReadMax = 128;
    double prompt_ms{};
    Clock::time_point read_t0{};   ///< the RESUME that starts the read: the net read's clock starts here
    /// The net prompt read: from that RESUME to the read's end, without the restore's time.
    double read_ms{};
    bool starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs);
    /// How a held conversation and its pictures meet this prompt; `shared`: the ids the two share from the start.
    HeldMeet meets(const std::vector<int32_t>& held, const std::vector<ImgKey>& held_imgs, int64_t& shared) const;
    /// The prompt, with the ids a held conversation wrote standing for the tokens that spell the same bytes.
    void respell_prompt();
    /// respell_prompt() has moved the pictures (`req_imgs`): a request's own list of them follows.
    virtual void place_media() {}
    Flow restore();
    Flow parse();
    Flow prepare_prompt();
    virtual Flow prepare_image() = 0;
    /// Once the prompt is known and fits the context: the room its slot's KV takes (Flow::next: the request does not run now).
    virtual Flow admit_room() { return Flow::proceed; }
    /// `ppl=K`: opens chunk K of the gate's base, with at most `most_rows` scored per window; `score=N`: the request's
    /// ids as the stream, its prompt cut to ids[0..N].
    Flow begin_quality_gate(const std::string& base, const std::string& out, int most_rows);
    Flow read_prompt();
    virtual Flow decode() = 0;
    bool leave_in_slot();
    Flow complete();
    template <class B> Flow decode_loop(B& b);
    virtual bool parse_begin() { return true; }
    virtual float default_relax() const { return 0.0f; }
    // ---- the end of a request
    virtual Flow complete_begin() { return Flow::proceed; }
    virtual DoneCounts done_counts() { return {}; }
    virtual bool tiers_settle() { return true; }
    virtual bool admit_draft() { return true; }
    virtual void slot_state_back(int) {}
    virtual bool slot_draft_keep(int) { return true; }
    virtual void slot_set_sampling(int) {}
    virtual void slot_init(BSlot&) {}
    virtual bool slot_leave() { return true; }
    virtual void report_request(const DoneCounts&) {}
    /// The decode's expert cache line; the server's Experts panel shows the same counts from DONE.
    void report_expert_counts(const DoneCounts& dc) const;
    // ---- reading the prompt, per part.  read_to: Flow::quit when a stop ended the read.
    virtual bool prompt_begin() { return true; }
    virtual Flow set_sampling() = 0;
    virtual void limit_parts() {}
    virtual void prompt_parts_begin() {}
    virtual void prompt_sfx_begin() {}
    virtual void prompt_sfx_end() {}
    virtual Flow read_to(int64_t to) = 0;
    /// Whether the checkpoint at `to` is saved while the read goes on past it, so no part ends there.
    virtual bool stop_inside(int64_t) { return false; }
    virtual void turn_begins() {}   ///< the read has reached ask_at
    /// ride=1: leaves the slot as a read that gave way before its first row, for the next read to take along; false: it reads now.
    virtual bool ride() { return false; }
    virtual bool riders_first() { return false; }   ///< a read too long for company let the prompts that wait for it go first
    virtual Flow prompt_end() { return Flow::proceed; }
    /// A template whose turn token opens the user's turn: the turn's checkpoint sits before the prompt's last token.
    virtual bool turn_checkpoint_at_last_token() const { return false; }
    /// The spacing of the checkpoints inside a long prompt part (ModelSession::prompt_checkpoint_rows); 0: none.
    virtual int64_t prompt_checkpoint_rows() const { return 0; }
    // ---- restoring a conversation: what it does to the model's sessions.  Per request.
    /// `cvec=0|1`: whether this request runs the control vector the engine loaded (on when the key is absent); the profile mask
    /// of a request's conversation (bit 0 the ucen projection, the K/V-changing adapters, loop, rope profile).
    virtual uint32_t cvec_wanted() const { return 1; }
    /// The conversation/prefix identity tag of the request's adapter weights (kernels/lora_weights.hpp): 0 for all 1.0.
    virtual uint32_t wtag_wanted() const { return 0; }
    /// Performance mode for short prompts: this read is one. By what the whole request reads, so no part of a long prompt is, nor what a read that
    /// gave way still has to do.
    int q2_rows() const { return req_q2miss != 0 && req_q2alone ? req_q2miss | basalt::model::ModelSession::kQ2Alone : req_q2miss; }   // for set_q2_misses
    bool prompt_copies() { return req_pmode && !resumed_partial && n - 1 - read_from < runtime_.slot_session(0).prompt_copies_rows(); }
    /// The context this request may reach: `context` (the slot's or the run's) capped by its RoPE profile's cells.
    virtual int64_t limit_context(int64_t context) const { return context; }
    /// Switch the loaded vector to `want_cvec` before the prompt is read.
    virtual void set_cvec() {}
    /// The adapter this request's prompt and caches key to, 0 when it runs on base or is decode-only.
    virtual uint64_t adapter_wanted() const { return req_decode_only ? 0 : req_adapter; }
    /// Tell the session which adapter to run with.
    virtual void set_adapter(uint64_t id) { (void) id; }
    /// Snapshot the neutral running state at `to` before enabling a decode-only adapter.
    virtual bool capture_neutral_snap(int64_t to, ConvCheckpoint& out) { (void) to; (void) out; return false; }
    /// Restores `neutral_snap` (or falls back to an earlier neutral checkpoint / clears live) and resets adapter to 0.
    void restore_decode_only_neutral();
    virtual void select_view() {}
    virtual bool slot_draft_in(int) { return true; }
    virtual void drop_stale_reuse() {}
    virtual bool release_room() = 0;
    virtual bool checkpoint_mount(const ConvCheckpoint& c) = 0;
    virtual bool restore_begin() { return true; }
    /// A looped request (`loop=1`) checked against the engine's loop and its seats before anything moves: an error (ERR, the engine
    /// serves on) or a wait (BWAIT, every seat is held by a running slot) answers here, Flow::next; else proceed.
    virtual Flow loop_admit() { return Flow::proceed; }
    /// The slot's profile reaches its session once the outgoing conversation is parked: the loop seat binds (or goes back),
    /// the seat a cached slot held is taken from it.  False: `runtime_.err`.
    virtual bool profile_bind() { return true; }
    virtual void slot_draft_out() {}
    virtual Flow slot_bind() { return Flow::proceed; }
    virtual void validate_incoming() {}
    virtual Flow make_room() { return Flow::proceed; }
    virtual Flow restore_image() { return Flow::proceed; }
    /// Whether a conversation on disk is read with its K/V left in its files, for restore_image to copy into the
    /// session from there (incoming_kv); asked with whether RAM admits its whole image.
    virtual bool disk_kv_in_files(bool) const { return false; }
    virtual void adopt_checkpoints() {}
    virtual void retain_image() {}
    virtual bool session_reset() { return true; }
    virtual void draft_begin() {}
    virtual void prompt_parts_reset() {}
    int req_loop_mode = 0, req_loop_phase = 0, req_loop_close = -1, req_loop_tool = -1;
    QualityRows quality;       ///< qmode=N, qcall=<open>,<close>: the reply's quality mode and where it does not apply
    ThinkHold req_think_hold;  ///< think_hold=N,<close>,<tool>,<state>: the pass ends at a paragraph's end in the thinking
    int req_think_wide = -1;   ///< max thinking: the thinking close token; the reply thinks with the wide expert count until it
};

}  // namespace basalt::program::serve
