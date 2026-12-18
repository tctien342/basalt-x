// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/batch_segs.hpp"
#include "models/mistral5/kv_budget.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/state_layout.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
    void* region = nullptr;                                     // proj, conv, go, gn, att and ffh, end to end
    size_t region_bytes = 0;
};

/// The rows of w.sel (`sel`, `sel_rows` = w.pass rows of `top_k`) a sparse-attention pass writes its selection into: every pass of a
/// segment reuses the segment's rows [sel_off, sel_off + min(rows, pass)) - a prompt chunk runs ceil(rows / pass) passes, and an offset
/// by each pass's first row wrote past w.sel (C1, Xid 31). nullptr when the segment's rows do not fit w.sel. Pure (state_test).
inline int32_t* pass_sel(int32_t* sel, int sel_rows, int top_k, int sel_off, int rows, int pass) {
    const int n = rows < pass ? rows : pass;
    if (sel_off < 0 || n < 0 || sel_off + n > sel_rows) return nullptr;
    return sel + (size_t) sel_off * top_k;
}

/// Elastic KV (default; MISTRAL5_ELASTIC_KV=0 turns it off): the attention caches reserve the whole context's addresses
/// and back the positions a conversation reaches, in powers of two from kKvBase (an attention row reads every key below
/// keys_of(), a power of two), lending the tier's copies as they grow; a new conversation gives them back.
constexpr int64_t kKvBase = 32768;
/// With a KV pool (--kv-pool-mib) a session backs from nothing in powers of two from this many positions (a conversation of
/// a few hundred tokens takes a few MiB of the budget, not the 200 of kKvBase).
constexpr int64_t kPoolBase = 4096;
bool elastic_kv(int64_t context);
/// The positions the caches back at start: the whole context, or kKvBase when elastic.
int64_t kv_start_positions(int64_t context);
/// MISTRAL5_DIAG_KV_FILL=T (read once; default off, -1): the token whose run at the start of a prompt piece is filled with synthetic
/// rows instead of read (Session::diag_fill), a decode measurement at long context without its prompt.
int diag_fill_token();

/// The forward's scratch of `R` rows for `context` positions: taken into `bufs`, or (bufs null) only counted into `bytes`.
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct;
    int pending = 0;
    // draft_batch (MISTRAL5_DRAFT_BATCH): the leader's one chain over its peers' rows, taken at its first use
    int32_t* bio = nullptr;     // positions [kMaxDrafts][kMaxSlots], then tokens [kMaxDrafts + 1][kMaxSlots]
    float *blp = nullptr, *blp_scr = nullptr;   // [kMaxDrafts][kMaxSlots][kLogprobStride], the logprobs' scratch of kMaxSlots rows
    int32_t* bio_h = nullptr;   // pinned, as bio
    std::map<uint64_t, core::CapturedGraph> bgraphs;   // by (draft count, peers, their slots)
    std::set<uint64_t> bdirect;
    // drawn drafts (MISTRAL5_DRAWN): the chain draws at the request's temperature (mtp_draw) and keeps its proposal, by which the
    // next window keeps or replaces each draft (speculative sampling); taken at the first use
    MtpDraw *dp = nullptr, *dp_h = nullptr;     // [1] the chain's draw, device and pinned
    int32_t* q_ids = nullptr;                   // [kMaxDrafts][kMtpQ]
    float* q_p = nullptr;                       // [kMaxDrafts][kMtpQ]
    bool drawing = false;                       // the chain in flight draws
    bool drawn = false;                         // draft_end read drawn drafts: the next window may verify them by q (once)
    int64_t drawn_pos = -1;
    int32_t drawn_anchor = -1;
    int drawn_n = 0;
    int32_t drawn_ids[kMaxDrafts] = {};
    MtpDraw *bdp = nullptr, *bdp_h = nullptr;   // draft_batch's: a draw a row [kMaxSlots]
    int32_t* bq_ids = nullptr;                  // [kMaxDrafts][kMaxSlots][kMtpQ]
    float* bq_p = nullptr;
};

class Session;

/// One segment of the batch window being launched: its session, its rows (row0 ..), the rows that take the head and its keys' bound.
struct BatchSeg {
    Session* s = nullptr;
    int row0 = 0, rows = 0, head = 0;
    int64_t keys = 0;
};

class Session final : public model::BatchSession {
public:
    /// Slot `id` of the model's sessions; its window scratch is the model's (windows of the sessions run one at a time).
    Session(Mistral5Model& m, int id) : m_(m), g_(m.geo()), id_(id), w_(m.window_work()), logit_rows_(m.logit_rows()) {}
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return logit_rows_; }
    // the slots take turns (each window is its own decode_window, ModelSession::decode_batch's default), a read goes in parts
    // with the other slots' windows between them (qwen4exp's recipe: two chunks a part, windows for 15% of a part's time)
    int batch_rows() const override { return kRows; }
    bool slot_logit_bias() const override { return true; }   // each slot is its own Session: its draws_ keep the request's bias (set_logit_bias, active slot at admission)
    int prefill_window_rows() const override { return 2 * PromptPath::kMaxChunk; }
    int prefill_alone_rows() const override { return 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int prefill_decode_share_pct() const override { return 15; }
    bool copy_drafts() const override { return true; }
    /// {experts a layer has, experts a token picks} (adapter.hpp's order: DraftCost's uniq(rows) reads them so).
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    /// MISTRAL5_MEASURED=1: the engine plans the batch rounds by measured windows, DraftCost pricing each draft row by its
    /// distinct experts (a verify row costs nearly a token's experts here); default off (main's rounds: every slot drafts).
    bool measured_rounds() const override;

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// MISTRAL5_DRAFT_BATCH=1: the peers' chains as ONE chain of a row a peer (=2: and each checked bitwise against its own chain).
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    /// MISTRAL5_SETTLE_BATCH=1: the kept rows of the group's windows settled at once, as one pass on this session's stream.
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;

    // session_state.cpp: the conversation as the engine keeps it (checkpoints, parked cells) and the notes embedding
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool embed_info(EmbedInfo& info) const override;
    model::Result embed(const std::vector<std::vector<int32_t>>& texts, int layer, bool mean, const std::function<bool()>& stop,
                        std::vector<float>& out) override;

    // session.cpp: the KV pool (one budget over the model's slots, model.hpp)
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    bool kv_lendable() const override;
    bool kv_lend(int64_t positions) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    bool prefill_marks() const override;   // MISTRAL5_READ_MARK=1
    model::Result prepare() override;       // MISTRAL5_PROMPT_WARM=1: slot 0 reads a prompt once at load
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;

private:
    friend class PromptPath;
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool work_init(Work& w, int R, std::string& err);
    bool settle(int64_t pos, std::string& err);
    int64_t keys_of(int64_t last) const;
    /// Elastic KV: the caches back at least `positions` positions (keys_of of the last one included), the tier lending
    /// its copies when the card is short. Call between windows (no prompt path open).
    bool ensure_positions(int64_t positions, std::string& err);
    /// ensure_positions without the lent conversation's return (the return itself backs its cells through this).
    bool grow_positions(int64_t positions, std::string& err);
    /// The positions a session backs first (kPoolBase with a pool, else kKvBase).
    int64_t kv_base() const { return m_.kv_pooled() || m_.kv_tier() ? kPoolBase : kKvBase; }
    /// What a grow or a shrink of the host KV tier's card state does with the expert tier (empty without one).
    Lender tier_lender();
    /// The sparse-attention layer `state`'s index in the host KV tier when its cache is the tier's (-1: a plain cache: no tier, or the
    /// notes embedding's private pass).
    int tier_layer(int state) const {
        const KvTier* kt = m_.kv_tier();
        return kt && caches_[(size_t) state].kv == kt->cache_rows(id_, state) ? state : -1;
    }
    /// The bytes of cells every cache backs now.
    uint64_t backed_bytes() const;
    /// A lent conversation's cells back from the shelf (kv_lend); false with `err` leaves it lent.
    bool unlend(std::string& err);
    /// `kv`'s cells (positions of each layer) written into the backed caches.
    bool upload_cells(const std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err);
    /// MISTRAL5_DIAG_KV_FILL: positions [pos0, pos0 + n) (backed) written with synthetic rows (every cache's rows and indexer keys,
    /// pseudo-random by layer and position, no NaN), the DeltaProduct states as they stand (zero from a conversation's start), the
    /// hit caches filled from the pool as a restore does: the conversation stands at pos0 + n, marked synthetic (synth_).
    bool diag_fill(int64_t pos0, int n, std::string& err);
    /// Waits for another session's drafter chain still running on the shared doorbell and tier (their results stay in its
    /// ds_): the sessions' windows, reads and drafts take turns.
    void quiesce();
    /// Elastic KV: the cells past what `positions` needs given back, the tier taking the room again.
    void trim_positions(int64_t positions);
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err);
    bool check(std::string& err);
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize = true);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    /// The blocks and the head over `rows` rows; with `segs` (a batch window) the launches of the sessions' own state run a
    /// segment each and the head's rows go to the model's batch logits, every other launch is once over all rows.
    void body(Work& w, int rows, int head, int64_t keys, bool window, const BatchSeg* segs = nullptr, int nsegs = 0);
    void gdp(Work& w, const BlockWeights& b, int rows, bool window, const BatchSeg* segs = nullptr, int nsegs = 0);
    /// This session's window rows [row0, row0 + rows) of a DeltaProduct layer: from its kept state, its records and its window's
    /// end state, on `st` (a batch window's leader's stream).
    void gdp_record(Work& w, const BlockWeights& b, int row0, int rows, cudaStream_t st);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, int tier_layer, const float* x, int rows, const int32_t* pos,
              int64_t keys, float* out);
    /// The products of the rows' attention inputs `x`, once over all rows (the keys', values', indexer's).
    void sdsa_project(Work& w, const SdsaWeights& s, const float* x, int rows, bool keys_only);
    /// The ONE launch group of a layer's attention for a session's rows [row0, row0 + rows) (positions `pos` + row0): the rows'
    /// keys into this session's cache `c`, the indexer's scores, top_k and the attend over `keys`. A host KV tier hooks between
    /// the top_k and the attend (selected rows, hits and misses, a gather); nothing else of a layer's attention is per session.
    /// `tier_layer` >= 0: the cache is the host KV tier's (its layer): the rows go to the staging, are committed to the pool and the hit
    /// cache, and the attend runs over the hit cache through kvt_select's index list.
    /// `sel_off` rows of w.sel (and of the tier's index list) come before this segment's; `defer` (a tier, rows within one select): stop after top_k,
    /// fill *defer for kvt_select_batch and return true, the attend following in sdsa_seg_attend (`defer_i`: the segment's ordinal, its select scratch).
    bool sdsa_seg(Work& w, const SdsaWeights& s, const SdsaCache& c, int tier_layer, int row0, int rows, const int32_t* pos, int64_t keys,
                  bool keys_only, cudaStream_t st, int sel_off, KvtSelSeg* defer, int defer_i);
    void sdsa_seg_attend(Work& w, const SdsaWeights& s, int tier_layer, int row0, int rows, const int32_t* pos, int64_t keys, const KvtSelSeg& d,
                         cudaStream_t st);
    /// A prompt chunk's pass over the host KV tier: the union of the selections gathered once (kvt_union), the attend over it.
    void tier_attend_union(Work& w, const SdsaWeights& s, int tier_layer, int g0, int n, const int32_t* pos, int32_t* sel, int64_t keys,
                           cudaStream_t st);
    /// A batch window's layer of attention over the segments (the tier's selects in one launch).
    void sdsa_batch(Work& w, const BlockWeights& b, const BatchSeg* segs, int nsegs, const int32_t* pos);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out);
    void decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring);
    int chunk_from() const;
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    bool chunk(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, std::string& err);
    bool snap_alloc(std::string& err);
    bool snap_live(std::string& err);   // the live state (settled at mark_) as the mark's
    bool prompt_end(std::string& err);
    void shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st = nullptr);
    void stage_rows(Work& w, const int32_t* tokens, const int32_t* positions, int rows);
    // session_batch.cpp: the BatchSession hooks (model::batch_driver.hpp)
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_ready() const override { return m_.batch_on(); }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
    /// Sessions ss[0..n)'s last windows settled to pos[i] as settle() does, on this session's stream with no sync between them:
    /// each one's DeltaProduct states and convolutions, and the MTP block's history of all of them as one pass of rows. ok[i] false:
    /// pos[i] is not reachable (that session untouched, `err` says why); false: a launch failed.
    bool settle_batch(Session* const* ss, const int64_t* pos, int n, bool* ok, std::string& err);
    // session_state.cpp
    bool embed_init(std::string& err);
    bool embed_text(const std::vector<int32_t>& text, bool mean, const std::function<bool()>& stop, float* out, std::string& err);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    void draft_chain(int n);
    /// The chains of ss[0..nb) as one chain of `n` steps, a row a session, on the model's window scratch and this session's stream.
    void draft_chain_batch(Session* const* ss, int nb, int n);
    /// MISTRAL5_DRAWN: whether this session's next chain draws (its last window sampled and lets drafts be drawn), with its buffers.
    bool draws_drafts();

    Mistral5Model& m_;
    const Geometry& g_;
    const int id_;                            // the slot: 0 is the solo session (EMB runs there)
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work& w_;                                 // a window's: the model's, one for all slots (windows take turns)
    const int logit_rows_;                    // rows of logits_ (the slot's window)
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    float* logits_ = nullptr;                // [logit_rows_][V]
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it; h_last_ is the row before it
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    bool synth_ = false;   // MISTRAL5_DIAG_KV_FILL: rows of the conversation are synthetic: no checkpoint, no parked cells (Refused)
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    PromptPath* prompt_ = nullptr;
    std::vector<std::unique_ptr<core::ElasticArray>> kv_ea_;   // elastic KV: every cache's rows and indexer rows
    std::vector<size_t> kv_row_;                                // their bytes a position
    int64_t backed_ = 0;                                        // positions every cache backs
    int64_t lent_ = 0;                                          // kv_lend: positions of the conversation whose cells wait in shelf_
    std::vector<core::ConversationKv> shelf_;
    bool elastic_ = false;
    // EMB (--embed-batch): the pass's own DeltaProduct states and attention caches (gs_, gconv_ and caches_ stand in for the
    // conversation's while it runs); body() stops after cut_blocks_ blocks (-1: all); no_mtp_: chunk() leaves the MTP block's rows
    float *emb_gs_ = nullptr, *emb_gconv_ = nullptr;
    std::vector<SdsaCache> emb_caches_;
    std::string emb_tag_;
    int cut_blocks_ = -1;
    bool no_mtp_ = false;
    // a read's mark (PrefillRequest::mark): the running state at mark_ kept beside the live one (snap_*: gs_, gconv_ and
    // h_last_'s shapes) for running_state(snap_pos_) after the read went on; mark_row_: the mark's row in the chunk being read
    // (gdp() splits its scan there; 0: none)
    int64_t mark_ = -1, snap_pos_ = -1, snap_mtp_next_ = 0;
    int mark_row_ = 0;
    float *snap_gs_ = nullptr, *snap_conv_ = nullptr, *snap_h_ = nullptr;
    std::vector<BatchSeg> bsegs_;             // the batch window in flight, on its leader
};

}  // namespace basalt::models::mistral5
