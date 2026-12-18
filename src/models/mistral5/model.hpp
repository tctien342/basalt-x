// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), the token embedding in
// mapped host memory, the routed experts (MXFP4 as released) where core::ExpertTier places them.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/kv_budget.hpp"
#include "models/mistral5/kvtier.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int64_t kDefaultContext = 32768;
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;
/// The most slots (sessions) a start runs.
constexpr int kMaxSlots = 4;
/// Rows of the logits a session keeps: its window's (an anchor and its drafts) with several slots, a whole decode window with one.
constexpr int logit_rows_for(int slots) { return slots > 1 ? kMaxDrafts + 1 : kRows; }

/// An MXFP8 matrix (type 46) [rows][K] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class TierExperts;
class PromptPath;
class Session;
struct Work;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head() const { return head_; }
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }

    // ---- what the slots share (one session runs at a time: the engine's windows, reads and drafts take turns)
    int slots() const { return slots_; }
    int logit_rows() const { return logit_rows_for(slots_); }
    /// The window scratch every session's windows run on, laid by the first session (window_init).
    Work& window_work() const { return *win_; }
    bool window_init(std::string& err);
    /// The batch window's shared state: the graphs of the compositions run so far, and the head's logits of every row of the
    /// window (kRows rows of the vocabulary: each segment's rows are copied into its session's logits).
    model::BatchShared& batch_shared() const { return bshared_; }
    float* batch_logits() const { return bt_logits_; }
    /// The prompt path: one for all sessions (it keeps nothing between reads: its buffers are the tier's while a read goes on).
    PromptPath* prompt() const { return path_.get(); }
    /// The KV budget of the slots (--kv-pool-mib): `kv_pooled()` when a floor of pages is held for it, else caches that lend
    /// the expert copies as they grow.
    bool kv_pooled() const { return pooled_; }
    /// MISTRAL5_KV_FLOOR=1 (the pool of before, for an A/B): the budget's bytes are held as a floor of pages from the start. Without it (the default)
    /// the budget only CAPS what the slots back together: a slot's cache grows as its positions are reached, from the card's free memory or
    /// by lending the expert copies, and gives the room back as it trims (what a prompt read or the experts can use meanwhile).
    bool kv_floor() const { return floor_; }
    /// --kv-host-cells: the host KV tier (null: off). With it the budget counts POSITIONS (the pool's cells), not bytes, and no floor of
    /// pages is held: the tier's card state grows elastically, lending the expert copies (kvtier.hpp).
    KvTier* kv_tier() const { return kvt_.get(); }
    /// `tokens` rows went through a window: every few thousand, the engine log says how the hit caches did (hits, rows fetched from the
    /// pool: the PCIe bytes a token costs). No-op without the tier.
    void tier_note(int tokens) const;
    KvBudget& kv_budget() const { return kv_budget_; }
    core::KvReservoir& kv_reservoir() const { return kv_res_; }
    uint64_t kv_per_position() const { return kv_per_pos_; }
    /// MISTRAL5_SLOT_LEND=1: an idle slot's cells go to RAM (kv_lend).
    bool lend_on() const { return lend_; }
    /// MISTRAL5_BATCH=0 runs the slots' windows in turn again (the batch window off): for the A/B of the batch window's speed.
    bool batch_on() const { return batch_on_; }
    /// The session whose drafter chain may still be running (it starts after a window, its result is read later).
    Session* drafting() const { return drafting_; }
    void set_drafting(Session* s) const { drafting_ = s; }

private:
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);
    bool open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1;
    std::unique_ptr<Work> win_;
    std::vector<void*> win_bufs_;
    float* bt_logits_ = nullptr;
    mutable model::BatchShared bshared_;
    std::unique_ptr<PromptPath> path_;
    bool pooled_ = false, floor_ = false, lend_ = false, batch_on_ = true;
    uint64_t kv_per_pos_ = 0;
    mutable KvBudget kv_budget_;
    std::unique_ptr<KvTier> kvt_;
    mutable int64_t tier_tokens_ = 0;
    mutable TierStats tier_last_{};
    mutable core::KvReservoir kv_res_;
    mutable Session* drafting_ = nullptr;
};

/// Slot `id` of `model`'s sessions; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, int id, std::string& err);
/// The device bytes `slots` sessions take for `context` positions beside the weights: what they share once (the window
/// scratch, the graphs, the notes embedding's scratch for texts of `embed_cap` tokens when above 0) and what each one has
/// (its states, records, logits, drafter and, unless `pooled`, its caches' first positions: with a KV pool they come from the
/// pool's floor instead, which the model holds apart). `tiered` (the host KV tier): the sparse-attention layers' caches are the
/// tier's (its own bytes), only the MTP block's are the session's, and they too start from nothing.
uint64_t session_bytes(const Geometry& g, int64_t context, KvFmt kv, bool mtp, int64_t embed_cap = 0, int slots = 1,
                       bool pooled = false, bool tiered = false);

}  // namespace basalt::models::mistral5
