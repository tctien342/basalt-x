// src/models/qwen4exp/serve/qfn_decision.hpp - the slotless decision pass's state (qfn_decision.cpp): the stored roots and, from S3b, the
// pockets and scratch a pass runs on.  See decision_root.hpp for the layout arithmetic.
#pragma once

#include "decision_root.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The state of a decision prompt's shared prefix, kept in host memory: the running state `slot_running_state` lists (its head, then each
/// stage's regions: GDN rows, PLE history, per QSA layer the indexer's tail, dead key and block positions) and the K/V cells of every
/// stage's QSA layers (`slot_save_cells`' order, the draft layer's last when the engine keeps one).
struct DecisionRoot {
    std::vector<int32_t> ids;                          ///< the prefix's tokens
    basalt::core::CheckpointBytes blob;                ///< the running state, `layout.total` bytes
    std::vector<basalt::core::ConversationKv> kv;      ///< per stage's QSA layers, stage by stage
    std::vector<RootStageSizes> sizes;                 ///< per stage
    RootLayout layout;
    bool ucen = false;                                 ///< read with the ucen projection and
    uint32_t lora = 0;                                 ///< this LoRA mask (the slot's settings at capture): a pass takes one setting
    basalt::model::LoraWeights lora_w;                 ///< ... and its per-adapter weights
    int runs = 0;                                      ///< read with this many of the repeated runs (SessionState::runs, 0: all): never read on with another count
    bool cards = false;                                ///< read in performance mode: only decisions of that mode resume from it
    bool pinned = false;                               ///< `blob` is page-locked: the passes read its GDN rows from the device
    mutable uint32_t uses = 0;                         ///< the prompts read on from it lately (root_victim)
    mutable uint64_t stamp = 0;                        ///< when it was captured or last found for a prompt (the engine's decision clock)
    /// Read with these settings: what a prompt must ask for to be read on from it, and every prompt of one pass alike.
    bool read_with(bool u, uint32_t l, const std::remove_cvref_t<decltype(lora_w.w)>& w, int r) const { return ucen == u && lora == l && lora_w.w == w && runs == r; }
    DecisionRoot() = default;
    DecisionRoot(const DecisionRoot&) = delete;
    DecisionRoot& operator=(const DecisionRoot&) = delete;
    ~DecisionRoot();
};

/// The device memory a decision pass runs on, per stage (the main card first): `n` pockets (a sequence's state without GDN rows: its K/V
/// cells and indexer state for `cap` cells, its PLE history) and one layer of GDN scratch that they share (Prefill::SegGdn).  Laid out once at start; a pass borrows the memory for it, restores
/// the roots into the pockets it uses and nothing is kept in them (they hold no lease of the shared pool: nothing to give back).
struct DecisionKit {
    static constexpr size_t kGdnRows = 2;
    static constexpr int64_t kLongCells = 4096;
    struct Stage {
        int dev = 0;
        uint8_t* mem = nullptr;                          ///< a range of `bytes` addresses: the pockets, `pocket_bytes` each, then the GDN rows and the head's buffers
        uint64_t bytes = 0;
        unsigned long long backing = 0;                  ///< the memory behind it, only while a pass runs (Engine::decision_borrow)
        uint64_t pocket_bytes = 0;
        float* gdn_work = nullptr;                       ///< kGdnRows x gdn_state_floats: the scratch, then the root's rows
        std::vector<basalt::core::SessionState> pocket;  ///< n
        basalt::core::SessionState long_pocket;          ///< `long_cap` cells over the same `mem`: for a prompt that fits no pocket, alone in its pass
        std::vector<basalt::core::SessionState> view;    ///< n: the stage's solo session carrying the pocket (what the prompt path binds)
    };
    int n = 0;
    int64_t cap = 0;
    int64_t long_cap = 0;                                ///< `cap` when the memory holds no longer one
    std::vector<Stage> stage;
    /// The head of the pass, on the last stage's card: the logits of each sequence's last row (device, `n` x n_vocab), the pick's and
    /// the row's logsumexp from kernels::row_logprobs (`lp`, kLogprobStride floats a row; `picks` are zeros: the pass's pick is the
    /// likeliest id it finds), and their pinned host copies.
    struct Head {
        int dev = 0;
        float* logits = nullptr;
        float* lp = nullptr;
        float* scratch = nullptr;
        int32_t* picks = nullptr;
        float* h_logits = nullptr;   ///< pinned, n x n_vocab
        float* h_lp = nullptr;       ///< pinned, n x kLogprobStride
        float* emb = nullptr;        ///< --embed-batch: a block of the EMB pass's rows (device, kEmbedBlockRows x n_embd),
        float* emb_work = nullptr;   ///< the output mix's scratch (lm_head_mix_rows) and
        float* h_emb = nullptr;      ///< the pass's rows, pinned host memory
    } head;
    uint64_t bytes = 0;                                  ///< device memory a pass borrows, all stages
};

/// One decision of a pass: the prompt (`ids`, `n` tokens) and the root its first `root->ids.size()` tokens are (null: an EMB text, read from
/// an empty start; decision_read refuses it).
struct DecisionRead {
    const DecisionRoot* root = nullptr;
    const int32_t* ids = nullptr;
    int64_t n = 0;
    bool cards = false;   ///< performance mode (Prefill::set_decision_moe); one for the pass
    bool copies = false;  ///< an EMB text's performance mode (Engine::CopiesRead); one for the pass
    DecisionRoot* keep = nullptr;   ///< the state after the prompt goes there (it may be `root`; without one the read starts empty, and its GDN rows are zeros)
    const DecisionRoot* as = nullptr;   ///< without `root`: how the prompt is read, and the ids of its shared prefix; no state
};

/// What a pass found for a decision: its greedy pick (the likeliest id of the prompt's last row, ties to the lower id), the pick's log
/// probability and the row's logsumexp, and the row's raw head logits (n_vocab floats, host memory valid until the next pass).
struct DecisionOut {
    int32_t pick = 0;
    float lp = 0, lse = 0;
    const float* logits = nullptr;
};

}  // namespace basalt::models::qwen4exp::serve
