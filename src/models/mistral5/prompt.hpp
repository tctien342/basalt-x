// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path: a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp, through MMQ's Product), the BF16 ones on cuBLAS with the rows rounded to BF16,
// the routed experts' MXFP4 codes widened to E4M3 against MXFP8 rows on the same tensor cores (prefill/moe_mxfp8.hpp,
// W4A8), grouped by expert and read in place: the card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "basalt/prefill/peer_share.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt_split.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <set>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::mistral5 {

struct Work;

/// The model's one prompt path: every session's reads go through it, a session ending it before it decodes (its buffers are the
/// tier's while a read goes on).
class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;
    /// Bytes after each blob in the second card's staging (the products read a little past a blob; the tails are zero).
    static constexpr uint64_t kShareTail = 4096;
    /// MISTRAL5_PEER_PROMPT=1 (read once): with a second card the prompt's routed experts are split between the cards (the
    /// model opens the second card's prompt share, the path computes the cards' split; prompt_split.hpp). Default off.
    static bool peer_wanted();
    /// MISTRAL5_PROMPT_FUSE=1 (read once, default off): the experts' up product writes relu2 as MXFP8 planes in its epilogue
    /// (prefill::mxfp8 Product::relu2_cap), so the FP32 rows [pairs][n_ff] are never held.
    static bool fuse_wanted();
    /// MISTRAL5_PEER_RING=D (1-3, with MISTRAL5_PEER_PROMPT=1): the second card copies the RAM experts of its share D layers
    /// ahead into a ring of its own slots, lent by its tier for the read, as the main card stages two layers ahead; 0: the
    /// second card copies a layer's share once that layer's routing is known (read once).
    static int ring_wanted();

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    bool begin(cudaStream_t st, int rows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    /// The cards split the prompt's experts (MISTRAL5_PEER_PROMPT=1 and a second card with a prompt share).
    bool peer() const { return peer_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The routed experts of MoE layer `l`: latent rows `lat` [rows][n_latent], choices `ids` [rows][k] into `out`
    /// [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);

private:
    void issue(int l);
    void warm_blas();
    bool init_peer(std::string& err);
    void experts_peer(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    SplitPlan plan_layer(int l, bool all_off = false) const;   // all_off: as if the main card held no copies
    bool ring_open(std::string& err);
    bool ring_close(std::string& err);
    void ring_issue(int l);
    bool alloc_all(std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    std::set<std::pair<int, int64_t>> loaded_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *iota_ = nullptr, *bounds1_ = nullptr;   // 0.. rows_ * k; {0, rows}
    void* xq_ = nullptr;                             // q8_1 or MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    void* sort_scr_ = nullptr;
    int32_t *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr, *blk_ = nullptr;
    void *xq_lat_ = nullptr, *xq_h_ = nullptr;
    float* h_ = nullptr;                             // [rows_ * k][n_ff_exp]
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the second card's share (peer_ set by init when MISTRAL5_PEER_PROMPT=1 and the tier has a prompt share)
    prefill::PeerShare* share_ = nullptr;
    prefill::PeerShare::Layer lay_;                  // the layer's formats and the second card's products
    bool fuse_ = false;                              // MISTRAL5_PROMPT_FUSE: no FP32 expert rows (h_ null)
    bool peer_ = false;
    int peer_dev_ = 0;
    double link_main_ = 1, link_peer_ = 1;           // the split of the RAM experts between the cards (weights)
    int take_ = 0;                                   // the second card's percent of them
    std::vector<SplitPlan> split_;                   // [moe layer] the cards' split, written in begin
    int32_t* rank_ = nullptr;                        // [n_moe][n_expert] each expert's place in the split's order
    int32_t* ids_r_ = nullptr;                       // [pairs] the router's ids through it
    float* peer_rows_ = nullptr;                     // [pairs][n_latent] the second card's rows, in the sorted order
    int32_t* route_h_ = nullptr;                     // pinned: bounds [n_expert + 1], tok [pairs], dst [pairs] of a layer
    int32_t* blk_peer_ = nullptr;                    // the second card's launch plan
    cudaEvent_t routed_ = nullptr;
    // the second card's ring (MISTRAL5_PEER_RING): layer l's first n experts of its staged share at slot[(l % depth) n + k]
    static constexpr int kRingMax = 3;
    struct Ring {
        int depth = 0, n = 0;
        size_t blob_bytes = 0;
        std::vector<const uint8_t*> slot;                  // [depth n] the lent slots
        std::unordered_map<const uint8_t*, int> buf_of;    // a lent slot -> its buffer (layer % depth)
        cudaEvent_t ready[kRingMax] = {};                  // second card: a buffer's copies landed
        cudaEvent_t freed[kRingMax] = {};                  // main card: the layer that read a buffer has joined
        cudaStream_t s = nullptr;                          // second card: the ring's copies
        std::vector<std::pair<int32_t, int32_t>> lent;     // the second card's tier's lent slots (PeerExperts::lend)
    };
    std::shared_ptr<Ring> ring_;                     // null unless MISTRAL5_PEER_RING (the share's staging reads it)
};

}  // namespace basalt::models::mistral5
