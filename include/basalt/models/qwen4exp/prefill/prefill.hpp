// include/basalt/models/qwen4exp/prefill/prefill.hpp - batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks of `chunk` tokens through all 48 layers, leaving
// the session state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path
// would have left it; the decode loop then continues with the next token.  Per layer: the projections are
// tensor-core GEMMs (quantized weights dequantized to FP16 on the fly, BF16 weights as they are), the recurrences
// walk the chunk inside one kernel, and the routed experts are grouped by expert: resident ones are read from the
// VRAM tier, the others streamed from the host arena through a pinned ring on a copy stream.
//
// Requires the native weights: every quantized projection must carry its GGUF blocks.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/model/segments.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/weights.hpp"

#include "basalt/model/lora_weights.hpp"
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <algorithm>
#include <vector>

namespace basalt::core { class PeerExperts; }
namespace basalt::kernels { struct TpSync; }
namespace basalt::kernels::cpu { class ExpertPool; }
namespace basalt::kernels { struct LoopDev; }

namespace basalt::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time staging non-resident experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> device
    int64_t experts_dma = 0;        ///< ...of which straight from the pinned arena (no CPU copy)
    int64_t experts_resident = 0;   ///< expert-layer groups served from the VRAM tier
    int64_t experts_cpu = 0;        ///< experts computed on the CPU pool instead of streamed
    int64_t expert_rows_peer = 0;   ///< (token, expert) rows the second card computed
    double weight_left = 0;         ///< routed weight that decisions in performance mode left out, over ...
    int64_t weight_rows = 0;        ///< ... these rows, a layer's each
    double cpu_share = 0;           ///< the share of the streamed experts the CPU took last
    double ms_ple = 0;
};

}  // namespace basalt::prefill
namespace basalt::core { class MtpDrafter; class Q2Read; }
namespace basalt::prefill {

/// Looped-Qwen4 (kernels/loop.hpp): the next `run()` reads a sub-range of the stage's layers as ONE PIECE of a looped
/// read - explicit host input and output rows, the loop ops at the core's boundaries, no hand-off to the next stage.
/// Every host pointer addresses the rows of the run's own tokens ([n][hc*n_embd] floats, row 0 = the run's first
/// token; a chunk adds its offset), and must be device-accessible on this stage's card (mapped pinned memory under
/// unified addressing: kernels read and write it in place).  Only the pointers a piece's layer range reaches are used.
struct LoopPiece {
    const kernels::LoopDev* dev = nullptr;   ///< this device's loop weights (needed by pass >= 1 and loop_cd)
    int64_t lb = 0, le = 0;                  ///< the layers this run reads, inside the stage's range
    int pass = 0;                            ///< 0: a pass-0 piece (anchor tap / s0); 1..P-1: entry and mixers of that pass
    int64_t core_lb = 12, core_le = 28;      ///< the looped core [core_lb, core_le) (the loop file's: Qwen4 12..28, FN 16..32)
    const float* in = nullptr;    ///< rows the piece starts from (null: the tokens' embeddings / image rows; needs lb == 0)
    float* out = nullptr;         ///< the rows after layer le - 1 are copied here (null: none)
    float* anchor = nullptr;      ///< pass 0, lb <= core_lb < le: the rows before layer core_lb go here; pass >= 1 entry reads it
    float* s_prev = nullptr;      ///< pass >= 1: entry (lb == core_lb) writes the rows it started from here, mixers read it; at core_le written when write_sprev
    float* s0 = nullptr;          ///< pass 0: written at core_le when write_sprev and s0 is set; loop_cd reads it (semantics 2 has no LoopCD: null)
    bool write_sprev = false;     ///< at core_le (the piece contains layer core_le - 1): rows -> s_prev (pass 0: also s0)
    bool loop_cd = false;         ///< at core_le, after write_sprev: rows <- loop_cd(rows, s0)
    void* scratch = nullptr;      ///< the loop ops' scratch (`kernels::loop_scratch_bytes(rows of the run)`, device, semantics 1 only) for a prompt path whose
                                  ///< layouts carve none (`--exp loop_p1=1`: the looped read owns it); null: the layout's own (set_loop_scratch)
    bool last = false;            ///< the piece ends at the model's last layer (needs le == n_layers and no successor stage):
                                  ///< the chunk then ends as a plain last stage (on_stage_chunk, on_chunk); any other piece ends silently
};

/// Host-side double-buffered PLE row handoff from TP=2 Rank 0 to Rank 1 so only Rank 0 reads the SSD.
struct TpPleShare {
    std::mutex mu;
    std::condition_variable cv;
    const float* r0_ptr[2] = {nullptr, nullptr};
    int64_t r0_ready_c0[2] = {-1, -1};
    int64_t r1_done_c0[2] = {-1, -1};
    bool r0_ok[2] = {false, false};
    bool aborted = false;

    void abort() {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
    }
};

/// Options for `Prefill::set_peer` per-layer load balancing.
struct PeerOptions {
    double main_link_gbps = 0.0;   ///< measured main card H2D bandwidth in GB/s (0: derive from device_rates)
    double peer_link_gbps = 0.0;   ///< measured peer card H2D bandwidth in GB/s (0: derive from device_rates)
    bool measured_links = true;    ///< false under --reproducible: derive links from driver facts only
};

class Prefill {
public:
    /// The draft layer's K/V for prompt cells [cell0, cell0 + n) from their final residual rows `R_rows`
    /// (device) and `next_tokens` (host: the token at cell+1), in batches through this path's GEMMs and its idle
    /// scratch - call it from on_chunk.  false with `err` empty: not applicable here (a hybrid K/V, another
    /// device, too little scratch), the caller runs the drafter's own pass.  Not bit-identical to that pass: the
    /// drafts may differ, never the target's tokens' logits.
    bool draft_kv(core::MtpDrafter& mtp, int store_id, int64_t first_needed, const float* R_rows,
                  const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// Frees every buffer, stream and event `init` made (as the destructor does) and starts over empty, so `init` can
    /// run again - with a smaller chunk when the first one did not fit.  The stage range (`set_stage`) and the
    /// callbacks stay.  The device `init` ran on must be current.
    void reset();

    /// `host_res`: the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.
    /// `borrow`/`borrow_bytes`: device memory to carve every buffer from (the top slots of the expert cache,
    /// lent for the prompt and refilled after it); null = allocate normally.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0);

    /// With borrowed buffers: lay them out again for chunks of `chunk` tokens (at most `init`'s) in `borrow` - a
    /// request lends only the slots its prompt needs.  The stream must be idle (between prompts).
    /// `cells` > 0: the KV staging pool (peer / shared host KV) holds only the pages of a read that ends there; a
    /// chunk past `stage_cells()` is refused.  <= 0: every page of a layer.
    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t cells = 0);
    /// The cells the KV staging pool of the current layout holds (0: no staging).
    int64_t stage_cells() const { return stage_cells_; }
    int64_t chunk() const;
    /// The next runs read their first chunk with at most `tokens` tokens (0: every chunk is `chunk()` long), so the
    /// rows it waits for before layer 1 are few; the chunks after it are `chunk()` long.
    void set_head_chunk(int64_t tokens) { head_chunk_ = tokens; }
    /// The block drafter's taps: when a chunk completes layer l (one of `layers`, slot k), the block input of layer
    /// l + 1, or the mean of the streams (hc_mean), of its last min(T, rows) rows goes to taps + r * ld + k * n_embd (r from
    /// 0); on_chunk reads them.  Null: none.
    void set_dflash2_taps(float* taps, int64_t ld, int64_t rows, std::vector<int> layers, bool hc_mean = false) {
        df_taps_ring_.clear();
        df_tap_slot_ = 0;
        df_taps_ = taps;
        df_ld_ = ld;
        df_rows_ = rows;
        df_layers_ = std::move(layers);
        df_hc_mean_ = hc_mean;
    }
    /// Layer split: a ring of mapped tap buffers rotated per chunk on the first stage and handed down to later stages.
    void set_dflash2_taps_ring(std::vector<float*> ring, int64_t ld, int64_t rows, std::vector<int> layers, bool hc_mean) {
        df_taps_ring_ = std::move(ring);
        df_taps_ = df_taps_ring_.empty() ? nullptr : df_taps_ring_[0];
        df_ld_ = ld;
        df_rows_ = rows;
        df_layers_ = std::move(layers);
        df_hc_mean_ = hc_mean;
        df_tap_slot_ = 0;
    }
    float* last_dflash2_taps() const { return df_taps_; }
    /// The DMTP drafter's taps: the same rows for its target layers, in place of the dflash2 drafter's.
    void set_dmtp_taps(float* taps, int64_t ld, int64_t rows, std::vector<int> layers) {
        set_dflash2_taps(taps, ld, rows, std::move(layers));
    }
    /// The next runs read no chat's rows (a decision, an EMB text: nothing is ever drafted after them): they copy no taps, and the
    /// taps stay bound for the chats' runs.
    void set_undrafted(bool on) { undrafted_ = on; }
    /// The rows of a chunk of T the taps hold (its last ones); 0 for an undrafted run.
    int64_t dflash2_tap_rows(int64_t T) const { return drafter_taps() != nullptr ? std::min(T, df_rows_) : 0; }
    /// Points the prompt path at another session's state (a view of `ss` with a batch slot's state fields) for the
    /// next runs; the buffers and the layer range stay.
    void set_session(core::SessionState& ss);
    void set_ucen(bool enabled) { ucen_ = enabled; }
    /// The slot's LoRA adapters (kernels/lora.hpp): each chunk's projections take their layer modules.  `weights` (32
    /// floats, kernels/lora_weights.hpp per bit) are the slot's per-adapter factors; null: all 1.0.
    void set_lora(uint32_t mask, const float* weights = nullptr) {
        lora_ = mask;
        lora_w_ = basalt::model::LoraWeights{};
        if (weights != nullptr)
            for (int i = 0; i < basalt::model::kLoraAdapters; ++i) lora_w_.w[(size_t) i] = weights[i];
    }
    /// The next runs are a decision's (`wread=0`: the serial read, the slotless pass): the MoE products take no stream-k split
    /// (`mmq::Product::tiling`), the CPU and peer shares are off and the LoRA hooks take the row kernels at any T
    /// (`lora_window_path`), so a row computes the same bits whatever else is in the run.  A run of 1024 rows or more (NVFP4 experts) is not covered; the pass keeps below it (`mmq::kMmqOnlyRows`).
    /// `cards` (performance mode): the router prefers the experts that the cards hold when the layer runs, and a missed one that is light in every row
    /// is left out (Chunk::lean_to_cards); the bits then follow what the cards hold and what else the run has.
    void set_decision_moe(bool on, bool cards = false) { decision_moe_ = on; decision_cards_ = on && cards; }
    bool decision_moe() const { return decision_moe_; }
    bool decision_cards() const { return decision_cards_; }
    /// A decision of quality mode: every expert the router picks, and bits that do not follow which card computes one or what else the run has.
    bool decision_exact() const { return decision_moe_ && !decision_cards_; }
    /// The next runs' chunks below `stream_all_min()` compute every expert no card holds from its Q2_0 copy where it has one (prefill/copies.cpp);
    /// null: from the pack's weights.  The caller keeps `r` until it sets null again.
    void set_copies(core::Q2Read* r) { copies_ = r; }

    /// The next `run()` (once; cleared by it, also when it fails) reads as this piece instead of the stage's whole layer
    /// range: layers [p.lb, p.le), with `p.in` as its input rows when set.  It never hands a chunk to the next stage, never
    /// keeps the last chunk, and calls neither on_chunk nor on_stage_chunk unless `p.last`.  A run of several chunks
    /// offsets every host pointer by its chunk's first row.  Refused (run returns false with an error) when the piece is
    /// inconsistent: a range outside the stage, a missing pointer or loop weights, no loop scratch, continue_in_place.
    /// Pair with `set_session` on the loop session's state.  Plain runs are bit-identical when no piece is set.
    void set_loop_piece(const LoopPiece& p) {
        lp_ = p;
        lp_on_ = true;
    }
    /// Layouts made from now on (`init`, `relayout`, `bytes_needed`, `layout_fits`) carve the loop ops' scratch
    /// (`kernels::loop_scratch_bytes(chunk)`) after their buffers; off (the default): layouts and byte counts are unchanged.
    /// Call once before sizing/init.  Needed by any prefill that runs a piece with loop ops (pass >= 1, loop_cd).  `semantics`
    /// is the loop file's (1 Looped-Qwen4, 2 Looped FN): semantics 2 also carves the rows of one mixer's deltas.
    /// Not called under `--exp loop_p1=1`: layouts then stay the loop-free ones and a looped read hands its scratch in `LoopPiece::scratch`.
    static void set_loop_scratch(bool on, int semantics = 1);

    /// Tensor mode: this rank's half of every layer, its FP32 partials summed with the other rank's over `sync`.
    void set_tp(const kernels::TpSync* sync);
    /// Share Rank 0's gathered PLE host rows with Rank 1 so TP=2 never double-reads the PLE table from SSD.
    void set_tp_ple_share(TpPleShare* share);

    /// Host-to-device copy rate in GB/s for pricing streamed KV history staging. When unset (or <= 0), `init` uses
    /// the card's fixed driver link estimate (`device_rates`).
    void set_link_gbps(double gbps);

    /// The share of the streamed experts' bytes DMA-able straight from pinned RAM (1 = all); sizes the prompt path's
    /// lend cap.
    static void set_pinned_share(double share);

    /// The chunk size from which every expert streams (below it only the routed experts are staged and the peer card
    /// computes the rows of its own); before init, which sizes the buffers by it.
    ///
    /// Choosing it.  The two modes cost, for a chunk of T tokens:
    ///   streamed:  t_s(T) = max(B / P, g * T + f)
    ///              every expert not resident in VRAM crosses the link once per layer whatever T is (B bytes over a
    ///              link of P bytes/s), and the fused v2 kernels compute them at g per token beside the copies
    ///   staged:    t_r(T) ~= t_r(T0) + s * (T - T0)
    ///              only the routed experts are copied and the CPU computes a share of them (cpu_share_now); the GPU
    ///              runs MMQ on the rest.  At a few thousand tokens nearly every expert of a layer is routed
    ///              anyway, so this saves link bytes only through the CPU's share, and its cost grows with T at a slope
    ///              s set by the CPU, its RAM and MMQ - not by the link.
    /// Streaming pays from the T where the staged cost reaches the streamed floor B / P:
    ///   T* ~= T0 + (B / P - t_r(T0)) / s
    /// B / P follows from the resident set and the link's probed speed; s and t_r(T0) must be measured.  The default is
    /// the first measured chunk size past T*.  T* moves with B and P: a larger expert cache lowers B and T*, a slower
    /// link raises B / P and T*, and a faster CPU or GPU MMQ lowers s and raises T*.
    /// One card: every expert is routed from a few hundred tokens on, so streaming them all costs the same as staging
    /// the routed ones and spares each layer's host sync.  With a second card (kStreamAllMinPeer) the chunks below it
    /// keep the peer's share.
    static constexpr int64_t kStreamAllMinDefault = 2048;
    static constexpr int64_t kStreamAllMinPeer = 6144;
    /// One card on a slow link raises the size with the link's time per pass (load/helpers' stream_all_min_for_gbps),
    /// at most this: the largest chunk `auto` reads when experts stream from RAM stays streamed.
    static constexpr int64_t kStreamAllMinCap = 16384;
    static void set_stream_all_min(int64_t tokens);
    static int64_t stream_all_from();   ///< ... as it stands
    /// Some adapter changes routed experts: the layouts made from now on hold the buffers of their unfused path.
    static void set_adapted_experts(bool on);

    /// The streamed ring's depth for the layouts made from now on (`relayout`, `bytes_needed`, `ring_slots_for`); at
    /// most the one `init` laid out.  A shallower ring takes fewer of the lent cache slots.
    static void set_ring_depth(int slots);
    /// The ring depth of the current layout.
    int ring_depth() const;
    static double pinned_share();

    /// The cells of a context up to which every layout is planned whole.  Over it, a layout that knows where its read ends
    /// (`cells` > 0) takes the indexer's scores for that end, not for the context.
    static constexpr int64_t kPlanCells = 524288;
    /// Device bytes `init` needs for a chunk of `chunk` tokens (what a borrowed region must hold).  `cells` > 0: the KV
    /// staging pool covers a read that ends at `cells` (see `relayout`); <= 0: every page.
    /// `tp`: use the TP=2 shared scratch layout and omit the staging ring for resident experts.
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 int64_t cells = 0, bool tp = false);

    /// Lays every buffer of a chunk of `chunk` tokens out over a region of exactly `bytes_needed` bytes without
    /// touching device memory (the pointers are never dereferenced) and reports the bytes the layout took; false when
    /// a buffer, or one of the sets that share the scratch region, does not fit.  `with_source`: the layout streams
    /// experts.  For tests of the sizing.
    static bool layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                            uint64_t* used, uint64_t* capacity, int64_t cells = 0, bool tp = false);

    /// The streamed ring's slot count for a chunk of `chunk` tokens.
    static int64_t ring_slots_for(int64_t chunk);
    bool uses_fused_fp4(int64_t rows) const;

    /// Positions [pos0, pos0 + n) holding `tokens`; `ss.ple_prev` must be the two tokens before pos0 (oldest
    /// first, -1 for none) and is advanced to the last two of these.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    /// For the next `run` (which must start at `run_pos0`): once its first chunk's n-gram rows have landed, the rows of
    /// `tokens[from, to)` (the prompt's later parts) are read into the row cache on a thread, so the runs that read
    /// them find the rows in memory.  Needs `from >= 2`; `to` is cut to what the cache holds.  Cleared by that run.
    void set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to);

    /// The next run reads several sequences (a decision batch): their rows follow each other in `tokens`, as `rows` lays
    /// them out (basalt/model/segments.hpp), and `sessions[i]` is sequence i's session on this stage (sequence 0: the one
    /// `set_session` bound).  Each sequence keeps its own position, KV, GDN and PLE state; the rows' dense and MoE work is
    /// shared.  One chunk only (the rows fit it), no drafter rows (`on_chunk` unset), no pictures, no looped piece.  The
    /// stage's next run takes the table and clears it; `set_segments({}, {})` clears it unread.  A run with no table is
    /// the single-sequence path, unchanged.
    /// `gdn[i]` (optional, same length as `rows`): a sequence that starts from a stored root has no GDN rows of its own: `from` is
    /// the root's rows on this stage (laid out as the session's `gdn_state`: row `ordinal - gdn_ord0`; host memory or device
    /// memory), `work` one layer's scratch (`gdn_state_floats`) the recurrence runs on after the layer's rows are copied into it,
    /// `base` another that keeps the root's rows for the next sequence of the same root.  All the sequences of a run may share both.
    /// `to` (optional, laid out as `from`, which it may be): where the rows go after the sequence's; there once the stage's stream has ended.
    struct SegGdn {
        const float* from = nullptr;
        float* work = nullptr;
        float* base = nullptr;
        float* to = nullptr;
    };
    void set_segments(std::vector<model::RowSegment> rows, std::vector<core::SessionState*> sessions, std::vector<SegGdn> gdn = {});
    /// The bound session's running state after the rows before position `pos`, copied to host bytes while a run goes on past it:
    /// the GDN rows by GDN ordinal, the PLE history, and per QSA ordinal the indexer's tail, dead key and block positions.
    /// Each run (and each stage) writes the taps inside its rows, in its layers; they are complete when the run ends.
    struct StateTap {
        int64_t pos = 0;
        uint8_t *gdn = nullptr, *ple = nullptr, *qsa = nullptr;
        size_t ple_bytes = 0, tail = 0, dead = 0, block_pos = 0;
    };
    /// For the runs until the next call (ascending positions; empty: none, the runs are the ones without taps).
    void set_state_taps(std::vector<StateTap> taps) { taps_ = std::move(taps); }
    /// Whether this stage's buffers and the bound session can read several sequences (`why` says what not): states whole in VRAM
    /// (not a split session over shared host pages), the batched PLE block when the PLE runs here, and no picture rows or taps of the
    /// block drafter (they hold one chat's last rows; an undrafted run has none).
    bool segments_ok(std::string& why) const;

    const PrefillStats& stats() const { return stats_; }

    /// Starts counting, per (layer, expert), the routed entries of the prompt rows this stage and the stages after it
    /// read, from zero.  Call with the stream idle (between requests).
    void route_hist_reset();
    /// Adds the counts since `route_hist_reset` (n_layers x n_expert, each stage fills its own layers) into `out`
    /// and the prompt tokens they cover into `tokens`, and stops counting.  False when counting was not started.
    bool route_hist_take(std::vector<uint32_t>& out, int64_t& tokens);
    /// The same in the middle of a read: the count goes on.
    bool route_hist_peek(std::vector<uint32_t>& out, int64_t& tokens);

    /// multi-GPU: the experts the peer GPU holds are computed THERE for routed-only prompt chunks, balanced per layer
    /// between the peer and main cards from hardware throughput rates and host link bandwidths.  Allocates the peer's
    /// buffers for routed-only chunks.
    /// `streams`: it also reads missed experts from RAM over its own link, so a group is staged while the last one computes.
    bool set_peer(core::PeerExperts* peer, std::string& err, PeerOptions opts = {}, bool streams = false);
    /// The bytes `set_peer` needs on both cards (including the host-memory mappings), and in pinned host memory.
    struct PeerMemory { uint64_t main = 0, peer = 0, host = 0; };
    static PeerMemory peer_memory(const core::ModelGeometry& g, int64_t chunk, bool streams = false);
    /// --peer-exclusive: experts only `peer` holds have no host copy; the prompt path copies them from its memory
    /// through host staging into the ring.  Independent of set_peer.
    void set_ring_peer(core::PeerExperts* peer);
    /// A stage on another card than the main one: an expert with no pinned host copy that the cache on `device` holds
    /// (`res`: n_layers x n_expert slot or -1, read at every chunk) is copied from that card through host staging into
    /// the ring.  Null `res`: none.
    void set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device);
    /// Off: the peer card's share (set_peer) is skipped, every expert of a chunk stays on this card - while the peer
    /// card runs a stage of the same prompt.
    void set_peer_share(bool on);
    /// The longest chunk the peer card takes a share of with --prefill-link-cost, whatever stream_all_min() says (serve lays
    /// a read out with it); 0: none now.
    int64_t peer_chunk_max() const;
    /// The chunk size from which the current layout's chunks stream every expert (stream_all_min() when it was laid out).
    int64_t streams_from() const;
    /// The adapter the next runs' tokens are read with (an index into the geometry's bank), -1: the base model.
    void set_adapter(int adapter) { adapter_ = adapter; }
    bool adapted_experts() const;
    /// The longest routed-only chunk for which prompt-split defers to CUDA0 + PeerShare (0: no peer share).
    int64_t peer_split_defer_max() const;

    /// The CPU expert pool (idle while a prompt is read). A chunk below stream_all_min() tokens hands it the
    /// non-resident experts with a host copy that few of its tokens route to, instead of streaming them; their rows
    /// go to the tail of Dm unweighted, like the peer's, and the combine weights them. The share is set by
    /// set_cpu_share(). Only for a pool no other thread runs meanwhile. Null: every expert on the GPU.
    void set_cpu_pool(kernels::cpu::ExpertPool* pool);
    /// The share, 0 to 1 (default 0.6), of the streamed experts the CPU computes; 0 leaves them all to the GPU. Fixed
    /// for the run, so the output does not depend on timing.  `link_cost` above 0 (--prefill-link-cost) replaces the share:
    /// the CPU, this card's link and the second card's (set_peer) divide the missed experts by constant costs.
    void set_cpu_share(double share, double link_cost = 0);

    /// Called after every chunk with the chunk's final multi-stream residual rows (device,
    /// T x hc*n_embd, valid until the next chunk) and the chunk's first position; the MTP draft layer builds its
    /// K/V from them.  The prefill stream is synchronized before the call.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    /// Called on the host before each layer of a chunk with the layers done so far, the layer count, the chunk's
    /// length and first position.  No device work is added; the MoE layers' routing readback keeps the host in step
    /// with the GPU.  Not called under a layer split.
    std::function<void(int64_t layers_done, int64_t n_layers, int64_t T, int64_t pos0)> on_layer;

    /// Layer split: called by every stage when it has read a chunk, with the position reached, while its own state
    /// is still at that chunk's end (its stream synchronized; the last stage calls it just before `on_chunk`).  An
    /// earlier stage is a chunk or more ahead of the last one by the time `on_chunk` runs, so this is where a
    /// mid-prompt checkpoint takes each stage's part.  Runs on that stage's thread, with its device current.
    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    /// Checked before every chunk: true stops the prompt early (`run` returns false with err "cancelled").
    std::function<bool()> should_stop;
    /// Layer split, a first stage with `set_keep_last`: checked at each chunk's end (the position reached) before the
    /// chunk is handed on; true keeps that chunk as the last one and ends the run there.
    std::function<bool(int64_t done)> keep_here;

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// LAYER SPLIT (multi-GPU): this prompt path runs layers [layer_begin, layer_end) (-1: to the last) on the
    /// device `init` runs on.  A stage that does not start at layer 0 reads each chunk's residual rows from the
    /// previous stage instead of embedding the tokens; a stage that does not end at the last layer copies its rows
    /// to pinned host buffers (two, allocated by `init`) and runs `next` on them - on a thread, so the next stage
    /// reads chunk c while this one reads chunk c + 1.  `on_chunk` belongs on the last stage.  Set before `init`, or
    /// between runs (a successor set after `init` needs `reserve_hand_off` first).
    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next);
    /// The two pinned hand-off buffers for chunks of up to `rows` tokens, for a successor set after `init`.
    bool reserve_hand_off(int64_t rows, std::string& err);
    /// Frees them, no run in progress (a deep SLEEP; `reserve_hand_off` makes them again): the rows each held, 0 for none.
    int64_t release_hand_off();
    /// Shared layer split only: reserve a fixed selected-page KV workspace within the stage's byte budget.
    bool reserve_selected_stage(uint64_t budget, std::string& err);
    /// Layer split: the first stage keeps a run's last chunk - it reads that chunk's layers and neither hands it on nor
    /// reports it - for its card to read the later layers too (`continue_in_place`) once the later stages are done.
    void set_keep_last(bool on) { keep_last_ = on; }
    /// The next run reads the rows this stage's own buffers hold (the chunk it kept), not tokens or a hand-off.
    void continue_in_place() { rows_in_place_ = true; hand_in_ = nullptr; }
    /// A later stage: the hand-off buffer it read its last chunk from (pinned host, the stage before's), or null.
    const float* hand_in() const { return hand_in_; }
    /// A stage that hands chunks on: its hand-off buffer `b` (0 or 1, pinned host, null before any), and the rows of
    /// the full residual width each holds.  A run writes a chunk's rows at the start of one of them.
    float* hand_buffer(int b) const;
    int64_t hand_rows() const;


private:
    struct Run;
    friend struct PrefillFusedRefusalTest;   // drives Run, Chunk and Experts directly, for the refusal test
    friend struct PrefillCancelStreamSyncTest;   // inspects history_copy directly for deterministic drain tests
    // Stage-1 pipeline: intermediate stages return after handing their chunk to
    // the direct successor. The public run() drains the chain once at prompt end.
    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool drain_pipeline(std::string& err);

    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;
    int64_t stage_lb_ = 0, stage_le_ = -1;
    bool ucen_ = false;
    uint32_t lora_ = 0;
    basalt::model::LoraWeights lora_w_;
    core::Q2Read* copies_ = nullptr;
    bool decision_moe_ = false, decision_cards_ = false;
    int adapter_ = -1;
    int64_t head_chunk_ = 0;
    int64_t stage_want_ = 0;    // the cells the next layout stages (<= 0: all), and what the carve gave: stage_cells_
    int64_t stage_cells_ = 0;
    float* drafter_taps() const { return undrafted_ ? nullptr : df_taps_; }   ///< where the run's taps go, null: none
    bool undrafted_ = false;     ///< set_undrafted
    float* df_taps_ = nullptr;   ///< set_dflash2_taps
    std::vector<float*> df_taps_ring_;
    size_t df_tap_slot_ = 0;
    int64_t df_ld_ = 0, df_rows_ = 0;
    std::vector<int> df_layers_;
    bool df_hc_mean_ = false;
    Prefill* next_ = nullptr;
    bool single_chunk_ = false;         ///< a later stage: the prompt is one chunk (set by the stage before)
    const float* hand_in_ = nullptr;    ///< the previous stage's rows of the chunk being read (host, pinned)
    bool hand_in_bf16_ = false;         ///< ... in BF16, as they are inside a chunk (else FP32)
    bool rows_in_place_ = false;        ///< the next run's rows are in this stage's own buffers (continue_in_place)
    bool keep_last_ = false;            ///< set_keep_last
    LoopPiece lp_;                      ///< set_loop_piece: read by the next run
    bool lp_on_ = false;
    std::vector<model::RowSegment> seg_rows_;      ///< set_segments: read by the next run
    std::vector<core::SessionState*> seg_ss_;
    std::vector<SegGdn> seg_gdn_;
    std::vector<StateTap> taps_;   ///< set_state_taps

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;

    bool carve(std::size_t T, void* alloc);   // the device buffers of a chunk (src/models/qwen4exp/prefill/layout.hpp's Alloc)
    void release();                          // the destructor's cleanup (also `reset`'s)
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}  // namespace basalt::prefill
