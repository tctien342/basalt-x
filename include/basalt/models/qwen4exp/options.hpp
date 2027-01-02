// basalt/models/qwen4exp/options.hpp - Flash-Next's flags on top of the common ones.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/options.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <array>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

/// The hidden loop adapters' names in --lora order: pass 1 .. depth-1 of the greatest depth, then with a file of every depth those of each
/// lesser one (`depth` > 0), then the coda (pass 0), which every depth shares.
inline std::string loop_lora_name(int pass, int depth = 0) {
    if (pass < 1) return "loop-coda";
    return (depth > 0 ? "loop-d" + std::to_string(depth) + "-pass" : std::string("loop-pass")) + std::to_string(pass);
}

struct Options : CommonOptions {
    /// The forms the pack's weights are in, from its sections (engine_run): the prompt path's readers and buffers follow them.
    bool native_dense = false;   ///< the dense projections are native GGUF blocks (no int8 copy)
    bool hc_bf16 = false;        ///< the hyper-connection matrices are BF16 (no int8 or FP8 copy)
    /// The verifier's window rows, decided when the expert cache is sized (cache_size): the batch slots' whole draft
    /// windows (kernels::verify_window_rows) when that leaves every expert resident, else the most rows that do; 0
    /// before the decision.
    int window_rows = 0;
    /// The VRAM the start's batch-window graphs may take (Engine::warm_batch_graphs), decided with window_rows from what
    /// is left once every expert and the slots' context are placed; 0: none captured at the start.
    int64_t window_graph_bytes = 0;
    /// The VRAM the start's plan left free beside the reserve for what the first requests allocate (cache_size); 0 when
    /// the expert cache's size was given.
    int64_t first_request_bytes = 0;
    int64_t ple_row_cache = model::flag_default::ple_row_cache;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = model::flag_default::ple_inflight;   // the prompt path reads a chunk's rows at once, so the SSD stays busy
    double ple_delay_us = model::flag_default::ple_delay_us;   ///< fault injection: every row read completes no earlier than this
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the large GEMV does not.
    std::string dump_mixed;
    /// The routing trace: one record per layer per position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is
    /// what a hit-rate curve for a candidate VRAM expert cache is computed from, and it needs no new kernels - the
    /// doorbell already publishes exactly this much to pinned memory.
    std::string dump_routing;
    bool no_capture = false;          // run the layers directly instead of replaying graphs
    bool no_pool = false;             // skip the CPU expert pool: the GPU-only floor
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< pre + post + head, the true per-token GPU floor
    std::string shared_expert_arena; ///< optional file backing for the resident arena shared by processes
    bool resident_cpu_experts = false; ///< mmap-backed static-cache misses copied into ordinary RAM
    /// `--resident-experts` (the low-RAM resident mode): `--resident-cpu-experts` with the copy
    /// page-locked when the driver allows (else locked in the working set), the RAM reserve as headroom, and plain mmap
    /// (with a warning) when even the experts no slot holds do not fit.
    bool resident_pin = false;
    uint64_t resident_headroom = 8ull << 30;
    bool resident_soft = false;
    bool resident_cpu_explicit = false;   // --resident-cpu-experts given by itself (not only implied)
    int peer_adapt_swaps = model::flag_default::peer_adapt_swaps;
    /// The peer's experts are held only on the peer, not also in the RAM complement (needs --resident-experts).
    bool peer_exclusive = false;
    /// The peer takes no prompt layers: long prompts are read entirely on the main card (--no-prompt-split).
    bool no_prompt_split = false;
    /// --light-expert-cpu F: the factor on the demand of the layers whose experts the CPU computes cheaply per VRAM byte,
    /// in the start's placement and the adaptive rounds (serve/tier_rank.hpp).  0 (the default): off.
    double light_expert_cpu = model::flag_default::light_expert_cpu;
    /// --cpu-node-share F: node 0's share of every RAM expert's rows on a machine with two NUMA nodes, and of the pool's
    /// work on them (FileExpertSource::set_node_share).  0 (the default): off.
    double cpu_node_share = model::flag_default::cpu_node_share;
    std::string resident_keep;   ///< --resident-keep FILE: the RAM copy of the experts stays there for the next start
    /// --q2-experts FILE, --q2-cache-gib G, --q2-score F: Q2_0 copies of the missed experts that weigh little (core::Q2Experts).
    std::string q2_experts;
    double q2_cache_gib = model::flag_default::q2_cache_gib;
    double q2_score = model::flag_default::q2_score;
    /// Capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    /// Opt-in: the expert cache in physical segments (CUDA virtual memory management), so the serve loop's
    /// `VRAM <reserve_mib>` command can give part of it back to other programs and take it again.  Off: one cudaMalloc.
    bool vram_elastic = false;
    int64_t vram_segment_mib = model::flag_default::vram_segment_mib;
    /// Batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    int64_t kv_pool_cells = 0;  ///< shared physical FP16 capacity; zero follows max_context
    /// Max thinking: routed experts per thinking row in the last `target_k_last_layer_num` layers (0 = off).
    int target_k_thinking_num = 0;
    int target_k_last_layer_num = 10;
    /// `--prefill auto`: the largest chunk (up to 8192) whose buffers the expert cache can lend.  Every expert a chunk
    /// routes to is streamed once per chunk, so a bigger chunk streams fewer bytes per token (the "ubatch" effect).
    bool prefill_auto = false;
    bool prefill_given = false;   // --prefill on the command line
    /// Opt-in: the largest chunk `--prefill auto` may take - 8192 by default; `--prefill auto:16384` or
    /// `auto:32768` lets it go further, never past the context
    int64_t prefill_auto_max = 8192;
    bool prefill_auto_fit = false;   // a bare `auto`: the ceiling is what the lend can fund (see auto_ceiling)
    /// Validation: batch only positions [0, P) and run the rest of the prompt through the token path (teacher-forced),
    /// so the logits of positions >= P - which depend on the batched state - can be scored against the oracle at many
    /// positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = model::flag_default::prefill_until;
    /// After every processed position, append the residual after the last layer (hc x n_embd floats, the MTP draft
    /// head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// --relaxed-drafting [P]: under sampling, a draft the target gives probability >= P is kept even when the target's
    /// own draw differs (0 = exact; the flag alone = kRelaxedDraftingDefault).  This changes the output distribution:
    /// docs/precision/qwen38-flash-next.md#relaxed-drafting.  Solo decode only; a request's relax=P key overrides it.
    float relaxed_drafting = 0.0f;
    /// Never relaxed: the added tokens (control and tool tags, ids from relax_special_from on) and every token
    /// between the tool-call tags, so tool calls are sampled exactly.
    int64_t relax_special_from = 248044;
    int64_t relax_call_open = 248058, relax_call_close = 248059;
    int spec_corrupt = model::flag_default::spec_corrupt;   // --spec-corrupt N > 0 replaces every Nth draft with a wrong token
    /// Names the model's draft layer when it has one (the file); empty means no drafter.
    std::string mtp;
    std::string dflash2;          ///< the pack whose `dflash2` section is the drafter (set instead of `mtp`)
    std::string dmtp;             ///< the pack whose `dmtp` section drafts T2..T7 behind the MTP's T1 (set beside `mtp`)
    std::string drafter;          ///< --drafter: mtp, dflash2 or dmtp (empty: the dmtp drafter on one card when the pack has it, else the block drafter, else the MTP)
    std::string dmtp_weights = "nvfp4";   ///< --dmtp-weights (A/B): bf16 or nvfp4, the DMTP drafter's projections
    std::string drafter_pack;     ///< --drafter-pack FILE: a pack whose block drafter stands in place of the model's own
    std::string ple_pack;         ///< --ple-pack FILE: a pack whose n-gram table is read in place of the model's own
    const std::string& ple_file() const { return ple_pack.empty() ? model : ple_pack; }   ///< the file the n-gram table is read from
    std::string draft_vocab;      ///< --draft-vocab FILE: the drafters' token list in place of the pack's mtp/draft_vocab
    std::string tensor_link;   ///< --diag-tensor-link: host or p2p (gpu-mode tensor; empty: p2p when both ways, else host)
    int64_t mtp_window = model::flag_default::mtp_window;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// The finite draft window with the prompt split's 64-cell slack; zero when there is no finite window.
    int64_t prompt_split_finite_draft_rows() const {
        return !mtp.empty() && mtp_window > 0 ? mtp_window + 64 : 0;
    }
    /// The share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the pinned arena while the
    /// CPU computes the rest (host-planned verify windows).  Set from the startup link probe.
    double pcie_frac = -1.0;
    /// Every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into the VRAM tier in
    /// place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = model::flag_default::adapt_every;
    bool adapt_every_given = false;   // --adapt-every on the command line
    bool peer_exclusive_given = false;   // --peer-exclusive on the command line
    float adapt_decay = (float) model::flag_default::adapt_decay;   ///< the usage counts are multiplied by this after each adaptation (--adapt-decay)
    bool adapt_decay_set = false;
    /// the share of the streamed prompt experts the CPU computes (--prefill-cpu-share)
    double prefill_cpu_share = model::flag_default::prefill_cpu_share;
    /// --prefill-link-cost: what streaming one missed expert costs, in the CPU's units (prefill/miss_split.hpp).  0 (the
    /// default): off, the fixed share above
    double prefill_link_cost = model::flag_default::prefill_link_cost;
    /// --diag-fixed-experts: every expert row runs the same way whatever the cards hold: a prompt's on the GPU (the
    /// missed experts read over PCIe, no CPU share), a window's on the CPU pool (the windows see no expert in VRAM), so
    /// placements that differ (a split and its reference on one card) compute the same rows
    bool diag_fixed_experts = false;
    /// gpu-mode peer: the expert tier's cards after the main one (the first is `peer_device`; -1 and empty: none), from
    /// the run's cards (CommonOptions::gpus)
    int peer_device = -1;
    std::vector<int> peer_devices;
    /// The most experts one adaptive round swaps into the main card's tier; a saturated pipeline (see `kSatBoost`) may
    /// swap `kSatBoost` times as many.
    int adapt_swaps = model::flag_default::adapt_swaps;
    bool adapt_swaps_given = false;   // --adapt-swaps on the command line
    /// --serve: a text part of the prompt of at most N tokens (a chat message, the assistant header, a short tool
    /// result) goes through the verify windows, S tokens at a time, instead of the batched prompt path (0 = always
    /// the batched path)
    int64_t short_read = model::flag_default::short_read;
    /// --serve: decisions (one-token answers among label ids, `lpids=`) of the plain profile whose system prompt a root holds are read
    /// slotless, up to N together in one pass of the prompt path (0 = off; qfn_decision.cpp).  `decision_cap`: the cells a decision's
    /// pocket holds (its prompt, the shared prefix included); a longer one takes the ordinary path.
    int64_t decision_batch = 0;
    int64_t decision_cap = 256;
    /// --serve: the EMB command (prefill-only embeddings of up to N texts of at most `embed_cap` tokens each, base weights, nothing kept;
    /// qfn_embed.cpp) reads on the decision pockets: with --embed-batch the pockets are made even without --decision-batch (0 = off).
    int64_t embed_batch = 0;
    int64_t embed_cap = 256;
    /// A control vector on the residual stream (basalt/kernels/cvec.hpp), with llama.cpp's flags: the
    /// `experimental-speed-projection` profile passes `--control-vector-scaled FILE:1.0 --control-vector-layer-range
    /// 4 44 --cvec-mode project --cvec-dir per-layer`.  None by default; --serve switches a loaded one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    std::string ucen_artifact;
    /// --lora NAME=FILE (repeatable): adapters in the engine's LoRA file format (lora_file.hpp); a request's `lora=`
    /// mask names them by position.
    std::vector<std::pair<std::string, std::string>> lora_files;
    /// --lora-lazy: the adapters' tables are pooled (kernels/lora.hpp, serve/lora_pool.hpp): loaded on the first request that names
    /// one, unloaded after --lora-idle-s idle seconds or when a load needs the room (LRU).  --lora-pin NAME (repeatable): loaded at
    /// the start and never unloaded.  --lora-r-cap N: the packed rank (sum over the adapters of one module) the scratch is sized for,
    /// so a hot `LORA ADD` moves no buffer.  Without --lora-lazy every adapter loads at the start and stays (as before).
    bool lora_lazy = false;
    std::vector<std::string> lora_pin;
    int lora_idle_s = 600;
    std::string lora_arena_mib;   ///< --lora-arena-mib A[,B]: the LoRA arena per CUDA device (empty: 256,112)
    int lora_r_cap = 1024;
    /// --xlora-cache-mib N: MiB of VRAM per device and loaded routed-expert adapter for its hottest per-expert LoRA slices (the rest are
    /// read from pinned host RAM; kernels/xlora.hpp).  0: every slice is read from the host.
    int xlora_cache_mib = 256;
    /// --loop FILE --loop-depth N: Looped-Qwen4 (kernels/loop.hpp).  FILE is a `.bsltloop` (serve/engine/loop.py); depth 1
    /// is off, 2 or 3 is the greatest number of passes a request may ask (`loop=2`, `loop=3`; `loop=1`: N) and equals FILE's passes.
    std::string loop_file;
    int loop_depth = 1;
    /// --loop-seats N: the loop seats (looped conversations whose extra passes are in VRAM at once); 0 = by the file: version 1
    /// (Looped-Qwen4) 4 seats at depth 2 and 2 at depth 3, version 2 (Looped FN) 1 (a seat is ~250 MiB there).
    int loop_seats = 0;
    /// What finish_flags reads from the loop file's header: its version and the core [lb, hi) the looped request runs again
    /// (Qwen4 12..28, FN 16..32), and the bytes that load after the expert cache is sized (the file, the hidden adapters,
    /// the replay rows, scratch and graphs; cache_size.cpp adds them to its reserve).
    int loop_version = 1;
    int64_t loop_core_lb = 12, loop_core_hi = 28;
    int64_t loop_late_bytes = 0;
    /// --loop-lora pass<p>=FILE (p = 1 .. depth-1), d<k>-pass<p>=FILE for each lesser depth k of a file of every depth, and coda=FILE
    /// (repeatable): the hidden adapters of a version 2 loop file (BSLTLORA
    /// files written beside it by serve/engine/loop.py); a version 1 file has none.  finish_flags appends them to lora_files after
    /// the user's under loop_lora_name(p) ("loop-pass1" .. , "loop-coda"): their mask bits are never requestable (lora_runnable), the
    /// engine ORs them into the rows of the pass or of the coda, and a request's profile never holds them.  First index in
    /// lora_files, -1: none.
    std::vector<std::pair<std::string, std::string>> loop_lora_files;
    int loop_lora_first = -1;
    int loop_lora_count = 0;
    /// The loop file holds the gates of every depth 2 .. loop_depth (version 2 above 2 passes): a request may ask any of them
    /// (`loop=N`).  Else the one depth it was made for.
    bool loop_all_depths = false;
    /// The mask bit (the position in lora_files) of the hidden adapter that pass `pass` of a reply of `depth` passes carries, or of the
    /// coda's (pass 0); -1 without hidden adapters.
    int loop_lora_bit(int depth, int pass) const {
        if (loop_lora_first < 0) return -1;
        if (pass < 1) return loop_lora_first + loop_lora_count - 1;
        return loop_lora_first + (depth == loop_depth ? 0 : loop_depth - 1 + (depth - 1) * (depth - 2) / 2) + pass - 1;
    }
    /// Every hidden adapter's bit, and those in the rows of a reply of `depth` passes (its passes' and the coda's).
    uint32_t loop_hidden_bits() const { return loop_lora_first < 0 ? 0u : ((1u << loop_lora_count) - 1u) << loop_lora_first; }
    uint32_t loop_depth_bits(int depth) const {
        uint32_t bits = 0;
        for (int p = 0; loop_lora_first >= 0 && p < depth; ++p) bits |= 1u << loop_lora_bit(depth, p);
        return bits;
    }
    /// The passes of a request with `loop=asked`: 1 is the engine's own depth; 0: this engine cannot run it.
    int loop_passes(int asked) const {
        if (loop_depth < 2 || asked < 1) return 0;
        if (asked == 1 || asked == loop_depth) return loop_depth;
        return loop_all_depths && asked < loop_depth ? asked : 0;
    }
    /// Not options, set while loading: the digests of the ucen table and of each adapter file by mask bit (load/weights.cpp; a hot
    /// ADD sets its bit's), which the disk conversation store keys profiles by (Session::profile_content).
    uint64_t ucen_digest = 0;
    std::array<uint64_t, 32> lora_digest{};
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
    /// --kv-disk DIR: back streamed INT8 K/V blocks on disk in this directory (empty = off).
    std::string kv_disk;
};

/// The verifier's window rows (Options::window_rows once decided).
inline int window_rows(const Options& o) {
    return o.window_rows > 0 ? o.window_rows : basalt::kernels::verify_window_rows(o.batch, o.spec);
}

/// The MTP drafter drafts alone (no block drafter beside it or in its place), once the drafter is decided.
inline bool mtp_drafts_alone(const Options& o) { return !o.mtp.empty() && o.spec >= 2 && o.dflash2.empty() && o.dmtp.empty(); }

}  // namespace basalt::models::qwen4exp
