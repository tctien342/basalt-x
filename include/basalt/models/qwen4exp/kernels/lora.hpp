// include/basalt/models/qwen4exp/kernels/lora.hpp - LoRA adapters applied unmerged, per row (`--lora NAME=FILE`).
//
// Each loaded adapter owns one bit of a row's mask (its `--lora` position).  A slot's mask comes with its request
// (`lora=<hex>`) and reaches the verify windows as one mapped u32 per row, so a captured graph serves every mix of
// adapters: a row whose mask has no bit of a module's adapters is left bit-identical.
//
// A module (kind, layer) of adapter i adds to a projection's output rows
//   y[t] += scale_i * B_i (A_i x_t)        x_t the projection's input row, A_i, B_i BF16 or 8-bit (lora_file.hpp version 3), FP32 accumulation,
// after the projection and before anything reads y (for in_proj_a/b: before softplus / sigmoid, for the router: before the
// top-k and the routing softmax).  The head (lm_head) is the module (kHead, -1); its rows take the
// exact head (Verifier::head_keep).  Layer modules run only in "adapter windows" (a separate set of captured graphs
// with the fused paths off, verify.hpp) and in prefill chunks of a slot with them.
#pragma once

#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/model/lora_weights.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct LoraModuleHost {
    int kind = 0;         // lora_file.hpp's Kind
    int layer = -1;       // -1: the head
    int bit = 0;          // the adapter's mask bit
    int rank = 0;
    int in = 0, out = 0;
    float scale = 0.0f;
    std::vector<uint16_t> a, b;   // A rank x in, B out x rank (BF16); empty for an 8-bit module, whose tables are in `x`
    uint32_t n_expert = 0;        // kinds 14 / 15 (the routed experts): n_expert Q8 records (lora_file.hpp xrecord_bytes) in `x`; a / b empty.  The pool
    std::vector<uint8_t> x;       // copies them into the adapter's slice store and drops `x`.  Other kinds: an 8-bit module's tables (q8_bytes).
};

struct LoraHeadHost {    // (the head's module, as the loader hands it over)
    int bit = 0;
    int rank = 0;
    float scale = 0.0f;
    std::vector<uint16_t> a, b;   // A rank x n_embd, B n_vocab x rank (BF16); empty for an 8-bit head, whose tables are in `x`
    std::vector<uint8_t> x;       // (lora_file.hpp q8_bytes)
};

/// The adapters' names in mask-bit order and which bits a request may name.
void lora_register(const std::vector<std::string>& names, uint32_t runnable);
const std::vector<std::string>& lora_names();
uint32_t lora_runnable_mask();
/// `name:r` (runnable) or `name:-` per adapter, comma-separated, for the INFO line; empty without adapters.
std::string lora_info();

// ---- the head ----
/// The head adapters (host copies, once at startup); n_embd / n_vocab are the head's (n_vocab may be unknown: <= 0).
bool lora_head_set(std::vector<LoraHeadHost> adapters, int64_t n_embd, int64_t n_vocab, std::string& err);
/// The bits of the adapters that have a head module (0: none).
uint32_t lora_head_mask();
/// Upload the head tables on the current device (the head's, n_embd x n_vocab); false when the adapters' head is of
/// another width.
bool lora_head_replicate(int64_t n_embd, int64_t n_vocab, std::string& err);
/// Scratch floats a head or layer hook needs for T rows (the widest module's, or pair's: lora_apply_pair), then the
/// in_proj_a/b deltas' 2 x T x out floats (lora_ab_delta).
int64_t lora_head_scratch_floats(int T);
/// The in_proj_a/b deltas' floats inside a lora_head_scratch_floats(T) scratch: alpha's [T][out], then beta's [T][out]
/// (the GDN gate kernels' `ab_da` / `ab_db`).  The hook zeroes them, adds the modules (lora_apply_pair) and a gate kernel
/// adds them before the nonlinearity; a row without the adapter's bit stays zero.
float* lora_ab_delta(float* scratch, int T);
/// logits (T x n_vocab) += the head adapters of each row's mask (row_masks: T u32, GPU-visible), on `stream`.
/// `row_slots` (T u32, GPU-visible): each row's engine slot, indexing the per-slot weight table (null: weights 1.0).
void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream, const uint32_t* row_slots = nullptr);

// ---- per-slot adapter weights (q4n-lorawt) ----
/// One float per adapter per engine slot, `[kLoraWeightSlots][32]` in a fixed device allocation on each card (allocated
/// on first use before any graph captures it; never moved); default 1.0 for every bit.  A row's effective adapter factor
/// is `scale[bit] * weight[slot][bit]`; weight 0 turns the adapter off (its contribution is 0).  The engine sets the
/// slot's row from the request (`lweights=`) at admission/restore; captured graphs keep pointing at the same table.
inline constexpr int kLoraWeightSlots = 64;
/// Make sure `dev`'s table exists (idempotent; called before captures and by the table accessors).  False with `err`.
bool lora_weight_init(int dev, std::string& err);
/// Set slot's 32 weights (null: all 1.0) in the host shadow and every device table (between windows, on the engine thread).
bool lora_weight_set(int slot, const float* weights);
/// The device pointer of `dev`'s table (allocates/initializes from the host shadow on first use; null for a bad device).
const float* lora_weight_table(int dev);
/// The process's host copy of the table (`[slot][bit]`), for the CPU expert tier.
const float* lora_weight_host();

// ---- layer modules ----
/// The layer modules of every runnable adapter (host copies, once at startup).
bool lora_layer_set(std::vector<LoraModuleHost> modules, std::string& err);
/// The bits of the adapters with a layer module in layers [lb, le); lora_kv_mask(): in any layer (they change the K/V:
/// a conversation's profile carries them).
uint32_t lora_layer_mask(int64_t lb, int64_t le);
uint32_t lora_kv_mask();
/// Whether any adapter has the module (kind, layer).
bool lora_module_on(int kind, int64_t layer);
/// The bits of the adapters with a module of one of `kinds` (n of them) in layers [lb, le).
uint32_t lora_kind_mask(const int* kinds, int n, int64_t lb, int64_t le);
/// Upload the modules of layers [lb, le) on the current device (once per device and layer); `bytes`: their tables'
/// size on the device (uploaded now or before).
bool lora_layer_replicate(int64_t lb, int64_t le, std::string& err, uint64_t* bytes = nullptr);
/// ---- the routed experts' slices (kinds 14 / 15; kernels/xlora.hpp).  Not in the VMM image: every expert adapter's slices (one per layer and
/// expert, gate_up + down records) sit in pinned mapped host RAM from the start; each device that computes experts has per adapter a table of
/// slice addresses (fixed address) that points at a VRAM cache slot when the slice is cached, else at the host slice; the cache's slots
/// (`--xlora-cache-mib`, lora_xl_set_cache_mib) are part of the adapter's load bytes on that device (lora_pool_devices / lora_pool_map): granules of
/// that device's LoRA arena (one range per adapter and device), so a card that computes experts without dense modules still has an arena share.
/// The view the window's DmXl is built from, for the device `dev` (registers it on the first call: from then on it counts and caches there);
/// false when no expert adapter is registered.  The tables of an adapter exist from its registration (also unloaded, pointing at the host).
bool lora_xl_args(int dev, XlTables& out);
/// MiB of VRAM slice cache per device and adapter while it is loaded (default 256; 0: every read goes to the host); before the adapters load.
void lora_xl_set_cache_mib(int mib);
/// Round boundary: read (and zero) the tiers' hit counters, plan the promotions; the slices the next lora_xl_apply moves (0: nothing to do).
int lora_xl_prepare();
/// Copy the planned slices into VRAM slots (evicting the least recently hit) and update the tables; no window may be in flight (the engine
/// drains first).  `moved`: slices moved.  On an error the caches are emptied (every slice back on its host address).
bool lora_xl_apply(std::string& err, int* moved = nullptr);
/// The slice pools' size.  A loaded adapter's pool starts at 16 MiB (or the whole cache when smaller; part of its load bytes) and grows toward
/// `--xlora-cache-mib` from the arena's free granules; a load (or another arena owner) that finds the arena short shrinks the pools back toward
/// their minimum, through the reclaim callback of lora_xl_set_reclaim.  The pool is chunks of 8 MiB from `lora_arena_alloc` (owner "xlora"; a slot
/// never straddles two), so a slot's address never changes while its chunk is held; growing and shrinking add and free chunks at the end.
/// Both change tables: no window may be in flight (the engine drains first).  A pinned adapter's pool (mapped before the arena) is fixed.
/// The engine's reclaim: asked to free `bytes_wanted` on a card (drain, lora_xl_shrink); registered with the pool's arena allocations.
void lora_xl_set_reclaim(ArenaReclaim fn);
uint32_t lora_xl_bits();                                              ///< adapters that have expert slices
uint32_t lora_xl_growable();                                          ///< devices with a loaded pool below its cache size (bit per device)
uint64_t lora_xl_grow(int dev, uint64_t keep, std::string& err);      ///< grows the pools on `dev` with free granules, leaving `keep` bytes free; bytes added
uint64_t lora_xl_shrinkable(int dev);                                 ///< bytes the pools on `dev` could give back (above their minimum)
uint64_t lora_xl_shrink(int dev, uint64_t bytes, std::string& err);   ///< gives back about `bytes` (the last slots go: the coldest); bytes returned to the arena
uint64_t lora_xl_pool_bytes(int dev);                                 ///< the pools' mapped bytes on `dev`
/// "CUDA0 H hits M misses (P% miss), CUDA1 ..." since the last call: the flagged entries the slice caches served / read from the host.
std::string lora_xl_round_stats();
/// JSON array, one object per (adapter bit, device): slots, used, hits, misses, promotions, evictions.
std::string lora_xl_status();
/// The bits of `mask` with a module in layers [lb, le) (the routed experts' apart) whose tables are not ready on `dev`: the
/// card never registered that layer (no lora_layer_replicate of it there), or the pool has them unmapped.  lora_apply must
/// not run there for those bits.
uint32_t lora_missing_on(int dev, uint32_t mask, int64_t lb, int64_t le);
/// Scratch floats lora_apply needs for T rows (every module's; 0 without layer modules).
int64_t lora_scratch_floats(int T);

enum LoraInput : int {
    kLoraInF32 = 0,       // x: T x in float
    kLoraInF16 = 1,       // x: T x in FP16 bits
    kLoraInSwiglu = 2,    // silu(x) * x2, both T x in float (the shared expert's down projection input)
};
/// Rows up to which a launch may take the window kernels (one warp per A row over tiles of rows; the verify windows and short
/// prompt chunks).  They sum an A row in another order than the row kernels (one block a row), so the same row got other
/// bits from a chunk of 60 rows than from one of 199.
inline constexpr int kLoraWindowMaxT = 64;
/// Whether a launch of T rows takes the window kernels: `rows_only` (a decision's read, whose rows must not depend on the rows
/// that share their run) never does.  (The kernels also need aligned, equal-width inputs.)
inline bool lora_window_path(int T, bool rows_only) { return !rows_only && T <= kLoraWindowMaxT; }

/// y (T x out) += the module's adapters on each row: row_masks (T u32, GPU-visible) or, when null, `uniform` for every
/// row (a prefill chunk is one slot).  No-op for a module no adapter has; throws when its tables are not on the device.
/// `rows_only`: the row kernels whatever T (lora_window_path).  `ldy`: y's row stride in floats (0: the module's width; the
/// prompt path adds in_proj_a/b onto its [T][2 x value heads] alpha|beta rows).
void lora_apply(int kind, int64_t layer, const void* x, const float* x2, int input, float* y, int T,
                const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only = false,
                int ldy = 0, const uint32_t* row_slots = nullptr, const float* uniform_w = nullptr);
/// lora_apply onto BF16 rows y (the prompt path's projection outputs): each element is read, added to and rounded back to BF16.
/// `uniform_w` (32 floats, prefill chunks): the weights when `row_masks == nullptr`; null: all 1.0.
void lora_apply_bf16(int kind, int64_t layer, const void* x, const float* x2, int input, uint16_t* y, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only = false,
                     const float* uniform_w = nullptr);
/// lora_apply of two modules that read the same FP32 rows x (k + v, GDN qkv + z, GDN a + b, shared gate + up) in one launch pair
/// (scratch: lora_head_scratch_floats).  A window of at most 64 rows takes one warp per A row over tiles of rows;
/// a longer chunk, each module's row kernels.
void lora_apply_pair(int kind0, float* y0, int kind1, float* y1, int64_t layer, const float* x, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, int ldy = 0,
                     const uint32_t* row_slots = nullptr, const float* uniform_w = nullptr);

// ---- the adapter pool (`--lora-lazy`) ----
// Without the pool every adapter's tables are uploaded once per device at the start and stay.  With it each adapter owns, per device
// that runs its modules, ONE reserved virtual range (cuMemAddressReserve; no VRAM) that every ModParams pointer of the
// adapter points into for the adapter's lifetime, so the kernel parameters captured in graphs stay valid across a load and an unload:
// a load backs the range (cuMemCreate + map) and copies the host tables in, an unload unmaps it.  A kernel reads an
// adapter's tables only for the rows whose mask has its bit (the engine admits a bit only while it is mapped).  The host
// copies stay in RAM for every registered adapter.  All calls below run on the engine thread at a quiescent round boundary,
// except lora_pool_enable / lora_pool_boot / lora_pool_seal (the start).
/// Pooled tables; call before lora_head_set / lora_layer_set.  `r_cap`: the packed rank (sum of the adapters' ranks of one module,
/// or of two that share an input) the scratch is sized for; `ab_v`: the width of the in_proj_a/b deltas (value heads).
void lora_pool_enable(int r_cap, int ab_v);
bool lora_pool_enabled();
/// The bits whose tables are mapped as their device's modules arrive (lora_layer_replicate / lora_head_replicate): the pinned ones.
void lora_pool_boot(uint32_t mask);
/// After the start's lora_head_set / lora_layer_set: fixes each adapter's table layout, the scratch width (the widest packed rank, at
/// least `r_cap`) and what a later ADD may bring (layer modules only when the start had some, a head only when it had one).
void lora_pool_seal();
struct LoraDevBytes {
    int dev = -1;
    uint64_t bytes = 0;    // the adapter's tables on `dev`, rounded up to the VMM granularity (what a load takes there)
    uint64_t mapped = 0;   // of which backed now
    uint64_t xl = 0;       // of `bytes`: the routed experts' VRAM slice cache (whole granules; carved from the arena like the tables)
};
/// The devices that run modules of `bit` with their bytes (empty before the stages have registered their layers).
std::vector<LoraDevBytes> lora_pool_devices(int bit);
/// The arena (`--lora-arena-mib`): `dev`'s share of physical memory the pool holds once, so a load never takes room from anything else.
/// lora_arena_carve holds `want` bytes there (rounded up to the granularity; the pinned adapters' tables already mapped count as part of
/// it) and returns the arena's total (0 and `err` on failure; a short driver answer gives a smaller one with `err` set).  From then on
/// lora_pool_map takes granules from it and lora_pool_unmap gives them back; a load that does not fit is refused.  Idempotent.
uint64_t lora_arena_carve(int dev, uint64_t want, std::string& err);
struct LoraArena {
    bool on = false;
    uint64_t total = 0;    // the arena's bytes (pinned + loaded tables + free + graphs)
    uint64_t free = 0;     // granules nothing uses
    uint64_t graphs = 0;   // bytes handed to the driver for adapter-window graphs
    uint64_t external = 0; // other owners' allocations and graph charges (arena.hpp)
    uint64_t borrowed = 0; // of `total`: granules taken from the expert cache (serve/lora_borrow.cpp)
};
LoraArena lora_arena_state(int dev);
/// The arena of `dev` grows by granules of memory the expert cache just let go (`bytes`, counted as borrowed), and gives free granules of the
/// borrowed part back to the driver (at most `bytes`).  Both return the bytes moved.
uint64_t lora_arena_grow(int dev, uint64_t bytes);
uint64_t lora_arena_give_back(int dev, uint64_t bytes);
/// Adapter-window graphs of `dev` hold `bytes` now (the engine's count of them times their charge): the difference to the last call
/// is taken from or given back to the arena's free granules.  False (nothing taken) when a growth does not fit.  No-op without the arena.
bool lora_arena_graphs(int dev, uint64_t bytes);
/// Whether the arena of `dev` could hold graphs of `bytes` in all (its free granules plus what the graphs already hold).  True without the arena.
bool lora_arena_fits_graphs(int dev, uint64_t bytes);
/// Back and fill `bit`'s tables on `dev` (the current device); false with `err` when the device lacks the memory (nothing stays mapped
/// of this call).  Idempotent.  `tables` false: only the routed experts' slice cache, for a card whose module tables only the prompt split reads
/// (lora_missing_on then keeps reads with this adapter off that card).
bool lora_pool_map(int bit, int dev, std::string& err, bool tables = true);
/// Unmap `bit`'s tables on `dev` (the current device).  The caller has drained every stream that may read them.
bool lora_pool_unmap(int bit, int dev, std::string& err);
/// Hot ADD: register a new adapter's modules (the head as kind 0, layer -1) under the free `bit` (a retired bit that
/// lora_pool_forget has freed, or a never used one).  Changes the module layouts (offsets, widths, masks): the caller drops every
/// captured graph that carries a LoRA hook afterwards, also when this fails (`changed` says the layouts moved).  Refused (nothing
/// changed) for modules the stages cannot take (see lora_pool_seal) or a packed rank over the scratch's.
bool lora_pool_add(std::vector<LoraModuleHost> modules, int bit, std::string& err, bool& changed);
/// A retired adapter's end: unmap everything, free its ranges, drop its host copy.  The layouts stay as they are (graphs that carry them
/// never see the bit again) until lora_pool_add reuses a bit.
void lora_pool_forget(int bit);
/// How many modules `bit` has and their kinds, comma-separated (the LORA status).
int lora_pool_modules(int bit, std::string& kinds);
/// Whether layer `l` (-1: the head) is run on some device (a hot ADD's reach).
bool lora_pool_serves(int64_t layer);

}  // namespace basalt::kernels
