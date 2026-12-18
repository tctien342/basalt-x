// src/models/mistral5/kvtier.hpp - the host KV tier of the sparse-attention layers (design: multislot-design.md "KV tier").
//
// What it is. The K/V rows of the 8 SDSA layers (528 bytes a row) live in ONE pinned, mapped host pool shared by the slots (a cell is
// 8 layers of a position, 4,224 bytes; 2M cells = 8.25 GiB). The card keeps what the indexer needs - the fp8 indexer keys, 132 bytes a
// position and layer, which score EVERY earlier position - and a small hit cache of K/V rows a (slot, layer): the first 64
// positions, a ring of the last 4,096 and an LRU of 16,384 rows fetched from the pool. After idx_topk picks a row's 2,048
// positions, kvt_select finds them in the hit cache or fetches the misses (about 60 of 2,048) from the pool by zero-copy loads, and
// sdsa_attend reads the hit cache through the index list it wrote. New rows are written through to the pool by kvt_commit.
//
// Pieces (all new; nothing here touches session*.cpp, model.cpp or sdsa.cu):
//   CellPages    pure page accounting of the pool: which pool page a slot's positions live in (CPU-tested)
//   HostKvPool   the pinned memory itself + CellPages
//   ElasticRows  per (slot, layer) ElasticArray rows of elem_bytes, backed as positions are reached (idx keys, maps, hit-cache rows)
//   Lender       what the session wraps around core::ExpertTier so growth lends the tier's copies and shrink gives them back
//   KvTier       the lot, per model: pool, per-slot card state, staging and scratch, views for the kernels, park / unpark
//   tier_*_bytes the card and host byte arithmetic (pure, CPU-tested)
//
// Threads. One engine thread calls everything that changes state (ensure, trim, park, the kernels' launches), between windows or
// inside one, as the session does. CellPages locks its own mutex so the statistics line can be read from another thread; the
// device-side state (hit caches, maps) is touched only by that thread's stream. Two slots' calls on different streams are
// independent: nothing is shared between slots except the pool pages (disjoint) and the scratch (see KvTier::scratch).
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/models/mistral5/kvtier_kernels.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::models::mistral5 {

struct KvTierConfig {
    TierShape shape;                          ///< the hit cache (sinks 64, ring 4096, lru 16384, top_k 2048, page 4096)
    int layers = 8;                           ///< SDSA layers
    int slots = 4;
    int64_t max_positions = 524288;           ///< a slot's context
    int64_t pool_cells = 2097152;             ///< 2M cells = layers x 2M x 528 = 8.25 GiB pinned
    int stage_rows = 16384;                   ///< the largest commit (a prompt chunk)
    int select_rows = 8;                      ///< the largest kvt_select call (<= lru / top_k)
    int window_rows = 16;                     ///< the rows of a decode window over all segments (the index list's rows, one select launch)
    int64_t union_rows = 131072;              ///< a prompt chunk's union buffer (kvt_union): distinct positions one pass gathers at most (69 MiB)
    int64_t pool_bytes() const { return (int64_t) layers * pool_cells * kTierRowBytes; }
    int64_t max_pages() const { return (max_positions + shape.page_cells - 1) / shape.page_cells; }
};

// ---- the byte arithmetic (pure) ---------------------------------------------------------------------------------------------

constexpr uint64_t kTierIdxRowBytes = 132;   ///< an indexer key: 128 fp8 codes + an fp32 scale (= kIdxRowBytes)

/// Card bytes a slot has when its attention keys bound is `positions` (the backed positions): the indexer keys of every layer,
/// the position -> LRU-row map, and the hit-cache rows (the ring only below sinks + ring, all of it past that). Not counting
/// the fixed per-slot part (tag, stamp, clock, page table): tier_fixed_card_bytes.
///
/// `granule` > 0: each of the 3 x layers arrays of the slot is a core::ElasticArray that backs whole allocation granules (one a step),
/// so each array's bytes round up to it (2 MiB on the 5060 Ti): the real cost of a slot, which at short contexts is the floor of
/// 3 x 8 x one granule = 48 MiB a slot (the map and the idx keys of a 2K context need 0.1-2 MiB an array, the rest of the granule is
/// unused address range's backing). That rounding is by design (an array a (slot, layer) keeps every pointer stable for graphs); the
/// room it wastes is bounded by 24 granules a slot, 192 MiB for four slots.
uint64_t tier_card_bytes(const KvTierConfig& c, int64_t positions, uint64_t granule = 0);
/// The card bytes that do not grow with positions: per slot the tags, stamps and clocks of every layer and the page table, once
/// the staging rows, the position iota, the select scratch, the index list and the counters.
uint64_t tier_fixed_card_bytes(const KvTierConfig& c);
/// What the card would hold at `positions` a slot without the tier: the 8 layers' K/V rows and indexer keys (660 B a position and layer).
uint64_t tier_baseline_card_bytes(const KvTierConfig& c, int64_t positions);

// ---- the pool's pages (pure) ------------------------------------------------------------------------------------------------

/// Which pool page holds each page of positions of each slot. A page is `page_cells` cells (4,096 positions); a slot's pages grow
/// with its positions and are allocated lowest first, so a slot's cells are deterministic and mostly contiguous. Parking moves a
/// slot's pages into a token (the cells stay, owned by the token) and a later adopt gives them to any slot.
class CellPages {
public:
    /// The pages one parked conversation owns, in position order. Move-only; give it back with release() or adopt() (a dropped
    /// token leaks its pages until the pool is reopened).
    struct Parked {
        Parked() = default;
        Parked(const Parked&) = delete;
        Parked& operator=(const Parked&) = delete;
        Parked(Parked&&) = default;
        Parked& operator=(Parked&&) = default;
        std::vector<int32_t> pages;
        bool empty() const { return pages.empty(); }
    };
    struct Stats {
        int64_t total_pages = 0, free_pages = 0, parked_pages = 0;
        std::vector<int64_t> slot_pages;
    };

    bool open(int64_t cells, int page_cells, int slots, int64_t max_positions, std::string& err);
    int page_cells() const { return page_cells_; }
    int slots() const { return slots_; }
    int64_t max_pages() const { return max_pages_; }
    int64_t total_pages() const { return total_pages_; }

    /// Backs positions [0, positions) of `slot` (pages it lacks, lowest free first); false with nothing changed when the pool lacks
    /// them or `positions` is past the slot's context.
    bool ensure(int slot, int64_t positions);
    /// Gives back the slot's pages past `positions` (<= 0: all of them).
    void trim(int slot, int64_t positions);
    /// The slot's backed positions (its pages x page_cells).
    int64_t positions(int slot) const;
    /// The pool cell of position p of the slot, -1 when its page is not backed.
    int64_t cell(int slot, int64_t p) const;
    /// The slot's page table (max_pages entries, -1 for none) copied to `out`; version() changes whenever it does.
    void copy_table(int slot, int32_t* out) const;
    uint64_t version(int slot) const;

    Parked park(int slot);                  ///< the slot's pages move out (the slot is left empty)
    bool adopt(int slot, Parked&& p);       ///< `slot` must hold no pages
    void release(Parked&& p);               ///< the token's pages go free
    Stats stats() const;

private:
    int64_t held_(int slot) const;   // callers hold mu_
    mutable std::mutex mu_;
    int page_cells_ = 0, slots_ = 0;
    int64_t total_pages_ = 0, max_pages_ = 0, parked_ = 0;
    std::set<int32_t> free_;
    std::vector<std::vector<int32_t>> table_;   // [slot][page of positions] -> pool page, -1
    std::vector<uint64_t> version_;
};

// ---- the pinned pool --------------------------------------------------------------------------------------------------------

/// The pinned, mapped memory of the cells and their page accounting.
class HostKvPool {
public:
    /// Where the bytes come from: the default is cudaHostAlloc(Mapped | Portable); a test supplies malloc.
    struct Backing {
        std::function<uint8_t*(size_t bytes, std::string& err)> alloc;
        std::function<void(uint8_t*)> release;
    };
    HostKvPool() = default;
    ~HostKvPool();
    HostKvPool(const HostKvPool&) = delete;
    HostKvPool& operator=(const HostKvPool&) = delete;

    bool open(const KvTierConfig& c, std::string& err, const Backing* backing = nullptr);
    uint8_t* base() const { return base_; }   ///< valid on the host, and on every card (portable, UVA)
    uint64_t bytes() const { return bytes_; }
    int64_t cells() const { return cells_; }
    /// A row (layer, cell) on the host (a checkpoint's copy out, a restore's copy in).
    uint8_t* row(int layer, int64_t cell) const { return base_ + ((uint64_t) layer * (uint64_t) cells_ + (uint64_t) cell) * kTierRowBytes; }
    CellPages& pages() { return pages_; }
    const CellPages& pages() const { return pages_; }

    /// Copies `n` consecutive positions of a slot, one layer, from the pool to `dst` (n x 528 bytes); false if a page is not backed.
    bool copy_out(int slot, int layer, int64_t pos0, int64_t n, uint8_t* dst) const;
    /// And back: rows into the pool (a restore from a host checkpoint).
    bool copy_in(int slot, int layer, int64_t pos0, int64_t n, const uint8_t* src);

private:
    uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    int64_t cells_ = 0;
    Backing backing_;
    CellPages pages_;
};

// ---- elastic card arrays ----------------------------------------------------------------------------------------------------

/// A (slot, layer) grid of core::ElasticArray, each reserving max_rows x elem_bytes of address space and backing a prefix as rows are reached.
/// Growth for a slot is all-or-nothing across layers (a failed ensure leaves every layer as it was).
class ElasticRows {
public:
    bool open(int slots, int layers, uint64_t elem_bytes, int64_t max_rows, std::string& err);
    uint8_t* data(int slot, int layer) const { return arr_[(size_t) slot * layers_ + layer]->data(); }
    int64_t backed_rows(int slot) const { return rows_[(size_t) slot]; }
    /// The device bytes ensure(slot, rows) would add over every layer (granule rounding included).
    uint64_t growth(int slot, int64_t rows) const;
    /// The device bytes the slot's layers back now.
    uint64_t backed_bytes(int slot) const;
    bool ensure(int slot, int64_t rows, uint64_t keep_free, void* stream, std::string& err);
    void trim(int slot, int64_t rows);
    int layers() const { return layers_; }

private:
    int slots_ = 0, layers_ = 0;
    uint64_t elem_ = 0;
    std::vector<std::unique_ptr<core::ElasticArray>> arr_;   // [slot][layer]
    std::vector<int64_t> rows_;                              // [slot] rows backed (requested, not rounded)
};

/// What a grow or a shrink does with the expert tier, supplied by the session (the same dance as Session::grow_positions and
/// trim_positions: the window's experts drained and the tables written, the tier lends what the cells need, takes back what fits).
/// Empty members mean "no tier": growth then only succeeds if the card has the memory.
struct Lender {
    std::function<uint64_t()> keep_free;              ///< ExpertTier::free_floor() (bytes the card keeps free beside new pages)
    std::function<bool(std::string&)> drain;          ///< prompt_end if a path is open, sync, experts()->prompt_begin, sync, tier->settle()
    std::function<void(uint64_t need)> lend;          ///< partial_lend() && lend(need + 64 MiB), else lend_all(); then settle()
    std::function<void()> lend_all;                   ///< lend_all(); settle()
    std::function<void()> restore;                    ///< reclaim(err, true) (warn on failure), grow(), experts()->prompt_begin, sync
    explicit operator bool() const { return (bool) lend; }
};
/// A Lender over a tier with the session's two callbacks (`drain`: the session part of the drain above, before tier->settle();
/// `resume`: experts()->prompt_begin + sync, after reclaim and grow).
Lender make_tier_lender(core::ExpertTier* tier, std::function<bool(std::string&)> drain, std::function<void()> resume);

/// The order KvTier::ensure and trim use the lender in (pure, CPU-tested). lend_and_grow: `grow` as the card stands; if that fails and a
/// lender is given: drain, lend(need()), grow, then lend_all, grow, and restore in every case after a lend (the tier takes back what
/// the growth left free). NotDrained: the drain failed (its message in `err`), nothing lent.
enum class LendGrow { Grown, Failed, NotDrained };
LendGrow lend_and_grow(const Lender* lender, const std::function<uint64_t()>& need, const std::function<bool()>& grow, std::string& err);
/// After a trim: when the card bytes went down, drain and restore so the expert tier takes the room back.
void give_back(const Lender* lender, bool shrank);

// ---- the tier ---------------------------------------------------------------------------------------------------------------

class KvTier {
public:
    KvTier() = default;
    ~KvTier();
    KvTier(const KvTier&) = delete;
    KvTier& operator=(const KvTier&) = delete;

    /// Allocates the pool, the per-slot fixed card state and the shared staging/scratch; reserves the elastic arrays (nothing backed).
    bool open(const KvTierConfig& c, std::string& err);
    const KvTierConfig& config() const { return cfg_; }
    const TierShape& shape() const { return cfg_.shape; }
    HostKvPool& pool() { return pool_; }

    // -- growth. `positions` is the attention keys bound the session uses (Session::keys_of: a power of two), so every position a
    //    kernel can name has its map entry, its indexer key and its pool cell.
    /// Backs the slot's pool cells, then its card arrays (idx keys, map, hit-cache rows), lending the tier through `lender` when the card is short.
    /// All-or-nothing; the page table is uploaded on `stream`.
    bool ensure(int slot, int64_t positions, const Lender* lender, void* stream, std::string& err);
    /// Gives back what lies past `positions` on the card (and in the pool when `host_too`); the tier takes the room back via `lender`.
    void trim(int slot, int64_t positions, bool host_too, const Lender* lender, void* stream);
    uint64_t card_bytes(int slot) const;   ///< the slot's backed elastic card bytes now (what a KvBudget would hold for it)
    /// The card bytes ensure(slot, positions) would add (granule rounding included): what the session asks the expert tier to make room for.
    uint64_t growth(int slot, int64_t positions) const;
    /// The hit cache forgotten and filled for a conversation of `length` positions that sits in the pool (a restore from a checkpoint's rows).
    void refill(int slot, int64_t length, void* stream);

    // -- park: the cells stay in the pool, the card state goes. The indexer keys are NOT in the pool (card only): the session saves
    //    them with its cells_* path before park() and restores them after unpark() (see the integration contract).
    CellPages::Parked park(int slot, const Lender* lender, void* stream);
    /// `length` positions are in the cells; the card is backed for `bound` (the attention keys bound >= length). On failure `cells` holds
    /// the pages again and the slot is empty.
    bool unpark(int slot, CellPages::Parked&& cells, int64_t length, int64_t bound, const Lender* lender, void* stream, std::string& err);
    /// A fresh conversation in the slot: every hit-cache row forgotten (the pool's cells are kept; trim them with trim(slot, 0, true)).
    void reset_cache(int slot, void* stream);

    // -- views for the kernels
    PoolView pool_view(int slot) const;
    LayerCacheView cache(int slot, int layer) const;
    uint8_t* idx_keys(int slot, int layer) const { return idx_.data(slot, layer); }   ///< SdsaCache::idx of the layer (the slot's [positions][132])
    uint8_t* cache_rows(int slot, int layer) const { return rows_.data(slot, layer); }   ///< SdsaCache::kv for sdsa_attend (the hit-cache rows)
    // -- shared, used by one call at a time (windows run one after the other; give each concurrent stream its own KvTier scratch)
    uint8_t* staging() const { return staging_; }           ///< [stage_rows][528]: kv_store's output for kvt_commit
    const int32_t* iota() const { return iota_; }           ///< 0..stage_rows-1, the position array that makes kv_store write staging row r
    int32_t* index_list() const { return index_; }          ///< [max(select_rows, window_rows)][top_k]: kvt_select's output, sdsa_attend's `sel` (a window's segment: its row0 on)
    /// kvt_scratch_bytes(select_rows) for segment `i` of a batched select (kMaxSelSegs of them)
    void* scratch(int i = 0) const { return static_cast<uint8_t*>(scratch_) + (size_t) i * scratch_stride_; }
    /// A prompt chunk's union buffer (kvt_union): bitmap, prefix, meta and `union_rows` rows.
    const UnionBuf& union_buf() const { return union_; }
    TierStats* stats_dev() const { return stats_; }
    TierStats read_stats(void* stream = nullptr) const;     ///< a synchronising copy of the counters
    void clear_stats(void* stream = nullptr);

private:
    bool grow_card(int slot, int64_t positions, uint64_t keep, void* stream, std::string& e);
    void trim_card(int slot, int64_t positions, void* stream);
    void upload_table(int slot, void* stream);
    void reset_meta(int slot, void* stream);

    KvTierConfig cfg_;
    HostKvPool pool_;
    ElasticRows idx_, map_, rows_;
    uint8_t* meta_ = nullptr;       // per slot: [layer][tag, stamp, clock] then the page table
    size_t meta_layer_ = 0, meta_slot_ = 0;
    uint8_t* staging_ = nullptr;
    int32_t* iota_ = nullptr;
    int32_t* index_ = nullptr;
    void* scratch_ = nullptr;
    size_t scratch_stride_ = 0;
    uint8_t* union_mem_ = nullptr;
    UnionBuf union_;
    TierStats* stats_ = nullptr;
    std::vector<int32_t> table_host_;
};

}  // namespace basalt::models::mistral5
