// include/basalt/models/mistral5/kvtier_kernels.hpp - the host KV tier's device side (src/models/mistral5/kvtier.hpp is the host
// side and has the design). A sparse-attention layer's K/V rows live in a pinned, mapped host pool; the card keeps, per (slot,
// layer), a hit cache of rows: the first `sinks` positions, a ring of the last `ring` positions, and `lru` rows fetched from the
// pool. Every device pointer below is device memory except `PoolView::base`, which is the pool's device-visible address.
//
// A cache row index is what the attention reads: sdsa_attend over SdsaCache{kv = LayerCacheView::rows} with `sel` =
// the index list kvt_select writes needs no change. A row that holds position p of a short context (p < sinks + ring) sits at
// row p (the ring is laid out so), so the attention's own "keys 0..pos" of a row with at most top_k keys reads the right rows.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define KVT_HD __host__ __device__
#else
#define KVT_HD
#endif

namespace basalt::models::mistral5 {

constexpr int kTierRowBytes = 528;   ///< one layer's row of a position: K and V codes (2 x 256) and 4 fp32 scales (= kv_row_bytes(Fp8))

/// The geometry of a hit cache (all layers and slots alike).
struct TierShape {
    int sinks = 64;       ///< the first `sinks` positions are kept for good (rows 0..sinks-1)
    int ring = 4096;      ///< the last `ring` positions from `sinks` on (rows sinks..sinks+ring-1): position p >= sinks at row sinks + (p - sinks) % ring
    int lru = 16384;      ///< rows for positions fetched from the pool, least recently used replaced first
    int top_k = 2048;     ///< selected positions a row
    int page_cells = 4096;   ///< the pool's page, a power of two
    KVT_HD int rows() const { return sinks + ring + lru; }
};

/// The pool as a kernel sees it: layer-major planes of `cells` cells, a row 528 bytes: row (layer, cell) at base + (layer * cells + cell) * 528.
/// A position's cell is page_table[p / page_cells] * page_cells + p % page_cells (page_table < 0: the page is not backed).
struct PoolView {
    uint8_t* base = nullptr;
    int64_t cells = 0;
    const int32_t* page_table = nullptr;   ///< the slot's, [pages] on the card
    int32_t pages = 0;                     ///< entries of page_table (positions at or past pages * page_cells have no cell)
};

/// One (slot, layer)'s hit cache.
struct LayerCacheView {
    uint8_t* rows = nullptr;       ///< [shape.rows()][528]; backed as far as the context needs (kvt_rows_for)
    int32_t* tag = nullptr;        ///< [shape.rows()] the position a row holds, -1 none
    uint32_t* stamp = nullptr;     ///< [shape.lru] the call that last used an LRU row (0: never)
    int32_t* map = nullptr;        ///< [map_positions] position -> LRU row (valid only while tag[row] == position); backed by the caller
    uint32_t* clock = nullptr;     ///< [1] the calls so far on this cache
    int64_t map_positions = 0;
};

/// What kvt_select counts (device counters, summed over calls; one set a tier).
struct TierStats {
    unsigned long long calls, entries, sink_hits, ring_hits, lru_hits, miss_entries, fetched_rows, errors;
};

/// Scratch bytes of kvt_select for `rows` rows (a cache's shape): owners and victims, int32 each.
size_t kvt_scratch_bytes(int rows, const TierShape& s);
/// The most rows one kvt_select call takes: lru / top_k (every distinct miss of the call must find a victim); the kernel's block also
/// holds at most kSelEntries entries (1,024 threads x 16) and kSelMaxLru LRU rows, which the host check of kvt_select enforces.
constexpr int kSelEntries = 16384;
constexpr int kSelMaxLru = 16384;
inline int kvt_max_rows(const TierShape& s) { return (s.lru < kSelEntries ? s.lru : kSelEntries) / s.top_k; }
/// The rows of the hit-cache buffer the context needs backed: all positions fit in the ring below sinks + ring, past it also the LRU.
inline int64_t kvt_rows_for(int64_t positions, const TierShape& s) {
    return positions <= s.sinks + s.ring ? positions : (int64_t) s.rows();
}

/// Writes `rows` just-stored rows (staging[r] = the quantised row of position pos[r], as kv_store leaves it in a scratch cache
/// whose position array is 0..rows-1) to the pool (the write-through) and to the hit cache (sink row, or ring row with its tag).
/// pos[] must be consecutive and ascending (a window or a chunk): a ring row several rows of the call map to takes the last.
void kvt_commit(const uint8_t* staging, const int32_t* pos, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, TierStats* stats, void* stream);

/// The classify + gather of one call (a slot's segment, one layer): for every row r (position pos[r]) and entry i < min(pos[r] + 1,
/// top_k): the position p = sel[r][i] (pos[r] + 1 > top_k) or i, found in the sinks, the ring or the LRU, else fetched from the
/// pool into the LRU's least recently used rows. out_idx[r * top_k + i] = the hit-cache row of p. Deterministic: the same
/// state and selections give the same index list and the same cache. rows <= kvt_max_rows. `scratch`: kvt_scratch_bytes.
void kvt_select(const int32_t* pos, const int32_t* sel, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, int32_t* out_idx, void* scratch, TierStats* stats, void* stream);

/// One segment (a slot's rows) of a batched select: its inputs and its own cache and scratch. Segments of one launch must be different
/// caches (different slots) and have their own `out_idx` and `scratch` (kvt_scratch_bytes(rows)).
struct KvtSelSeg {
    const int32_t* pos = nullptr;   ///< [rows] the rows' positions
    const int32_t* sel = nullptr;   ///< [rows][top_k] the indexer's selection
    int rows = 0;                   ///< <= kvt_max_rows
    PoolView pool;
    LayerCacheView cache;
    int32_t* out_idx = nullptr;     ///< [rows][top_k]
    void* scratch = nullptr;
};
constexpr int kMaxSelSegs = 8;
/// kvt_select over up to kMaxSelSegs segments (`n`; more are launched in groups) with ONE launch: a thread block each, so the segments
/// run side by side on different multiprocessors. No host synchronisation; every argument is by value or a stable pointer (capturable).
/// The result of each segment is what kvt_select gives for it alone.
void kvt_select_batch(const KvtSelSeg* segs, int n, int layer, const TierShape& s, TierStats* stats, void* stream);
/// Which select kernel kvt_select and kvt_select_batch launch: 1 = the first kernel, a launch a segment; 2 = the rewritten schedule, one
/// launch over the segments (both GPU-verified); 3 = version 2 with the pool fetch split into a second launch of many blocks a segment
/// (fetch_kernel: one block reads the pool at ~1.7 GB/s, the link takes ~5). All give the same index lists and caches bit for bit. Read
/// once from MISTRAL5_KVT_SELECT (unset or not 2/3: 1); set it before a graph is captured (a captured graph keeps the kernel it saw).
int kvt_select_version();
void kvt_set_select_version(int v);   ///< (the GPU test's arms)

/// The chunk path (a prompt chunk's rows, far more than kvt_max_rows): instead of a hit cache the union of every selected position of the
/// rows is gathered ONCE from the pool into `union_rows` (a row of the union per distinct position, in position order) and `sel` is
/// rewritten in place to the union's row of each entry (an entry past a row's keys gets 0): sdsa_attend over SdsaCache{kv = union_rows}
/// reads the right rows. `UnionBuf` is the tier's scratch (kvt_union_bytes). Returns by the device word `meta` (UnionMeta) how many
/// distinct positions the rows selected; when that is more than `capacity` rows nothing is gathered and `sel` is left as it was.
struct UnionBuf {
    uint32_t* bitmap = nullptr;    ///< [words] one bit a position
    uint32_t* prefix = nullptr;    ///< [words] the union rows before each word
    int32_t* meta = nullptr;       ///< [2]: distinct positions (nu), 1 when nu > capacity
    uint8_t* rows = nullptr;       ///< [capacity][528]
    int64_t words = 0;             ///< bitmap words (positions / 32, rounded up)
    int64_t capacity = 0;          ///< rows of `rows`
};
size_t kvt_union_bytes(int64_t positions, int64_t capacity);
/// Bitmap + prefix words for positions < `keys`, row bytes, gather, remap. `rows` rows at pos[], their selections `sel` [rows][top_k].
void kvt_union(const int32_t* pos, int32_t* sel, int rows, int layer, const TierShape& s, const PoolView& pool, const UnionBuf& u,
               int64_t keys, void* stream);

/// Forgets every cached row of a position >= from_pos (a rewind, a fork, a trim): tag -1, LRU stamp 0.
void kvt_truncate(int32_t from_pos, const TierShape& s, const LayerCacheView& c, void* stream);
/// Resets every row's tag to -1, the LRU's stamps and the clock to 0 (a fresh or dropped cache).
void kvt_reset(const TierShape& s, const LayerCacheView& c, void* stream);

/// Fills the sinks and the ring for a context of `positions` positions from the pool (a restored or unparked slot, a fresh
/// cache over existing cells): positions 0..sinks-1 and max(sinks, positions - ring)..positions-1.
void kvt_refill(int64_t positions, int layer, const TierShape& s, const PoolView& pool, const LayerCacheView& c, TierStats* stats,
                void* stream);

}  // namespace basalt::models::mistral5
