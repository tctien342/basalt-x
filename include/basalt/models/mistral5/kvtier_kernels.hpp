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
/// The most rows one kvt_select call takes: lru / top_k (every distinct miss of the call must find a victim).
inline int kvt_max_rows(const TierShape& s) { return s.lru / s.top_k; }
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

/// Forgets every cached row of a position >= from_pos (a rewind, a fork, a trim): tag -1, LRU stamp 0.
void kvt_truncate(int32_t from_pos, const TierShape& s, const LayerCacheView& c, void* stream);
/// Resets every row's tag to -1, the LRU's stamps and the clock to 0 (a fresh or dropped cache).
void kvt_reset(const TierShape& s, const LayerCacheView& c, void* stream);

/// Fills the sinks and the ring for a context of `positions` positions from the pool (a restored or unparked slot, a fresh
/// cache over existing cells): positions 0..sinks-1 and max(sinks, positions - ring)..positions-1.
void kvt_refill(int64_t positions, int layer, const TierShape& s, const PoolView& pool, const LayerCacheView& c, TierStats* stats,
                void* stream);

}  // namespace basalt::models::mistral5
