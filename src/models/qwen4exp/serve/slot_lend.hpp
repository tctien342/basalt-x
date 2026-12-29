// src/models/qwen4exp/serve/slot_lend.hpp - the shelf of a lent slot (slot lending, Engine::slot_lend): pinned RAM that holds the part of a
// slot's VRAM state that is authoritative while its range is unmapped.  Pure arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The cells of pooled indexer keys slot 0 keeps mapped with --exp slot_sparse=1 while it holds no conversation (about 4 MiB): enough for the
/// start's warm-up reads, so the first grow, which notes the VRAM the start left free (Engine::kv_fit), comes after the start.
inline constexpr int64_t kSlot0Cells = 4096;

/// The VRAM (MiB) a wake and the cache's regrow leave free at most (less when the start left less): what the engine allocates between two
/// of them without asking for room, such as a new row count's window graphs and the expert lists' tables. The next wake or regrow makes it whole again.
inline constexpr int64_t kLendKeepMib = 256;

/// The pooled indexer rows a slot holds for `pos` positions: one per idx_block cells, and the spare row of the partial block, at most
/// `max_rows` (the layer's allocation).
inline int64_t shelf_pooled_rows(int64_t pos, int64_t idx_block, int64_t max_rows) {
    if (pos <= 0 || idx_block <= 0) return 0;
    const int64_t rows = pos / idx_block + 1;
    return rows < max_rows ? rows : max_rows;
}

/// What the shelf holds: the running state's regions (GDN rows, PLE history, each QSA layer's indexer tail, dead keys and block
/// position: `running_bytes`) and `qsa_layers` layers' pooled rows of `row_bytes` each.  The K/V pages never move: they are in the shared
/// host pool, and the slot keeps its lease.
inline size_t shelf_bytes(size_t running_bytes, int64_t qsa_layers, size_t row_bytes, int64_t pos, int64_t idx_block, int64_t max_rows) {
    return running_bytes + (size_t) qsa_layers * row_bytes * (size_t) shelf_pooled_rows(pos, idx_block, max_rows);
}

}  // namespace basalt::models::qwen4exp::serve
