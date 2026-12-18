// src/models/mistral5/state_layout.hpp - what a conversation's checkpoint and parked cells hold, as pure arithmetic (no GPU):
// the sizes the engine reserves, the head's bytes, and the notes embedding's scratch. Session::running_state / save_cells /
// embed lay their buffers by these; tests/models/mistral5/state_test.cpp holds them to the geometry.
#pragma once

#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5 {

// ---- a checkpoint: the running state at one position (what cannot be rewound)

/// The host part of a checkpoint: where the MTP block's caches stand (its rows below it are written; the row before it
/// is the state in `h_last_`) and whether the session has the MTP block (a checkpoint is not taken across that).
constexpr size_t kStateHeadBytes = 16;
struct StateHead {
    int64_t mtp_next = 0;
    int64_t has_mtp = 0;
};
inline void put_state_head(std::vector<uint8_t>& out, const StateHead& h) {
    out.assign(kStateHeadBytes, 0);
    std::memcpy(out.data(), &h.mtp_next, 8);
    std::memcpy(out.data() + 8, &h.has_mtp, 8);
}
inline StateHead get_state_head(const uint8_t* p) {
    StateHead h;
    std::memcpy(&h.mtp_next, p, 8);
    std::memcpy(&h.has_mtp, p + 8, 8);
    return h;
}

/// Floats of the DeltaProduct layers' kept states, their convolution histories, and the row before the MTP's next one.
inline size_t gdp_state_floats(const Geometry& g) {
    return (size_t) g.gdp_layers() * (size_t) g.gdp.heads * kGdpV * kGdpK;
}
inline size_t gdp_conv_floats(const Geometry& g) {
    return (size_t) g.gdp_layers() * (size_t) (g.gdp.conv - 1) * (size_t) g.gdp.conv_cols();
}
/// The bytes of a checkpoint (head and regions): the same at every position.
inline size_t running_state_bytes(const Geometry& g) {
    return kStateHeadBytes + (gdp_state_floats(g) + gdp_conv_floats(g) + (size_t) g.n_embd) * sizeof(float);
}

// ---- parked cells: the positional state below a position, one entry a sparse-attention layer (the MTP block's last)

/// ConversationKv::format of a layer's cells: the release's FP8 rows, int8 rows, or the MTP block's BF16 rows.
inline int cell_format(KvFmt f) { return f == KvFmt::Fp8 ? 1 : f == KvFmt::Int8 ? 4 : 3; }
/// Bytes of one position's cells over every layer: the sparse attention's rows and indexer keys, then the MTP block's.
inline size_t cell_bytes_a_position(const Geometry& g, KvFmt kv, bool mtp) {
    size_t n = (size_t) g.sdsa_layers() * (kv_row_bytes(kv) + kIdxRowBytes);
    if (mtp) n += kv_row_bytes(KvFmt::Bf16) + kIdxRowBytes;
    return n;
}

/// The device bytes ONE session's elastic caches back at `positions` positions: every cache is an own core::ElasticArray backed in whole
/// allocation granules (`granule`, 0: no rounding), so each array's bytes round UP. (Sparse layers: a row array and an indexer-key array
/// each; the MTP block's two; `tiered`: only the MTP block's, the sparse layers' are the host KV tier's.) Session::grow_positions counts
/// exactly this against the KV budget, so a cap meant to hold a slot at its context must be at least this, not positions x cell_bytes.
inline uint64_t cell_span_bytes(const Geometry& g, KvFmt kv, bool mtp, int64_t positions, uint64_t granule, bool tiered = false) {
    if (positions <= 0) return 0;
    const auto up = [&](uint64_t n) { return granule > 0 ? (n + granule - 1) / granule * granule : n; };
    uint64_t n = 0;
    if (!tiered) n += (uint64_t) g.sdsa_layers() * (up((uint64_t) positions * kv_row_bytes(kv)) + up((uint64_t) positions * kIdxRowBytes));
    if (mtp) n += up((uint64_t) positions * kv_row_bytes(KvFmt::Bf16)) + up((uint64_t) positions * kIdxRowBytes);
    return n;
}

/// The KV budget (--kv-pool-mib, 0: none) of `slots` slots at `context`: the request clamped to what the slots can ever back at the whole
/// context, granule rounding included (a cap below one slot's own span at its context would refuse the slot's last growth step: "818 MiB of
/// the pool's 804 MiB" at 131,072 positions and one slot, with 804.5 MiB the unrounded figure).
inline uint64_t kv_pool_cap(uint64_t requested_mib, int slots, const Geometry& g, KvFmt kv, bool mtp, int64_t context, uint64_t granule) {
    if (requested_mib == 0) return 0;
    return std::min<uint64_t>(requested_mib << 20, (uint64_t) slots * cell_span_bytes(g, kv, mtp, context, granule));
}

// ---- EMB: the notes embedding's own scratch (the live conversation's buffers are not touched)

/// The most tokens of an EMB text (--embed-cap's own limit).
constexpr int64_t kEmbedMaxCap = 1024;
/// A text shorter than this is padded to it with its last token (the prompt path runs more than a window's rows; the rows
/// after the text do not change the ones before it, and only the text's rows are pooled).
constexpr int kEmbedMinRows = kRows + 1;
/// The positions of the scratch caches for texts of at most `cap` tokens: a power of two from 1,024 (the attention reads
/// keys in such a bound, Session::keys_of).
inline int64_t embed_positions(int64_t cap) {
    int64_t k = 1024;
    while (k < std::max<int64_t>(cap, kEmbedMinRows)) k <<= 1;
    return k;
}
/// The device bytes of the scratch: the kept state and history of the DeltaProduct layers and the sparse attention's caches.
inline uint64_t embed_scratch_bytes(const Geometry& g, KvFmt kv, int64_t cap) {
    return (uint64_t) (gdp_state_floats(g) + gdp_conv_floats(g)) * sizeof(float) +
           (uint64_t) embed_positions(cap) * (uint64_t) cell_bytes_a_position(g, kv, false);
}

}  // namespace basalt::models::mistral5
