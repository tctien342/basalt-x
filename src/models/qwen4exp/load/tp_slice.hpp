#pragma once
// src/models/qwen4exp/load/tp_slice.hpp - the tensor-parallel halves of a core layer's dense weights: under TP card h of 2 holds
// half of every core layer (12..27), and this says which tensors of a layer are cut, along which axis and in which runs, and
// copies the half out of the host bytes of the whole tensor. Host only, no CUDA; the cuts of a GDN layer are
// gdn_head_split.hpp's (key heads [h * h_k / 2, + h_k / 2)), a QSA layer's follow its KV heads, the shared expert's its ff rows.
//
// A tensor is a matrix of `rows` rows of `row_len` values (ne1 rows of ne0; a vector has ne1 == 0 and is ne0 rows of 1).
// A row slice keeps whole rows, with their per-row scale if the store has one; a column slice keeps the same columns of every
// row and ALL the row scales, so the two cards' partial dot products add up to the whole one (to summation order).
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

/// How a tensor is stored in the pack: the codes of every row, then (I8Row, Fp8Row) one scale per row in a second plane.
enum class TpStore { I8Row, Fp8Row, Bf16, F32 };   ///< int8 + fp32 scale, E4M3FN + bf16 scale, bf16, f32
enum class TpClass { SlicedRows, SlicedCols, Replicated };
/// Which cut a tensor takes (None: replicated).
enum class TpSplit {
    None,
    GdnQkv,      ///< rows: qkv / conv1d channels, key-head runs
    GdnVheadS,   ///< rows: z, one run per value-head group (s rows a head)
    GdnVhead1,   ///< rows: alpha, beta, dt, a (a row a head)
    GdnOut,      ///< columns: the out projection's value-head runs
    AttnQ,       ///< rows: the {q, gate} blocks of the card's query heads
    AttnKv,      ///< rows: the K or V rows of the card's KV heads
    AttnOut,     ///< columns: the card's query heads' outputs
    FfRows,      ///< rows: shared gate / up
    FfCols,      ///< columns: shared down
};
inline TpClass tp_class(TpSplit s) {
    switch (s) {
        case TpSplit::None: return TpClass::Replicated;
        case TpSplit::GdnOut:
        case TpSplit::AttnOut:
        case TpSplit::FfCols: return TpClass::SlicedCols;
        default: return TpClass::SlicedRows;
    }
}

constexpr int kTpCards = 2;

/// The widths the cuts need, from the active Shape.
struct TpGeom {
    int embd = 0, hc_lr = 0, idx_dim = 0, ff = 0, n_expert = 0;
    int h_k = 0, h_v = 0, s = 0, d_conv = 0;   ///< GDN key heads, value heads, head size, conv taps
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    /// the layer's hyper-connection width: 4 streams of embd
    int hc_width() const { return 4 * embd; }
    /// whether both cards can take an equal part of every cut
    bool even() const { return h_k % 2 == 0 && h_v % h_k == 0 && n_head_kv % 2 == 0 && n_head % n_head_kv == 0 && ff % 2 == 0; }
};
/// Qwen4-35B-A3B's (256 experts, 2 KV heads); the other widths are the Shape's.
TpGeom tp_geom(const Shape& sh, int n_head_kv = 2, int n_expert = 256);

/// QSA layers are every fourth one (15, 19, 23, 27 of the core), the rest GDN.
inline bool tp_is_qsa(int layer) { return layer % 4 == 3; }

struct TpTensor {
    std::string name;   ///< as the pack names it
    TpStore store = TpStore::F32;
    int64_t ne0 = 0, ne1 = 0;   ///< row length, rows (0: a vector of ne0)
    TpSplit split = TpSplit::None;
    TpClass cls() const { return tp_class(split); }
    int64_t rows() const { return ne1 > 0 ? ne1 : ne0; }
    int64_t row_len() const { return ne1 > 0 ? ne0 : 1; }
    size_t code_bytes() const;     ///< bytes a value takes in the codes plane
    size_t scale_bytes() const;    ///< bytes a row takes in the scales plane (0: none)
    uint64_t bytes() const { return (uint64_t) rows() * ((uint64_t) row_len() * code_bytes() + scale_bytes()); }
};

/// Every tensor of one core layer's dense weights, by pack name, with the cut it takes. A projection that the pack holds in two
/// stores (the indexer's: bf16 and an int8 copy) is listed once for each. The routed experts are not among them.
std::vector<TpTensor> tp_layer_tensors(const TpGeom& g, int layer);

/// One card's part of a tensor: the shape it packs to and, for a cut, the row or column runs of the whole it takes, in order.
struct TpHalf {
    bool ok = false;   ///< false: the widths do not fit the cut (`why` says which)
    std::string why;
    TpTensor t;        ///< the half: same name, store and split, its own shape
    std::vector<basalt::core::GdnRun> runs;   ///< empty for a replicated tensor
};
TpHalf tp_half(const TpGeom& g, const TpTensor& whole, int card);

/// Packs the half out of the whole tensor's planes (`scales` null when the store has none) into the half's planes, which
/// hold half.t.bytes() between them: codes_out half.t.rows() * row_len() * code_bytes(), then scales_out rows * scale_bytes().
void tp_apply(const TpTensor& whole, const TpHalf& half, const void* codes, const void* scales, void* codes_out, void* scales_out);

}  // namespace basalt::models::qwen4exp
