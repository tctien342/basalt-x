// include/basalt/models/qwen4exp/lora_file.hpp - a LoRA adapter as the engine reads it (`--lora NAME=FILE`), host only.
//
// The bridge converts a PEFT adapter (adapter_config.json + adapter_model.safetensors) into this file
// (serve/engine/lora.py): every module already in the pack's tensor order (the GDN value-head permutation applied),
// alpha / r times the configured strength folded into `scale`, A and B as BF16.  Little-endian:
//
//   "BSLTLORA"  u32 version (1)  u32 module count
//   per module: u32 kind  i32 layer (-1 for the head)  u32 rank  u32 in  u32 out  f32 scale
//               A  rank x in   BF16, row-major
//               B  out x rank  BF16, row-major
//
// Version 2 adds the routed experts' modules (kinds 14 / 15: `experts.gate_up_proj` in = hidden, out = 2 x expert width; `experts.down_proj`
// in = expert width, out = hidden): after the header `u32 n_expert`, then n_expert records, expert-major, each
//               A  int8 [rank][in] row-major | A scales f16 [rank][in/32] (Q8_0 blocks of 32 along `in`) |
//               B  int8 [out][rank]          | B scales f32 [out] (one per row)
// (xrecord_bytes; `in % 32 == 0`, `rank % 16 == 0`, `out % 4 == 0`).  The delta of expert e on x is
// scale * (Bq_e * Bd) @ ((Aq_e * Ad) @ x), see kernels/xlora.hpp.  A file without those kinds stays version 1.
//
// Version 3 is an adapter stored at 8 bits: every module but kinds 14 / 15 (those stay as in version 2) holds, after its header, the tables
// an expert record has, for the one module, with each part padded to 16 bytes so the card can hold the same bytes (q8_bytes; `in % 32 == 0`):
//               A  int8 [rank][in] | A scales f16 [rank][in/32] || B  int8 [out][rank] || B scales f32 [out] ||
//
// The delta of a module on an input row x is  y += scale * B (A x).  A kind the engine does not run yet makes the
// adapter not runnable (it is listed, a request for it is refused); an unknown kind or a malformed file is a load error.
// in_proj_a / in_proj_b (the GDN gates' inputs, one value per value head) and the router (mlp.gate, one logit per
// expert) are modules like the others: their delta is added before the gate nonlinearity / the top-k reads the rows.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::lora {

enum Kind : uint32_t {
    kHead = 0,     // lm_head / output.weight
    kQ = 1, kK = 2, kV = 3, kO = 4,                                // full-attention q/k/v/o_proj
    kGdnQkv = 5, kGdnZ = 6, kGdnA = 7, kGdnB = 8, kGdnOut = 9,     // linear attention in_proj_qkv/z/a/b, out_proj
    kShGate = 10, kShUp = 11, kShDown = 12,                        // shared_expert gate/up/down_proj
    kRouter = 13,                                                  // mlp.gate: the router's expert logits
    kExpGateUp = 14, kExpDown = 15,                                // routed experts' gate_up_proj / down_proj (version 2, Q8 records)
    kKindCount = 16,
};

inline const char* kind_name(uint32_t k) {
    static const char* const names[kKindCount] = {"lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
                                                  "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                                                  "shared_expert.gate_proj", "shared_expert.up_proj",
                                                  "shared_expert.down_proj", "mlp.gate", "experts.gate_up_proj",
                                                  "experts.down_proj"};
    return k < kKindCount ? names[k] : "?";
}

inline bool kind_is_expert(uint32_t k) { return k == kExpGateUp || k == kExpDown; }

/// One expert's Q8 record of a (rank, in, out) expert module: A int8 [rank][in], A scales f16 [rank][in/32], B int8 [out][rank],
/// B scales f32 [out]; the offsets inside the record.
inline size_t xrec_a_scales(size_t rank, size_t in) { return rank * in; }
inline size_t xrec_b(size_t rank, size_t in) { return rank * in + rank * (in / 32) * 2; }
inline size_t xrec_b_scales(size_t rank, size_t in, size_t out) { return xrec_b(rank, in) + out * rank; }
inline size_t xrecord_bytes(size_t rank, size_t in, size_t out) { return xrec_b_scales(rank, in, out) + out * 4; }

/// The file versions: BF16 modules; with routed-expert modules; 8-bit modules (and any expert ones).
constexpr uint32_t kVersionBf16 = 1, kVersionExperts = 2, kVersionQ8 = 3;

/// A version-3 module's tables: A at 0, its scales at xrec_a_scales, B at q8_b, B's scales at q8_b_scales.
inline size_t q8_pad(size_t n) { return (n + 15) / 16 * 16; }
inline size_t q8_b(size_t rank, size_t in) { return q8_pad(xrec_b(rank, in)); }
inline size_t q8_b_scales(size_t rank, size_t in, size_t out) { return q8_b(rank, in) + q8_pad(out * rank); }
inline size_t q8_bytes(size_t rank, size_t in, size_t out) { return q8_b_scales(rank, in, out) + q8_pad(out * 4); }

/// The kinds this build applies: every kind of the enum.
inline bool kind_runs(uint32_t k) { return k < kKindCount; }

constexpr int kMaxAdapters = 31;   // one bit each in a request's `lora=` mask (and in a conversation's profile, << 1)
constexpr uint32_t kMaxRank = 256;   // (the kernels have no rank limit: the packed rank R of a module costs T*(R+1) scratch floats, --lora-r-cap)

struct Module {
    uint32_t kind = 0;
    int32_t layer = -1;
    uint32_t rank = 0, in = 0, out = 0;
    float scale = 0.0f;
    std::vector<uint16_t> a, b;   // BF16; left empty for a kind this build does not run, and in version 3
    uint32_t n_expert = 0;        // kinds 14 / 15: the experts' Q8 records (xrecord_bytes each, expert-major) in `x`, a / b empty
    std::vector<uint8_t> x;       // those records, or a version-3 module's tables (q8_bytes), a / b empty
};

struct Adapter {
    std::string name;
    std::vector<Module> modules;
    /// Every module is of a kind this build applies.
    bool runnable() const {
        for (const Module& m : modules)
            if (!kind_runs(m.kind)) return false;
        return !modules.empty();
    }
    /// A module changes the K/V (anything but the head): conversations must not be shared with other adapter sets.
    bool kv_affecting() const {
        for (const Module& m : modules)
            if (m.kind != kHead) return true;
        return false;
    }
};

inline bool bf16_finite(uint16_t v) { return (v & 0x7F80u) != 0x7F80u; }

inline bool f16_finite(uint16_t v) { return (v & 0x7C00u) != 0x7C00u; }

/// Why a Q8 table's scales (`na` f16 at `a`, `nb` f32 at `b`) are refused, or null.
inline const char* q8_scales_fault(const uint8_t* a, size_t na, const uint8_t* b, size_t nb) {
    for (size_t i = 0; i < na; ++i) {
        uint16_t d;
        std::memcpy(&d, a + 2 * i, 2);
        if (!f16_finite(d)) return "non-finite A scale";
    }
    for (size_t i = 0; i < nb; ++i) {
        float d;
        std::memcpy(&d, b + 4 * i, 4);
        if (!std::isfinite(d)) return "non-finite B scale";
    }
    return nullptr;
}

/// Parses `bytes` (the whole file) into `out`; an empty string on success, else why it was refused.  `n_expert` / `expert_ff`: the
/// model's routed experts (count, width); expert modules (version 2) are refused without them.
inline std::string parse(const std::string& name, const std::vector<char>& bytes, int64_t n_embd, int64_t n_vocab,
                         int64_t n_layers, Adapter& out, int64_t n_expert = 0, int64_t expert_ff = 0) {
    out = Adapter{};
    out.name = name;
    size_t at = 0;
    auto take = [&](void* dst, size_t n) {
        if (bytes.size() - at < n) return false;
        std::memcpy(dst, bytes.data() + at, n);
        at += n;
        return true;
    };
    char magic[8];
    uint32_t version = 0, count = 0;
    if (!take(magic, 8) || std::memcmp(magic, "BSLTLORA", 8) != 0) return "not a Basalt LoRA file (magic)";
    if (!take(&version, 4)) return "truncated header";
    if (version != kVersionBf16 && version != kVersionExperts && version != kVersionQ8)
        return "unsupported LoRA file version " + std::to_string(version) + " (this build reads 1 to 3)";
    if (!take(&count, 4) || count == 0 || count > 4096) return "bad module count";
    std::set<std::pair<uint32_t, int32_t>> seen;
    for (uint32_t i = 0; i < count; ++i) {
        Module m;
        if (!take(&m.kind, 4) || !take(&m.layer, 4) || !take(&m.rank, 4) || !take(&m.in, 4) || !take(&m.out, 4) ||
            !take(&m.scale, 4))
            return "truncated module header";
        const std::string where = "module " + std::to_string(i) + " (" + kind_name(m.kind) + ", layer " +
                                  std::to_string(m.layer) + "): ";
        if (m.kind >= kKindCount || (m.kind >= kExpGateUp && version < kVersionExperts)) return where + "unknown kind " + std::to_string(m.kind);
        if (m.rank < 1 || m.rank > kMaxRank) return where + "rank must be 1.." + std::to_string(kMaxRank);
        if (!std::isfinite(m.scale)) return where + "non-finite scale";
        if (kind_is_expert(m.kind)) {
            if (n_expert < 1 || expert_ff < 1) return where + "the model has no routed experts to adapt";
            if (m.layer < 0 || m.layer >= n_layers) return where + "bad layer";
            const bool gu = m.kind == kExpGateUp;
            if ((int64_t) m.in != (gu ? n_embd : expert_ff) || (int64_t) m.out != (gu ? 2 * expert_ff : n_embd))
                return where + "expected in " + std::to_string(gu ? n_embd : expert_ff) + ", out " +
                       std::to_string(gu ? 2 * expert_ff : n_embd);
            if (m.in % 32 != 0 || m.rank % 16 != 0 || m.out % 4 != 0) return where + "in must be a multiple of 32, rank of 16, out of 4";
        } else if (m.kind == kHead) {
            if (m.layer != -1) return where + "the head has no layer";
            // n_vocab <= 0: the head's width is checked where the head is (lora_head_replicate)
            if ((int64_t) m.in != n_embd || (n_vocab > 0 && (int64_t) m.out != n_vocab))
                return where + "expected in " + std::to_string(n_embd) + ", out " + std::to_string(n_vocab);
        } else if (m.layer < 0 || m.layer >= n_layers || m.in == 0 || m.out == 0) {
            return where + "bad layer or width";
        }
        if (!seen.insert({m.kind, m.layer}).second) return where + "appears twice";
        if (kind_is_expert(m.kind)) {
            if (!take(&m.n_expert, 4)) return where + "truncated expert count";
            if ((int64_t) m.n_expert != n_expert) return where + "has " + std::to_string(m.n_expert) + " experts, the model " + std::to_string(n_expert);
            const size_t rb = xrecord_bytes(m.rank, m.in, m.out);
            if ((bytes.size() - at) / rb < m.n_expert) return where + "truncated expert records";
            m.x.resize(rb * m.n_expert);
            take(m.x.data(), m.x.size());
            const size_t as = xrec_a_scales(m.rank, m.in), bs = xrec_b_scales(m.rank, m.in, m.out), nas = (size_t) m.rank * (m.in / 32);
            for (uint32_t e = 0; e < m.n_expert; ++e) {
                const uint8_t* r = m.x.data() + rb * e;
                if (const char* why = q8_scales_fault(r + as, nas, r + bs, m.out)) return where + why + " (expert " + std::to_string(e) + ")";
            }
            out.modules.push_back(std::move(m));
            continue;
        }
        if (version == kVersionQ8) {
            if (m.in % 32 != 0) return where + "in must be a multiple of 32";
            const size_t n = q8_bytes(m.rank, m.in, m.out);
            if (bytes.size() - at < n) return where + "truncated weights";
            m.x.resize(n);
            take(m.x.data(), n);
            if (const char* why = q8_scales_fault(m.x.data() + xrec_a_scales(m.rank, m.in), (size_t) m.rank * (m.in / 32),
                                                  m.x.data() + q8_b_scales(m.rank, m.in, m.out), m.out))
                return where + why;
            out.modules.push_back(std::move(m));
            continue;
        }
        const size_t na = (size_t) m.rank * m.in, nb = (size_t) m.out * m.rank;
        if (bytes.size() - at < 2 * (na + nb)) return where + "truncated weights";
        if (kind_runs(m.kind)) {
            m.a.resize(na);
            m.b.resize(nb);
            take(m.a.data(), 2 * na);
            take(m.b.data(), 2 * nb);
            for (uint16_t v : m.a)
                if (!bf16_finite(v)) return where + "non-finite A";
            for (uint16_t v : m.b)
                if (!bf16_finite(v)) return where + "non-finite B";
        } else {
            at += 2 * (na + nb);   // listed, not loaded: a later build runs it
        }
        out.modules.push_back(std::move(m));
    }
    for (const Module& g : out.modules)   // one rank per layer for both expert kinds (the kernels take one)
        if (g.kind == kExpGateUp)
            for (const Module& d : out.modules)
                if (d.kind == kExpDown && d.layer == g.layer && d.rank != g.rank) return "expert modules of layer " + std::to_string(g.layer) + " differ in rank";
    if (at != bytes.size()) return "trailing bytes after the last module";
    return {};
}

}  // namespace basalt::models::qwen4exp::lora
