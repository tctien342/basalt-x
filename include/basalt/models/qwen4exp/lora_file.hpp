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
    kKindCount = 14,
};

inline const char* kind_name(uint32_t k) {
    static const char* const names[kKindCount] = {"lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
                                                  "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                                                  "shared_expert.gate_proj", "shared_expert.up_proj",
                                                  "shared_expert.down_proj", "mlp.gate"};
    return k < kKindCount ? names[k] : "?";
}

/// The kinds this build applies: every kind of the enum.
inline bool kind_runs(uint32_t k) { return k < kKindCount; }

constexpr int kMaxAdapters = 31;   // one bit each in a request's `lora=` mask (and in a conversation's profile, << 1)
constexpr uint32_t kMaxRank = 256;   // (the kernels have no rank limit: the packed rank R of a module costs T*(R+1) scratch floats, --lora-r-cap)

struct Module {
    uint32_t kind = 0;
    int32_t layer = -1;
    uint32_t rank = 0, in = 0, out = 0;
    float scale = 0.0f;
    std::vector<uint16_t> a, b;   // BF16; left empty for a kind this build does not run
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

/// Parses `bytes` (the whole file) into `out`; an empty string on success, else why it was refused.
inline std::string parse(const std::string& name, const std::vector<char>& bytes, int64_t n_embd, int64_t n_vocab,
                         int64_t n_layers, Adapter& out) {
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
    if (!take(&version, 4) || version != 1) return "unsupported LoRA file version";
    if (!take(&count, 4) || count == 0 || count > 4096) return "bad module count";
    std::set<std::pair<uint32_t, int32_t>> seen;
    for (uint32_t i = 0; i < count; ++i) {
        Module m;
        if (!take(&m.kind, 4) || !take(&m.layer, 4) || !take(&m.rank, 4) || !take(&m.in, 4) || !take(&m.out, 4) ||
            !take(&m.scale, 4))
            return "truncated module header";
        const std::string where = "module " + std::to_string(i) + " (" + kind_name(m.kind) + ", layer " +
                                  std::to_string(m.layer) + "): ";
        if (m.kind >= kKindCount) return where + "unknown kind " + std::to_string(m.kind);
        if (m.rank < 1 || m.rank > kMaxRank) return where + "rank must be 1.." + std::to_string(kMaxRank);
        if (!std::isfinite(m.scale)) return where + "non-finite scale";
        if (m.kind == kHead) {
            if (m.layer != -1) return where + "the head has no layer";
            // n_vocab <= 0: the head's width is checked where the head is (lora_head_replicate)
            if ((int64_t) m.in != n_embd || (n_vocab > 0 && (int64_t) m.out != n_vocab))
                return where + "expected in " + std::to_string(n_embd) + ", out " + std::to_string(n_vocab);
        } else if (m.layer < 0 || m.layer >= n_layers || m.in == 0 || m.out == 0) {
            return where + "bad layer or width";
        }
        if (!seen.insert({m.kind, m.layer}).second) return where + "appears twice";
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
    if (at != bytes.size()) return "trailing bytes after the last module";
    return {};
}

}  // namespace basalt::models::qwen4exp::lora
