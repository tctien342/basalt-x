// include/basalt/model/lora_weights.hpp - the per-request LoRA adapter weights and their wire form.
//
// A request selects LoRA adapters with `lora=<hex>` (one bit per loaded adapter, in the engine's `--lora` order).  The
// optional `lweights=<bit>:<weight>,...` key gives an adapter a per-request factor in [0, 4]: the effective factor of a row
// that runs adapter `i` is its converted scale times this weight.  Absent bits, or no key at all, are 1.0 (an old bridge's
// request is unchanged).  The weights are part of the conversation/prefix profile together with the K/V adapter bits:
// `lora_weight_tag` is 0 when every selected weight is 1.0, so all-default requests keep today's profile and cache keys.
#pragma once

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::model {

inline constexpr int kLoraAdapters = 32;

/// One factor per adapter bit, default 1.0 (the engine and the bridge both read/adjust this form).
struct LoraWeights {
    std::array<float, kLoraAdapters> w{};

    LoraWeights() { w.fill(1.0f); }
    float operator[](int bit) const { return w[(size_t) bit]; }
};

/// Parses `lweights=`'s value: `<bit>:<weight>` items separated by commas, bit 0..31 decimal, weight a finite number in
/// [0, 4]; empty = every weight 1.0.  False with a clear reason for anything else.  Missing bits stay 1.0.
inline bool lora_weights_parse(const std::string& text, LoraWeights& out, std::string& err) {
    out = LoraWeights{};
    if (text.empty()) return true;
    uint32_t seen = 0;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t comma = text.find(',', at);
        const size_t end = comma == std::string::npos ? text.size() : comma;
        const std::string item = text.substr(at, end - at);
        if (item.empty()) { err = "an empty item"; return false; }
        const size_t colon = item.find(':');
        if (colon == std::string::npos || item.find(':', colon + 1) != std::string::npos) {
            err = "item '" + item + "' is not bit:weight";
            return false;
        }
        const std::string bs = item.substr(0, colon), ws = item.substr(colon + 1);
        if (bs.empty() || ws.empty()) { err = "item '" + item + "' is not bit:weight"; return false; }
        for (char c : bs)
            if (c < '0' || c > '9') { err = "item '" + item + "': the bit is not a decimal integer"; return false; }
        const long bit = std::strtol(bs.c_str(), nullptr, 10);
        if (bit < 0 || bit >= kLoraAdapters) { err = "bit " + std::to_string(bit) + " is outside 0..31"; return false; }
        if ((seen >> bit) & 1u) { err = "bit " + std::to_string(bit) + " is given twice"; return false; }
        errno = 0;
        char* stop = nullptr;
        const float w = std::strtof(ws.c_str(), &stop);
        if (errno == ERANGE || stop == ws.c_str() || *stop != '\0' || !std::isfinite(w)) {
            err = "bit " + std::to_string(bit) + ": weight '" + ws + "' is not a finite number";
            return false;
        }
        if (w < 0.0f || w > 4.0f) {
            err = "bit " + std::to_string(bit) + ": weight " + ws + " is outside [0, 4]";
            return false;
        }
        out.w[(size_t) bit] = w == 0.0f ? 0.0f : w;   // (-0 normalized to 0)
        seen |= 1u << bit;
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return true;
}

/// The identity tag of the weights selected by `mask`: 0 when every selected adapter's weight is 1.0 (or none is selected),
/// else a stable 32-bit FNV-1a hash of the (bit, float bits) pairs, in bit order.  0 is reserved for the default weights so
/// today's cache keys stay what they were.
inline uint32_t lora_weight_tag(uint32_t mask, const LoraWeights& lw) {
    bool any = false;
    uint32_t h = 2166136261u;
    const auto mix = [&h](uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 16777619u;
        }
    };
    for (int b = 0; b < kLoraAdapters; ++b) {
        if (((mask >> b) & 1u) == 0 || lw.w[(size_t) b] == 1.0f) continue;
        any = true;
        const float x = lw.w[(size_t) b] == 0.0f ? 0.0f : lw.w[(size_t) b];
        uint32_t bits = 0;
        std::memcpy(&bits, &x, sizeof bits);
        mix((uint32_t) b);
        mix(bits);
    }
    if (!any) return 0;
    return h == 0 ? 1u : h;
}

/// What stands behind a conversation profile for the disk store, which outlives the process (an adapter bit is only a
/// position): the ucen table's digest, each profile adapter's file digest at its bit, the loop's.  `ucen`, `loop`: 0 when
/// the profile has none; `lora`: the profile's adapter bits; `adapters`: the loaded files' digests by bit.  0: nothing
/// beyond the store's identity (the base model).
inline uint64_t profile_content_digest(uint64_t ucen, uint32_t lora, const std::array<uint64_t, kLoraAdapters>& adapters,
                                       uint64_t loop) {
    if (ucen == 0 && lora == 0 && loop == 0) return 0;
    uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 1099511628211ull;
        }
    };
    mix(ucen);
    mix(loop);
    for (int b = 0; b < kLoraAdapters; ++b) {
        if (((lora >> b) & 1u) == 0) continue;
        mix((uint64_t) b);
        mix(adapters[(size_t) b]);
    }
    return h == 0 ? 1 : h;
}

}  // namespace basalt::model
