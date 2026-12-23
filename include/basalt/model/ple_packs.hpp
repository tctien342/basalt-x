// include/basalt/model/ple_packs.hpp - a request's knowledge packs: the `packs=` key, and their part of a conversation's tag.
//
// A pack replaces rows of the model's per-layer embedding table (the n-gram table).  It is named by its content, the first 16 hex of
// the sha256 of its records, so a name means the same rows after a restart and on disk.  `packs=<digest>:<strength>,...` gives a
// request its set; no key: the stock table.  The set's hash goes into the conversation's weight tag (lora_weights.hpp), which every
// cache already compares, and which stays as it was for a request without packs.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::model {

inline constexpr size_t kPlePacks = 16;        ///< packs in one set
inline constexpr float kPleStrengthMax = 2.0f;
/// The version of the rule that makes one row out of several packs' (kernels/ple_pack.cpp, ple_pack_mix); part of the tag.
inline constexpr uint32_t kPlePackRule = 1;

struct PlePackUse {
    uint64_t digest = 0;
    float strength = 1.0f;
    bool operator==(const PlePackUse&) const = default;
};

/// 16 lowercase hex digits as a digest; false for anything else.
inline bool ple_digest_parse(const std::string& s, uint64_t& out) {
    if (s.size() != 16) return false;
    out = 0;
    for (char c : s) {
        const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) return false;
        out = out << 4 | (uint64_t) v;
    }
    return true;
}

/// Parses `packs=`'s value: up to 16 `<digest>:<strength>` items, strength in (0, 2]; a pack at 0 is left out by the caller, so one set
/// has one spelling.  `out` is in digest order: the rule does not depend on the order, and so neither does the tag.
inline bool ple_packs_parse(const std::string& text, std::vector<PlePackUse>& out, std::string& err) {
    out.clear();
    for (size_t at = 0; at <= text.size();) {
        const size_t end = std::min(text.find(',', at), text.size());
        const std::string item = text.substr(at, end - at);
        PlePackUse u;
        if (item.size() < 18 || item[16] != ':' || !ple_digest_parse(item.substr(0, 16), u.digest)) {
            err = "item '" + item + "' is not <16 hex digits>:<strength>";
            return false;
        }
        const char* const s = item.c_str() + 17;
        char* stop = nullptr;
        errno = 0;
        u.strength = std::strtof(s, &stop);
        if (errno == ERANGE || stop == s || *stop != '\0' || !(u.strength > 0.0f && u.strength <= kPleStrengthMax)) {
            err = "item '" + item + "': the strength is not a number above 0 and up to 2";
            return false;
        }
        out.push_back(u);
        at = end + 1;
    }
    if (out.size() > kPlePacks) { err = "more than 16 packs"; return false; }
    std::sort(out.begin(), out.end(), [](const PlePackUse& a, const PlePackUse& b) { return a.digest < b.digest; });
    for (size_t i = 1; i < out.size(); ++i)
        if (out[i].digest == out[i - 1].digest) { err = "a pack is named twice"; return false; }
    return true;
}

/// `wtag` (the adapter weights' tag) with the pack set in it; a request without packs keeps `wtag` as it is.
inline uint32_t ple_pack_tag(uint32_t wtag, const std::vector<PlePackUse>& packs) {
    if (packs.empty()) return wtag;
    uint32_t h = 2166136261u;
    const auto mix = [&h](uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 16777619u;
        }
    };
    mix(0x504C4501u);   // "PLE" and a version: apart from the weights' own hashes
    mix(kPlePackRule);
    mix(wtag);
    for (const PlePackUse& p : packs) {
        uint32_t bits = 0;
        std::memcpy(&bits, &p.strength, sizeof bits);
        mix((uint32_t) (p.digest >> 32));
        mix((uint32_t) p.digest);
        mix(bits);
    }
    return h == 0 ? 1u : h;
}

}  // namespace basalt::model
