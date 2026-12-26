// src/program/serve/embed_line.hpp - the EMB line (pure): `EMB [layer=<L|final>] [pool=last|mean] [pmode=0|1] <ids> ; <ids> ; ...` and its vectors' base64.
// The command is Runtime::embed_command (embed_command.cpp); the model's pass is ModelSession::embed.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::program::serve {

struct EmbedLine {
    int layer = 0;      ///< 0 = after the last layer (also `layer=final`), else after that many layers
    bool mean = false;  ///< pool=mean (default pool=last)
    bool copies = false;   ///< pmode=1: performance mode, experts on no card from their Q2_0 copies (default off)
    std::vector<std::vector<int32_t>> texts;
};

/// False with `why` for a malformed line: an unknown or repeated key, a bad layer or pool, a token that is not a non-negative id, an empty text.
inline bool parse_embed_line(const std::string& line, EmbedLine& out, std::string& why) {
    out = EmbedLine{};
    std::istringstream in(line);
    std::string tok;
    if (!(in >> tok) || tok != "EMB") { why = "not an EMB line"; return false; }
    bool seen_layer = false, seen_pool = false, seen_pmode = false, in_ids = false;
    std::vector<int32_t> cur;
    while (in >> tok) {
        if (tok == ";") {
            if (cur.empty()) { why = "an empty text"; return false; }
            out.texts.push_back(std::move(cur));
            cur.clear();
            in_ids = true;
            continue;
        }
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            if (in_ids) { why = "a key after the ids: " + tok; return false; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "layer" && !seen_layer) {
                seen_layer = true;
                if (v == "final") { out.layer = 0; continue; }
                char* end = nullptr;
                const long l = std::strtol(v.c_str(), &end, 10);
                if (v.empty() || *end != '\0' || l < 0 || l > 4096) { why = "bad layer: " + v; return false; }
                out.layer = (int) l;
            } else if (k == "pool" && !seen_pool) {
                seen_pool = true;
                if (v == "mean") out.mean = true;
                else if (v != "last") { why = "bad pool: " + v; return false; }
            } else if (k == "pmode" && !seen_pmode) {
                seen_pmode = true;
                if (v != "0" && v != "1") { why = "bad pmode: " + v; return false; }
                out.copies = v == "1";
            } else {
                why = "unknown or repeated key: " + k;
                return false;
            }
            continue;
        }
        char* end = nullptr;
        const long long id = std::strtoll(tok.c_str(), &end, 10);
        if (*end != '\0' || id < 0 || id > 0x7fffffffll) { why = "bad token id: " + tok; return false; }
        cur.push_back((int32_t) id);
        in_ids = true;
    }
    if (cur.empty()) { why = out.texts.empty() ? "no text" : "an empty text"; return false; }
    out.texts.push_back(std::move(cur));
    return true;
}

inline std::string base64_bytes(const uint8_t* b, size_t n) {
    static const char* kAlpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t x = (uint32_t) b[i] << 16 | (i + 1 < n ? (uint32_t) b[i + 1] << 8 : 0u) | (i + 2 < n ? b[i + 2] : 0u);
        s += kAlpha[x >> 18 & 63];
        s += kAlpha[x >> 12 & 63];
        s += i + 1 < n ? kAlpha[x >> 6 & 63] : '=';
        s += i + 2 < n ? kAlpha[x & 63] : '=';
    }
    return s;
}

/// `n` floats as base64 of their little-endian IEEE-754 bytes.
inline std::string base64_f32(const float* v, size_t n) {
    std::vector<uint8_t> b(n * 4);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        for (int k = 0; k < 4; ++k) b[i * 4 + (size_t) k] = (uint8_t) (u >> (8 * k));
    }
    return base64_bytes(b.data(), b.size());
}

}  // namespace basalt::program::serve
