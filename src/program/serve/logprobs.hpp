// basalt/program/serve/logprobs.hpp - the protocol fields of a sent pick's log probability.
//
// A request with `logprobs=K` gets one line per sent pick ahead of the pick itself: `P <id> <lp> [<id>:<lp> ...]` (solo)
// or `BP <slot> <id> <lp> [...]` (batch slots, ahead of the slot's BT line). The model computes the values on the GPU
// (kernels::row_logprobs): `lp` is the natural log of the pick's probability under the row's raw head logits, before
// temperature, penalties, bias, top-k/top-p or a grammar mask, as OpenAI reports it; the K alternatives follow,
// likeliest first, ties to the lower id.
//
// `lpids=<id>,<id>,...` (1..512 distinct token ids) asks for the log probabilities of those tokens instead: every sent
// pick gets its P/BP line (as with logprobs=0) whose alternatives are exactly the asked ids in the asked order, each
// `logit[id] - logsumexp(row)` under the same raw logits (the row's logsumexp is row_logprobs' out[1]); `logprobs=K` is
// then ignored for the alternatives. Plain values in, the line's fields out; no engine state.
#pragma once

#include "basalt/kernels/logprobs.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::serve {

constexpr int kMaxTopLogprobs = basalt::kernels::kLogprobMaxTop;
constexpr size_t kMaxLpids = 512;   ///< `lpids=`: the most token ids one request asks for

/// `lpids=` value "id,id,..." into `out`: 1..kMaxLpids distinct ids in [0, n_vocab). False with `err` (the ERR text after
/// "sampling lpids: ") otherwise.
inline bool parse_lpids(const std::string& text, int64_t n_vocab, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    const char* at = text.c_str();
    while (true) {
        char* end = nullptr;
        const long long v = std::strtoll(at, &end, 10);
        if (end == at || (*end != ',' && *end != '\0')) { err = "a comma-separated list of token ids"; return false; }
        if (v < 0 || v >= n_vocab) { err = "token id " + std::to_string(v) + " is outside the vocabulary"; return false; }
        if (out.size() >= kMaxLpids) { err = "at most " + std::to_string(kMaxLpids) + " ids"; return false; }
        for (const int32_t id : out)
            if (id == (int32_t) v) { err = "token id " + std::to_string(v) + " is listed twice"; return false; }
        out.push_back((int32_t) v);
        if (*end == '\0') return true;
        at = end + 1;
    }
}

/// " <tok> <lp>[ <id>:<lp> ...]" from one row of kernels::row_logprobs (kLogprobStride floats) for pick `tok`.
inline std::string logprob_fields(const float* row, int32_t tok, int top) {
    if (top > kMaxTopLogprobs) top = kMaxTopLogprobs;
    auto lp = [](float v) { return std::isfinite(v) ? (double) v : -9999.0; };   // a masked logit: OpenAI's floor
    char buf[48];
    std::snprintf(buf, sizeof buf, " %d %.6f", (int) tok, lp(row[0]));
    std::string out = buf;
    for (int k = 0; k < top; ++k) {
        int32_t id = 0;
        std::memcpy(&id, &row[2 + 2 * k], sizeof id);
        if (id < 0) break;   // a row with fewer tokens than asked
        std::snprintf(buf, sizeof buf, " %d:%.6f", (int) id, lp(row[3 + 2 * k]));
        out += buf;
    }
    return out;
}

/// The `lpids=` form of logprob_fields: " <tok> <lp> <id>:<lp> ..." for pick `tok`, the pick's value and logsumexp from one
/// row of kernels::row_logprobs (`row`), the asked ids' raw logits from the same head row (`logits`, n_vocab floats).
inline std::string lpid_fields(const float* row, const float* logits, int32_t tok, const std::vector<int32_t>& ids) {
    auto lp = [](float v) { return std::isfinite(v) ? (double) v : -9999.0; };   // a masked logit: OpenAI's floor
    char buf[48];
    std::snprintf(buf, sizeof buf, " %d %.6f", (int) tok, lp(row[0]));
    std::string out = buf;
    for (const int32_t id : ids) {
        std::snprintf(buf, sizeof buf, " %d:%.6f", (int) id, lp(logits[id] - row[1]));
        out += buf;
    }
    return out;
}

}  // namespace basalt::program::serve
