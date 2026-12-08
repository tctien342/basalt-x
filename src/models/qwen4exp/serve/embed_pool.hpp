// src/models/qwen4exp/serve/embed_pool.hpp - the EMB pass's host arithmetic (pure): the limits of a call and a text's pooled, L2-normalized vector.
// The engine side is qfn_embed.cpp; the wire form is program/serve/embed_line.hpp.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The most rows (tokens, all texts) one EMB pass reads: one call is a few hundred ms of engine time at most (the prompt path's normal MoE, not the
/// decision pass's: 256 rows ~0.3-0.5 s).
constexpr int64_t kEmbedMaxRows = 256;

/// Whether texts of `lens` tokens fit one EMB call on `batch` pockets of `cap` cells; `why` says what does not.
inline bool embed_fits(const std::vector<int64_t>& lens, int64_t batch, int64_t cap, int64_t max_rows, std::string& why) {
    if (lens.empty()) { why = "no text"; return false; }
    if ((int64_t) lens.size() > batch) { why = "more than " + std::to_string(batch) + " texts"; return false; }
    int64_t total = 0;
    for (const int64_t n : lens) {
        if (n < 1) { why = "a text with no tokens"; return false; }
        if (n > cap) { why = "a text of more than " + std::to_string(cap) + " tokens"; return false; }
        total += n;
    }
    if (total > max_rows) { why = "more than " + std::to_string(max_rows) + " tokens in all"; return false; }
    return true;
}

/// One text's `n` rows of `dim` floats (row-major) pooled into `out` (`dim` floats): the last row (`mean` false) or the mean of the rows,
/// then divided by its L2 norm.  False when the vector has a non-finite value or a zero norm (`out` is then unspecified).
inline bool embed_pool(const float* rows, int64_t n, int64_t dim, bool mean, float* out) {
    if (n < 1 || dim < 1) return false;
    std::vector<double> acc((size_t) dim, 0.0);
    const int64_t first = mean ? 0 : n - 1;
    for (int64_t r = first; r < n; ++r)
        for (int64_t i = 0; i < dim; ++i) acc[(size_t) i] += (double) rows[(size_t) (r * dim + i)];
    const double div = (double) (n - first);
    double sq = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        acc[(size_t) i] /= div;
        sq += acc[(size_t) i] * acc[(size_t) i];
    }
    if (!std::isfinite(sq) || sq <= 0.0) return false;
    const double inv = 1.0 / std::sqrt(sq);
    for (int64_t i = 0; i < dim; ++i) out[(size_t) i] = (float) (acc[(size_t) i] * inv);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
