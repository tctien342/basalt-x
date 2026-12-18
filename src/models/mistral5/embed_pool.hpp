// src/models/mistral5/embed_pool.hpp - the EMB pass's host arithmetic (pure): the limits of a call and a text's pooled,
// L2-normalized vector. Same contract as models/qwen4exp/serve/embed_pool.hpp (the wire form: program/serve/embed_line.hpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// Whether texts of `lens` tokens fit one EMB call of at most `batch` texts of at most `cap` tokens; `why` says what does not.
inline bool embed_fits(const std::vector<int64_t>& lens, int64_t batch, int64_t cap, std::string& why) {
    if (lens.empty()) { why = "no text"; return false; }
    if ((int64_t) lens.size() > batch) { why = "more than " + std::to_string(batch) + " texts"; return false; }
    for (const int64_t n : lens) {
        if (n < 1) { why = "a text with no tokens"; return false; }
        if (n > cap) { why = "a text of more than " + std::to_string(cap) + " tokens"; return false; }
    }
    return true;
}

/// One text's `n` rows of `dim` floats (row-major) pooled into `out` (`dim` floats): the last row (`mean` false) or the mean
/// of the rows, then divided by its L2 norm. False when the vector has a non-finite value or a zero norm.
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

}  // namespace basalt::models::mistral5
