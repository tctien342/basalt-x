// src/models/qwen4exp/serve/expert_keep.cpp - see expert_keep.hpp.
#include "expert_keep.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace basalt::models::qwen4exp::serve {
namespace {

constexpr size_t kNotes = 64;   // conversations whose counts are kept, 98 KB each

void unit(float* x, int64_t n) {
    double sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += x[i] = std::max(x[i], 0.0f);
    if (sum > 0) for (int64_t i = 0; i < n; ++i) x[i] = (float) (x[i] / sum);
}

}  // namespace

bool ExpertKeep::load(const std::string& path, int64_t layers, int64_t experts, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    char magic[8] = {};
    int32_t le[2] = {};
    float l0 = 0;
    f.read(magic, sizeof magic);
    f.read((char*) le, sizeof le);
    f.read((char*) &l0, sizeof l0);
    if (!f || std::memcmp(magic, "KEEP1\0\0\0", 8) != 0) { err = "no predictor file"; return false; }
    if (le[0] != layers || le[1] != experts || !(l0 >= 0)) { err = "a predictor of another model"; return false; }
    std::vector<float> prior((size_t) (layers * experts)), t((size_t) (layers * experts * experts));
    f.read((char*) prior.data(), (std::streamsize) (prior.size() * sizeof(float)));
    f.read((char*) t.data(), (std::streamsize) (t.size() * sizeof(float)));
    if (!f || f.peek() != std::ifstream::traits_type::eof()) { err = "the predictor file has another length"; return false; }
    const auto bad = [](float x) { return !std::isfinite(x); };
    if (std::any_of(prior.begin(), prior.end(), bad) || std::any_of(t.begin(), t.end(), bad)) { err = "the predictor has values that are no numbers"; return false; }
    for (int64_t l = 0; l < layers; ++l) unit(prior.data() + l * experts, experts);
    path_ = path; layers_ = layers; experts_ = experts; l0_ = l0; prior_ = std::move(prior); t_ = std::move(t);
    return true;
}

void ExpertKeep::add(const int32_t* ids, int64_t n, const std::vector<uint32_t>& hist, int64_t tokens) {
    // the hash of every prefix that a note has, in one pass
    std::vector<int64_t> at;
    for (const Note& x : notes_) if (x.n <= n) at.push_back(x.n);
    std::sort(at.begin(), at.end());
    std::vector<uint64_t> of(at.size());
    uint64_t h = 14695981039346656037ull;
    size_t next = 0;
    for (int64_t i = 0;; ++i) {
        while (next < at.size() && at[next] == i) of[next++] = h;
        if (i == n) break;
        h = (h ^ (uint32_t) ids[i]) * 1099511628211ull;
    }
    const int64_t from = n - 1 - tokens;   // the rows read now begin about here (the last token is the first window's)
    const Note* best = nullptr;
    for (const Note& x : notes_) {
        const auto i = std::lower_bound(at.begin(), at.end(), x.n);
        if (i == at.end() || *i != x.n || of[(size_t) (i - at.begin())] != x.hash) continue;
        if (x.n - 1 <= from || tokens == 0) { if (best == nullptr || x.n > best->n) best = &x; }
    }
    counts_.assign((size_t) (layers_ * experts_), 0u);
    tokens_ = 0;
    if (best != nullptr) { counts_ = best->counts; tokens_ = best->tokens; }
    if (tokens > 0 && hist.size() == counts_.size()) {
        for (size_t i = 0; i < hist.size(); ++i) counts_[i] += hist[i];
        tokens_ += tokens;
    }
    if (tokens_ == 0) return;
    notes_.erase(std::remove_if(notes_.begin(), notes_.end(), [&](const Note& x) { return x.n == n && x.hash == h; }), notes_.end());
    notes_.push_front({n, h, tokens_, counts_});
    if (notes_.size() > kNotes) notes_.pop_back();
}

std::vector<uint8_t> ExpertKeep::choose(int keep, int k) const {
    const int64_t E = experts_;
    std::vector<uint8_t> out((size_t) (layers_ * E), 0);
    std::vector<float> score((size_t) E);
    std::vector<int> order((size_t) E);
    const float a = tokens_ > 0 ? (float) ((double) tokens_ / ((double) tokens_ + l0_)) : 0.0f;
    for (int64_t l = 0; l < layers_; ++l) {
        std::fill(score.begin(), score.end(), 0.0f);
        if (tokens_ > 0)
            for (int64_t j = 0; j < E; ++j) {
                const uint32_t c = counts_[(size_t) (l * E + j)];
                if (c == 0) continue;
                const float r = (float) ((double) c / ((double) k * (double) tokens_));
                const float* row = t_.data() + (l * E + j) * E;
                for (int64_t m = 0; m < E; ++m) score[(size_t) m] += r * row[m];
            }
        unit(score.data(), E);
        const float* p = prior_.data() + l * E;
        for (int64_t m = 0; m < E; ++m) score[(size_t) m] = a * score[(size_t) m] + (1.0f - a) * p[m];
        std::iota(order.begin(), order.end(), 0);
        const int64_t n = std::min<int64_t>(keep, E);
        std::partial_sort(order.begin(), order.begin() + n, order.end(),
                          [&](int x, int y) { return score[(size_t) x] > score[(size_t) y] || (score[(size_t) x] == score[(size_t) y] && x < y); });
        for (int64_t i = 0; i < n; ++i) out[(size_t) (l * E + order[(size_t) i])] = 1;
    }
    return out;
}

}  // namespace basalt::models::qwen4exp::serve
