// tests/program/logprobs_test.cpp - the P line fields (logprobs.hpp) from a row of kernels::row_logprobs: the pick's
// value, the alternatives in order, the clamp to 20, a masked value's floor and a row shorter than asked; the lpids=
// form (the asked ids in the asked order, each logit - logsumexp) and its list parser.
#include "logprobs.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using basalt::kernels::kLogprobStride;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {
std::vector<float> row(float pick, const std::vector<std::pair<int32_t, float>>& alts) {
    std::vector<float> r((size_t) kLogprobStride, 0.0f);
    r[0] = pick;
    for (size_t k = 0; k < (size_t) basalt::kernels::kLogprobMaxTop; ++k) {
        const int32_t id = k < alts.size() ? alts[k].first : -1;
        std::memcpy(&r[2 + 2 * k], &id, sizeof id);
        r[3 + 2 * k] = k < alts.size() ? alts[k].second : -INFINITY;
    }
    return r;
}
}  // namespace

int main() {
    const auto r = row(-0.25f, {{7, -0.25f}, {9, -1.5f}, {3, -2.0f}});
    CHECK(logprob_fields(r.data(), 7, 0) == " 7 -0.250000");
    CHECK(logprob_fields(r.data(), 7, 2) == " 7 -0.250000 7:-0.250000 9:-1.500000");
    CHECK(logprob_fields(r.data(), 7, 5) == " 7 -0.250000 7:-0.250000 9:-1.500000 3:-2.000000");   // fewer than asked
    std::vector<std::pair<int32_t, float>> many;
    for (int i = 0; i < kMaxTopLogprobs + 5; ++i) many.push_back({i, -0.1f * (float) i});
    const auto m = row(-1.0f, many);
    const std::string all = logprob_fields(m.data(), 4, 99);
    int n = 0;
    for (char c : all) n += c == ':';
    CHECK(n == kMaxTopLogprobs);   // clamped to kMaxTopLogprobs
    const auto masked = row(-INFINITY, {{1, -INFINITY}});
    CHECK(logprob_fields(masked.data(), 5, 1) == " 5 -9999.000000 1:-9999.000000");
    {   // lpids=: the asked ids' raw log probabilities, in the asked order, from the row's logsumexp and the head logits
        const auto lr = row(-0.5f, {{7, -0.5f}});
        std::vector<float> logits(16, 0.0f);
        auto with_lse = lr;
        with_lse[1] = 2.0f;   // logsumexp(row)
        logits[3] = 1.5f;
        logits[9] = -1.0f;
        logits[11] = -INFINITY;   // masked
        CHECK(lpid_fields(with_lse.data(), logits.data(), 7, {9, 3}) == " 7 -0.500000 9:-3.000000 3:-0.500000");
        CHECK(lpid_fields(with_lse.data(), logits.data(), 7, {3, 11}) == " 7 -0.500000 3:-0.500000 11:-9999.000000");
        CHECK(lpid_fields(with_lse.data(), logits.data(), 7, {}) == " 7 -0.500000");
    }
    {   // lpids= parse: 1..512 distinct ids inside the vocabulary
        std::vector<int32_t> ids;
        std::string err;
        CHECK(parse_lpids("5,0,12", 16, ids, err) && ids == std::vector<int32_t>({5, 0, 12}));
        CHECK(parse_lpids("3", 16, ids, err) && ids == std::vector<int32_t>({3}));
        CHECK(!parse_lpids("", 16, ids, err));
        CHECK(!parse_lpids("1,,2", 16, ids, err));
        CHECK(!parse_lpids("1,2,", 16, ids, err));
        CHECK(!parse_lpids("1,x", 16, ids, err));
        CHECK(!parse_lpids("-1", 16, ids, err));
        CHECK(!parse_lpids("16", 16, ids, err) && err.find("outside the vocabulary") != std::string::npos);
        CHECK(!parse_lpids("4,5,4", 16, ids, err) && err.find("listed twice") != std::string::npos);
        std::string many;
        for (int i = 0; i < 512; ++i) many += (i ? "," : "") + std::to_string(i);
        CHECK(parse_lpids(many, 1000, ids, err) && ids.size() == 512);
        CHECK(!parse_lpids(many + ",600", 1000, ids, err) && err.find("at most 512") != std::string::npos);
    }
    if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
    std::printf("logprobs_test: ok\n");
    return 0;
}
