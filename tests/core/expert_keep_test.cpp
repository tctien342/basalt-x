// tests/core/expert_keep_test.cpp - which experts a reply gets from its prompt's picks (qwen4exp serve/expert_keep.hpp), against the
// formula written out: score = a * unit(max(r T, 0)) + (1 - a) * unit(prior), a = tokens / (tokens + l0).
#include "../../src/models/qwen4exp/serve/expert_keep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>

using basalt::models::qwen4exp::serve::ExpertKeep;

static int checks = 0, failed = 0;
static void check(bool ok, const char* what) { ++checks; if (!ok) { ++failed; std::printf("FAILED: %s\n", what); } }

int main() {
    constexpr int L = 3, E = 40, K = 4;
    const float l0 = 25;
    std::mt19937 g(4);
    std::normal_distribution<float> nd(0.01f, 0.05f);
    std::vector<float> prior(L * E), t(L * E * E);
    for (float& x : prior) x = std::abs(nd(g));
    for (float& x : t) x = nd(g);
    const std::string path = "expert_keep_test.bin";
    const auto write = [&](int layers, size_t cut) {
        std::ofstream f(path, std::ios::binary);
        const int32_t le[2] = {layers, E};
        f.write("KEEP1\0\0\0", 8); f.write((const char*) le, 8); f.write((const char*) &l0, 4);
        f.write((const char*) prior.data(), (std::streamsize) prior.size() * 4); f.write((const char*) t.data(), (std::streamsize) (t.size() - cut) * 4);
    };
    ExpertKeep k;
    std::string err;
    write(L, 1); check(!k.load(path, L, E, err) && !k.loaded(), "a short file is refused");
    write(L + 1, 0); check(!k.load(path, L, E, err), "another model's file is refused");
    write(L, 0); check(k.load(path, L, E, err) && k.loaded(), "a good file");
    std::remove(path.c_str());

    const auto counts = [&](int tokens) { std::vector<uint32_t> h(L * E); for (int l = 0; l < L; ++l) for (int i = 0; i < tokens * K; ++i) ++h[l * E + (g() % (unsigned) E) * (g() % 2)]; return h; };
    const auto want = [&](const std::vector<uint32_t>& h, double n, int keep) {
        std::vector<uint8_t> out(L * E);
        for (int l = 0; l < L; ++l) {
            std::vector<double> s(E), q(E);
            double sum = 0, ps = 0;
            for (int m = 0; m < E; ++m) {
                if (n > 0) for (int j = 0; j < E; ++j) s[m] += h[l * E + j] / (K * n) * t[(l * E + j) * E + m];
                s[m] = std::max(s[m], 0.0); sum += s[m]; ps += prior[l * E + m];
            }
            const double a = n / (n + l0);
            for (int m = 0; m < E; ++m) q[m] = a * (sum > 0 ? s[m] / sum : 0) + (1 - a) * prior[l * E + m] / ps;
            std::vector<int> o(E);
            for (int m = 0; m < E; ++m) o[m] = m;
            std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return q[x] > q[y]; });
            for (int i = 0; i < keep; ++i) out[l * E + o[i]] = 1;
        }
        return out;
    };
    std::vector<int32_t> a(100), b(160);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (int32_t) (i * 7 % 50);
    std::copy(b.begin(), b.begin() + 100, a.begin());
    const auto ha = counts(99), hb = counts(59);
    k.add(a.data(), 100, ha, 99);
    for (int keep : {5, 20, 40}) check(k.choose(keep, K) == want(ha, 99, keep), "the formula");
    // the next turn reads only what is new: the first turn's counts are found by its tokens
    auto both = ha;
    for (size_t i = 0; i < both.size(); ++i) both[i] += hb[i];
    k.add(b.data(), 160, hb, 59);
    check(k.tokens() == 158 && k.choose(20, K) == want(both, 158, 20), "a second turn goes on from the first");
    k.add(b.data(), 160, {}, 0);
    check(k.tokens() == 158 && k.choose(20, K) == want(both, 158, 20), "a prompt that was all there has its counts");
    // a prompt read whole does not count its first part twice, and another conversation takes nothing
    k.add(b.data(), 160, hb, 159);
    check(k.tokens() == 159, "a prompt read whole counts once");
    std::vector<int32_t> c = b; c[3] ^= 1;
    k.add(c.data(), 160, hb, 59);
    check(k.tokens() == 59 && k.choose(20, K) == want(hb, 59, 20), "other tokens, other counts");
    k.add(c.data() + 5, 20, {}, 0);
    check(k.tokens() == 0 && k.choose(20, K) == want(hb, 0, 20), "nothing known: the prior");
    std::printf("expert_keep_test: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
