// tests/core/expert_keep_test.cpp - which experts a reply gets from its prompt's picks (qwen4exp serve/expert_keep.hpp), against the
// formula written out: score = a * unit(max(r T, 0)) + (1 - a) * unit(prior), a = tokens / (tokens + l0);
// r = (1 - b) * the picks before the last user turn + b * those in it, each as shares.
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
    using Picks = ExpertKeep::Picks;
    // h: picks before the last user turn, q: in it, with their tokens
    const auto want = [&](const Picks& h, const Picks& q, int keep) {
        std::vector<uint8_t> out(L * E);
        const double u = (double) q.tokens, v = (double) h.tokens, n = u + v;
        const double b = u == 0 ? 0 : v == 0 ? 1 : std::max(u / n, u / (u + 32));
        for (int l = 0; l < L; ++l) {
            std::vector<double> s(E), z(E);
            double sum = 0, ps = 0;
            for (int m = 0; m < E; ++m) {
                for (int j = 0; j < E; ++j) {
                    double r = 0;
                    if (u > 0) r += b * q.n[l * E + j] / (K * u);
                    if (v > 0) r += (1 - b) * h.n[l * E + j] / (K * v);
                    s[m] += r * t[(l * E + j) * E + m];
                }
                s[m] = std::max(s[m], 0.0); sum += s[m]; ps += prior[l * E + m];
            }
            const double a = n / (n + l0);
            for (int m = 0; m < E; ++m) z[m] = a * (sum > 0 ? s[m] / sum : 0) + (1 - a) * prior[l * E + m] / ps;
            std::vector<int> o(E);
            for (int m = 0; m < E; ++m) o[m] = m;
            std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return z[x] > z[y]; });
            for (int i = 0; i < keep; ++i) out[l * E + o[i]] = 1;
        }
        return out;
    };
    const auto plus = [](Picks x, const Picks& y) { for (size_t i = 0; i < y.n.size(); ++i) x.n[i] += y.n[i]; x.tokens += y.tokens; return x; };
    const auto picks = [&](int tokens) { return Picks{counts(tokens), tokens}; };
    const Picks none{std::vector<uint32_t>(L * E), 0};
    std::vector<int32_t> b(300);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (int32_t) (i * 7 % 50);

    // 100 tokens: 70 of a system prompt, then the user's turn (the last token is the first window's)
    const Picks sys = picks(70), ask = picks(29);
    k.add(b.data(), 100, plus(sys, ask), 70, sys);
    for (int keep : {5, 20, 40}) check(k.choose(keep, K) == want(sys, ask, keep), "the formula, a turn after a system prompt");
    check(k.tokens() == 99 && k.turn_tokens() == 29, "its tokens");
    // the same prompt again, all of it there
    k.add(b.data(), 100, {}, 70, {});
    check(k.choose(20, K) == want(sys, ask, 20), "a prompt that was all there has its counts, still apart");
    // the next turn reads the reply (up to 130) and the new user turn: all from before is in front of it
    const Picks reply = picks(30), next = picks(29);
    k.add(b.data(), 160, plus(reply, next), 130, reply);
    const Picks front = plus(plus(sys, ask), reply);
    check(k.choose(20, K) == want(front, next, 20) && k.tokens() == 158, "a second turn goes on from the first");
    // more of the same turn (it began in what is noted)
    const Picks more = picks(20);
    k.add(b.data(), 180, more, 130, {});
    check(k.choose(20, K) == want(front, plus(next, more), 20), "a turn that goes on in a second read");
    // where the turn begins is not known, or was not seen: all the same weight
    std::vector<int32_t> c = b; c[3] ^= 1;
    const Picks all = picks(99);
    k.add(c.data(), 100, all, -1, {});
    check(k.choose(20, K) == want(none, all, 20), "no turn known: every token the same");
    c[4] ^= 1;
    k.add(c.data(), 100, all, 70, {});
    check(k.choose(20, K) == want(none, all, 20), "a turn no stop was made for: every token the same");
    // a prompt read whole does not count its first part twice, and another conversation takes nothing
    const Picks whole = picks(159);
    k.add(b.data(), 160, whole, 130, front);
    check(k.tokens() == 159, "a prompt read whole counts once");
    c[5] ^= 1;
    k.add(c.data(), 160, next, 130, {});
    check(k.tokens() == 29 && k.choose(20, K) == want(none, next, 20), "other tokens, other counts");
    k.add(c.data() + 5, 20, {}, 3, {});
    check(k.tokens() == 0 && k.choose(20, K) == want(none, none, 20), "nothing known: the prior");
    {   // prompts read together: one count for all of them
        std::vector<int32_t> s = b;
        s[6] ^= 1;
        const Picks both = picks(150), own = picks(99), tail = picks(29);
        k.add(s.data(), 100, both, 70, {}, true);
        check(k.tokens() == 0, "read together: nothing is known of the prompt");
        k.add(s.data(), 100, {}, 70, {});
        check(k.tokens() == 0, "the same text again, nothing read: still not known");
        k.add(s.data(), 101, {}, 70, {});
        check(k.tokens() == 0, "nor of the text with a token more");
        k.add(s.data(), 130, tail, 100, {});
        check(k.tokens() == 29 && k.choose(20, K) == want(none, tail, 20), "a next turn has its own rows only");
        k.add(s.data(), 100, own, -1, {});
        k.add(s.data(), 100, {}, -1, {});
        check(k.tokens() == 99 && k.choose(20, K) == want(none, own, 20), "read alone since: its own counts");
        k.add(s.data(), 101, {}, -1, {});
        check(k.tokens() == 99, "and those go on with a token more");
        k.add(s.data(), 100, both, -1, {}, true);
        check(k.tokens() == 99 && k.choose(20, K) == want(none, own, 20), "read together again: the note of its own stays");
        k.add(s.data(), 160, both, 130, {}, true);
        check(k.tokens() == 0, "a later turn read together: the turns before it are not taken for the whole");
        k.add(s.data(), 160, {}, 130, {});
        check(k.tokens() == 0, "nor when the same text comes again");
    }
    {   // new chats with the same instructions: the first reads them, the others find them in the prompt cache
        std::vector<int32_t> s = b, o;
        s[8] ^= 1;
        const Picks own = picks(70), first = picks(29), second = picks(19), third = picks(9);
        k.add(s.data(), 100, plus(own, first), 70, own);
        o = s; o[70] ^= 1;
        k.add(o.data(), 90, second, 70, {});
        check(k.tokens() == 89 && k.turn_tokens() == 19 && k.choose(20, K) == want(own, second, 20), "a second chat knows what its instructions picked");
        o[70] ^= 2;
        k.add(o.data(), 80, third, 70, {});
        check(k.tokens() == 79 && k.choose(20, K) == want(own, third, 20), "a third too, without the second's question");
        o[5] ^= 1;
        k.add(o.data(), 80, third, 70, {});
        check(k.tokens() == 9, "other instructions: not");
    }
    {   // only the last 64 prompts are noted
        std::vector<int32_t> s = b;
        s[7] ^= 1;
        const Picks own = picks(99), other = picks(9);
        k.add(s.data(), 100, own, -1, {});
        std::vector<int32_t> o(10);
        const auto others = [&](int from, int to) { for (int i = from; i < to; ++i) { o[0] = 1000 + i; k.add(o.data(), 10, other, -1, {}); } };
        others(0, 63);
        k.add(s.data(), 100, {}, -1, {});
        check(k.tokens() == 99, "after 63 others it is still known");
        others(63, 127);
        k.add(s.data(), 100, {}, -1, {});
        check(k.tokens() == 0 && !k.enough(100), "after 64 others nothing is known: 0 tokens");
        k.add(s.data(), 100, picks(6), -1, {});
        check(k.tokens() == 6 && !k.enough(100), "its last 6 tokens read again: too little to choose from");
        k.add(s.data(), 100, {}, -1, {});
        check(k.tokens() == 6 && !k.enough(100), "nor when it comes once more and all of it is there");
        k.add(s.data(), 116, picks(15), 100, {});
        check(k.tokens() == 21 && !k.enough(116), "a short next message, 21 tokens known in all: still too little");
        k.add(s.data(), 117, {picks(1).n, 1}, 100, {});
        check(k.tokens() == 22 && k.enough(117), "22 are enough");
        k.add(o.data(), 10, other, -1, {});
        check(k.tokens() == 9 && k.enough(10), "a short prompt known whole is enough");
        k.add(o.data() + 1, 1, {}, -1, {});
        check(k.tokens() == 0 && !k.enough(1), "a prompt of one token: nothing");
    }
    {   // a list that follows its reply: one layer of 256 experts, 128 at the start, between 96 and 192
        using basalt::models::qwen4exp::serve::ExpertList;
        std::vector<uint8_t> on(256);
        std::vector<float> score(256), used(256);
        for (int e = 0; e < 256; ++e) { on[e] = e < 128; score[e] = (float) (256 - e); }
        ExpertList l;
        check(!l.on(), "no list yet");
        l.begin(on, score, 1, 256, 96, 192);
        used[5] = 8; used[200] = 8;
        check(l.look(used, 16) && l.mean() == 160 && l.table()[200] && l.table()[128 + 30] && !l.table()[128 + 31], "half of it missed: what was asked for comes in, then the prompt's next best");
        used[200] = 0;
        check(l.look(used, 16) && l.mean() == 128 && l.table()[5] && l.table()[200] && !l.table()[158] && !l.table()[127], "covered: the least used go, the worst scores first");
        check(l.look(used, 16) && l.mean() == 96 && !l.look(used, 16) && l.mean() == 96, "never under the least");
        for (int e = 0; e < 256; ++e) used[e] = 1;
        for (int i = 0; i < 9; ++i) (void) l.look(used, 16);
        check(l.mean() == 192, "never over the most");
        check(!l.look(std::vector<float>(256), 16), "nothing counted changes nothing");
    }
    {   // a prompt sent again, and a conversation that goes on, read the last tokens of the note again
        ExpertKeep m;
        write(L, 0); check(m.load(path, L, E, err), "loads again"); std::remove(path.c_str());
        std::vector<int32_t> ids(60);
        for (int i = 0; i < 60; ++i) ids[(size_t) i] = 100 + i;
        const Picks first{counts(39), 39}, end{counts(6), 6}, more{counts(26), 26};
        m.add(ids.data(), 40, first, 10, {});
        const auto table = m.choose(12, K);
        m.add(ids.data(), 40, end, 10, {});
        check(m.tokens() == 39 && m.enough(40) && m.choose(12, K) == table, "the same prompt again gets the same list");
        m.add(ids.data(), 12, Picks{counts(11), 11}, 2, {});
        m.add(ids.data(), 12, end, 2, {});
        check(m.tokens() == 11 && m.enough(12), "a short one too");
        m.add(ids.data(), 60, more, 45, {});
        check(m.tokens() == 39 + 26 && m.turn_tokens() == 26, "a longer one keeps what is known of its beginning");
        ids[5] = 7;
        m.add(ids.data(), 60, end, 45, {});
        check(m.tokens() == 6 && !m.enough(60), "another beginning knows nothing of it");
    }
    {   // the counts ahead of a reply
        using basalt::models::qwen4exp::serve::expect_usage;
        std::vector<float> u{5, 1, 9, 0};
        expect_usage(u, {1, 1, 0, 1}, {0.01f, 0.2f, 0.5f, 0.29f}, 100);
        check(u[0] == 5 && std::abs(u[1] - 20) < 1e-4f && u[2] == 0 && std::abs(u[3] - 29) < 1e-4f, "a list's experts count as expected, the others nothing");
        u = {5, 1, 9, 0};
        expect_usage(u, {}, {0.01f, 0.2f, 0.5f, 0.29f}, 10);
        check(u[0] == 5 && u[2] == 9 && std::abs(u[3] - 2.9f) < 1e-4f, "without a list none is put back");
        expect_usage(u, {1}, {0.1f, 0.2f, 0.3f, 0.4f}, 10);
        check(u[0] == 5, "a table of another size changes nothing");
    }
    std::printf("expert_keep_test: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
