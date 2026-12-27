// src/models/qwen4exp/serve/expert_keep.cpp - see expert_keep.hpp.
#include "expert_keep.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace basalt::models::qwen4exp::serve {
namespace {

constexpr size_t kNotes = 64;   // conversations whose counts are kept, 197 KB each
constexpr int64_t kTwice = 4;   // a note serves although tokens of it are read again if it knows so many times more than those
constexpr double kTurn = 32;    // tokens at which the last user turn counts half at least (tools/keep/turns.py: 32 to 64 is flat)

void unit(float* x, int64_t n) {
    double sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += x[i] = std::max(x[i], 0.0f);
    if (sum > 0) for (int64_t i = 0; i < n; ++i) x[i] = (float) (x[i] / sum);
}

void put(ExpertKeep::Picks& to, const ExpertKeep::Picks& x) {
    if (x.tokens <= 0) return;
    if (to.n.size() != x.n.size()) to.n.assign(x.n.size(), 0u);
    for (size_t i = 0; i < x.n.size(); ++i) to.n[i] += x.n[i];
    to.tokens += x.tokens;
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

void ExpertKeep::add(const int32_t* ids, int64_t n, const Picks& read, int64_t turn, const Picks& before, bool shared) {
    const int64_t tokens = shared ? 0 : read.tokens;
    // the hash of every prefix that a note has, in one pass
    std::vector<int64_t> at;
    for (const Note& x : notes_) if (x.n <= n) at.push_back(x.n);
    if (turn > 0 && turn < n) at.push_back(turn);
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
        // the last tokens of what a note knows are often read again (a conversation goes on from a stop in front of the template's end): few of them count twice then
        const int64_t twice = x.n - 1 - from;
        if (twice <= 0 || tokens == 0 || x.before.tokens + x.in_turn.tokens >= (x.n == n ? tokens : kTwice * twice)) { if (best == nullptr || x.n > best->n) best = &x; }
    }
    if (shared && best != nullptr && best->n != n) best = nullptr;   // (the rows behind it are in no count)
    bool front = best != nullptr && best->n == turn;   // what is known in front of the turn is of exactly those tokens
    Picks old_before, old_turn;
    if (best != nullptr) {
        // the turn began in what is noted already: it goes on; else all of that is before it
        if (turn >= 0 && best->n > turn) { old_before = best->before; old_turn = best->in_turn; }
        else { put(old_before, best->before); put(old_before, best->in_turn); }
    }
    before_ = std::move(old_before);
    turn_ = std::move(old_turn);
    if (tokens > 0 && (best == nullptr || best->n != n) && (int64_t) read.n.size() == layers_ * experts_) {
        const bool cut = turn >= 0 && before.tokens > 0 && before.tokens <= tokens && before.n.size() == read.n.size();
        Picks rest = read;
        if (cut) {
            for (size_t i = 0; i < rest.n.size(); ++i) rest.n[i] -= std::min(rest.n[i], before.n[i]);
            rest.tokens -= before.tokens;
            put(before_, before);
            front = true;
        }
        put(turn_, rest);
    }
    if (this->tokens() == 0 && !shared) return;
    const auto note = [&](Note x) {
        notes_.erase(std::remove_if(notes_.begin(), notes_.end(), [&](const Note& y) { return y.n == x.n && y.hash == x.hash; }), notes_.end());
        notes_.push_front(std::move(x));
        if (notes_.size() > kNotes) notes_.pop_back();
    };
    // also what stands in front of the turn alone: a new chat with the same instructions finds them in the prompt cache and reads only its question
    if (front && turn < n) note({turn, of[(size_t) (std::lower_bound(at.begin(), at.end(), turn) - at.begin())], -1, before_, {}});
    note({n, h, turn, before_, turn_});
}

std::vector<uint8_t> ExpertKeep::choose(int keep, int k, std::vector<float>* scores) const {
    const int64_t E = experts_;
    std::vector<uint8_t> out((size_t) (layers_ * E), 0);
    std::vector<float> score((size_t) E);
    std::vector<int> order((size_t) E);
    const double u = (double) turn_.tokens, v = (double) before_.tokens;
    const float a = u + v > 0 ? (float) ((u + v) / (u + v + l0_)) : 0.0f;
    const double b = u > 0 ? std::max(u / (u + v), u / (u + kTurn)) : 0.0;
    const double in_turn = u > 0 ? (v > 0 ? b : 1.0) / (k * u) : 0.0, in_front = v > 0 ? (1.0 - b) / (k * v) : 0.0;
    for (int64_t l = 0; l < layers_; ++l) {
        std::fill(score.begin(), score.end(), 0.0f);
        for (int64_t j = 0; j < E; ++j) {
            const size_t at = (size_t) (l * E + j);
            const float r = (float) ((u > 0 ? in_turn * turn_.n[at] : 0.0) + (v > 0 ? in_front * before_.n[at] : 0.0));
            if (r == 0.0f) continue;
            const float* row = t_.data() + (l * E + j) * E;
            for (int64_t m = 0; m < E; ++m) score[(size_t) m] += r * row[m];
        }
        unit(score.data(), E);
        const float* p = prior_.data() + l * E;
        for (int64_t m = 0; m < E; ++m) score[(size_t) m] = a * score[(size_t) m] + (1.0f - a) * p[m];
        if (scores != nullptr) scores->insert(scores->end(), score.begin(), score.end());
        std::iota(order.begin(), order.end(), 0);
        const int64_t n = std::min<int64_t>(keep, E);
        std::partial_sort(order.begin(), order.begin() + n, order.end(),
                          [&](int x, int y) { return score[(size_t) x] > score[(size_t) y] || (score[(size_t) x] == score[(size_t) y] && x < y); });
        for (int64_t i = 0; i < n; ++i) out[(size_t) (l * E + order[(size_t) i])] = 1;
    }
    return out;
}

void expect_usage(std::vector<float>& usage, const std::vector<uint8_t>& table, const std::vector<float>& share, float picks) {
    if (usage.size() != share.size() || (!table.empty() && table.size() != share.size())) return;
    for (size_t i = 0; i < usage.size(); ++i) usage[i] = table.empty() || table[i] ? std::max(usage[i], picks * share[i]) : 0.0f;
}

void ExpertList::begin(std::vector<uint8_t> table, std::vector<float> score, int64_t layers, int64_t experts, int least, int most) {
    layers_ = layers; experts_ = experts; least_ = least; most_ = (int) std::min<int64_t>(most, experts);
    table_ = std::move(table);
    score_ = std::move(score);
    missed_.assign(table_.size(), 0.0f);
    recent_.assign(table_.size(), 0.0f);
    size_.resize((size_t) layers);
    for (int64_t l = 0; l < layers; ++l) size_[(size_t) l] = (int) std::count(table_.begin() + l * experts, table_.begin() + (l + 1) * experts, (uint8_t) 1);
}

float ExpertList::mean() const {
    return size_.empty() ? 0.0f : (float) std::accumulate(size_.begin(), size_.end(), 0) / (float) size_.size();
}

bool ExpertList::look(const std::vector<float>& used, float tokens) {
    const float fade = std::pow(0.5f, tokens / kHalf);
    bool changed = false;
    std::vector<int> order;
    for (int64_t l = 0; l < layers_; ++l) {
        const size_t at = (size_t) (l * experts_);
        const float *u = used.data() + at, *s = score_.data() + at;
        float *miss = missed_.data() + at, *lately = recent_.data() + at;
        uint8_t* have = table_.data() + at;
        int& size = size_[(size_t) l];
        double all = 0, in = 0, was = 0, was_in = 0;
        for (int64_t e = 0; e < experts_; ++e) {
            lately[e] = lately[e] * fade + u[e];
            all += u[e]; was += lately[e];
            if (have[e]) { in += u[e]; was_in += lately[e]; } else miss[e] += u[e];
        }
        if (all <= 0) continue;
        const bool grow = in < kLimit * all;
        const int n = grow ? std::min(kStep, most_ - size) : std::min(kStep, size - least_);
        if (n <= 0) continue;
        order.clear();
        for (int e = 0; e < (int) experts_; ++e) if ((have[e] != 0) != grow) order.push_back(e);
        const float* first = grow ? miss : lately;
        const auto more = [&](int a, int b) { return first[a] != first[b] ? first[a] > first[b] : s[a] != s[b] ? s[a] > s[b] : a < b; };
        std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) { return grow ? more(a, b) : more(b, a); });
        if (!grow) {
            double gone = 0;
            for (int i = 0; i < n; ++i) gone += lately[order[(size_t) i]];
            if (was_in - gone < std::min(kLimit + kSlack, 1.0f) * was) continue;
        }
        for (int i = 0; i < n; ++i) have[order[(size_t) i]] = grow;
        size += grow ? n : -n;
        changed = true;
    }
    return changed;
}

}  // namespace basalt::models::qwen4exp::serve
