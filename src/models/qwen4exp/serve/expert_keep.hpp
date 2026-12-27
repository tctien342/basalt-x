// src/models/qwen4exp/serve/expert_keep.hpp - which experts a reply will need, told from the experts its prompt picked (KEEP, arXiv
// 2611.36547): the prompt is read with all experts, then the reply runs with the N of each layer that score best.
#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class ExpertKeep {
public:
    /// The predictor's file (tools/keep/README.md): "KEEP1", layers, experts, l0, prior [L, E], T [L, E, E].
    bool load(const std::string& path, int64_t layers, int64_t experts, std::string& err);
    bool loaded() const { return !t_.empty(); }
    const std::string& path() const { return path_; }

    /// Picks (layers x experts) of `tokens` rows.
    struct Picks {
        std::vector<uint32_t> n;
        int64_t tokens = 0;
    };

    /// What the prompt's rows of a conversation picked: `read`, on top of what an earlier request noted for a prefix of `ids`. The last
    /// user turn begins at `turn` (-1: not known); `before`: the part of `read` in front of it. Noted for the requests that go on from here.
    /// `shared`: rows of it were read together with other prompts, so the counts are of all of them. Without a note of exactly these tokens
    /// nothing is known of the prompt then, and that is what is noted.
    void add(const int32_t* ids, int64_t n, const Picks& read, int64_t turn, const Picks& before, bool shared = false);

    /// The `keep` best experts of each layer as a table of an expert set, from the counts of `add`'s last call. The last user turn counts
    /// b = max(u / (u + v), u / (u + 32)) of the whole (u: its tokens, v: those before it), or a long system prompt decides alone.
    /// `scores`, if given, takes every expert's score.
    std::vector<uint8_t> choose(int keep, int k, std::vector<float>* scores = nullptr) const;
    /// 0: nothing is known of the prompt, `choose` would give the prior alone.
    int64_t tokens() const { return before_.tokens + turn_.tokens; }
    /// Whether that is enough to choose from for a prompt of `n` tokens (its last one is the first window's): all of it, however short, or
    /// kFew of them. The last six are the template's, the same in every prompt: a list from them alone holds 65 % of what a reply needs at
    /// 256 experts, less than the prior's 77 %; with 16 of the prompt's own it is 90 %, with all 93 % (the predictor's held-out examples).
    /// In the engine 22 known tokens gave no bad token in 392.
    static constexpr int64_t kFew = 22;
    bool enough(int64_t n) const { return tokens() > 0 && (tokens() >= kFew || tokens() >= n - 1); }
    int64_t turn_tokens() const { return turn_.tokens; }

private:
    struct Note { int64_t n = 0; uint64_t hash = 0; int64_t turn = -1; Picks before, in_turn; };
    std::string path_;
    int64_t layers_ = 0, experts_ = 0;
    float l0_ = 256.0f;
    std::vector<float> prior_, t_;
    Picks before_, turn_;            // of the last `add`: before the last user turn, and in it
    std::deque<Note> notes_;         // the newest first
};

/// The usage counts that the cards' swaps follow, set ahead of a reply: `share`: of a layer's picks, the part each expert is expected to get;
/// `picks`: how many picks of a layer to count ahead. An expert the reply cannot pick (`table` 0; empty: it picks among all) counts nothing
/// and gives its place first. Never lowers what an expert that stays was used.
void expect_usage(std::vector<float>& usage, const std::vector<uint8_t>& table, const std::vector<float>& share, float picks);

/// A reply's experts while it writes (tools/keep/adaptive_shrink.py): each layer looks at what the last tokens would have picked among all experts.
/// Under kLimit of their weight in the list: kStep more, first those asked for and missed, then by the prompt's score. Else the kStep used least
/// lately go, if the rest still covers kLimit + kSlack of what was used lately.
class ExpertList {
public:
    static constexpr int kStep = 32, kLook = 16;   ///< experts at a time; tokens between two looks
    static constexpr float kLimit = 0.95f, kSlack = 0.03f, kHalf = 64.0f;   ///< kHalf: tokens after which a use counts half

    void begin(std::vector<uint8_t> table, std::vector<float> score, int64_t layers, int64_t experts, int least, int most);
    /// `used`: the weights that `tokens` rows gave each expert (layers x experts). True when the table changed.
    bool look(const std::vector<float>& used, float tokens);
    const std::vector<uint8_t>& table() const { return table_; }
    float mean() const;   ///< experts a layer
    bool on() const { return !table_.empty(); }
    void end() { table_.clear(); }

private:
    int64_t layers_ = 0, experts_ = 0;
    int least_ = 0, most_ = 0;
    std::vector<uint8_t> table_;
    std::vector<int> size_;
    std::vector<float> score_, missed_, recent_;
};

}  // namespace basalt::models::qwen4exp::serve
