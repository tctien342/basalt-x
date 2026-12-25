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
    void add(const int32_t* ids, int64_t n, const Picks& read, int64_t turn, const Picks& before);

    /// The `keep` best experts of each layer as a table of an expert set, from the counts of `add`'s last call. The last user turn counts
    /// b = max(u / (u + v), u / (u + 32)) of the whole (u: its tokens, v: those before it), or a long system prompt decides alone.
    std::vector<uint8_t> choose(int keep, int k) const;
    int64_t tokens() const { return before_.tokens + turn_.tokens; }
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

}  // namespace basalt::models::qwen4exp::serve
