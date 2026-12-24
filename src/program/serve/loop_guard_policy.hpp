#pragma once

#include "loop_guard_detector.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

namespace basalt::serve::loop_guard {

// One policy per admitted decode pass. Phase markers are token IDs from the active template, not text heuristics.
class Policy {
public:
    enum Action { None, Observed, Nudge, Close, Terminate };
    Policy(int mode, bool thinking, int32_t close, int32_t tool)
        : mode_(mode), thinking_(thinking), close_(close), tool_(tool) {}

    Action committed(int32_t id, std::string_view bytes, bool closing_room) {
        if (tool_frame_) return in_call(id);
        if (id == tool_ || (thinking_ && id == close_) || bytes.empty()) {
            reset();
            if (id == tool_) tool_frame_ = true;
            if (id == close_) thinking_ = false;
            return None;
        }
        ++at_;
        const auto hit = detector_.push(id, bytes, thinking_);
        if (!hit) {
            level = 0;
            answer_ = 0;
            return None;
        }
        // A window-clipped start may move forward, but a new cycle cannot begin after the preceding hit's end.
        const bool same = level != 0 && hit->period == period && hit->start < at_ - 1;
        period = hit->period;
        tokens = hit->tokens;
        next_ = hit->next_id;
        if (!thinking_ && mode_ == 2) {      // no penalty and no early stop: people ask for repeats
            if (++answer_ < answer_repeat) return None;
            ++events;
            level = 4;
            return Terminate;
        }
        if (!same) {
            ++events;
            level = 1;
            since_ = at_;
            return mode_ == 1 ? Observed : Nudge;
        }
        if (mode_ == 2 && thinking_ && closing_room && at_ - since_ >= (size_t) std::min(2 * period, 128)) {
            level = 4;
            return Close;
        }
        return None;
    }

    bool suppress_drafts() const { return mode_ == 2 && level != 0; }
    int bias_id() const { return level == 1 && suppress_drafts() && at_ - since_ < 256 ? next_ : -1; }
    float bias() const { return -std::min(8.0f, 2.0f + (tokens - 1) * 0.01f); }

    int events = 0, level = 0, period = 0, tokens = 0;

    // A call's arguments are exempt from the detector (records, code and lists repeat legitimately), but a short cycle
    // repeated token for token this long is no argument: the pass stops as an answer loop does.
    static constexpr int call_period = 16, call_repeat = 256;

    // An answer ends only when it has done nothing but repeat itself for this many tokens.
    static constexpr int answer_repeat = 2048;

private:
    void reset() {
        detector_.clear();
        at_ = 0;
        level = 0;
        answer_ = 0;
    }

    Action in_call(int32_t id) {
        const int n = call_n_++;
        int hit = 0;
        for (int p = 1; p <= call_period; ++p) {
            run_[p] = n >= p && call_ids_[(n - p) % call_period] == id ? run_[p] + 1 : 0;
            if (hit == 0 && run_[p] + p >= call_repeat) hit = p;
        }
        call_ids_[n % call_period] = id;
        if (hit == 0 || call_hit_) return None;
        call_hit_ = true;
        ++events;
        period = hit;
        tokens = run_[hit] + hit;
        level = mode_ == 1 ? 0 : 4;
        return mode_ == 1 ? Observed : Terminate;
    }

    Detector detector_;
    int mode_;
    bool thinking_;
    int32_t close_, tool_;
    bool tool_frame_ = false;
    size_t at_ = 0, since_ = 0;
    int next_ = -1;
    int answer_ = 0;                                // tokens in a row that repeat, in an answer
    std::array<int32_t, call_period> call_ids_{};   // the call's last ids, for the exact repeat in it
    std::array<int, call_period + 1> run_{};        // [p]: the call's last ids that equal the id p before them
    int call_n_ = 0;
    bool call_hit_ = false;
};

}  // namespace basalt::serve::loop_guard
