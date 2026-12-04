#pragma once

#include "loop_guard_detector.hpp"

#include <algorithm>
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
        if (tool_frame_) return None;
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
            return None;
        }
        // A window-clipped start may move forward, but a new cycle cannot begin after the preceding hit's end.
        const bool same = level != 0 && hit->period == period && hit->start < at_ - 1;
        period = hit->period;
        tokens = hit->tokens;
        next_ = hit->next_id;
        if (!same) {
            ++events;
            level = 1;
            since_ = at_;
            if (mode_ == 1) return Observed;
            if (!thinking_) { level = 4; return Terminate; }
            return Nudge;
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

private:
    void reset() {
        detector_.clear();
        at_ = 0;
        level = 0;
    }

    Detector detector_;
    int mode_;
    bool thinking_;
    int32_t close_, tool_;
    bool tool_frame_ = false;
    size_t at_ = 0, since_ = 0;
    int next_ = -1;
};

}  // namespace basalt::serve::loop_guard
