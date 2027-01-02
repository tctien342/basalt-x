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
        if (tool_frame_) return in_call(id);
        if (id == tool_ || (thinking_ && id == close_) || bytes.empty()) {
            reset();
            if (id == tool_) tool_frame_ = true;
            if (id == close_) thinking_ = false;
            return None;
        }
        ++at_;
        const auto hit = detector_.push(id, bytes, thinking_);
        if (thinking_ || !detector_.fenced()) {
            const int block = passage_.push(id, passage_repeat, passage_times);
            if (block > (thinking_ ? 0 : answer_period) && !passage_hit_ && (mode_ == 1 || !thinking_ || closing_room)) {
                passage_hit_ = true;
                return stopped(block, passage_.tokens(), thinking_ ? Close : Terminate);
            }
        } else passage_.clear();
        if (!hit) {
            level = 0;
            answer_ = 0;
            if (detector_.fenced()) return in_code(id, closing_room);
            code_.clear();
            code_hit_ = false;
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
    // (ShortRepeat) repeated token for token this long is no argument: the pass stops as an answer loop does.
    static constexpr int call_repeat = 256;

    // So does a longer block (BlockRepeat) that fills this many tokens and stands there this many times. Measured
    // 2026-12-30: none in 943 calls that the model wrote, one in 13,419 files of up to 200 KB (an icon).
    static constexpr int block_repeat = 2048, block_times = 8;

    // And a passage, token for token the same, that fills this many tokens and stands there this many times: it closes the
    // thinking, code blocks included, and ends an answer, outside of them. In an answer only a period that the detector does
    // not know, as below that people ask for repeats (answer_repeat).
    static constexpr int passage_repeat = 1536, passage_times = 3, answer_period = 512;

    // A code block, which the detector skips: a short cycle this long closes the thinking or ends the answer. The longest
    // in those files was 477 tokens; 4 KB of base64 zeros are 512, 300 zeros on one line 900.
    static constexpr int code_repeat = 1024;

    // An answer ends only when it has done nothing but repeat itself for this many tokens.
    static constexpr int answer_repeat = 2048;

private:
    void reset() {
        detector_.clear();
        at_ = 0;
        level = 0;
        answer_ = 0;
        code_.clear();
        code_hit_ = false;
        passage_.clear();
        passage_hit_ = false;
    }

    Action in_call(int32_t id) {
        const int cycle = call_.push(id, call_repeat), block = block_.push(id, block_repeat, block_times);
        if ((cycle == 0 && block == 0) || call_hit_) return None;
        call_hit_ = true;
        return cycle != 0 ? stopped(cycle, call_.tokens(cycle), Terminate) : stopped(block, block_.tokens(), Terminate);
    }

    Action in_code(int32_t id, bool closing_room) {
        const int cycle = code_.push(id, code_repeat);
        if (cycle == 0 || code_hit_ || (mode_ == 2 && thinking_ && !closing_room)) return None;
        code_hit_ = true;
        return stopped(cycle, code_.tokens(cycle), thinking_ ? Close : Terminate);
    }

    Action stopped(int cycle, int length, Action action) {
        ++events;
        period = cycle;
        tokens = length;
        level = mode_ == 1 ? 0 : 4;
        return mode_ == 1 ? Observed : action;
    }

    Detector detector_;
    int mode_;
    bool thinking_;
    int32_t close_, tool_;
    bool tool_frame_ = false;
    size_t at_ = 0, since_ = 0;
    int next_ = -1;
    int answer_ = 0;                                // tokens in a row that repeat, in an answer
    detail::ShortRepeat call_, code_;               // of the call's arguments; of the open code block
    detail::BlockRepeat<512> block_;
    detail::BlockRepeat<4096> passage_;             // 64 KiB
    bool call_hit_ = false, code_hit_ = false, passage_hit_ = false;    // one event per call pass, per code block and per phase
};

}  // namespace basalt::serve::loop_guard
