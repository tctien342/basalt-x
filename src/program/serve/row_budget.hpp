// src/program/serve/row_budget.hpp - the limit of the requests marked aside=1 (the server's comparisons) while another request runs:
// a share of the engine's time, or so many tokens a second, for all of them together.
#pragma once

#include <algorithm>
#include <cstddef>

namespace basalt::program::serve {

/// The budget fills with the clock and pays for what marked rows took, afterwards: it may go below zero, and then no marked slot
/// joins a round until it is paid back. One marked slot joins at a time, in turn. Nothing here applies while no other request runs.
class RowBudget {
public:
    /// So many windows in a row a slot whose turn it is joins, whatever they cost. More of them mean fewer changes between a lone
    /// slot's own windows and shared ones, and longer pauses in between.
    static constexpr int kJoinWindows = 1;
    static constexpr double kSavedMs = 100.0;   ///< at most what so much time brings is saved up

    int share() const { return share_; }     ///< percent of the engine's time, 0: no such limit
    int tokens() const { return tokens_; }   ///< tokens a second, 0: no such limit
    bool on() const { return share_ > 0 || tokens_ > 0; }
    bool applies() const { return applies_; }   ///< a limit is set and another request ran at the last `turn`
    /// One of the two is there at a time: a value above 0 turns the other one off. What is owed stays while one of them is changed,
    /// and goes when it is turned off or on: it is counted in that limit's own unit, milliseconds or tokens.
    void set_share(int percent) {
        if ((percent > 0) != (share_ > 0)) left_ = 0;
        if (percent > 0) tokens_ = 0;
        share_ = percent;
    }
    void set_tokens(int per_second) {
        if ((per_second > 0) != (tokens_ > 0)) left_ = 0;
        if (per_second > 0) share_ = 0;
        tokens_ = per_second;
    }

    /// Says for each slot whether the limit keeps it out of the next round (`rests`). `reads`: an unmarked request's prompt is read
    /// now. `room(b)`: slot `b` does not wait for KV room. (An unmarked one that does is not running: a marked slot may hold the room.)
    template <class Slots, class Room>
    void turn(Slots& slots, bool reads, double now_ms, Room room) {
        const int n = (int) slots.size();
        const auto runs = [&](int b) { const auto& s = slots[(size_t) b]; return s.active && !s.held && !s.swapped && room(b); };
        // `alone`: no other slot decodes beside that read. It is then planned as one that nothing runs beside, so the marked slots
        // rest to its end, also when the limit is taken off meanwhile: a window that came back into it would find no place kept.
        bool others = reads, alone = reads;
        for (int b = 0; b < n; ++b) {
            const auto& s = slots[(size_t) b];
            if (s.aside || !s.active || s.held) continue;
            alone = false;
            others = others || runs(b);
        }
        if (at_ms_ >= 0) left_ = std::min(rate() * kSavedMs, left_ + rate() * std::max(0.0, now_ms - at_ms_));
        at_ms_ = now_ms;
        applies_ = others && (on() || (alone && applies_));
        if (applies_ && !alone && (joins_ <= 0 || slot_ < 0 || slot_ >= n || !slots[(size_t) slot_].aside || !runs(slot_))) {
            const int last = slot_;
            joins_ = 0;
            for (int k = 1; left_ > 0 && joins_ == 0 && k <= n; ++k) {
                const int b = (std::max(last, -1) + k) % n;
                if (slots[(size_t) b].aside && runs(b)) slot_ = b, joins_ = kJoinWindows;
            }
        }
        for (int b = 0; b < n; ++b) slots[(size_t) b].rests = applies_ && slots[(size_t) b].aside && (alone || joins_ <= 0 || b != slot_);
    }

    /// A marked slot's window: its part of the window's time, and the tokens it wrote.
    void window(double ms, int written) {
        if (!applies_) return;
        left_ -= share_ > 0 ? ms : (double) written;
        --joins_;
    }
    /// A marked request's prompt was read in `ms`. (Tokens a second are the written ones: a read costs none.)
    void read(double ms) {
        if (applies_ && share_ > 0) left_ -= ms;
    }

private:
    double rate() const { return share_ > 0 ? share_ / 100.0 : tokens_ / 1000.0; }   ///< a millisecond brings so much
    int share_ = 0, tokens_ = 0;
    bool applies_ = false;
    double left_ = 0, at_ms_ = -1;
    int slot_ = -1, joins_ = 0;   ///< whose turn it is, and the windows left of it
};

}  // namespace basalt::program::serve
