// basalt/program/serve/think_hold.hpp - ends a pass at a paragraph's end inside the thinking.
//
// `think_hold=<after>,<close>,<tool>,<state>`: from the pass's token number `after` on, the pass ends with the first token whose
// text completes a blank line ("\n\n") outside a ``` block. The window keeps no row past that token, drafts accepted behind it
// included, so the server can write its own line there (a thinking template's next heading) and go on from the live state.
// The thinking's close token and the opener of a tool call switch it off for the rest of the pass. `state`: what the text
// before the pass left open, bit 0 a ``` block, bit 1 a line break as the last character. Plain values, no engine state.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string_view>

namespace basalt::program::serve {

class ThinkHold {
public:
    /// The key's value; false (and `out` off) for anything malformed.
    static bool parse(const char* text, ThinkHold& out) {
        int after = 0, close = -1, tool = -1, state = 0;
        char rest = 0;
        out = ThinkHold{};
        if (std::sscanf(text, "%d,%d,%d,%d%c", &after, &close, &tool, &state, &rest) != 4 || after < 1 || close < 0 || state < 0 || state > 3)
            return false;
        out.after_ = after;
        out.close_ = close;
        out.tool_ = tool;
        out.code_ = (state & 1) != 0;
        out.breaks_ = (state & 2) != 0 ? 1 : 0;
        return true;
    }

    bool on() const { return after_ > 0; }

    /// The pass's next token and its bytes (empty: a special one); true: the pass ends with it.
    bool ends_with(int32_t id, std::string_view bytes) {
        if (!on()) return false;
        if (id == close_ || id == tool_) {
            after_ = 0;
            return false;
        }
        ++n_;
        for (const char c : bytes) {
            breaks_ = c == '\n' ? breaks_ + 1 : 0;
            ticks_ = c == '`' ? ticks_ + 1 : 0;
            if (ticks_ == 3) {
                code_ = !code_;
                ticks_ = 0;
            }
        }
        return n_ >= after_ && breaks_ >= 2 && !code_;
    }

private:
    int after_ = 0;                  // 0: off
    int32_t close_ = -1, tool_ = -1;
    int64_t n_ = 0;
    int breaks_ = 0, ticks_ = 0;     // line breaks, backticks at the end of the text so far
    bool code_ = false;
};

}  // namespace basalt::program::serve
