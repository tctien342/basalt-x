// tests/program/think_hold_test.cpp - where a pass ends inside the thinking (think_hold.hpp).
#include "think_hold.hpp"

#include <cstdio>
#include <vector>

using basalt::program::serve::ThinkHold;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// The number of the token the pass ends with, 0 for none; ids 7 and 8 are the close and the call's opener.
static int ends_at(const char* key, const std::vector<const char*>& pieces) {
    ThinkHold h;
    if (!ThinkHold::parse(key, h)) return -1;
    int n = 0;
    for (const char* p : pieces) {
        ++n;
        if (h.ends_with(p[0] == '<' ? (p[1] == '/' ? 7 : 8) : 1, p[0] == '<' ? "" : p)) return n;
    }
    return 0;
}

int main() {
    CHECK(ends_at("1,7,8,0", {"a", ".\n\n", "b"}) == 2);
    CHECK(ends_at("1,7,8,0", {"a\n", "\n", "b"}) == 2);              // over two tokens
    CHECK(ends_at("1,7,8,0", {"a", "\n\nSo", "b"}) == 0);            // text behind the blank line: not there
    CHECK(ends_at("3,7,8,0", {"a\n\n", "b", "c", "d\n\n"}) == 4);    // not before token 3
    CHECK(ends_at("1,7,8,0", {"```py\n", "x\n\n", "y\n", "```", "\n\n", "z"}) == 5);
    CHECK(ends_at("1,7,8,0", {"``", "`\n\n", "``", "`", "\n\n"}) == 5);   // fences cut by tokens
    CHECK(ends_at("1,7,8,1", {"x\n\n", "```\n\n"}) == 2);            // begins inside a block
    CHECK(ends_at("1,7,8,2", {"\n", "a"}) == 1);                     // begins behind a line break
    CHECK(ends_at("1,7,8,0", {"\n", "a\n\n"}) == 2);
    CHECK(ends_at("1,7,8,0", {"a", "</think>", "b\n\n"}) == 0);
    CHECK(ends_at("1,7,8,0", {"a", "<tool_call>", "b\n\n"}) == 0);
    CHECK(ends_at("1,7,-1,0", {"a\n\n"}) == 1);                      // no call opener
    for (const char* bad : {"", "0,7,8,0", "1,7,8", "1,-1,8,0", "1,7,8,4", "1,7,8,0,", "x"}) CHECK(ends_at(bad, {"a\n\n"}) == -1);
    ThinkHold off;
    CHECK(!off.on() && !off.ends_with(1, "a\n\n"));
    if (g_fail == 0) std::printf("think_hold_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
