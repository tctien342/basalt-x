#include "loop_guard_policy.hpp"

#include <cassert>
#include <iostream>

using Guard = basalt::serve::loop_guard::Policy;

int main() {
    Guard thinking(2, true, 9, 10);
    for (int i = 0; i < 63; ++i) assert(thinking.committed(3, "loop", true) == Guard::None);
    assert(thinking.committed(3, "loop", true) == Guard::Nudge);
    assert(thinking.suppress_drafts() && thinking.level == 1 && thinking.bias_id() == 3 && thinking.bias() < 0);
    assert(thinking.committed(3, "loop", true) == Guard::None);
    assert(thinking.committed(3, "loop", true) == Guard::Close);
    assert(thinking.events == 1 && thinking.level == 4);

    Guard recovered(2, true, 9, 10);
    for (int i = 0; i < 64; ++i) recovered.committed(3, "loop", true);
    assert(recovered.committed(4, "different", true) == Guard::None);
    assert(!recovered.suppress_drafts() && recovered.bias_id() == -1);

    Guard observe(1, true, 9, 10);
    for (int i = 0; i < 63; ++i) observe.committed(3, "loop", true);
    assert(observe.committed(3, "loop", true) == Guard::Observed);
    for (int i = 0; i < 256; ++i) assert(observe.committed(3, "loop", true) == Guard::None);
    assert(!observe.suppress_drafts() && observe.bias_id() == -1 && observe.events == 1);

    Guard after_close(2, true, 9, 10);
    for (int i = 0; i < 60; ++i) after_close.committed(3, "loop", true);
    assert(after_close.committed(9, "", true) == Guard::None);
    for (int i = 0; i < 63; ++i) assert(after_close.committed(3, "loop", true) == Guard::None);
    assert(after_close.committed(3, "loop", true) == Guard::Terminate);

    Guard tool(2, false, 9, 10);
    assert(tool.committed(10, "", true) == Guard::None);
    for (int i = 0; i < 256; ++i) assert(tool.committed(3, "loop", true) == Guard::None);
    assert(tool.events == 0);
    // Exact emitted token bytes (equal pieces share an ID), including the answer's original lead-in.
    static constexpr struct { int id; std::string_view bytes; } code[] = {
        {1000, "ENABLE"}, {1001, "_EXPORT"}, {1002, " ="}, {1003, " True"},
        {1004, "\n"}, {1005, "FIELD"}, {1006, "_"}, {1007, "0"},
        {1007, "0"}, {1007, "0"}, {1002, " ="}, {1008, " (\""},
        {1009, "coordinate"}, {1006, "_"}, {1007, "0"}, {1007, "0"},
        {1007, "0"}, {1010, "\","}, {1011, " \""}, {1012, "m"},
        {1013, "eters"}, {1010, "\","}, {1011, " \""}, {1014, "sample"},
        {1015, "d"}, {1010, "\","}, {1016, " "}, {1007, "0"},
        {1017, ")"}, {1004, "\n"}, {1005, "FIELD"}, {1006, "_"},
        {1007, "0"}, {1007, "0"}, {1018, "1"}, {1002, " ="},
        {1008, " (\""}, {1009, "coordinate"}, {1006, "_"}, {1007, "0"},
        {1007, "0"}, {1018, "1"}, {1010, "\","}, {1011, " \""},
        {1012, "m"}, {1013, "eters"}, {1010, "\","}, {1011, " \""},
        {1014, "sample"}, {1015, "d"}, {1010, "\","}, {1016, " "},
        {1018, "1"}, {1017, ")"}, {1004, "\n"}, {1005, "FIELD"},
        {1006, "_"}, {1007, "0"}, {1007, "0"}, {1019, "2"},
        {1002, " ="}, {1008, " (\""}, {1009, "coordinate"}, {1006, "_"},
        {1007, "0"}, {1007, "0"}, {1019, "2"}, {1010, "\","},
        {1011, " \""}, {1012, "m"}, {1013, "eters"}, {1010, "\","},
        {1011, " \""}, {1014, "sample"}, {1015, "d"}, {1010, "\","},
        {1016, " "}, {1019, "2"}, {1017, ")"}, {1004, "\n"},
        {1005, "FIELD"}, {1006, "_"}, {1007, "0"}, {1007, "0"},
        {1020, "3"}, {1002, " ="}, {1008, " (\""}, {1009, "coordinate"},
        {1006, "_"}, {1007, "0"}, {1007, "0"}, {1020, "3"},
        {1010, "\","}, {1011, " \""}, {1012, "m"}, {1013, "eters"},
        {1010, "\","}, {1011, " \""}, {1014, "sample"}, {1015, "d"},
        {1010, "\","}, {1016, " "}, {1020, "3"}, {1017, ")"},
        {1004, "\n"},
    };
    Guard code_answer(2, false, 9, 10);
    for (const auto& token : code) assert(code_answer.committed(token.id, token.bytes, true) == Guard::None);

    // The same numeric record verbatim does qualify as a terminating answer loop.
    Guard repeated_code(2, false, 9, 10);
    bool terminated = false;
    for (int i = 0; i < 125 && !terminated; ++i) {
        const auto& token = code[5 + i % 25];
        terminated = repeated_code.committed(token.id, token.bytes, true) == Guard::Terminate;
    }
    assert(terminated);

    // One changing digit in a long cycle fits the ordinary raw mismatch budget; still not an answer loop.
    Guard numbered_answer(2, false, 9, 10), numbered_thinking(2, true, 9, 10);
    constexpr std::string_view counter[] = {" Step", " ", "", ":", " re", " check", " the", " current", " plan", " again", " please", ".\n"};
    bool nudged = false;
    for (int i = 0; i < 120; ++i) {
        const int phase = i % 12;
        const char digit = static_cast<char>('0' + i / 12);
        const int id = phase == 2 ? digit : 200 + phase;
        const std::string_view piece = phase == 2 ? std::string_view(&digit, 1) : counter[phase];
        assert(numbered_answer.committed(id, piece, true) == Guard::None);
        nudged |= numbered_thinking.committed(id, piece, true) == Guard::Nudge;
    }
    assert(nudged);

    std::cout << "Loop guard policy: 8 fixture groups passed\n";
}
