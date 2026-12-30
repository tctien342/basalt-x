#include "loop_guard_detector.hpp"
#include "loop_guard_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string>

using basalt::serve::loop_guard::Detector;
using basalt::serve::loop_guard::Hit;
using basalt::serve::loop_guard::Policy;

namespace {

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (ok) return;
    std::printf("FAIL %s:%u\n", loc.function_name(), loc.line());
    std::exit(1);
}

void check_hit(const std::optional<Hit>& hit, int period, int tokens, int next, std::size_t start) {
    if (hit && hit->period == period && hit->tokens == tokens && hit->next_id == next && hit->start == start) return;
    std::printf("FAIL expected period=%d tokens=%d next=%d start=%zu\n", period, tokens, next, start);
    if (hit) std::printf("     got period=%d tokens=%d next=%d start=%zu\n", hit->period, hit->tokens, hit->next_id, hit->start);
    std::exit(1);
}

void exact_periods() {
    for (const int p : {1, 2, 7, 8, 64, 512}) {
        Detector detector;
        const int threshold = p < 8 ? 64 : std::max(3 * p, 96);
        for (int i = 0; i < threshold + 4; ++i) {
            const auto hit = detector.push(i % p, "");
            if (i + 1 < threshold) check(!hit);
            else check_hit(hit, p, i + 1, (i + 1) % p, 0);
        }
    }
}

void near_cycle(int p, int mismatches, bool expected) {
    Detector detector;
    const int threshold = std::max(3 * p, 96);
    for (int i = 0; i < threshold; ++i) {
        const int offset = i % p;
        const int id = i >= p && offset < mismatches ? i + threshold : offset;
        const auto hit = detector.push(id, "");
        if (expected && i + 1 == threshold) {
            const int start_of_last = threshold - p;
            const int next = start_of_last % p < mismatches ? start_of_last + threshold : start_of_last % p;
            check_hit(hit, p, threshold, next, 0);
        } else check(!hit);
    }
}

void near_cycles() {
    near_cycle(80, 4, true);    // 5%
    near_cycle(80, 12, false);  // 15%
    near_cycle(9, 1, false);
    near_cycle(10, 1, true);
    near_cycle(512, 51, true);
    near_cycle(512, 52, false);

    Detector detector;
    for (int i = 0; i < 300; ++i) {
        const int offset = i % 100;
        // Each aligned comparison has ten misses; one that straddles has twenty.
        const bool differs = (i >= 100 && offset >= 90) || (i >= 200 && offset < 10);
        const auto hit = detector.push(offset + (differs ? 100 : 0), "");
        if (i == 299) check_hit(hit, 100, 300, 100, 0);
        else check(!hit);
    }
}

void rolling_history_and_clear() {
    Detector detector;
    constexpr int prefix = 4096 + 27;
    for (int i = 0; i < prefix; ++i) check(!detector.push(i + 10000, ""));
    for (int i = 0; i < 4096 + 23; ++i) {
        const auto hit = detector.push(i % 7, "");
        if (i < 63) check(!hit);
        else {
            const int span = std::min(i + 1, 4096);
            check_hit(hit, 7, span, (i + 1) % 7, static_cast<std::size_t>(prefix + i + 1 - span));
        }
    }
    detector.clear();
    for (int i = 0; i < 64; ++i) {
        const auto hit = detector.push(88, "");
        if (i == 63) check_hit(hit, 1, 64, 88, 0);
        else check(!hit);
    }
}

void normalization() {
    Detector detector;
    for (int i = 0; i < 64; ++i) {
        const auto hit = detector.push(i, i % 2 == 0 ? "\n" : " \t");
        if (i == 63) check_hit(hit, 1, 64, 63, 0);
        else check(!hit);
    }

    detector.clear();
    int raw = 0;
    for (int i = 0; i < 20; ++i) {
        const int previous_white = i == 0 ? 0 : 1 + (i - 1) % 3;
        const auto word = detector.push(10, "repeat");
        if (++raw < 64) check(!word);
        else check_hit(word, 2 + previous_white, raw, 100, 0);
        const auto number = detector.push(100, " 123");
        if (++raw < 64) check(!number);
        else check_hit(number, 2 + previous_white, raw, 200, 0);
        for (int j = 0; j < 1 + i % 3; ++j) {
            ++raw;
            const auto hit = detector.push(200 + j, " ");
            if (raw < 64) check(!hit);
            else check_hit(hit, 3 + j, raw, 10, 0);
        }
    }
}

void counters() {
    Detector detector;
    for (const auto separator : {", ", "\n"}) {
        for (const bool split : {false, true}) {
            detector.clear();
            for (int n = 1; n <= 1500; ++n) {
                const auto digits = std::to_string(n);
                auto push = [&](int id, std::string_view piece) {
                    if (const auto hit = detector.push(id, piece)) {
                        std::printf("FAIL counting n=%d split=%d period=%d tokens=%d\n", n, split, hit->period, hit->tokens);
                        std::exit(1);
                    }
                };
                if (split) {
                    for (const char c : digits) push(c - '0', {&c, 1});
                } else push(n, digits);
                push(2000, separator);
            }
        }
    }

    detector.clear();
    for (int i = 0; i < 64; ++i) {
        const auto hit = detector.push(7, "7");
        if (i < 63) check(!hit);
        else check_hit(hit, 1, 64, 7, 0);
    }

    detector.clear();
    constexpr std::string_view prose[] = {" retry", " the", " same", " sequence", " of", " steps", " for", " counter "};
    for (int i = 0; i < 96; ++i) {
        const auto phase = i % 9;
        const int iteration = i / 9;
        const auto hit = phase < 8 ? detector.push(50 + phase, prose[phase])
                                   : detector.push(100 + iteration, std::to_string(iteration));
        if (i < 95) check(!hit);
        else check_hit(hit, 9, 96, 56, 0);
    }
}

void progressing_numeric_records() {
    // Exact tokenizer IDs and pieces from the last 127 tokens of the sampled handoff.
    static constexpr struct { int id; std::string_view piece; } tail[] = {
        {15, "0"}, {11, ","}, {43140, " depot"}, {220, " "},
        {15, "0"}, {11, ","}, {5416, " stock"}, {220, " "},
        {15, "0"}, {681, "),"}, {2743, " Log"}, {220, " "},
        {15, "0"}, {16, "1"}, {17, "2"}, {318, " ("},
        {21572, "delay"}, {220, " "}, {17, "2"}, {17, "2"},
        {11, ","}, {43140, " depot"}, {220, " "}, {20, "5"},
        {11, ","}, {5416, " stock"}, {220, " "}, {24, "9"},
        {16, "1"}, {681, "),"}, {2743, " Log"}, {220, " "},
        {15, "0"}, {17, "2"}, {19, "4"}, {318, " ("},
        {21572, "delay"}, {220, " "}, {19, "4"}, {19, "4"},
        {11, ","}, {43140, " depot"}, {220, " "}, {18, "3"},
        {11, ","}, {5416, " stock"}, {220, " "}, {16, "1"},
        {23, "8"}, {17, "2"}, {681, "),"}, {2743, " Log"},
        {220, " "}, {15, "0"}, {18, "3"}, {21, "6"},
        {318, " ("}, {21572, "delay"}, {220, " "}, {21, "6"},
        {21, "6"}, {11, ","}, {43140, " depot"}, {220, " "},
        {16, "1"}, {11, ","}, {5416, " stock"}, {220, " "},
        {22, "7"}, {21, "6"}, {681, "),"}, {2743, " Log"},
        {220, " "}, {15, "0"}, {19, "4"}, {23, "8"},
        {318, " ("}, {21572, "delay"}, {220, " "}, {23, "8"},
        {23, "8"}, {11, ","}, {43140, " depot"}, {220, " "},
        {21, "6"}, {11, ","}, {5416, " stock"}, {220, " "},
        {16, "1"}, {21, "6"}, {22, "7"}, {681, "),"},
        {2743, " Log"}, {220, " "}, {15, "0"}, {21, "6"},
        {15, "0"}, {318, " ("}, {21572, "delay"}, {220, " "},
        {16, "1"}, {24, "9"}, {11, ","}, {43140, " depot"},
        {220, " "}, {19, "4"}, {11, ","}, {5416, " stock"},
        {220, " "}, {21, "6"}, {16, "1"}, {681, "),"},
        {2743, " Log"}, {220, " "}, {15, "0"}, {22, "7"},
        {17, "2"}, {318, " ("}, {21572, "delay"}, {220, " "},
        {19, "4"}, {16, "1"}, {11, ","}, {43140, " depot"},
        {220, " "}, {17, "2"}, {11, ","},
    };
    Detector detector;
    for (const auto& row : tail) check(!detector.push(row.id, row.piece));

    // Repeating the same two records is a loop, not progress through the worklist.
    detector.clear();
    bool repeated = false;
    for (int i = 0; i < 3 * 41; ++i) {
        const auto& row = tail[4 + i % 41];
        if (detector.push(row.id, row.piece)) repeated = true;
    }
    check(repeated);

    // A single changing three-digit field is still allowed in a prose loop.
    detector.clear();
    constexpr std::string_view prose[] = {" retry", " the", " same", " steps", " for", " counter ",
                                          "", "", "", " again"};
    repeated = false;
    for (int i = 0; i < 10 * 12; ++i) {
        const int k = i % 10, n = i / 10;
        const char digit = static_cast<char>('0' + (n + k) % 10);
        const auto hit = k >= 6 && k <= 8 ? detector.push(digit, {&digit, 1})
                                         : detector.push(100 + k, prose[k]);
        repeated = repeated || bool(hit);
    }
    check(repeated);
}

void sentences() {
    constexpr std::string_view unit = "Review the current plan 12 before starting.";
    Detector detector;
    constexpr std::string_view pieces[] = {
        "  REVIEW the", " current  plan 1 before starting!",
        "Review the current", " plan 22 before starting\n",
        "Review the current plan", " 333 before starting?",
        "review the current plan 4444", " BEFORE starting\xe3\x80\x82 ",
    };
    for (int i = 0; i < 8; ++i) {
        const auto hit = detector.push(i, pieces[i]);
        if (i == 7) check_hit(hit, 2, 8, 6, 0);
        else check(!hit);
    }

    detector.clear();
    for (int i = 0; i < 14; ++i) check(!detector.push(i, "Unrelated text."));
    for (int i = 14; i < 20; ++i) {
        const auto hit = detector.push(i, unit);
        if (i == 19) check_hit(hit, 1, 6, 19, 14); // Exactly 30%.
        else check(!hit);
    }

    detector.clear();
    for (int i = 0; i < 3; ++i) check(!detector.push(i, unit));
    check_hit(detector.push(3, "Other text. Review the current plan 12 before starting. Different text"), 1, 4, -1, 0);

    detector.clear();
    for (int i = 0; i < 3; ++i) check(!detector.push(i, unit));
    for (int i = 3; i < 1024; ++i) check(!detector.push(i, "Unrelated text."));
    check(!detector.push(1024, unit));

    detector.clear();
    for (int i = 0; i < 60; ++i) check(!detector.push(i, "Review the current plan. Review the current plan."));
    // Repeated long units covering the same raw token must not double count.
    detector.clear();
    for (int i = 0; i < 7; ++i) check(!detector.push(i, "Unrelated text."));
    const std::string doubled = std::string(unit) + " " + std::string(unit);
    check(!detector.push(7, doubled));
    check(!detector.push(8, doubled)); // Four occurrences but only 2/9 raw tokens.
}

void fences() {
    Detector detector;
    constexpr auto repeated = "All systems should reuse the same check.\n";
    check(!detector.push(1, "  `"));
    check(!detector.push(2, "```cpp"));
    check(!detector.push(3, "\r\n"));
    for (int i = 0; i < 100; ++i) check(!detector.push(42, repeated));
    check(!detector.push(4, "```\n")); // Too short.
    check(!detector.push(5, "~~~~\n")); // Wrong marker.
    check(!detector.push(6, "```` after\n")); // Not a closing line.
    for (int i = 0; i < 100; ++i) check(!detector.push(42, repeated));
    check(!detector.push(7, "``"));
    check(!detector.push(8, "`` \n"));
    for (int i = 0; i < 4; ++i) {
        const auto hit = detector.push(50 + i, repeated);
        if (i == 3) check_hit(hit, 1, 4, 53, 208);
        else check(!hit);
    }

    detector.clear();
    check(!detector.push(1, "Examples include inline ``` and other text.\n"));
    for (int i = 0; i < 64; ++i) {
        const auto hit = detector.push(72, "x");
        if (i == 63) check_hit(hit, 1, 64, 72, 1);
        else check(!hit);
    }

    detector.clear();
    for (int i = 0; i < 3; ++i) check(!detector.push(i, repeated));
    check(!detector.push(8, "~~~\n"));
    check(!detector.push(42, repeated));
    detector.clear(); // Drops fence state and both detector histories.
    for (int i = 0; i < 4; ++i) {
        const auto hit = detector.push(i, repeated);
        if (i == 3) check_hit(hit, 1, 4, 3, 0);
        else check(!hit);
    }
}

void legitimate_structures() {
    Detector detector;
    const auto push = [&](int id, std::string_view text) {
        if (const auto hit = detector.push(id, text)) {
            std::printf("FAIL legitimate structure: id=%d period=%d tokens=%d\n", id, hit->period, hit->tokens);
            std::exit(1);
        }
    };
    const auto name = [](int i) {
        std::string key = "part-";
        key += static_cast<char>('A' + i / 26);
        key += static_cast<char>('A' + i % 26);
        return key;
    };
    push(1, "| Part | Value |\n| --- | --- |\n");
    for (int i = 0; i < 80; ++i) {
        push(2, "| ");
        push(100 + i, name(i));
        push(3, " | ");
        push(4, "in stock |\n");
    }
    detector.clear();
    push(1, "[\n");
    for (int i = 0; i < 80; ++i) {
        push(2, "  {\"name\":\"");
        push(100 + i, name(i));
        push(3, "\",\"available\":");
        push(4, "true");
        push(i < 79 ? 5 : 6, i < 79 ? "},\n" : "}\n");
    }
    push(7, "]");
    detector.clear();
    for (int i = 1; i < 81; ++i) {
        push(100 + i, std::to_string(i));
        push(2, ". ");
        push(3, "Inspect the connector for component ");
        push(200 + i, name(i));
        push(4, "\n");
    }
}


// A call's arguments: exempt from the detector, but an exact short cycle of call_repeat tokens stops the pass.
void call_frames() {
    constexpr int32_t close = 1000, tool = 1001;
    for (const int p : {1, 2, 16}) {
        Policy policy(2, false, close, tool);
        check(policy.committed(tool, "<tool_call>", true) == Policy::None);
        for (int i = 1; i <= Policy::call_repeat; ++i) {
            const auto action = policy.committed(7 + i % p, "x", true);
            check(action == (i == Policy::call_repeat ? Policy::Terminate : Policy::None));
        }
        check(policy.period == p && policy.tokens == Policy::call_repeat && policy.events == 1 && policy.level == 4);
        check(policy.committed(7, "x", true) == Policy::None);   // one event per pass
    }
    {   // a longer period for a while, and records that differ in a field, run on in a call
        Policy policy(2, true, close, tool);
        policy.committed(tool, "<tool_call>", true);
        for (int i = 0; i < 4 * Policy::call_repeat; ++i) check(policy.committed(100 + i % 17, "x", true) == Policy::None);
        for (int i = 0; i < 4 * Policy::call_repeat; ++i)
            check(policy.committed(i % 8 == 3 ? 500 + i / 8 : 200 + i % 8, "x", true) == Policy::None);
    }
    {   // observe mode reports the repeat once and stops nothing
        Policy policy(1, false, close, tool);
        policy.committed(tool, "<tool_call>", true);
        int observed = 0;
        for (int i = 0; i < 2 * Policy::call_repeat; ++i) observed += policy.committed(9, "x", true) == Policy::Observed;
        check(observed == 1 && policy.level == 0);
    }
    {   // the same repeat outside a call is an answer's: it may be wanted, so it runs far longer before it ends
        Policy policy(2, false, close, tool);
        int at = 0;
        while (policy.committed(9, "x", true) == Policy::None) ++at;
        check(at >= Policy::answer_repeat && at < Policy::answer_repeat + 128);
    }
}

} // namespace

int main() {
    exact_periods();
    near_cycles();
    rolling_history_and_clear();
    normalization();
    counters();
    progressing_numeric_records();
    sentences();
    fences();
    legitimate_structures();
    call_frames();
    std::puts("loop_guard_detector: 10 fixture groups passed");
}
