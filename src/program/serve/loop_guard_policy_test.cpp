#include "loop_guard_policy.hpp"

#include <cassert>
#include <cctype>
#include <iostream>
#include <map>
#include <vector>

using Guard = basalt::serve::loop_guard::Policy;

namespace {

// The tokens up to the first action other than None, or -1; `action` is what it was.
struct Stop { int at; Guard::Action action; };

template <class Next>
Stop first(Guard& guard, int tokens, Next next) {
    for (int i = 0; i < tokens; ++i) {
        const auto [id, bytes] = next(i);
        const auto action = guard.committed(id, bytes, true);
        if (action != Guard::None) return {i + 1, action};
    }
    return {-1, Guard::None};
}

struct Token { int id; std::string_view bytes; };

constexpr Token two_letters[] = {{700, "\xc4\x90"}, {701, "\xc4\x91"}};   // the loop of 2026-12-30
constexpr Token html = {600, "```html\n"}, closed = {601, "\n```\n"};

void code_blocks() {
    const auto loop = [](int i) { return two_letters[i % 2]; };
    for (const bool thinking : {false, true}) {
        Guard guard(2, thinking, 9, 10);
        assert(guard.committed(html.id, html.bytes, true) == Guard::None);
        for (int i = 0; i < 300; ++i) assert(guard.committed(1000 + i, "code ", true) == Guard::None);
        const auto stop = first(guard, 9000, loop);
        assert(stop.at == Guard::code_repeat && stop.action == (thinking ? Guard::Close : Guard::Terminate));
        assert(guard.events == 1 && guard.level == 4 && guard.period == 2 && guard.tokens == Guard::code_repeat);
    }
    {   // the thinking is not closed without room for the close; then as soon as there is
        Guard guard(2, true, 9, 10);
        guard.committed(html.id, html.bytes, true);
        for (int i = 0; i < 2000; ++i) assert(guard.committed(5, "x", false) == Guard::None);
        assert(guard.committed(5, "x", true) == Guard::Close);
    }
    {   // observe: once a block, and nothing stops
        Guard guard(1, false, 9, 10);
        for (int block = 1; block <= 2; ++block) {
            guard.committed(html.id, html.bytes, true);
            assert(first(guard, 2000, loop).action == Guard::Observed);
            assert(first(guard, 2000, loop).at == -1);
            guard.committed(closed.id, closed.bytes, true);
            guard.committed(602, "text\n", true);
            assert(guard.events == block && guard.level == 0);
        }
    }
    {   // what counts is one block: two that repeat for less than the limit, with text between them
        Guard guard(2, false, 9, 10);
        for (int block = 0; block < 4; ++block) {
            guard.committed(html.id, html.bytes, true);
            assert(first(guard, Guard::code_repeat - 1, loop).at == -1);
            guard.committed(closed.id, closed.bytes, true);
            guard.committed(603 + block, "text\n", true);
        }
        assert(guard.events == 0);
    }
}

// What people write in code and in files, token by token as the model's tokenizer cuts it (ids made up).
void wanted_repeats() {
    const auto passes = [](int tokens, auto next) {
        Guard code(2, false, 9, 10), call(2, false, 9, 10);
        code.committed(html.id, html.bytes, true);
        call.committed(10, "", true);
        assert(first(code, tokens, next).at == -1);
        return first(call, tokens, next).at == -1;
    };
    // rulers of 300 characters: each a token of its own at worst, or a few of many
    assert(!passes(300, [](int) { return Token{20, "\xe2\x96\x91"}; }));     // (a call stops at 256, as before)
    assert(passes(38, [](int) { return Token{21, "\xe2\x94\x80\xe2\x94\x80"}; }));
    assert(!passes(300, [](int i) { return i % 2 ? Token{22, " "} : Token{23, "-"}; }));
    // 300 zeros on one line: "0", ",", " "
    assert(!passes(900, [](int i) { return i % 3 == 0 ? Token{24, "0"} : i % 3 == 1 ? Token{25, ","} : Token{26, " "}; }));
    // a table of 40 rows of 24 zeros, 49 tokens a row
    assert(passes(40 * 49, [](int i) { return i % 49 == 48 ? Token{27, "],\n["} : i % 2 ? Token{25, ", "} : Token{24, "0"}; }));
    // 4 KB of base64 zeros: "AAAAAAAA"
    assert(!passes(512, [](int) { return Token{28, "AAAAAAAA"}; }));
    // a CSV of 400 rows that differ in their number alone, and one whose rows are the same but for a few here and there
    static constexpr std::string_view cell[] = {"", ",", "Hanoi", ",", "open", ",", "0", ".", "0", ",", "yes", ",", "none", ",", "0", ",", "a", ",", "b", "\n"};
    assert(passes(400 * 20, [](int i) { return Token{i % 20 ? 100 + i % 20 : 1000 + i / 20, i % 20 ? cell[i % 20] : "17"}; }));
    assert(passes(400 * 20, [](int i) { return Token{i % 20 == 8 && i / 20 * 7919 % 97 < 10 ? 99 : 100 + i % 20, cell[i % 20]}; }));
}

// In a call a block that is written again and again.
void blocks_in_a_call() {
    const auto lines = [](int period) { return [period](int i) { return Token{2000 + i % period, "line "}; }; };
    for (const int period : {17, 40, 255, 256}) {
        Guard guard(2, false, 9, 10);
        guard.committed(10, "", true);
        for (int i = 0; i < 700; ++i) assert(guard.committed(5000 + i, "start ", true) == Guard::None);
        const auto stop = first(guard, 9000, lines(period));
        assert(stop.action == Guard::Terminate && guard.period == period && guard.events == 1);
        assert(stop.at >= Guard::block_repeat && stop.at <= Guard::block_repeat + 16);
    }
    {   // a longer one stands there eight times before it counts, one past 512 tokens never
        Guard guard(2, false, 9, 10), longer(2, false, 9, 10);
        guard.committed(10, "", true);
        longer.committed(10, "", true);
        const auto stop = first(guard, 9000, lines(500));
        assert(stop.at >= 8 * 500 && stop.at <= 8 * 500 + 16 && guard.period == 500);
        assert(first(longer, 20000, lines(513)).at == -1);
    }
    {   // a block with repeats inside it: its rulers and zeros mislead for a while only
        Guard guard(2, false, 9, 10);
        guard.committed(10, "", true);
        const auto stop = first(guard, 9000, [](int i) { const int k = i % 90; return Token{k < 30 ? 1 : k < 60 ? 2 + k % 2 : k, "x"}; });
        assert(stop.action == Guard::Terminate && guard.period == 90 && stop.at <= Guard::block_repeat + 200);
    }
    Guard observe(1, false, 9, 10);
    observe.committed(10, "", true);
    assert(first(observe, 9000, lines(40)).action == Guard::Observed);
    assert(first(observe, 9000, lines(40)).at == -1 && observe.level == 0);
}

// One round of the answer of 2027-01-02 that wrote this 15 times, until max_tokens: some 1,100 tokens, no code block.
constexpr std::string_view written_15_times = R"TEXT(=> S_u = (1/2) S_parent + 1/2 + (1/(2c)) Σ S_c.
This relates S_u to parent and children. Not directly bottom-up.

Maybe define T_u = expected time from u to hit parent? There may be recurrence using children U? Let's derive directly for U_v=H(v,p). Starting at v. If v internal: U_v =1+avg children H(c,p). For child c of v, H(c,p) can be decomposed? Since p is parent of v, LCA(c,p)=p? Actually p is ancestor of c. To hit p from c, must hit v? Not necessarily; leaf in subtree c can jump directly to p, bypassing v. So H(c,p) not H(c,v)+H(v,p). But maybe H(c,p) = U_c + something? Starting c to p: first hit v? Is v necessary? To hit p, leaf jumps can go to p directly without v. So no.

But for leaf l in subtree c, jump to p with probability 1/d_l. So bypass possible.

Let's attempt compute U_v via solving a linear equation on the path from p to leaves using prefix sums. Maybe there is closed form in terms of subtree "K" quantities.

Recall stationary K_v recurrence: For non-root internal, K_v = S_v /? K_v = Σ K_child / (c_v - Σ K_child). This involved denominators. Maybe hitting times similarly have quantities satisfying recurrences.

Let's search memory: There is concept of "expected time to parent" maybe denoted dp1[v], and "expected time from ancestor to node" dp2. Recurrences:
Let sz[v] maybe. For y=1 scoring, solution uses dp[v] = something with children and depth. For x=1 scoring, uses another. Full solution maybe uses heavy-light and matrices.

Let's derive Up transformation using linear algebra and subtree aggregation.

For fixed target p, we want f_v for all v in subtree(v). The equations are linear. Let's write them for all nodes in subtree(v) with external B_p. Because leaf equations include prefix sums along path from p. This is like a linear system on a tree with nonlocal leaf-boundary. We can solve using two quantities per node: f_u as affine in f_parent? Let's try with prefix sums.

For target p, define for each node u (descendant of p), let f_u=H(u,p). For leaf l:
f_l = 1 + (1/d_l)[ f_v + Σ_{ancestors above v} H(a,v) + Σ_{ancestors between v and l, excluding v,l?} f_w ].
Let B_p = sum_{a proper ancestor of p} H(a,p). (If p=root, B=0.) Note f_p=0.
Thus leaf equation: f_l =1 + (1/d_l)( B_p + Σ_{a on path child(p)..parent(l)} f_a ).
This is exactly same as target p. We want solve for f_v.

Maybe we can express f_u for u in subtree(v) as linear function of f_parent(u) and B_p? Let's try with a parameterized recurrence top-down.

For a node u (descendant of v), suppose we know for its parent a relation? Let's define for each node u a function F_u(z) = expected time to hit parent? Hmm.

Consider target p fixed. Define for any node u in subtree(v), the equation at u if internal relates f_u to children. We can solve subtree u bottom-up expressing f_u as α_u f_parent(u) + β_u? But leaf equation includes all ancestors above parent, not just parent. However maybe the sum of ancestors can be represented by f_p and maybe a known prefix sum if we propagate a "potential". Let's introduce prefix sum S_u = sum of f along path root..u? Leaf equation uses prefix sum. Internal equation uses children. This resembles recurrences with prefix sums.

Let's derive for target p, define S_u = f_u + S_parent(u), with S_p=0. For leaf l:
f_l = 1 + (B_p + S_parent(l)) / d_l.
Then S_l = S_parent(l) + 1 + (B_p + S_parent(l))/d_l = 1 + (1+1/d_l) S_parent(l) + B_p/d_l.
This gives leaf S as affine in parent S.
For internal u: f_u = 1 + (1/c_u) Σ f_child. In terms of S: S_u = S_parent + f_u. Children S_c = S_u + f_c. So f_c = S_c - S_u. Equation:
S_u - S_parent = 1 + (1/c) Σ (S_c - S_u)
=> S_u - S_parent = 1 + (1/c)Σ S_c - S_u
=> 2 S_u = S_parent + 1 + (1/c)Σ S_c.
)TEXT";

// Words, numbers and single characters, which stand for the tokens: what counts is that the same text gives the same ids.
std::vector<Token> tokens_of(std::string_view text) {
    const auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
    std::map<std::string_view, int> ids;
    std::vector<Token> out;
    for (size_t at = 0, end; at < text.size(); at = end) {
        for (end = at + 1; end < text.size() && word(text[at]) && word(text[end]);) ++end;
        const auto piece = text.substr(at, end - at);
        out.push_back({ids.try_emplace(piece, 1000 + (int) ids.size()).first->second, piece});
    }
    return out;
}

// In an answer a passage longer than the detector's periods, outside code blocks.
void passages_in_an_answer() {
    const auto round = tokens_of(written_15_times);
    const int period = static_cast<int>(round.size());
    assert(period > Guard::answer_period);
    const auto again = [&](int i) { return round[i % period]; };
    const auto start = [](Guard& guard) { for (int i = 0; i < 700; ++i) assert(guard.committed(50000 + i, "start ", true) == Guard::None); };
    {
        Guard guard(2, false, 9, 10), twice(2, false, 9, 10), observe(1, false, 9, 10), closed_first(2, true, 9, 10);
        start(guard);
        const auto stop = first(guard, 15 * period, again);
        assert(stop.action == Guard::Terminate && guard.period == period && guard.events == 1 && guard.level == 4);
        assert(stop.at >= 3 * period && stop.at <= 3 * period + 16);
        assert(first(twice, 3 * period - 1, again).at == -1);
        assert(first(observe, 15 * period, again).action == Guard::Observed && first(observe, 15 * period, again).at == -1 && observe.level == 0);
        // what the thinking wrote does not count in the answer
        assert(first(closed_first, 2 * period, again).at == -1 && closed_first.committed(9, "", true) == Guard::None);
        assert(first(closed_first, 3 * period - 1, again).at == -1);
    }
    {   // the same rounds as code: written as asked; and text that stands between code blocks counts from its own begin
        Guard code(2, false, 9, 10), between(2, false, 9, 10);
        code.committed(html.id, html.bytes, true);
        assert(first(code, 15 * period, again).at == -1);
        for (int i = 0; i < 6; ++i) {
            assert(first(between, period, again).at == -1);
            between.committed(html.id, html.bytes, true);
            between.committed(closed.id, closed.bytes, true);
        }
    }
    {   // up to the detector's longest period the answer keeps its own, longer limit
        Guard guard(2, false, 9, 10);
        const auto stop = first(guard, 9000, [](int i) { return Token{2000 + i % 512, "word "}; });
        assert(stop.action == Guard::Terminate && stop.at >= Guard::answer_repeat);
    }
    {   // one word of each round is another: no repeat
        Guard guard(2, false, 9, 10);
        assert(first(guard, 20000, [](int i) { return Token{i % 800 == 400 ? 90000 + i : 2000 + i % 800, "word "}; }).at == -1);
    }
}

// In the thinking a passage longer than the detector's periods, token for token the same.
void passages_in_the_thinking() {
    const auto passage = [](int period) { return [period](int i) { return Token{2000 + i % period, "word "}; }; };
    for (const int period : {513, 1961, 4095, 4096}) {
        Guard guard(2, true, 9, 10);
        for (int i = 0; i < 700; ++i) assert(guard.committed(50000 + i, "start ", true) == Guard::None);
        const auto stop = first(guard, 20000, passage(period));
        assert(stop.action == Guard::Close && guard.period == period && guard.events == 1 && guard.level == 4);
        assert(stop.at >= 3 * period && stop.at <= 3 * period + 16 && guard.tokens >= 3 * period && guard.tokens <= stop.at);
        Guard twice(2, true, 9, 10), longer(2, true, 9, 10);
        assert(first(twice, 3 * period - 1, passage(period)).at == -1);
        assert(first(longer, 30000, passage(4097)).at == -1);
    }
    {   // one with code in it, which the detector skips, and too short for its own limits
        Guard guard(2, true, 9, 10);
        const auto stop = first(guard, 9000, [](int i) { const int k = i % 300; return k == 100 ? html : k == 200 ? closed : Token{2000 + k, "x"}; });
        assert(stop.action == Guard::Close && guard.period == 300 && stop.at <= Guard::passage_repeat + 16);
    }
    {   // the same passage with one other word in each round is no repeat
        Guard guard(2, true, 9, 10);
        assert(first(guard, 20000, [](int i) { return Token{i % 800 == 400 ? 90000 + i : 2000 + i % 800, "word "}; }).at == -1);
    }
    {   // closed as soon as there is room for the close; observe: told once
        Guard guard(2, true, 9, 10), observe(1, true, 9, 10);
        for (int i = 0; i < 4000; ++i) assert(guard.committed(2000 + i % 600, "word ", false) == Guard::None);
        assert(guard.committed(2000 + 4000 % 600, "word ", true) == Guard::Close);
        assert(first(observe, 9000, passage(600)).action == Guard::Observed && first(observe, 9000, passage(600)).at == -1 && observe.level == 0);
    }
}

} // namespace

int main() {
    code_blocks();
    passages_in_the_thinking();
    passages_in_an_answer();
    wanted_repeats();
    blocks_in_a_call();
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
    for (int i = 0; i < 63 + Guard::answer_repeat - 1; ++i) {
        assert(after_close.committed(3, "loop", true) == Guard::None);
        assert(!after_close.suppress_drafts() && after_close.bias_id() == -1);      // a wanted repeat is written as asked
    }
    assert(after_close.committed(3, "loop", true) == Guard::Terminate);

    // "Write it 40 times", in numbered lines: a period of 9 tokens, 360 of them. Then other text starts the count again.
    Guard wanted(2, false, 9, 10);
    constexpr std::string_view line[] = {"", ".", " I", " will", " not", " talk", " in", " class", ".\n"};
    for (int round = 0; round < 6; ++round) {
        for (int i = 0; i < 360; ++i) {
            const char digit = static_cast<char>('0' + i / 9 % 10);
            assert(wanted.committed(i % 9 ? 300 + i % 9 : digit, i % 9 ? line[i % 9] : std::string_view(&digit, 1), true) == Guard::None);
        }
        for (int i = 0; i < 40; ++i) assert(wanted.committed(500 + 40 * round + i, "other", true) == Guard::None);
    }
    assert(wanted.events == 0);

    Guard tool(2, false, 9, 10);
    assert(tool.committed(10, "", true) == Guard::None);
    for (int i = 0; i < Guard::call_repeat - 1; ++i) assert(tool.committed(3, "loop", true) == Guard::None);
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
    for (int i = 0; i < 25 * 90 && !terminated; ++i) {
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

    std::cout << "Loop guard policy: 14 fixture groups passed\n";
}
