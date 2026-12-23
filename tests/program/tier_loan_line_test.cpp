// tests/program/tier_loan_line_test.cpp - the PEER line (tier_loan_line.hpp): what each word asks, that a tier is not lent
// while a request runs but may start home then, and the answers.
#include "tier_loan_line.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using namespace basalt::model;
using basalt::program::serve::is_peer_line;
using basalt::program::serve::peer_answer;

namespace {

// a tier whose refill lands at the second question after the word
struct Model {
    LoanState state = LoanState::home;
    int polls = 0;
    std::string refuse;
    std::vector<LoanAsk> asked;
    bool tier_loan(LoanAsk ask, TierLoan& now, std::string& err) {
        asked.push_back(ask);
        if (!refuse.empty()) { err = refuse; return false; }
        if (ask == LoanAsk::lend) state = LoanState::lent;
        else if (ask == LoanAsk::home && state == LoanState::lent) { state = LoanState::returning; polls = 0; }
        else if (state == LoanState::returning && ++polls == 2) state = LoanState::home;
        now = {state, "GPU-00", state == LoanState::lent ? 15440 : 542};
        return true;
    }
};
struct None {
    bool tier_loan(LoanAsk, TierLoan&, std::string&) { return false; }
};

}  // namespace

int main() {
    CHECK(is_peer_line("PEER") && is_peer_line("PEER LEND") && !is_peer_line("PEERS") && !is_peer_line("SET peer 1"));
    Model m;
    CHECK(peer_answer(m, "PEER", false) == "PEER state=home card=GPU-00 vram_free_mib=542");
    CHECK(peer_answer(m, "PEER LEND", true) == "ERR PEER: not while a request runs");
    CHECK(m.asked.size() == 1 && m.state == LoanState::home);   // the model was not asked
    CHECK(peer_answer(m, "PEER LEND", false) == "PEER state=lent card=GPU-00 vram_free_mib=15440");
    CHECK(peer_answer(m, "PEER", true).rfind("PEER state=lent ", 0) == 0);
    CHECK(peer_answer(m, "PEER HOME", true).rfind("PEER state=returning ", 0) == 0);   // beside a running request
    CHECK(peer_answer(m, "PEER HOME", true).rfind("PEER state=returning ", 0) == 0);   // asked twice: the same refill
    CHECK(peer_answer(m, "PEER", true).rfind("PEER state=home ", 0) == 0);
    const size_t n = m.asked.size();
    CHECK(peer_answer(m, "PEER AWAY", false) == "ERR PEER: expected PEER, PEER LEND or PEER HOME" && m.asked.size() == n);
    m.refuse = "the driver has no VRAM for another expert-cache segment";
    CHECK(peer_answer(m, "PEER HOME", false) == "ERR PEER: " + m.refuse);
    None none;
    CHECK(peer_answer(none, "PEER LEND", false) == "ERR PEER: this engine has no expert tier to lend");
    if (g_fail == 0) std::puts("tier_loan_line_test: ok");
    return g_fail == 0 ? 0 : 1;
}
