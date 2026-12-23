// src/program/serve/tier_loan_line.hpp - `PEER`: the second card's expert tier lent to another process and taken back,
// apart from the engine, so the line's rules can be tested without one.
#pragma once

#include "basalt/model/tier_loan.hpp"

#include <cstdio>
#include <string>

namespace basalt::program::serve {

inline bool is_peer_line(const std::string& line) { return line == "PEER" || line.rfind("PEER ", 0) == 0; }

/// The answer to `PEER [LEND|HOME]` on the model `M`, whose tier_loan (model/adapter.hpp) does it. `busy`: slots decode, or a request
/// holds the serving thread; the tier may then start its way home, and land, but is not lent.
template <class M>
std::string peer_answer(M& model, const std::string& line, bool busy) {
    using basalt::model::LoanAsk;
    const std::string word = line.size() > 5 ? line.substr(5) : std::string();
    LoanAsk ask = LoanAsk::state;
    if (word == "LEND") ask = LoanAsk::lend;
    else if (word == "HOME") ask = LoanAsk::home;
    else if (!word.empty()) return "ERR PEER: expected PEER, PEER LEND or PEER HOME";
    if (ask == LoanAsk::lend && busy) return "ERR PEER: not while a request runs";
    basalt::model::TierLoan now;
    std::string err;
    if (!model.tier_loan(ask, now, err)) return "ERR PEER: " + (err.empty() ? std::string("this engine has no expert tier to lend") : err);
    char out[160];
    std::snprintf(out, sizeof out, "PEER state=%s card=%s vram_free_mib=%lld", basalt::model::loan_state_name(now.state), now.card.c_str(),
                  (long long) now.free_mib);
    return out;
}

}  // namespace basalt::program::serve
