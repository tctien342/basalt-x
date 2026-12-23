// include/basalt/model/tier_loan.hpp - the second card's expert tier on loan to another process (a training job) while the
// engine goes on answering from the main card; its experts are computed from their RAM copy meanwhile.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::model {

enum class LoanAsk : uint8_t {
    state,   ///< where the tier is; a finished refill is taken into use here
    lend,    ///< its VRAM goes to the driver
    home     ///< its VRAM is taken back and the refill started, beside whatever runs
};
enum class LoanState : uint8_t { home, lent, returning };

inline const char* loan_state_name(LoanState s) {
    return s == LoanState::home ? "home" : s == LoanState::lent ? "lent" : "returning";
}

struct TierLoan {
    LoanState state = LoanState::home;
    std::string card;        ///< the card as CUDA_VISIBLE_DEVICES takes it: GPU-<uuid>
    int64_t free_mib = 0;    ///< its free VRAM now
};

}  // namespace basalt::model
