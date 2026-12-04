#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// Call after mapping every segment that preserves the free-memory target.
// The next segment must fit and improve the distance to the target strictly.
constexpr bool expert_regrow_nearer_target(uint64_t free, uint64_t target, uint64_t segment) {
    if (!segment || segment > free || free <= target) return false;
    const auto after = free - segment;
    return after >= target || target - after < free - target;
}

} // namespace basalt::models::qwen4exp::serve
