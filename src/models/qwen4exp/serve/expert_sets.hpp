// src/models/qwen4exp/serve/expert_sets.hpp - the expert sets an engine holds (kernels/expert_set.hpp), by their digest.
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "basalt/models/qwen4exp/kernels/expert_set.hpp"

namespace basalt::models::qwen4exp::serve {

struct ExpertSets {
    struct Place { uint64_t digest = 0; int fewest = 0; };              ///< 0: free. `fewest`: experts kept in the layer that keeps the fewest
    std::array<Place, basalt::kernels::kExpertSets + 1> at{};

    /// The place of a set, 0 for digest 0 (the whole model), -1 when it is not loaded.
    int find(uint64_t digest) const {
        if (digest == 0) return 0;
        for (size_t i = 1; i < at.size(); ++i)
            if (at[i].digest == digest) return (int) i;
        return -1;
    }
};

}  // namespace basalt::models::qwen4exp::serve
