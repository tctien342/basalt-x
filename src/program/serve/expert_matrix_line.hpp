// src/program/serve/expert_matrix_line.hpp - the `EXPERTS` answer: the expert matrix as one line of JSON.
#pragma once

#include "basalt/core/expert_matrix.hpp"
#include "embed_line.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// home and heat are base64 of one byte per pair. heat: 0 = not used in the window, else 1..255 on a log scale up to the
/// most used pair's.
inline std::string expert_matrix_json(const basalt::core::ExpertMatrix& m, uint64_t seq) {
    const uint32_t most = m.uses.empty() ? 0u : *std::max_element(m.uses.begin(), m.uses.end());
    std::vector<uint8_t> heat(m.home.size(), 0);
    for (size_t i = 0; i < heat.size() && i < m.uses.size(); ++i)
        if (m.uses[i])
            heat[i] = (uint8_t) (most <= 1 ? 255 : 1 + std::lround(254.0 * std::log((double) m.uses[i]) / std::log((double) most)));
    long long counts[5] = {};
    for (const uint8_t h : m.home) ++counts[std::min<int>(h, 4)];
    static const char* const kNames[5] = {"gpu0", "gpu1", "cpu", "cpu_cached", "disk"};
    std::string out = "{\"layers\":" + std::to_string(m.layers) + ",\"experts\":" + std::to_string(m.experts) +
                      ",\"seq\":" + std::to_string(seq) + ",\"home\":\"" + base64_bytes(m.home.data(), m.home.size()) +
                      "\",\"heat\":\"" + base64_bytes(heat.data(), heat.size()) + "\",\"counts\":{";
    for (int i = 0; i < 5; ++i) out += std::string(i ? "," : "") + "\"" + kNames[i] + "\":" + std::to_string(counts[i]);
    return out + "},\"window_s\":" + std::to_string((long long) std::llround(m.window_s)) + "}";
}

}  // namespace basalt::program::serve
