// include/basalt/core/expert_matrix.hpp - the Engine page's expert matrix: one byte per (layer, expert) for where it is,
// and its routed uses over the last minute or two.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Where a pair's expert is (the matrix's home byte). A GPU one is 0 or 1 by the console's card number.
enum class MatrixHome : uint8_t { Gpu0 = 0, Gpu1 = 1, Cpu = 2, CpuCached = 3, File = 4 };

struct ExpertMatrix {
    int layers = 0, experts = 0;
    std::vector<uint8_t> home;     ///< MatrixHome per pair, layer by layer
    std::vector<uint32_t> uses;    ///< routed uses per pair over `window_s`
    double window_s = 0;
};

/// The console numbers cards in PCI bus order (nvidia-smi's), which CUDA's order and the plan's need not be: a card's
/// number is how many of the visible cards' bus ids ("0000:04:00.0") come before its own.
inline int pci_card_number(const std::string& bus, const std::vector<std::string>& visible) {
    return (int) std::count_if(visible.begin(), visible.end(), [&](const std::string& other) { return other < bus; });
}

/// Routed uses over a sliding window of kSpan to twice that: add() takes the counts since the last add.
class ExpertUseWindow {
public:
    static constexpr double kSpan = 60.0;
    void add(const std::vector<uint32_t>& counts, double now) {
        if (now_.size() != counts.size()) {
            now_.assign(counts.size(), 0u);
            before_.assign(counts.size(), 0u);
            start_ = before_start_ = now;
        }
        for (size_t i = 0; i < counts.size(); ++i) now_[i] += counts[i];
        if (now - start_ >= kSpan) {
            before_.swap(now_);
            std::fill(now_.begin(), now_.end(), 0u);
            before_start_ = start_;
            start_ = now;
        }
    }
    std::vector<uint32_t> uses() const {
        std::vector<uint32_t> out(now_);
        for (size_t i = 0; i < out.size(); ++i) out[i] += before_[i];
        return out;
    }
    double seconds(double now) const { return now_.empty() ? 0.0 : now - before_start_; }

private:
    std::vector<uint32_t> now_, before_;
    double start_ = 0, before_start_ = 0;
};

}  // namespace basalt::core
