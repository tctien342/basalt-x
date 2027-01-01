// src/models/qwen4exp/load/repeats.hpp - layers that stand more than once in the pack (repeats.cpp).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp {

/// Looks for a block of layers that stands several times one after the other, every dense tensor byte for byte the same, and writes it to
/// `g.run_first`, `run_len` and `runs_made`; leaves them 0 when there is none, or anything else repeats than one such block.  Layers that
/// differ differ in their first bytes, so a model without repeats costs a few page reads a layer.
void find_runs(const basalt::GgufFile& f, basalt::core::ModelGeometry& g);

/// Where a start keeps what RepeatsCheck found: beside the learned profile; empty without one.
inline std::string repeats_file(const std::string& profile) { return profile.empty() ? "" : profile + ".repeats"; }

/// The row each layer's experts may use (ExpertLayout::rows) going by the geometry's runs and the layout's formats and sizes; empty when
/// there is no run or one of its layers is laid out otherwise.  Says nothing about the bytes.
std::vector<int32_t> repeated_rows(const basalt::core::ModelGeometry& g, const basalt::kernels::cpu::ExpertLayout& lay);

/// Compares the experts of every repeated layer with the first one's, byte for byte (15.9 GiB for Agnes-3.1-Pro).  `stop`: give up.
/// `busy`: wait while it says so, asked before every 16 MiB (beside a reply such reads cost it speed; the disk may know no priorities).
enum class SameExperts { Yes, No, Unknown };
SameExperts compare_repeats(const basalt::core::ModelFile& pack, const std::vector<int32_t>& rows, const std::atomic<bool>& stop,
                            const std::function<bool()>& busy = {});
bool write_repeats(const std::string& file, const basalt::core::ModelFile& pack, const std::vector<int32_t>& rows, bool same);

/// Lets the repeated layers use the first one's places when `file` says that a comparison of this very pack found their experts the same.
/// No file, another pack or another layout: every layer keeps its own.  `--exp share_experts=0` too.
void share_repeats(const basalt::core::ModelFile& pack, const basalt::core::ModelGeometry& g, const std::string& file);

/// Compares in the background, when the pack has repeated layers and `file` does not speak of it yet, and writes `file` for the next start.
/// `pack` and what `busy` reads outlive it (serve.cpp: they are the callers'); its end waits for one step of the reading.
class RepeatsCheck {
public:
    RepeatsCheck(const basalt::core::ModelFile& pack, const basalt::core::ModelGeometry& g, const std::string& file, std::function<bool()> busy);
    ~RepeatsCheck();
private:
    std::atomic<bool> stop_{false};
    std::thread work_;
};

}  // namespace basalt::models::qwen4exp
