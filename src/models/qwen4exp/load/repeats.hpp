// src/models/qwen4exp/load/repeats.hpp - layers that stand more than once in the pack (repeats.cpp).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

namespace basalt::models::qwen4exp {

/// Looks for a block of layers that stands several times one after the other, every dense tensor byte for byte the same, and writes it to
/// `g.run_first`, `run_len` and `runs_made`; leaves them 0 when there is none, or anything else repeats than one such block.  Layers that
/// differ differ in their first bytes, so a model without repeats costs a few page reads a layer.
void find_runs(const basalt::GgufFile& f, basalt::core::ModelGeometry& g);

}  // namespace basalt::models::qwen4exp
