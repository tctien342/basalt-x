// src/models/qwen4exp/load/ple_file.hpp - another pack's n-gram table in place of the model's own (--ple-pack).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"

#include <string>

namespace basalt::models::qwen4exp {

/// Why `other`'s n-gram table cannot be read in place of `own`'s, empty when it can: the same rows, row width and hash constants.
/// The rows' format may differ (an IQ4_NL table's model reads a Q8_0 one).
std::string ple_table_misfit(const GgufFile& own, const GgufFile& other);

/// Opens `pack` (a .basalt) beside the opened model `model` and checks that its table fits; its tensors can be read by its path
/// from then on. False with the reason.
bool take_ple_pack(const std::string& model, const std::string& pack, std::string& err);

}  // namespace basalt::models::qwen4exp
