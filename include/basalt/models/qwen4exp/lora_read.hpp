// include/basalt/models/qwen4exp/lora_read.hpp - one `--lora NAME=FILE` adapter read and checked against the model, for the host
// tables of kernels/lora.hpp: the start reads each file given on the command line, a hot `LORA ADD` reads the file it is given the
// same way.
#pragma once

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora {

struct Read {
    bool runnable = false;                                 ///< every module is of a kind this build runs
    std::string not_run;                                   ///< else the kinds it does not (for the log)
    size_t modules = 0;                                    ///< modules in the file
    std::vector<basalt::kernels::LoraModuleHost> layers;   ///< the layer modules (bit = `bit`), for lora_layer_set
    std::vector<basalt::kernels::LoraHeadHost> heads;      ///< its head module, if any
    int64_t head_vocab = -1;                               ///< the head module's output width, -1 without one
    std::string kinds;                                     ///< the kinds it has, comma-separated (the LORA status)
    uint64_t digest = 0;                                   ///< of the file's bytes: the adapter's content in the disk store's keys
};

/// Empty on success, else why the file was refused.  `head_vocab`: the head width an earlier adapter fixed (-1: none yet).
std::string read(const basalt::core::ModelGeometry& g, const std::string& name, const std::string& path, int bit,
                 int64_t head_vocab, Read& out);

}  // namespace basalt::models::qwen4exp::lora
