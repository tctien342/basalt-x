#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Joint windows support unrotated INT8 or FP16 K/V, resident or streamed. Other formats take solo turns.
inline bool kv_has_batch_kernels(const std::string& kv) {
    return kv == "int8" || kv == "fp16";
}

}  // namespace basalt::models::qwen4exp::cli
