#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8, K8V5 and NVFP4 K/V (resident or streamed;
// NVFP4 uses segment attention mode 6, the rotated batch tail) and on FP16 K/V (resident or streamed: the segment
// append writes the host copy too). The other formats (rotated 4-bit, K8V4) have no segment attention kernels:
// their slots take turns on the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    (void) kv_resident;
    return kv == "int8" || kv == "k8v5" || kv == "nvfp4" || kv == "fp16";
}

}  // namespace basalt::models::qwen4exp::cli
