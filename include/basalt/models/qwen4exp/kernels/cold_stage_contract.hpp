#pragma once

#include <cstdint>

namespace basalt::kernels {
#if defined(__CUDACC__)
#define BASALT_COLD_HD __host__ __device__
#else
#define BASALT_COLD_HD
#endif

// Window epoch and physical layer both have to match before a table lookup.
BASALT_COLD_HD constexpr bool cold_descriptor_valid(uint32_t id, uint32_t epoch, uint32_t bytes,
                                                     uint32_t current, int layer, int expected_layer,
                                                     int layers, int experts, uint64_t capacity) {
    return id != 0 && experts > 0 && id <= uint32_t(experts) && epoch != 0 && epoch == current &&
           layer >= 0 && layer < layers && layer == expected_layer && bytes != 0 &&
           (bytes & 15u) == 0 && bytes <= capacity;
}

enum class ColdAck { pending, ready, aborted };
// The doorbell namespace is reset after drain. Within one window it cannot wrap.
BASALT_COLD_HD constexpr ColdAck cold_ack(uint32_t observed, uint32_t ring) {
    return observed == ring ? ColdAck::ready : observed > ring ? ColdAck::aborted : ColdAck::pending;
}
#undef BASALT_COLD_HD
}  // namespace basalt::kernels
