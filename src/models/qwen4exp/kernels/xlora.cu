// src/models/qwen4exp/kernels/xlora.cu - see include/basalt/models/qwen4exp/kernels/xlora.hpp.
#include "basalt/models/qwen4exp/kernels/xlora.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::kernels {

void xlora_gu(const XloraArgs&, void*) { throw std::runtime_error("xlora_gu: not implemented"); }
void xlora_down(const XloraArgs&, void*) { throw std::runtime_error("xlora_down: not implemented"); }

}  // namespace basalt::kernels
