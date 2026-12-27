// src/kernels/cpu/iq_avx2_bmi2.cpp - iq_avx2_rows.inc built for AVX2 + BMI2 without AVX-VNNI: the base build's arithmetic,
// the grid indices made with `pdep`, and on Broadwell IQ3_S's grid rows gathered and IQ3_XXS's signs decoded a block at a
// time.  Only called behind cpu_broadwell_ok() or cpu_bmi2_fast_ok().

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#define BASALT_IQ_VNNI 0
#define BASALT_IQ_BMI2 1
#define BASALT_IQ_EXPORT(name) name##_bmi2
#include "iq_avx2_rows.inc"
