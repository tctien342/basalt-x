// src/models/qwen4exp/kernels/xlora_cpu.cpp - the CPU tier's twins of xlora_dev.cuh (see include/basalt/models/qwen4exp/kernels/xlora.hpp): the
// same int8 weights and slice layout, fp32 arithmetic on the f32 input row (the CUDA tiers use the tier's q8_1 row).
#include "basalt/models/qwen4exp/kernels/xlora.hpp"

#pragma GCC optimize("fp-contract=off")   // (the same order of operations as xlora_dev.cuh, never fused; the f32 row makes the bits differ from the CUDA tiers anyway)

#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::kernels {
namespace {

float f16f(uint16_t h) {   // IEEE half -> float
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {   // subnormal
            e = 127 - 15 + 1;
            while (!(m & 1024u)) { m <<= 1; --e; }
            u = s | (e << 23) | ((m & 1023u) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// z_k = (A row k) . v for k < r: A int8 [r][in] with an f16 scale per 32 inputs
void a_rows(const int8_t* aq, const uint16_t* as, const float* v, int in, int r, float* z) {
    for (int k = 0; k < r; ++k) {
        float acc = 0.0f;
        for (int b = 0; b < in / 32; ++b) {
            float s = 0.0f;
            const int8_t* q = aq + (size_t) k * in + (size_t) b * 32;
            for (int i = 0; i < 32; ++i) s += (float) q[i] * v[b * 32 + i];
            acc += s * f16f(as[(size_t) k * (in / 32) + b]);
        }
        z[k] = acc;
    }
}

// out[o] = (s * d_B[o]) * sum_k qB[o][k] z[k]
float b_row(const int8_t* bq, const float* bs, const float* z, float s, int o, int r) {
    float acc = 0.0f;
    for (int k = 0; k < r; ++k) acc += (float) bq[(size_t) o * r + k] * z[k];
    return (s * bs[o]) * acc;
}

}  // namespace

void xl_gu_entry_cpu(const uint8_t* slice, const float* x, float* gate, float* up, float s_gu, int H, int I, int r) {
    const int nb = H / 32;
    const int8_t* aq = reinterpret_cast<const int8_t*>(slice);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(slice + (size_t) r * H);
    const int8_t* bq = reinterpret_cast<const int8_t*>(slice + (size_t) r * H + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(slice + (size_t) r * H + (size_t) r * nb * 2 + (size_t) 2 * I * r);
    std::vector<float> z((size_t) r);
    a_rows(aq, as, x, H, r, z.data());
    for (int o = 0; o < I; ++o) gate[o] += b_row(bq, bs, z.data(), s_gu, o, r);
    for (int o = 0; o < I; ++o) up[o] += b_row(bq, bs, z.data(), s_gu, I + o, r);
}

void xl_dy_entry_cpu(const uint8_t* slice, const float* h, float* dy, float s_dn, int H, int I, int r) {
    const int nb = I / 32;
    const uint8_t* d = slice + xl_gu_bytes(r, H, I);
    const int8_t* aq = reinterpret_cast<const int8_t*>(d);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(d + (size_t) r * I);
    const int8_t* bq = reinterpret_cast<const int8_t*>(d + (size_t) r * I + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(d + (size_t) r * I + (size_t) r * nb * 2 + (size_t) H * r);
    std::vector<float> z((size_t) r);
    a_rows(aq, as, h, I, r, z.data());
    for (int o = 0; o < H; ++o) dy[o] = b_row(bq, bs, z.data(), s_dn, o, r);
}

}  // namespace basalt::kernels
