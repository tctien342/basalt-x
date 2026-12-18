// tests/prefill/mxfp8_e2m1_probe.cu - F8 of the prefill track: can the block-scaled MMA take FP4 weights as they are?
// prefill/moe_mxfp8.cu widens every MXFP4 stage to E4M3 codes before `mma ... kind::mxf8f6f4 ... e4m3.e4m3`; the instruction
// also has an `.e2m1` operand type (4-bit codes in 8-bit containers). This probe finds where in the byte the code must sit
// and whether the products are bit for bit the widened path's. One warp, m16n8k32, UE8M0 scales of 1.
//   phase 1: every E2M1 code at every shift 0..4 in all of B (A all ones): D must be 32 x the code's value;
//   phase 2: random E4M3 A and random E2M1 B: D(e4m3.e2m1 at a shift) == D(e4m3.e4m3 on the widened codes), bit for bit.
// Prints one line per shift and exits 0 when some shift passes both phases (the answer), 1 when none, 77 without a GPU.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

__device__ __forceinline__ void mma_e4m3(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned sf = 0x7f7f7f7fu;
    const unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sf), "h"(z), "h"(z), "r"(sf), "h"(z), "h"(z));
}
__device__ __forceinline__ void mma_e2m1(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned sf = 0x7f7f7f7fu;
    const unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sf), "h"(z), "h"(z), "r"(sf), "h"(z), "h"(z));
}

// a: [16][32] E4M3 bytes; b: [32 k][8 n] bytes, B's code of (k, n) at b[n * 32 + k] (E4M3 for `wide`, else a 4-bit code << shift)
// d: [32 lanes][4]
template <bool WIDE>
__global__ void probe(const uint8_t* a, const uint8_t* b, float* d) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    unsigned af[4];
    auto ld4 = [&](const uint8_t* p) { unsigned v; std::memcpy(&v, p, 4); return v; };
    af[0] = ld4(a + g * 32 + 4 * t);
    af[1] = ld4(a + (g + 8) * 32 + 4 * t);
    af[2] = ld4(a + g * 32 + 16 + 4 * t);
    af[3] = ld4(a + (g + 8) * 32 + 16 + 4 * t);
    const unsigned b0 = ld4(b + g * 32 + 4 * t), b1 = ld4(b + g * 32 + 16 + 4 * t);
    float c[4] = {0, 0, 0, 0};
    if (WIDE) mma_e4m3(c, af, b0, b1);
    else mma_e2m1(c, af, b0, b1);
    for (int i = 0; i < 4; ++i) d[lane * 4 + i] = c[i];
}

const double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
const uint8_t kE4m3[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};   // the same magnitudes as E4M3 codes
double e2m1_value(int c) { return (c & 8 ? -1.0 : 1.0) * kMag[c & 7]; }
uint8_t widen(int c) { return (uint8_t) (kE4m3[c & 7] | (c & 8 ? 0x80 : 0)); }

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "mxfp8_e2m1_probe: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mxfp8_e2m1_probe: no GPU\n");
        return 77;
    }
    uint8_t *da = nullptr, *db = nullptr;
    float* dd = nullptr;
    if (!ok(cudaMalloc((void**) &da, 512), "alloc") || !ok(cudaMalloc((void**) &db, 256), "alloc") ||
        !ok(cudaMalloc((void**) &dd, 128 * 4), "alloc"))
        return 1;
    std::vector<uint8_t> a(512), b(256);
    std::vector<float> d(128);
    std::mt19937 rng(7);
    int passing = 0;
    for (int shift = 0; shift <= 4; ++shift) {
        int bad1 = 0, bad2 = 0;
        // phase 1: one code everywhere
        std::fill(a.begin(), a.end(), (uint8_t) 0x38);   // 1.0
        for (int code = 0; code < 16; ++code) {
            std::fill(b.begin(), b.end(), (uint8_t) (code << shift));
            cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
            cudaMemcpy(db, b.data(), 256, cudaMemcpyHostToDevice);
            probe<false><<<1, 32>>>(da, db, dd);
            if (!ok(cudaDeviceSynchronize(), "probe e2m1")) return 1;
            cudaMemcpy(d.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            for (float v : d) bad1 += std::fabs((double) v - 32.0 * e2m1_value(code)) > 1e-4;
        }
        // phase 2: random operands against the widened path
        for (int trial = 0; trial < 200; ++trial) {
            for (auto& x : a) {   // finite E4M3 of modest size: exponent field 5..9
                x = (uint8_t) (((5 + rng() % 5) << 3) | (rng() & 7) | ((rng() & 1) << 7));
            }
            std::vector<uint8_t> bw(256), bn(256);
            for (int i = 0; i < 256; ++i) {
                const int c = (int) (rng() & 15);
                bw[(size_t) i] = widen(c);
                bn[(size_t) i] = (uint8_t) (c << shift);
            }
            std::vector<float> dw(128);
            cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
            cudaMemcpy(db, bw.data(), 256, cudaMemcpyHostToDevice);
            probe<true><<<1, 32>>>(da, db, dd);
            cudaMemcpy(dw.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(db, bn.data(), 256, cudaMemcpyHostToDevice);
            probe<false><<<1, 32>>>(da, db, dd);
            if (!ok(cudaDeviceSynchronize(), "probe")) return 1;
            cudaMemcpy(d.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < 128; ++i) {
                uint32_t x, y;
                std::memcpy(&x, &d[(size_t) i], 4);
                std::memcpy(&y, &dw[(size_t) i], 4);
                bad2 += x != y;
            }
        }
        std::printf("shift %d: phase 1 %s (%d wrong), phase 2 %s (%d words differ)\n", shift, bad1 ? "FAIL" : "ok", bad1,
                    bad2 ? "FAIL" : "ok", bad2);
        if (!bad1 && !bad2) ++passing;
    }
    std::printf("mxfp8_e2m1_probe: %s\n", passing ? "a shift takes the codes as they are" : "no shift works");
    return passing ? 0 : 1;
}
