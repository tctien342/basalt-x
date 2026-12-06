// tests/models/qwen4exp/expert_ff_slice_test.cpp - an expert blob cut into its two ff halves (decode/expert_ff_slice.hpp), host only.
//
// A random blob at the real widths (hidden 2048, ff 512) in the layout of kernels/moe_ffn.hpp: every row of each half's gate, up and
// down matrices equals the whole expert's rows (columns) it stands for, the tail is copied, the padding is zero and the size is the
// blob size of width 256; the SwiGLU expert of the whole blob equals the sum of the halves' (double, dequantized weights); the refusals
// (a width that does not cut into whole blocks, a third half) write nothing.
#include "basalt/models/qwen4exp/decode/expert_ff_slice.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using basalt::core::expert_blob_bytes;
using basalt::core::expert_ff_slice;
using basalt::core::expert_ff_slice_bytes;
using basalt::core::expert_tail_offset;

constexpr int H = 2048, F = 512;
int fails = 0;

void check(bool ok, const char* what) {
    std::printf("  %-60s %s\n", what, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

double ue4m3(unsigned c) {
    const unsigned e = c >> 3, m = c & 7;
    return e == 0 ? m / 512.0 : (8 + m) * std::ldexp(1.0, (int) e - 10);
}
const double kE2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// value (r, c) of a row-major NVFP4 matrix of `cols` columns at p (blocks of 64: four group scales, then 32 code bytes where group s
// keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one)
double at(const uint8_t* p, int cols, int r, int c) {
    const uint8_t* blk = p + ((size_t) r * (size_t) (cols / 64) + (size_t) (c / 64)) * 36;
    const int sub = (c % 64) / 16, j = c % 16;
    const uint8_t b = blk[4 + 8 * sub + (j % 8)];
    return kE2m1[j < 8 ? b & 15 : b >> 4] * ue4m3(blk[sub]);
}

// the expert's output for x: down (silu(gate x) * up x), each matrix times its tail scale
double expert_out(const uint8_t* blob, int hidden, int ff, const std::vector<double>& x, int out_row) {
    const uint8_t* gate = blob;
    const uint8_t* up = blob + (size_t) ff * (size_t) (hidden / 64) * 36;
    const uint8_t* dn = up + (size_t) ff * (size_t) (hidden / 64) * 36;
    float tail[4];
    std::memcpy(tail, blob + expert_tail_offset(hidden, ff), 16);
    double y = 0;
    for (int r = 0; r < ff; ++r) {
        double g = 0, u = 0;
        for (int c = 0; c < hidden; ++c) {
            g += at(gate, hidden, r, c) * x[(size_t) c];
            u += at(up, hidden, r, c) * x[(size_t) c];
        }
        g *= tail[0];
        u *= tail[1];
        y += at(dn, ff, out_row, r) * tail[2] * (g / (1 + std::exp(-g)) * u);
    }
    return y;
}
}  // namespace

int main() {
    std::mt19937 rng(7);
    const size_t full_bytes = expert_blob_bytes(H, F), half_bytes = expert_ff_slice_bytes(H, F);
    std::printf("expert_ff_slice: hidden %d, ff %d -> 2 x %d; blob %zu bytes, half %zu bytes\n", H, F, F / 2, full_bytes, half_bytes);
    check(half_bytes == expert_blob_bytes(H, F / 2), "half size is the blob size of width ff / 2");
    check(expert_tail_offset(H, F) == 2 * (size_t) F * (H / 64) * 36 + (size_t) H * (F / 64) * 36, "tail offset formula");

    std::vector<uint8_t> full(full_bytes, 0);
    const size_t tail_at = expert_tail_offset(H, F);
    for (size_t b = 0; b < tail_at / 36; ++b) {
        uint8_t* blk = &full[b * 36];
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (40 + rng() % 70);   // moderate scales, none the NaN code
        for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
    }
    const float tail[4] = {1.3e-3f, 0.7e-3f, 0.9e-3f, 0.0f};
    std::memcpy(&full[tail_at], tail, 16);

    std::vector<uint8_t> half[2];
    for (int h = 0; h < 2; ++h) {
        half[h].assign(half_bytes, 0xAA);
        check(expert_ff_slice(full.data(), H, F, h, half[h].data()), h == 0 ? "slice half 0" : "slice half 1");
    }

    const int fh = F / 2;
    for (int h = 0; h < 2; ++h) {
        const uint8_t* g = half[h].data();
        const uint8_t* u = g + (size_t) fh * (H / 64) * 36;
        const uint8_t* d = u + (size_t) fh * (H / 64) * 36;
        const uint8_t* fg = full.data();
        const uint8_t* fu = fg + (size_t) F * (H / 64) * 36;
        const uint8_t* fd = fu + (size_t) F * (H / 64) * 36;
        bool gate_ok = true, up_ok = true, down_ok = true;
        for (int r = 0; r < fh; ++r)
            for (int c = 0; c < H; c += 7) {
                gate_ok &= at(g, H, r, c) == at(fg, H, h * fh + r, c);
                up_ok &= at(u, H, r, c) == at(fu, H, h * fh + r, c);
            }
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < fh; ++c) down_ok &= at(d, fh, r, c) == at(fd, F, r, h * fh + c);
        char what[96];
        std::snprintf(what, sizeof what, "half %d gate rows = whole rows %d..", h, h * fh);
        check(gate_ok, what);
        std::snprintf(what, sizeof what, "half %d up rows = whole rows %d..", h, h * fh);
        check(up_ok, what);
        std::snprintf(what, sizeof what, "half %d down columns = whole columns %d..", h, h * fh);
        check(down_ok, what);
        // the bytes themselves, not only the values they decode to
        bool bytes_ok = !std::memcmp(g, fg + (size_t) h * fh * (H / 64) * 36, (size_t) fh * (H / 64) * 36);
        bytes_ok &= !std::memcmp(u, fu + (size_t) h * fh * (H / 64) * 36, (size_t) fh * (H / 64) * 36);
        std::snprintf(what, sizeof what, "half %d gate and up bytes", h);
        check(bytes_ok, what);
        const size_t tail_h = expert_tail_offset(H, fh);
        std::snprintf(what, sizeof what, "half %d tail copied, padding zero", h);
        bool pad_ok = !std::memcmp(&half[h][tail_h], tail, 16);
        for (size_t i = tail_h + 16; i < half_bytes; ++i) pad_ok &= half[h][i] == 0;
        check(pad_ok, what);
    }

    // full(x) == half0(x) + half1(x): outputs of a few down rows for a random x
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x((size_t) H);
    for (double& v : x) v = nd(rng);
    double max_abs = 0, max_ref = 0;
    for (const int row : {0, 1, 777, 2047}) {
        const double ref = expert_out(full.data(), H, F, x, row);
        const double sum = expert_out(half[0].data(), H, fh, x, row) + expert_out(half[1].data(), H, fh, x, row);
        max_abs = std::fmax(max_abs, std::fabs(ref - sum));
        max_ref = std::fmax(max_ref, std::fabs(ref));
    }
    std::printf("RESULT cpu full vs half0 + half1: max abs %.3e, max |full| %.3e, rel %.3e\n", max_abs, max_ref, max_abs / max_ref);
    check(max_abs <= 1e-9 * max_ref, "full(x) = half0(x) + half1(x) (double, rel 1e-9)");

    // refusals write nothing
    std::vector<uint8_t> dst(half_bytes, 0x55);
    check(!expert_ff_slice(full.data(), H, F, 2, dst.data()), "a third half is refused");
    check(!expert_ff_slice(full.data(), H, 192, 0, dst.data()), "ff 192 (not whole blocks per half) is refused");
    check(!expert_ff_slice(full.data(), 2000, F, 0, dst.data()), "hidden 2000 is refused");
    bool untouched = true;
    for (const uint8_t b : dst) untouched &= b == 0x55;
    check(untouched, "refusals leave dst untouched");

    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
