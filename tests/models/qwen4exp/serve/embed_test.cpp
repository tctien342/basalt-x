// tests/models/qwen4exp/serve/embed_test.cpp - EMB's pure parts: the call's limits, pooling and L2 norm, the wire line and the vectors' base64 (host only).
#include "models/qwen4exp/serve/embed_pool.hpp"
#include "program/serve/embed_line.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace basalt::models::qwen4exp::serve;
using namespace basalt::program::serve;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static double norm(const float* v, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) v[i] * v[i];
    return std::sqrt(s);
}

int main() {
    // limits
    std::string why;
    CHECK(embed_fits({5, 9}, 4, 16, 512, why));
    CHECK(!embed_fits({}, 4, 16, 512, why) && why == "no text");
    CHECK(!embed_fits({1, 1, 1}, 2, 16, 512, why));
    CHECK(!embed_fits({17}, 4, 16, 512, why));
    CHECK(!embed_fits({0}, 4, 16, 512, why));
    CHECK(!embed_fits({10, 10}, 4, 16, 15, why));
    CHECK(embed_fits({10, 10}, 4, 16, 20, why));

    // pooling: last row vs mean, then unit norm
    const float rows[6] = {3, 0, 0, 1, 4, 0};   // 3 rows of 2: (3,0) (0,1) (4,0)... laid out row-major: (3,0), (0,1), (4,0)
    float out[2];
    CHECK(embed_pool(rows, 3, 2, false, out) && std::fabs(out[0] - 1.0f) < 1e-6f && std::fabs(out[1]) < 1e-6f);   // last (4,0) -> (1,0)
    CHECK(embed_pool(rows, 3, 2, true, out) && std::fabs(norm(out, 2) - 1.0) < 1e-6);                             // mean (7/3, 1/3)
    CHECK(std::fabs(out[0] - 7.0f / std::sqrt(50.0f)) < 1e-6f && std::fabs(out[1] - 1.0f / std::sqrt(50.0f)) < 1e-6f);
    const float zero[2] = {0, 0};
    CHECK(!embed_pool(zero, 1, 2, false, out));
    const float nan2[2] = {NAN, 1};
    CHECK(!embed_pool(nan2, 1, 2, false, out));
    CHECK(!embed_pool(rows, 0, 2, false, out));

    // the line
    EmbedLine el;
    CHECK(parse_embed_line("EMB 1 2 3 ; 4 5 ; 6", el, why));
    CHECK(el.layer == 0 && !el.mean && el.texts.size() == 3 && el.texts[0].size() == 3 && el.texts[1][1] == 5 && el.texts[2][0] == 6);
    CHECK(parse_embed_line("EMB layer=31 pool=mean 7 8", el, why) && el.layer == 31 && el.mean && el.texts.size() == 1);
    CHECK(parse_embed_line("EMB layer=final 7", el, why) && el.layer == 0);
    CHECK(!parse_embed_line("EMB", el, why));
    CHECK(!parse_embed_line("EMB 1 ; ; 2", el, why));
    CHECK(!parse_embed_line("EMB 1 2 ;", el, why));
    CHECK(!parse_embed_line("EMB ; 1", el, why));
    CHECK(!parse_embed_line("EMB 1 layer=3", el, why));
    CHECK(!parse_embed_line("EMB layer=3 layer=4 1", el, why));
    CHECK(!parse_embed_line("EMB pool=max 1", el, why));
    CHECK(!parse_embed_line("EMB lora=1 1", el, why));
    CHECK(parse_embed_line("EMB 7", el, why) && !el.copies);
    CHECK(parse_embed_line("EMB layer=16 pmode=1 7", el, why) && el.copies && el.layer == 16);
    CHECK(parse_embed_line("EMB pmode=0 7", el, why) && !el.copies);
    CHECK(!parse_embed_line("EMB pmode=2 7", el, why) && !parse_embed_line("EMB pmode=1 pmode=1 7", el, why));
    CHECK(!parse_embed_line("EMB 1 x", el, why));
    CHECK(!parse_embed_line("EMB -1", el, why));
    CHECK(!parse_embed_line("EMB 99999999999", el, why));
    CHECK(!parse_embed_line("EMB layer=-2 1", el, why));

    // base64 of little-endian float32: 1.0f = 00 00 80 3f, -2.0f = 00 00 00 c0
    const float v[2] = {1.0f, -2.0f};
    CHECK(base64_f32(v, 2) == "AACAPwAAAMA=");
    CHECK(base64_f32(v, 1) == "AACAPw==");
    CHECK(base64_f32(v, 0).empty());

    if (fails == 0) std::printf("embed_test: all ok\n");
    return fails == 0 ? 0 : 1;
}
