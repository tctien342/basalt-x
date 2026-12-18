// src/models/mistral5/state_test.cpp - the sizes of a Mistral 5 session's checkpoint, parked cells and EMB scratch (state_layout.hpp), the
// EMB pass's limits and pooling (embed_pool.hpp), and the table rows that let mistral5 take --embed-batch / --embed-cap. CPU only.
#include "basalt/model/flag_table.hpp"
#include "models/mistral5/embed_pool.hpp"
#include "models/mistral5/state_layout.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
using namespace basalt::models::mistral5;

int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);              \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

// The Nano's geometry: 32 DeltaProduct, 8 sparse attention and 4 dense MLP blocks (the 28 MoE layers follow mixers).
Geometry nano() {
    Geometry g;
    g.n_embd = 3072;
    g.n_vocab = 131072;
    for (int i = 0; i < 44; ++i) {
        Block b;
        b.layer = i;
        b.kind = i < 32 ? Kind::Gdp : i < 40 ? Kind::Sdsa : Kind::Mlp;
        g.blocks.push_back(b);
    }
    return g;   // GdpShape's defaults are the model's: 24 heads, 3 steps, a 4-tap convolution
}

void layout() {
    const Geometry g = nano();
    CHECK(g.gdp_layers() == 32 && g.sdsa_layers() == 8);
    CHECK(g.gdp.conv_cols() == 16896);
    // the checkpoint: 24 MiB of states, 6.2 MiB of histories, one row, the 16-byte head
    CHECK(gdp_state_floats(g) * 4 == 24u << 20);
    CHECK(gdp_conv_floats(g) == 32u * 3 * 16896);
    CHECK(running_state_bytes(g) == 16 + (6291456 + 1622016 + 3072) * 4);
    // a position's cells: 8 layers of 528 + 132 bytes, the MTP block's 1,024 + 132 more
    CHECK(cell_bytes_a_position(g, KvFmt::Fp8, false) == 5280);
    CHECK(cell_bytes_a_position(g, KvFmt::Int8, false) == 5280);
    CHECK(cell_bytes_a_position(g, KvFmt::Fp8, true) == 6436);
    CHECK(cell_format(KvFmt::Fp8) != cell_format(KvFmt::Int8) && cell_format(KvFmt::Bf16) != cell_format(KvFmt::Fp8));
    // the head round-trips
    std::vector<uint8_t> head;
    StateHead h;
    h.mtp_next = 123456789012345ll;
    h.has_mtp = 1;
    put_state_head(head, h);
    CHECK(head.size() == kStateHeadBytes);
    const StateHead back = get_state_head(head.data());
    CHECK(back.mtp_next == h.mtp_next && back.has_mtp == 1);
    // the EMB scratch: a text of the cap's tokens fits its caches (the attention's key bound is a power of two from 1,024)
    CHECK(embed_positions(16) == 1024 && embed_positions(256) == 1024 && embed_positions(kEmbedMaxCap) == 1024);
    CHECK(embed_positions(2000) == 2048);
    CHECK(kEmbedMinRows == 17);
    CHECK(embed_scratch_bytes(g, KvFmt::Fp8, 256) == (uint64_t) (6291456 + 1622016) * 4 + 1024ull * 5280);
}

void pool() {
    std::string why;
    CHECK(embed_fits({5, 17}, 2, 256, why));
    CHECK(!embed_fits({}, 2, 256, why) && why == "no text");
    CHECK(!embed_fits({1, 1, 1}, 2, 256, why));
    CHECK(!embed_fits({0}, 2, 256, why));
    CHECK(!embed_fits({257}, 2, 256, why));
    // rows (1, 0), (3, 0), (0, 4): last = (0, 1); mean = (4/3, 4/3) normalised = (.707, .707)
    const float rows[6] = {1, 0, 3, 0, 0, 4};
    float v[2];
    CHECK(embed_pool(rows, 3, 2, false, v) && std::fabs(v[0]) < 1e-6f && std::fabs(v[1] - 1.0f) < 1e-6f);
    CHECK(embed_pool(rows, 3, 2, true, v) && std::fabs(v[0] - 0.70710678f) < 1e-5f && std::fabs(v[1] - 0.70710678f) < 1e-5f);
    CHECK(std::fabs(v[0] * v[0] + v[1] * v[1] - 1.0f) < 1e-6f);
    const float zero[2] = {0, 0}, bad[2] = {NAN, 1};
    CHECK(!embed_pool(zero, 1, 2, false, v) && !embed_pool(bad, 1, 2, true, v));
}

void flags() {
    using basalt::model::find_flag;
    for (const char* f : {"--embed-batch", "--embed-cap"}) {
        CHECK(find_flag(f, "mistral5") != nullptr);
        CHECK(find_flag(f, "qwen4exp") != nullptr);
        CHECK(find_flag(f, "glm5next") == nullptr);   // the other models still refuse it
    }
}

}  // namespace

int main() {
    layout();
    pool();
    flags();
    if (failures) {
        std::printf("mistral5_state_test: %d failures\n", failures);
        return 1;
    }
    std::printf("mistral5_state_test: ok\n");
    return 0;
}
