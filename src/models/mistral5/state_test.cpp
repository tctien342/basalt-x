// src/models/mistral5/state_test.cpp - the sizes of a Mistral 5 session's checkpoint, parked cells and EMB scratch (state_layout.hpp), the
// EMB pass's limits and pooling (embed_pool.hpp), the slots' KV budget (kv_budget.hpp), the device bytes `slots` sessions take
// (session_bytes), and the table rows that let mistral5 take --embed-batch / --embed-cap / --kv-pool-mib. CPU only.
#include "basalt/model/flag_table.hpp"
#include "models/mistral5/batch_segs.hpp"
#include "models/mistral5/embed_pool.hpp"
#include "models/mistral5/kv_budget.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/state_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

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

// ---- the slots' KV budget: back, refuse, trim, lend (a lent slot's bytes are its trim's)
void budget() {
    constexpr uint64_t MiB = 1ull << 20;
    KvBudget b;
    b.open(1000, 3);
    CHECK(b.limited() && b.budget() == 1000 && b.slots() == 3 && b.used() == 0 && b.free() == 1000);
    CHECK(b.fits(0, 1000) && !b.fits(0, 1001));
    b.set(0, 600);                                   // slot 0 backs 600
    CHECK(b.used() == 600 && b.free() == 400 && b.held(0) == 600);
    CHECK(b.fits(1, 400) && !b.fits(1, 401));        // refused: nothing is changed by asking
    CHECK(b.used() == 600);
    CHECK(b.fits(0, 1000) && !b.fits(0, 1001));      // a slot grows into what it holds already
    CHECK(b.room(1) == 400 && b.room(0) == 1000);
    b.set(1, 400);
    CHECK(b.used() == 1000 && b.free() == 0 && !b.fits(2, 1) && b.fits(1, 400));
    b.set(0, 0);                                     // slot 0 trimmed to 0 (parked, lent, or left): its bytes are free again
    CHECK(b.free() == 600 && b.fits(2, 600) && !b.fits(2, 601));
    b.set(0, 100);                                   // a trim to part of it
    CHECK(b.used() == 500 && b.room(2) == 500);
    KvBudget none;
    none.open(0, 2);
    CHECK(!none.limited() && none.fits(1, UINT64_MAX / 2) && none.free() == UINT64_MAX && none.room(0) == UINT64_MAX);
    none.set(0, 7 * MiB);
    CHECK(none.used() == 7 * MiB && none.fits(1, 1ull << 40));
    // the backing steps: powers of two from the base, at most the context; 0 for a slot that left
    constexpr int64_t kCtx = 524288;
    CHECK(backed_target(0, 4096, kCtx) == 0 && backed_target(-3, 4096, kCtx) == 0);
    CHECK(backed_target(1, 4096, kCtx) == 4096 && backed_target(4096, 4096, kCtx) == 4096 && backed_target(4097, 4096, kCtx) == 8192);
    CHECK(backed_target(300000, 4096, kCtx) == 524288 && backed_target(1 << 20, 4096, kCtx) == kCtx);
    CHECK(backed_target(100000, 4096, 100000) == 100000);   // a context that is not a power of two caps the last step
    CHECK(backed_target(5, 32768, kCtx) == 32768);
    // a cell costs 6,436 bytes: one slot reaches the whole 512K inside 5 GiB, three do not all
    const uint64_t cell = cell_bytes_a_position(nano(), KvFmt::Fp8, true);
    CHECK(cell == 6436);
    CHECK(pool_ceiling(5120 * MiB, cell, 4096, kCtx) == kCtx);
    CHECK(pool_ceiling(1024 * MiB, cell, 4096, kCtx) == 131072);   // 1 GiB: 128K backs 0.78 GiB, 256K would take 1.57
    CHECK(pool_ceiling(1000, cell, 4096, kCtx) == 0);
    CHECK((uint64_t) kCtx * cell < 5120 * MiB && 2 * (uint64_t) kCtx * cell > 5120 * MiB);   // 3.14 GiB: a second 512K does not fit
}

// ---- the device bytes of `slots` sessions: what they share once and what each has
Geometry nano_full() {
    Geometry g = nano();
    g.n_vocab = 262144;
    g.n_ff = 12288;
    g.n_expert = 512, g.n_used = 10, g.n_ff_exp = 2048, g.n_latent = 768, g.n_moe = 28;
    g.mtp_layers = 1, g.mtp_depth = 3;
    g.context_length = 524288;
    return g;
}

void plan() {
    constexpr uint64_t MiB = 1ull << 20;
    const Geometry g = nano_full();
    constexpr int64_t ctx = 524288;
    uint64_t pooled[5] = {}, fixed[5] = {}, noemb[5] = {};
    for (int n = 1; n <= 4; ++n) {
        pooled[n] = session_bytes(g, ctx, KvFmt::Fp8, true, 256, n, true);
        fixed[n] = session_bytes(g, ctx, KvFmt::Fp8, true, 256, n, false);
        noemb[n] = session_bytes(g, ctx, KvFmt::Fp8, true, 0, n, true);
    }
    const uint64_t slot = pooled[3] - pooled[2];
    std::printf("plan bytes at 512K, pooled: N=1 %llu MiB, 2 %llu, 3 %llu, 4 %llu; a further slot (N>=2) %llu MiB; unpooled N=1 %llu MiB\n",
                (unsigned long long) (pooled[1] / MiB), (unsigned long long) (pooled[2] / MiB), (unsigned long long) (pooled[3] / MiB),
                (unsigned long long) (pooled[4] / MiB), (unsigned long long) (slot / MiB), (unsigned long long) (fixed[1] / MiB));
    // linear in the slots: the shared part once, each slot's own beside it (one slot keeps the whole window's logits)
    CHECK(slot > 0 && pooled[4] - pooled[3] == slot && pooled[2] > pooled[1] && pooled[2] - pooled[1] <= slot + 16 * MiB);   // (the second slot adds the batch window's head rows once)
    CHECK(pooled[1] > 0 && pooled[2] > slot);         // a shared part exists (the window scratch, the graphs)
    CHECK(slot > 100 * MiB && slot < 300 * MiB);      // states, records, the window's logits, the drafter, a slot's graphs
    // one slot is the session of before (the logits keep the whole window), the pool takes the start positions out of every slot
    CHECK(logit_rows_for(1) == kRows && logit_rows_for(2) == 4 && logit_rows_for(4) == kMaxDrafts + 1);
    const uint64_t start = fixed[1] - pooled[1];
    CHECK(start >= 200 * MiB && start < 240 * MiB);   // 32,768 positions x 6,436 bytes
    for (int n = 2; n <= 4; ++n) CHECK(fixed[n] - pooled[n] == (uint64_t) n * start);
    // the KV cap clamps to what the slots can back at the whole context WITH each array's granule rounding (one slot, 131,072 positions, 2 MiB
    // granule: 818 MiB backed against 804.5 MiB unrounded - the cap that refused the slot's own last growth step)
    {
        constexpr uint64_t gran = 2 * MiB;
        const uint64_t per = cell_bytes_a_position(g, KvFmt::Fp8, true);
        const uint64_t span = cell_span_bytes(g, KvFmt::Fp8, true, 131072, gran);
        std::printf("KV span at 131072: %.1f MiB rounded (%.1f unrounded)\n", (double) span / MiB, (double) (131072 * per) / MiB);
        CHECK(per == 6436 && span > 131072 * per && span == 818 * MiB);
        CHECK(cell_span_bytes(g, KvFmt::Fp8, true, 131072, 0) == 131072 * per);
        const uint64_t cap = kv_pool_cap(5120, 1, g, KvFmt::Fp8, true, 131072, gran);   // the default --kv-pool-mib on one slot
        CHECK(cap == span);
        KvBudget b1;
        b1.open(cap, 1);
        CHECK(b1.fits(0, span));                                  // the slot reaches its whole context
        KvBudget old;
        old.open(131072 * per, 1);
        CHECK(!old.fits(0, span));                                // the unrounded cap that failed
        // a small request stays the request; several slots scale; 0 is no cap; the tier-off 512K 4-slot case is far above the default 5 GiB
        CHECK(kv_pool_cap(100, 4, g, KvFmt::Fp8, true, 524288, gran) == 100 * MiB && kv_pool_cap(0, 4, g, KvFmt::Fp8, true, 524288, gran) == 0);
        CHECK(kv_pool_cap(1 << 30, 3, g, KvFmt::Fp8, true, 131072, gran) == 3 * span);
        // the sum over slots of a slot's step-wise spans never passes the cap at any power-of-two step either
        for (int64_t p = 4096; p <= 131072; p <<= 1) CHECK(cell_span_bytes(g, KvFmt::Fp8, true, p, gran) <= span);
        CHECK(cell_span_bytes(g, KvFmt::Fp8, false, 131072, gran, true) == 0);   // tiered, no MTP block: nothing on the card
    }
    // the embedding scratch is counted once however many slots
    const uint64_t emb = pooled[1] - noemb[1];
    CHECK(emb > 0);
    for (int n = 2; n <= 4; ++n) CHECK(pooled[n] - noemb[n] == emb);
    // a slot's own part against the old session it replaces: no copy of the window scratch
    CHECK(slot < pooled[1]);
}

void flags() {
    using basalt::model::find_flag;
    for (const char* f : {"--embed-batch", "--embed-cap"}) {
        CHECK(find_flag(f, "mistral5") != nullptr);
        CHECK(find_flag(f, "qwen4exp") != nullptr);
        CHECK(find_flag(f, "glm5next") == nullptr);   // the other models still refuse it
    }
    CHECK(basalt::model::find_flag("--kv-pool-mib", "mistral5") != nullptr);
    CHECK(basalt::model::find_flag("--kv-pool-mib", "qwen4exp") == nullptr);   // mistral5's own
    // the slots' own flag: the engine refuses an unknown flag at once, so a table that left mistral5 out (it batches since the slots
    // landed) fails every `--max-running N` start before it loads
    CHECK(basalt::model::find_flag("--max-running", "mistral5") != nullptr);
    CHECK(basalt::model::find_flag("--max-running", "glm5next") == nullptr);   // a model of one slot has no slot flags
    CHECK(basalt::model::find_flag("--kv-host-cells", "mistral5") != nullptr);
    CHECK(basalt::model::find_flag("--kv-host-cells", "qwen4exp") == nullptr);
}

}  // namespace

// A batch window's segments: rows, the keys bound of each segment's last position, the head's rows.
void segs() {
    CHECK(keys_bound(0, 1 << 20) == 1024 && keys_bound(1023, 1 << 20) == 1024 && keys_bound(1024, 1 << 20) == 2048);
    CHECK(keys_bound(70000, 1 << 20) == 131072 && keys_bound(70000, 100000) == 100000);   // within the context
    const int32_t t[] = {5, 6, 7, 8, 9, 10, 11};
    basalt::model::DecodeRequest r[3];
    r[0].tokens = t, r[0].n_tokens = 1, r[0].pos = 2000;
    r[1].tokens = t + 1, r[1].n_tokens = 4, r[1].pos = 1020;   // crosses 1024: its bound is the last row's
    r[2].tokens = t + 5, r[2].n_tokens = 2, r[2].pos = 0;
    basalt::model::BatchWindow w;
    std::string err;
    CHECK(w.build(r, 3, kRows, 1 << 20, err) && w.rows == 7);
    CHECK(w.positions[1] == 1020 && w.positions[4] == 1023 && w.positions[5] == 0 && w.positions[6] == 1);
    const int head[3] = {1, 4, 0};
    const std::vector<SegPlan> p = plan_segs(w, head, 1 << 20);
    CHECK(p.size() == 3 && p[0].row0 == 0 && p[1].row0 == 1 && p[2].row0 == 5 && p[2].rows == 2);
    CHECK(p[0].keys == 2048 && p[1].keys == 1024 && p[2].keys == 1024);
    CHECK(head_rows(p, w.rows) == 7);   // from the first row that takes the head (segment 0's) to the end
    const int none[3] = {0, 0, 0};
    CHECK(head_rows(plan_segs(w, none, 1 << 20), w.rows) == 0);
    const int tail[3] = {0, 0, 1};
    CHECK(head_rows(plan_segs(w, tail, 1 << 20), w.rows) == 1);
    // 4 slots of a full window (an anchor and 3 drafts) fill kRows exactly; a fifth segment does not fit
    basalt::model::DecodeRequest q[5];
    for (int i = 0; i < 5; ++i) q[i].tokens = t, q[i].n_tokens = 4, q[i].pos = 100 * i;
    basalt::model::BatchWindow full;
    CHECK(full.build(q, 4, kRows, 1 << 20, err) && full.rows == kRows);
    CHECK(!full.build(q, 5, kRows, 1 << 20, err));
}

// ---- the host KV tier: the budget counts cells (positions), the card side is elastic per slot and small
void tier() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr int64_t ctx = 524288;
    const Geometry g = nano_full();
    // the tier's slots start from nothing like a pool's: the session's own bytes are the pool's (the sparse layers' caches are the tier's)
    for (int n = 1; n <= 4; ++n) CHECK(session_bytes(g, ctx, KvFmt::Fp8, true, 256, n, true, true) == session_bytes(g, ctx, KvFmt::Fp8, true, 256, n, true));
    // the budget is the pool's cells: 4 slots reach 512K each in 2,097,152 cells, a fifth position does not fit
    KvBudget b;
    b.open(2097152, 4);
    for (int i = 0; i < 3; ++i) b.set(i, (uint64_t) backed_target(ctx, 4096, ctx));
    CHECK(b.fits(3, 524288) && !b.fits(3, 524289) && b.free() == 524288);
    b.set(0, 4096);   // a short conversation takes 4,096 cells, the rest is another slot's
    CHECK(b.room(3) == 524288 + 524288 - 4096 && !b.fits(3, 2 * 524288 - 4096 + 1));
    // the card per slot: the indexer keys (132 bytes a position and layer), the position map and the hit cache's rows, at 512K about 0.6 GiB
    // against the 2.6 GiB the rows and keys take without the tier; an idle slot gives its elastic bytes back
    KvTierConfig c;
    c.max_positions = ctx;
    const uint64_t at512 = tier_card_bytes(c, ctx), at4k = tier_card_bytes(c, 4096), base512 = tier_baseline_card_bytes(c, ctx);
    std::printf("tier card bytes a slot: 4K %.1f MiB, 512K %.1f MiB (without the tier %.1f MiB), fixed %.1f MiB, host %.2f GiB\n", (double) at4k / MiB,
                (double) at512 / MiB, (double) base512 / MiB, (double) tier_fixed_card_bytes(c) / MiB, (double) c.pool_bytes() / (double) (1ull << 30));
    CHECK(at512 > 500 * MiB && at512 < 700 * MiB && base512 > 2500 * MiB && at512 * 4 < base512);
    CHECK(at4k < 40 * MiB && tier_card_bytes(c, 0) == 0);
    CHECK(4 * at512 + tier_fixed_card_bytes(c) < 3 * 1024 * MiB);   // four slots at 512K inside 3 GiB of the card
    CHECK(c.pool_bytes() == 8ll * 2097152 * 528 && c.pool_bytes() / (1ll << 30) == 8);   // 2M cells: 8.25 GiB pinned
}

// The selection rows of a sparse-attention pass (pass_sel): inside w.sel for every pass of a segment that fits, refused otherwise; the
// pre-fix offset (r0 rows on) runs past w.sel from the second pass of a prompt chunk (C1: 7168 rows, passes of 1024).
void pass_rows() {
    constexpr int K = 2048;
    std::vector<int32_t> buf((size_t) 1024 * K);
    int checked = 0;
    for (const int w_pass : {16, 1024})
        for (const int pass : {1, 4, 16, 1024})
            for (const int rows : {1, 4, 16, 17, 1024, 1025, 4096, 7168})
                for (const int sel_off : {0, 4, 12, 13, 1000}) {
                    if (pass > w_pass) continue;   // (the session's pass is min(w.pass, ...))
                    int32_t* s = pass_sel(buf.data(), w_pass, K, sel_off, rows, pass);
                    const bool fits = sel_off + std::min(rows, pass) <= w_pass;
                    CHECK((s != nullptr) == fits);
                    if (!s) continue;
                    for (int r0 = 0; r0 < rows; r0 += pass) {   // each pass's rows [s, s + n * K) inside w.sel's w_pass rows
                        const int n = std::min(pass, rows - r0);
                        CHECK(s >= buf.data() && s + (size_t) n * K <= buf.data() + (size_t) w_pass * K);
                        ++checked;
                    }
                }
    // the C1 shape with the old offset: the second pass already starts at w.sel's end
    const int w_pass = 1024, rows = 7168, pass = 1024;
    int past = 0;
    for (int r0 = 0; r0 < rows; r0 += pass) past += (size_t) r0 * K + (size_t) pass * K > (size_t) w_pass * K;
    CHECK(past == 6);
    std::printf("pass rows: %d passes inside w.sel; the old r0 offset runs past it in %d of 7 passes of a 7168-row chunk\n", checked, past);
}

int main() {
    pass_rows();
    segs();
    layout();
    pool();
    budget();
    plan();
    tier();
    flags();
    if (failures) {
        std::printf("mistral5_state_test: %d failures\n", failures);
        return 1;
    }
    std::printf("mistral5_state_test: ok\n");
    return 0;
}
