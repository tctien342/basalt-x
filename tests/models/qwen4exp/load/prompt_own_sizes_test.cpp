// tests/models/qwen4exp/load/prompt_own_sizes_test.cpp - what the prompt path allocates on CUDA0 when the shared host KV
// pool forbids prefill loans (peer mode, `pf_borrow` false), and how the start sizes the expert cache for it: from
// `Prefill::bytes_needed`, the count `init` carves, not from a per-token estimate (load/cache_size.cpp).  Host only: no
// device memory, no pack file.
//   layout: bytes_needed of the production session (Qwen4-35B-A3B widths, Q5_K/Q6_K experts, INT8 shared host KV, 524288
//           cells, 20480 resident) at 1024 / 2048 / 4096 tokens against the old `160 + chunk*680/1024` MiB estimate
//           and a 1048576-cell session: a read that ends within 524288 cells needs what it needs there
//   sizing: the cache the start's arithmetic leaves from the B0..B2 window's figures: it never books less than the prompt
//           path takes, and a smaller chunk gives its saved VRAM to the cache
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/load/late_bytes.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, MetaValue> m;
    const MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
    Meta& arr(const char* k, std::initializer_list<uint64_t> vs) {
        MetaValue x;
        x.type = MetaType::ARRAY;
        for (uint64_t v : vs) {
            MetaValue e;
            e.u = v;
            x.items.push_back(e);
        }
        m[k] = x;
        return *this;
    }
};

// Qwen4-35B-A3B's widths
static Meta a3b() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 256).u("qwen4exp.expert_used_count", 8).u("qwen4exp.hyper_connection.low_rank", 256);
    m.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    return m;
}

namespace cpu = basalt::kernels::cpu;

// the pack's experts as the production file has them: Q5_K gate/up with Q6_K down in layers 0-31, Q6_K both after
static bool load_q5k_layout(std::string& err) {
    constexpr int kQ5K = 13, kQ6K = 14;
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int l = 0; l < 40; ++l) {
        const int gt = l < 32 ? kQ5K : kQ6K, dt = kQ6K;
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, 2048, 512, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * 256;
    }
    return cpu::expert_layout_load_text(t.str(), 40, 256, err, 2048, 512);
}

constexpr int64_t kCells = 524288, kResident = 20480;

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    core::ModelGeometry g;
    check(geometry_from_meta(a3b(), g).empty(), "the A3B geometry");
    select_shape(g);
    std::string err;
    check(load_q5k_layout(err), "the Q5_K/Q6_K layout");
    if (failures) { std::printf("%s\n", err.c_str()); return 1; }
    // slot 0 as the start makes it: INT8, streamed over the shared host pool (kv_plan: mode 1, every logical page of the
    // context, a resident part of it in VRAM)
    const int64_t page = kernels::qsa_real_shapes().page_size;
    core::SessionState s;
    core::QsaState qs;
    qs.max_cells = kCells;
    qs.kv_mode = 1;
    qs.kv_int8 = true;
    qs.n_pages = (kCells + page - 1) / page;
    qs.n_slots = (kResident + page - 1) / page;
    s.qsa_states = &qs;
    prefill::Prefill::set_stream_all_min(prefill::Prefill::kStreamAllMinPeer);   // a peer start's

    const int64_t chunks[] = {1024, 2048, 4096};
    int64_t need_mib[3];
    for (int i = 0; i < 3; ++i) {
        const uint64_t need = prefill::Prefill::bytes_needed(g, s, chunks[i]);
        need_mib[i] = (int64_t) ((need + (1 << 20) - 1) >> 20);
        std::printf("chunk %lld: bytes_needed %lld MiB, old estimate %lld MiB, ring %lld slots\n", (long long) chunks[i],
                    (long long) need_mib[i], (long long) (160 + chunks[i] * 680 / 1024),
                    (long long) prefill::Prefill::ring_slots_for(chunks[i]));
    }
    if (mode == "probe") {
        // VRAM probe (q4n-vram, not committed): the share of bytes_needed that follows the context, not the chunk
        const int64_t ctxs[] = {8192, 65536, 131072, 524288};
        for (int64_t c : chunks) {
            for (int64_t ctx : ctxs) {
                qs.n_pages = (ctx + page - 1) / page;
                std::printf("probe chunk %lld ctx %lld: %.1f MiB\n", (long long) c, (long long) ctx,
                            (double) prefill::Prefill::bytes_needed(g, s, c) / 1048576.0);
            }
            qs.n_pages = 0;
            std::printf("probe chunk %lld no-stage: %.1f MiB ring %lld x %.2f MiB\n", (long long) c,
                        (double) prefill::Prefill::bytes_needed(g, s, c) / 1048576.0,
                        (long long) prefill::Prefill::ring_slots_for(c), (double) cpu::expert_layout().max_blob / 1048576.0);
            qs.n_pages = (kCells + page - 1) / page;
        }
        s.qsa_states = nullptr;
        return 0;
    }
    if (mode == "stage" || mode == "all") {
        // the host KV staging pool follows the read's end (`cells`), not the session's max_cells: INT8 = K and V rows of
        // head_dim bytes plus FP16 scales per 64 (the part of bytes_needed that carries the context)
        const int64_t cuts[] = {8192, 65536, 131072, kCells};
        const int64_t row_bytes = 2 * g.head_dim + 2 * (g.head_dim / 64) * 2;
        for (int64_t c : {1024, 2048, 4096, 16384}) {
            const uint64_t full = prefill::Prefill::bytes_needed(g, s, c);
            check(prefill::Prefill::bytes_needed(g, s, c, 0) == full, "cells 0 is the whole session");
            check(prefill::Prefill::bytes_needed(g, s, c, kCells) == full, "cells = max_cells equals cells 0");
            check(prefill::Prefill::bytes_needed(g, s, c, kCells * 4) == full, "cells past max_cells equals cells 0");
            uint64_t prev = 0;
            bool mono = true, fits = true;
            std::printf("chunk %lld MiB at cells:", (long long) c);
            for (int64_t cut : cuts) {
                const uint64_t b = prefill::Prefill::bytes_needed(g, s, c, cut);
                std::printf(" %lldK=%.1f", (long long) (cut / 1024), (double) b / 1048576.0);
                if (b < prev) mono = false;
                prev = b;
                uint64_t used = 0, cap = 0;
                fits = prefill::Prefill::layout_fits(g, s, c, true, &used, &cap, cut) && fits;
            }
            std::printf(" full=%.1f\n", (double) full / 1048576.0);
            check(fits, "the carve fits the count at every cells");
            check(mono, "bytes_needed grows with cells");
            if (c == 4096) {
                const int64_t rows_full = qs.n_pages * g.n_head_kv * page, rows_cut = (8192 / page) * g.n_head_kv * page;
                const uint64_t want = (uint64_t) ((rows_full - rows_cut) * row_bytes);
                const uint64_t got = full - prefill::Prefill::bytes_needed(g, s, c, 8192);
                std::printf("chunk 4096: saved %llu bytes at 8192 cells, staging difference %llu\n", (unsigned long long) got,
                            (unsigned long long) want);
                check(got <= want + 4096 && got + 4096 >= want, "the saving is the staging rows' bytes (INT8 + scales)");
                check(prefill::Prefill::bytes_needed(g, s, c, 8192) < full, "8192 cells need less than the whole session");
            }
        }
    }
    if (mode == "layout" || mode == "all") {
        // measured on this layout (the engine's A3B figures): the part that does not follow the chunk is the host KV's staging
        // pool of every page of one layer, the sel_scores and the ring; the old estimate's 160 MiB leaves it out
        check(need_mib[0] > 1100 && need_mib[0] < 1300, "1024 tokens: about 1.2 GiB");
        check(need_mib[1] > 1450 && need_mib[1] < 1650, "2048 tokens: about 1.5 GiB");
        check(need_mib[2] > 1850 && need_mib[2] < 2050, "4096 tokens: about 1.9 GiB");
        check(need_mib[0] < need_mib[1] && need_mib[1] < need_mib[2], "a bigger chunk needs more");
        check(need_mib[0] > 160 + chunks[0] * 680 / 1024, "the old estimate booked too little for 1024 tokens (the draft head or arena then did not fit)");
        check(need_mib[2] < 160 + chunks[2] * 680 / 1024, "and too much for 4096 (which hid it)");
        check(need_mib[0] - 160 > chunks[0] * 680 / 1024 / 2, "the chunk-independent part is well above its 160 MiB");
        // the same start with --max-context 1048576
        core::QsaState q1 = qs;
        q1.max_cells = 2 * kCells;
        q1.n_pages = (2 * kCells + page - 1) / page;
        core::SessionState s1;
        s1.qsa_states = &q1;
        for (int64_t c : {1024, 4096, 16384}) {
            const uint64_t half = prefill::Prefill::bytes_needed(g, s, c, kCells), whole = prefill::Prefill::bytes_needed(g, s1, c);
            check(prefill::Prefill::bytes_needed(g, s1, c, 8192) == prefill::Prefill::bytes_needed(g, s, c, 8192) &&
                      prefill::Prefill::bytes_needed(g, s1, c, kCells) == half,
                  "a 1M context: a read within 524288 cells needs no more than on a 512K one");
            check(prefill::Prefill::bytes_needed(g, s1, c, kCells + 8192) > half &&
                      prefill::Prefill::bytes_needed(g, s1, c, 2 * kCells) == whole,
                  "a read past them needs its own end's, the longest the whole context's");
            std::printf("chunk %lld at 1048576 cells: %.1f MiB more than at 524288\n", (long long) c,
                        (double) (whole - half) / 1048576.0);
        }
        s1.qsa_states = nullptr;
    }
    if (mode == "sizing" || mode == "all") {
        // the start's arithmetic (cache_size.cpp) with the window WB's figures: 11.71 GiB free on CUDA0, 128 MiB reserve, the
        // draft head's 229, what loads after 568 and the first requests' 61 MiB, 2.4617 MiB per slot (the pack's widest blob
        // at its 256-byte stride)
        constexpr int64_t free_mib = 11991, reserve = 128, draft = 229, late = 568, first = 61;
        constexpr double blob_mib = 2.4617;
        int64_t slots[3], own[3];
        for (int i = 0; i < 3; ++i) {
            own[i] = generate::prompt_own_mib(g, s, chunks[i]);
            slots[i] = (int64_t) ((double) (free_mib - reserve - own[i] - draft - late - first) / blob_mib);
            std::printf("chunk %lld: prompt %lld MiB -> %lld slots, %lld MiB left over the reserve\n", (long long) chunks[i],
                        (long long) own[i], (long long) slots[i],
                        (long long) (free_mib - (int64_t) ((double) slots[i] * blob_mib) - reserve - own[i] - draft - late - first));
        }
        check(own[0] == need_mib[0] + (int64_t) (models::qwen4exp::serve::kFeatureLateBytes >> 20), "the prompt path's own MiB: its bytes_needed and the features' late bytes");
        check(slots[0] > slots[1] && slots[1] > slots[2], "a smaller chunk gives its saved VRAM to the cache");
        for (int i = 0; i < 3; ++i)
            check(slots[i] > 3300, "every chunk keeps a cache of at least the 3300 slots the 4096 start had");
        // the old estimate sized 2048 and 1024 for 3853 and 4130 slots: more than the cards hold beside the prompt path
        check(slots[1] < 3853 && slots[0] < 4130, "the cache no longer promises what the prompt path's own buffers need");
        check(generate::prompt_own_mib(g, s, 0) == 0, "no prompt path, no buffers");
        // what is left of the card past the reserve is only the rounding to a slot
        bool exact = true;
        for (int i = 0; i < 3; ++i) {
            const int64_t left = free_mib - (int64_t) ((double) slots[i] * blob_mib) - reserve - own[i] - draft - late - first;
            if (left < 0 || left > 3) exact = false;
        }
        check(exact, "the booked parts and the cache fill the card to the reserve");
    }
    s.qsa_states = nullptr;
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
