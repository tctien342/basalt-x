// tests/models/qwen4exp/serve/loop_fn_test.cpp - Looped FN's host arithmetic (no GPU): a loop seat's VRAM, the shared pool's cells
// a looped token takes, the loop flags (header, seats, hidden adapters' order) and the prompt path's loop scratch.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "program/serve/loop_sessions.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill::detail {
size_t loop_ops_bytes(int64_t T);
size_t loop_scratch_total(int64_t T, int64_t row_floats);
}  // namespace basalt::prefill::detail

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}
constexpr double MiB = 1048576.0;

// a loop file with only the header the flags read (BSLTLOOP + nine u32; the body is loop_upload's)
std::string loop_file(const std::filesystem::path& dir, const char* name, uint32_t version, uint32_t passes, uint32_t c0, uint32_t c1,
                      uint32_t n_embd, bool every = false) {
    const std::string path = (dir / name).string();
    std::ofstream f(path, std::ios::binary);
    f.write("BSLTLOOP", 8);
    const uint32_t w[9] = {version, passes, c0, c1, 4, n_embd, 128, 128, 16};
    f.write((const char*) w, sizeof w);
    uint32_t rest[16 + 4] = {};   // mixer_layer[16], omega, reserved[3]
    for (uint32_t m = 0; m < 16; ++m) rest[m] = c0 + m;
    rest[17] = version == 2 ? 2 : 0;
    rest[18] = every ? 1 : 0;
    f.write((const char*) rest, sizeof rest);
    const std::string pad(1000, 'x');
    f.write(pad.data(), (std::streamsize) pad.size());
    return path;
}
std::string any_file(const std::filesystem::path& dir, const char* name, size_t n) {
    const std::string path = (dir / name).string();
    std::ofstream f(path, std::ios::binary);
    const std::string pad(n, 'y');
    f.write(pad.data(), (std::streamsize) n);
    return path;
}
}  // namespace

int main() {
    namespace core = basalt::core;
    namespace q = basalt::models::qwen4exp;
    const core::ModelGeometry g;   // FN: 48 layers, 12 QSA (3, 7, .. 47), 36 GDN, hc 4, n_embd 2560

    // FN serves the shared host KV: a slot keeps a 20480-cell resident window of int8 K/V in VRAM (the rest is the pool's)
    core::qsa_set_kv_resident(20480);
    core::qsa_set_kv_int8(true);
    // ---- a seat's VRAM: the loop session carves the core [16, 32) of a 512K slot: 12 GDN + 4 QSA layers
    const uint64_t gdn_floats = (uint64_t) 128 * 48 * 128 + (uint64_t) 10240 * 3;
    check(gdn_floats * 4 == 3268608, "FN's GDN state is 817152 floats a layer (3.117 MiB)");
    const uint64_t whole = core::slot_state_bytes(g, 524288, 0, 48), core_b = core::slot_state_bytes(g, 524288, 16, 32);
    const uint64_t gdn_part = core_b - core::slot_state_bytes(g, 524288, 16, 32, false);
    check(gdn_part >= 12 * 3268608 && gdn_part <= 12 * 3268608 + 256, "a loop session holds the core's 12 GDN layers' state");
    const uint64_t whole_gdn = whole - core::slot_state_bytes(g, 524288, 0, 48, false);
    check(whole_gdn >= 36 * 3268608 && whole_gdn <= 36 * 3268608 + 256, "the real slot holds 36 GDN layers' state (112.2 MiB)");
    std::printf("whole %.2f MiB, core %.2f MiB, gdn_part %.2f, whole_gdn %.2f\n", whole / MiB, core_b / MiB, gdn_part / MiB, whole_gdn / MiB);
    check(whole / MiB > 700.0 && whole / MiB < 800.0, "a whole 512K slot is about 751 MiB");
    // a seat (T = 2): one loop session, ~250 MiB: 12 GDN layers (37.4 MiB) + 4 QSA layers of a 512K window + the PLE history
    check(core_b / MiB > 200.0 && core_b / MiB < 300.0, "a loop seat at T = 2 is about 250 MiB (512K cells)");
    check(core_b < whole / 2, "a loop session is a third of a slot's layers, not a slot");

    // ---- a looped checkpoint: the GDN rows of the core add to the slot's (12 of 36 layers: a third more)
    core::ConversationStateSizes z;
    std::string err;
    check(core::conversation_state_sizes(g, z, err), "conversation_state_sizes");
    check(z.gdn == 36 * 3268608, "a slot's checkpoint holds 36 GDN layers (112.2 MiB)");
    check((z.gdn + 12 * 3268608) / MiB > 149.0 && (z.gdn + 12 * 3268608) / MiB < 151.0, "a looped checkpoint holds 48 GDN-layer states (~150 MiB with the tails)");

    // ---- the shared KV pool: a looped token takes `depth` cells (the slot's lease and one per extra pass, one pool)
    for (int depth : {2, 3}) {
        core::SharedKvPages pool((int32_t) core::SharedKvPages::pages_for(1u << 20));   // FN's 1,048,576 cells
        std::vector<std::unique_ptr<core::SharedKvPages::Lease>> leases;
        for (int p = 0; p < depth; ++p) {
            leases.push_back(std::make_unique<core::SharedKvPages::Lease>(pool));
            check(pool.resize(*leases.back(), core::SharedKvPages::pages_for(100000)), "a lease grows by pages");
        }
        const size_t taken = pool.capacity() - pool.available();
        check(taken == (size_t) depth * core::SharedKvPages::pages_for(100000), "each pass's lease charges its own pages");
        check(!pool.resize(*leases.back(), pool.capacity()), "a lease larger than the rest is refused");
    }
    {   // a 512K looped conversation at T = 2 takes the whole pool; at T = 3 one more is refused
        core::SharedKvPages pool((int32_t) core::SharedKvPages::pages_for(1u << 20));
        core::SharedKvPages::Lease a(pool), b(pool), c(pool);
        check(pool.resize(a, core::SharedKvPages::pages_for(524288)), "512K cells, the slot's");
        check(pool.resize(b, core::SharedKvPages::pages_for(524288)), "512K cells, the pass 1's");
        check(pool.available() == 0 && !pool.resize(c, 1), "a 512K looped slot fills the 1M-cell pool");
    }

    // ---- the loop flags
    const auto dir = std::filesystem::temp_directory_path() / "basalt_loop_fn_test";
    std::filesystem::create_directories(dir);
    const std::string fn2 = loop_file(dir, "fn-t2.bsltloop", 2, 2, 16, 32, 2560);
    const std::string fn3 = loop_file(dir, "fn-t3.bsltloop", 2, 3, 16, 32, 2560);
    const std::string q2 = loop_file(dir, "q4-t2.bsltloop", 1, 2, 12, 28, 2048);
    const std::string p1 = any_file(dir, "p1.bsltlora", 3000), p2 = any_file(dir, "p2.bsltlora", 3000), co = any_file(dir, "coda.bsltlora", 2000);
    const auto base = [&](const std::string& file, int depth) {
        q::Options o;
        o.serve = true;
        o.loop_file = file;
        o.loop_depth = depth;
        o.lora_files = {{"multi", "/m.bsltlora"}, {"cyber", "/c.bsltlora"}};
        return o;
    };
    {   // FN, depth 2: core 16..32, version 2, the hidden adapters after the user's: bits 2 (pass 1) and 3 (coda)
        q::Options o = base(fn2, 2);
        o.loop_lora_files = {{"pass1", p1}, {"coda", co}};
        check(!q::finish_flags(o).has_value(), "FN depth 2 flags accepted");
        check(o.loop_version == 2 && o.loop_core_lb == 16 && o.loop_core_hi == 32, "the core comes from the file's header");
        check(o.lora_files.size() == 4 && o.loop_lora_first == 2, "two hidden adapters follow the two user adapters");
        check(o.lora_files[2].first == q::loop_lora_name(1) && o.lora_files[2].first == "loop-pass1" && o.lora_files[2].second == p1, "pass 1's adapter is bit 2");
        check(o.lora_files[3].first == "loop-coda" && o.lora_files[3].second == co, "the coda's adapter is the last bit");
        check(o.loop_late_bytes >= (int64_t) (1000 + 8 + 36 + 3000 + 2000) + (64 << 20), "what loads after counts the files and the replay rows");
        check(o.loop_seats == 0, "seats stay 0: FN's default is by the file (1)");
    }
    {   // depth 3: pass1, pass2, coda in that order
        q::Options o = base(fn3, 3);
        o.loop_lora_files = {{"coda", co}, {"pass2", p2}, {"pass1", p1}};
        check(!q::finish_flags(o).has_value(), "FN depth 3 flags accepted in any order");
        check(o.lora_files.size() == 5 && o.lora_files[2].first == "loop-pass1" && o.lora_files[3].first == "loop-pass2" &&
                  o.lora_files[4].first == "loop-coda" && o.lora_files[3].second == p2, "pass 1, pass 2, then the coda");
    }
    {   // a file of every depth: the lesser depth's own pass adapter after the greatest's, the coda shared and last
        const std::string all3 = loop_file(dir, "fn-all3.bsltloop", 2, 3, 16, 32, 2560, true);
        q::Options o = base(all3, 3);
        o.loop_lora_files = {{"pass1", p1}, {"pass2", p2}, {"coda", co}};
        check(q::finish_flags(o).value_or(0) == 2, "the lesser depth's adapter is missing: refused");
        o = base(all3, 3);
        o.loop_lora_files = {{"pass1", p1}, {"pass2", p2}, {"d2-pass1", p1}, {"coda", co}};
        check(!q::finish_flags(o).has_value() && o.loop_all_depths, "a file of every depth accepted");
        check(o.lora_files.size() == 6 && o.lora_files[4].first == "loop-d2-pass1" && o.lora_files[5].first == "loop-coda", "pass1, pass2, d2-pass1, coda");
        check(o.loop_lora_bit(3, 1) == 2 && o.loop_lora_bit(3, 2) == 3 && o.loop_lora_bit(2, 1) == 4 && o.loop_lora_bit(2, 0) == 5 && o.loop_lora_bit(3, 0) == 5,
              "each depth's pass has its own bit");
        check(o.loop_hidden_bits() == 0x3c && o.loop_depth_bits(3) == 0x2c && o.loop_depth_bits(2) == 0x30, "the bits of a reply of 3 and of 2 passes");
        check((o.loop_depth_bits(2) ^ o.loop_depth_bits(3)) != 0, "a conversation of 2 passes is never one of 3 (loop_profile_bits)");
        check(o.loop_passes(1) == 3 && o.loop_passes(2) == 2 && o.loop_passes(3) == 3 && o.loop_passes(4) == 0 && o.loop_passes(0) == 0,
              "loop=1 is the engine's own depth; 2 and 3 themselves; more is refused");
        q::Options one = base(fn3, 3);   // the gates of 3 passes only
        one.loop_lora_files = {{"pass1", p1}, {"pass2", p2}, {"coda", co}};
        check(!q::finish_flags(one).has_value() && one.loop_passes(2) == 0 && one.loop_passes(1) == 3, "a file of one depth runs that one");
        q::Options two = base(fn2, 2);
        two.loop_lora_files = {{"pass1", p1}, {"coda", co}};
        check(!q::finish_flags(two).has_value() && two.loop_passes(1) == 2 && two.loop_passes(2) == 2 && two.loop_passes(3) == 0 &&
                  two.loop_hidden_bits() == 0xc && two.loop_depth_bits(2) == 0xc && two.loop_lora_bit(2, 1) == 2 && two.loop_lora_bit(2, 0) == 3,
              "an engine of 2 passes: loop=1 and loop=2 are the same, the bits as before");
        check(two.loop_passes(1) != 0 && q::Options{}.loop_passes(1) == 0 && q::Options{}.loop_hidden_bits() == 0, "no loop: nothing");
    }
    {   // whose loop sessions a request takes: one pool, a reply of N passes needs N - 1
        using basalt::program::serve::loop_takes_from;
        const double idle[6] = {5, 3, -1, 4, -1, 9};   // (below 0: it runs)
        const auto since = [&](int b) { return idle[b]; };
        using V = std::vector<int>;
        check(loop_takes_from(V{-1, -1}, 0, 2, since) == V{}, "both free");
        check(loop_takes_from(V{0, -1}, 0, 2, since) == V{}, "its own and a free one");
        check(loop_takes_from(V{1, -1}, 0, 1, since) == V{}, "two passes beside two passes");
        check(loop_takes_from(V{1, 3}, 0, 1, since) == V{1}, "the longest idle goes");
        check(loop_takes_from(V{3, 1}, 0, 2, since) == (V{1, 3}), "three passes take both idle ones, the longest idle first");
        check(loop_takes_from(V{3, 3}, 0, 1, since) == V{3}, "an idle reply of three passes gives both back");
        check(!loop_takes_from(V{2, 3}, 0, 2, since).has_value(), "one runs: three passes wait, and nobody is sent away");
        check(loop_takes_from(V{2, 3}, 0, 1, since) == V{3} && !loop_takes_from(V{2, 4}, 0, 1, since).has_value(), "two passes need one");
    }
    {   // Qwen4's file: core 12..28, no hidden adapters, seats left to sessions.cpp (4 at depth 2)
        q::Options o = base(q2, 2);
        check(!q::finish_flags(o).has_value(), "Qwen4's loop flags accepted");
        check(o.loop_version == 1 && o.loop_core_lb == 12 && o.loop_core_hi == 28 && o.lora_files.size() == 2 && o.loop_lora_first == -1,
              "version 1: core 12..28 and no hidden adapters");
        q::Options bad = base(q2, 2);
        bad.loop_lora_files = {{"coda", co}};
        check(q::finish_flags(bad).value_or(0) == 2, "a version 1 loop file takes no --loop-lora");
    }
    {   // refusals
        q::Options a = base(fn2, 2);
        a.loop_lora_files = {{"pass1", p1}};
        check(q::finish_flags(a).value_or(0) == 2, "the coda adapter is required");
        q::Options b = base(fn2, 3);
        b.loop_lora_files = {{"pass1", p1}, {"pass2", p2}, {"coda", co}};
        check(q::finish_flags(b).value_or(0) == 2, "the file's passes must equal --loop-depth");
        q::Options c = base(fn2, 2);
        c.loop_lora_files = {{"pass1", p1}, {"coda", co}};
        c.lora_files.emplace_back("loop-coda", "/x");
        check(q::finish_flags(c).value_or(0) == 2, "a user adapter cannot take a loop name");
        q::Options d = base(dir.string() + "/missing.bsltloop", 2);
        check(q::finish_flags(d).value_or(0) == 2, "a missing loop file");
        q::Options e = base(p1, 2);
        check(q::finish_flags(e).value_or(0) == 2, "a file that is not a loop file");
        q::Options f = base(fn2, 2);
        f.loop_lora_files = {{"pass1", p1}, {"coda", dir.string() + "/nothing"}};
        check(q::finish_flags(f).value_or(0) == 2, "a missing hidden adapter file");
        q::Options h = base(fn2, 2);
        h.loop_lora_files = {{"pass1", p1}, {"coda", co}};
        h.loop_seats = 5;
        check(q::finish_flags(h).value_or(0) == 2, "--loop-seats is 0 .. 4");
        q::Options off = base(fn2, 1);
        off.loop_lora_files = {{"pass1", p1}};
        check(q::finish_flags(off).value_or(0) == 2, "--loop-lora without the loop is refused");
    }

    // ---- the prompt path's loop scratch: semantics 1 as before, semantics 2 adds one mixer's delta rows after the ops' scratch
    {
        using namespace basalt::prefill::detail;
        basalt::prefill::Prefill::set_loop_scratch(true, 1);
        const size_t s1 = loop_scratch_total(4096, 8192);
        check(s1 == basalt::kernels::loop_scratch_bytes(4096) && loop_ops_bytes(4096) == s1, "semantics 1: the layout carves loop_scratch_bytes only");
        basalt::prefill::Prefill::set_loop_scratch(true, 2);
        const size_t ops = loop_ops_bytes(4096), total = loop_scratch_total(4096, 10240);
        basalt::kernels::LoopDev one;
        one.semantics = 2;
        one.n_mix = 1;
        check(ops >= basalt::kernels::loop_scratch_bytes(4096, one) && ops % 256 == 0, "semantics 2: the ops' scratch for the entry and one mixer, 256-aligned");
        check(total == ops + (size_t) 256 * 10240 * 4, "semantics 2: 256 rows of one mixer's deltas follow");
        check(loop_scratch_total(100, 10240) == loop_ops_bytes(100) + (size_t) 100 * 10240 * 4, "a short chunk holds only its rows' deltas");
        basalt::prefill::Prefill::set_loop_scratch(false, 1);
    }
    std::printf("qwen4exp_loop_fn_test: %d checks ok (FN loop session %.1f MiB, whole slot %.1f MiB)\n", checks, (double) core_b / MiB,
                (double) whole / MiB);
    return 0;
}
