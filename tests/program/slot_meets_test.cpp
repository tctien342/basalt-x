// tests/program/slot_meets_test.cpp - Runtime::slot_meets and SlotMeet::turn (CPU only):
// a text prompt that keeps the latest kTurnEnd checkpoint below what a slot holds marks :turn;
// media prompts, full matches, root-only matches and checkpoints past the match do not.
#include "state.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

ConvCheckpoint make_cp(ConvCheckpoint::Source src, std::vector<int32_t> ids) {
    ConvCheckpoint c;
    c.source = src;
    c.ids = std::move(ids);
    return c;
}

void test_slot_meets_turn() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);

    // Slot 0: holds 6 tokens, root=2, latest turn=4
    rt.bs[0].cached = true;
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
    };

    // Slot 1: holds 6 tokens, root=2, turn=4, plus a periodic checkpoint at 5 past match
    rt.bs[1].cached = true;
    rt.bs[1].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[1].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
        make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4, 5}),
    };

    // Slot 2: holds 6 tokens, root=2 only (no turn checkpoint)
    rt.bs[2].cached = true;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
    };

    // 1. Text prompt continuing from turn checkpoint (4 < 6): only slot 0 gets turn=true
    auto m = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, /*profile=*/-1);
    CHECK(m.size() == 3);
    CHECK(m[0].match == 4 && m[0].held == 6 && m[0].turn);
    CHECK(m[1].match == 4 && m[1].held == 6 && !m[1].turn);
    CHECK(m[2].match == 2 && m[2].held == 6 && !m[2].turn);

    // 2. Media prompt with the same prefix: turn must stay false
    auto mm = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/true, /*profile=*/-1);
    CHECK(mm[0].match == 4 && mm[0].held == 6 && !mm[0].turn);

    // 3. Root-only match (2 < 4): turn must stay false
    auto mr = rt.slot_meets({1, 2, 9}, /*media=*/false, /*profile=*/-1);
    CHECK(mr[0].match == 2 && mr[0].held == 6 && !mr[0].turn);

    // 4. Full match (match == held == 6): turn is false (already a full cover)
    auto mf = rt.slot_meets({1, 2, 3, 4, 5, 6, 9}, /*media=*/false, /*profile=*/-1);
    CHECK(mf[0].match == 6 && mf[0].held == 6 && !mf[0].turn);
}

// conversation_profile: the old cvec_wanted / PMATCH cases, and pfbase (decode-only adapters / ucen read as a request that named none)
void test_conversation_profile() {
    const uint32_t kv = 0x6u;   // two K/V-changing adapters (bits 1, 2)
    // (has_ucen, ucen, lora, kv_mask, loop, rope, pfbase)
    CHECK(conversation_profile(false, false, 0, kv, false, false, 0) == 1u);   // a plain engine, a plain request
    CHECK(conversation_profile(true, false, 0, kv, false, false, 0) == 0u);    // ucen engine, no ucen
    CHECK(conversation_profile(true, true, 0, kv, false, false, 0) == 1u);
    CHECK(conversation_profile(false, false, 0x4, kv, false, false, 0) == (1u | (0x4u << 1)));
    CHECK(conversation_profile(true, true, 0x7, kv, false, false, 0) == (1u | (0x6u << 1)));   // a head-only bit (0x1) is not in the profile
    CHECK(conversation_profile(false, false, 0, kv, true, false, 0) == (1u | kLoopProfileBit));
    CHECK(conversation_profile(true, true, 0, kv, false, true, 0) == (1u | kRopeProfileBit));
    // pfbase 1: the adapters are not in the profile, ucen is
    CHECK(conversation_profile(true, true, 0x6, kv, false, false, 1) == 1u);
    CHECK(conversation_profile(true, true, 0x6, kv, false, false, 1) == conversation_profile(true, true, 0, kv, false, false, 0));
    // pfbase 2: ucen is not, the adapters are
    CHECK(conversation_profile(true, true, 0x4, kv, false, false, 2) == (0x4u << 1));
    // pfbase 3: neither
    CHECK(conversation_profile(true, true, 0x6, kv, false, false, 3) == conversation_profile(true, false, 0, kv, false, false, 0));
    // a no-ucen engine keeps bit 0 whatever pfbase says; the rope bit is untouched
    CHECK(conversation_profile(false, true, 0x6, kv, false, false, 3) == 1u);
    CHECK(conversation_profile(false, false, 0x4, kv, false, true, 1) == (1u | kRopeProfileBit));
}

}  // namespace

int main() {
    test_slot_meets_turn();
    test_conversation_profile();
    if (g_fail) return 1;
    std::printf("slot_meets_test: ok\n");
    return 0;
}
