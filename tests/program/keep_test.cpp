// tests/program/keep_test.cpp - what goes into the conversation cache and what does not (CPU only, no device): a kept
// conversation is asked for its state when it must leave its session, one of a keep=0 request (a decision, a call of the
// server's own) never is, by no way out of VRAM, and it pushes nothing out.
#include "session_runtime.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int asked = 0;   // captures begun: a real one needs a card, so this session refuses its state

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState&) override {
        ++asked;
        return {basalt::model::Status::NotImplemented, "no card"};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d;
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

basalt::model::Started started(int slots) {
    basalt::model::Started s;
    s.model = std::make_unique<FakeModel>();
    for (int i = 0; i < slots; ++i) s.sessions.push_back(std::make_unique<FakeSession>());
    return s;
}

struct Engine {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile file{};
    std::string err;
    basalt::model::Started st;
    SessionRuntime rt;
    explicit Engine(int slots, int cache_slots) : st(started(slots)), rt(set(opts, slots), file, err, st) {
        rt.bs.resize((size_t) slots);
        rt.conversations.emplace(1ull << 30, cache_slots);
        asked = 0;
    }
    static basalt::program::CommonOptions& set(basalt::program::CommonOptions& o, int slots) {
        o.prompt_cache = 4;
        o.batch = slots;
        o.conversation_cache_min_tokens = 0;
        o.conversation_cache_min_free_mib = 0;
        return o;
    }
    void holds(int b, std::vector<int32_t> ids, bool keep, double since = 0) {
        BSlot& s = rt.bs[(size_t) b];
        s.ids = std::move(ids);
        s.cached = true;
        s.keep = keep;
        s.idle_busy = since;
    }
    using BSlot = Runtime::BSlot;
};

basalt::core::SavedConversation conversation(std::vector<int32_t> ids) {
    basalt::core::SavedConversation s;
    s.live.ids = std::move(ids);
    s.live.state_a.resize(64, 7);
    return s;
}

// a request takes the session: restore() asks outgoing_parks, then park_current
void take(SessionRuntime& rt, bool goes_on, bool request_keep) {
    if (outgoing_parks(rt.live_keep, goes_on, request_keep)) CHECK(rt.park_current(0, 0, false));
}

void test_a_request_takes_the_session() {
    Engine e(2, 1);
    CHECK(e.rt.conversations->put(conversation({1, 2, 3})));   // the RAM tier is full with one chat
    e.rt.live_ok = true;
    // decisions, one after another, and what follows them: another decision, a chat
    for (int i = 0; i < 20; ++i) {
        e.rt.live = {7, 7, i};
        e.rt.live_keep = false;
        take(e.rt, false, i % 2 != 0);
    }
    CHECK(asked == 0);
    CHECK(e.rt.conversations->size() == 1 && e.rt.conversations->evictions() == 0);
    CHECK(e.rt.conversations->best(std::vector<int32_t>{1, 2, 3, 4}, std::vector<ImgKey>{}, 1).tokens == 3);   // the chat is there for its next turn
    // a chat that a decision displaces is captured, and so is one that a request which is not kept goes on from
    e.rt.live = {4, 5, 6};
    e.rt.live_keep = true;
    take(e.rt, false, false);
    CHECK(asked == 1);
    e.rt.live_ok = true;
    take(e.rt, true, false);
    CHECK(asked == 2);
    e.rt.live_ok = true;
    take(e.rt, true, true);   // its own next turn: it stays where it is
    CHECK(asked == 2);
    // the turns of a job, each from the end of the one before
    e.rt.live = {8, 8};
    e.rt.live_keep = false;
    take(e.rt, true, false);
    CHECK(asked == 2 && e.rt.live_ok && e.rt.live.size() == 2);
}

void test_an_idle_slot_gives_its_room() {
    Engine e(3, 4);
    CHECK(e.rt.conversations->put(conversation({1, 2, 3})));
    e.holds(0, {4, 5}, true, 1);
    e.holds(1, {7, 7}, false, 5);
    e.holds(2, {8, 8}, false, 3);
    // the ones not to be kept go first, though the chat has been idle for longer
    const auto idle = e.rt.pool_idle(-1, false);
    CHECK(idle.size() == 3 && idle[0].second == 2 && idle[1].second == 1 && idle[2].second == 0);
    CHECK(e.rt.pool_park(1, true));   // also for room that can be done without: there is nothing to lose
    CHECK(asked == 0 && !e.rt.bs[1].cached && e.rt.bs[1].ids.empty());
    CHECK(e.rt.conversations->size() == 1 && e.rt.conversations->evictions() == 0);
    e.rt.pool_park(0, false);
    CHECK(asked == 1);
}

void test_nothing_of_it_on_disk() {
    Engine e(2, 4);
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_keep_test";
    std::filesystem::remove_all(dir);
    std::string err;
    CHECK(e.rt.disk.open(dir.string(), 1, 1ull << 30, err));
    e.holds(0, {7, 7}, false);
    e.holds(1, {8, 8}, false);
    e.rt.live = {9, 9};
    e.rt.live_ok = true;
    e.rt.live_keep = false;
    for (const bool at_exit : {false, true}) CHECK(e.rt.spill_to_disk(at_exit, SIZE_MAX) == 0);
    e.rt.conversations_to_disk();   // before a deep sleep
    CHECK(asked == 0 && e.rt.disk.stats().written == 0 && e.rt.conversations->size() == 0);
    CHECK(!e.rt.bs[0].cached && !e.rt.bs[1].cached);
    std::filesystem::remove_all(dir);
}

// the end of a batch slot's request leaves what it read, with its checkpoints, in the slot: the next call with the same
// start goes on from there; for the choice of a slot it counts as empty
void test_the_slot_after_the_end() {
    Engine e(2, 4);
    for (const int b : {0, 1}) {
        e.holds(b, {5, 5, 1, 2}, b == 0);
        e.rt.bs[(size_t) b].active = true;
        ConvCheckpoint c;
        c.ids = {5, 5};
        e.rt.bs[(size_t) b].checks = {c};
        e.rt.end_slot(b, "length");
        CHECK(e.rt.bs[(size_t) b].cached && e.rt.bs[(size_t) b].keep == (b == 0) && e.rt.bs[(size_t) b].checks.size() == 1);
    }
    const auto m = e.rt.slot_meets({5, 5, 3, 4}, false, -1, 0);
    CHECK(m[0].match == 2 && m[0].held == 4);
    CHECK(m[1].match == 2 && m[1].held == 0);
}

}  // namespace

int main() {
    test_a_request_takes_the_session();
    test_an_idle_slot_gives_its_room();
    test_nothing_of_it_on_disk();
    test_the_slot_after_the_end();
    if (g_fail) return 1;
    std::printf("keep_test: ok\n");
    return 0;
}
