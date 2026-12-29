// tests/program/between_requests_test.cpp - what Runtime does between requests (CPU only):
// dispatch's between_requests() hook fires once no batch slot is active after a solo request or final batch window,
// and skips while decoding and on QUIT; with the disk tier on, the awake idle loop writes nothing, while a
// conversation leaving RAM, a SLEEP and the exit still write; idle_step runs until the model is done or a line comes.
#include "state.hpp"

#include <cstdio>
#include <filesystem>
#include <functional>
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

struct FakeSession final : basalt::model::ModelSession {
    int between_calls = 0;
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void between_requests() override { ++between_calls; }
    int idle_calls = 0, idle_left = 0;    // steps asked for; steps that still leave work
    std::function<void()> on_idle_step;
    bool idle_step() override {
        ++idle_calls;
        if (on_idle_step) on_idle_step();
        return idle_left > 0 && idle_left-- > 0;
    }
    std::string refill_error;   // why the RAM a deep SLEEP gave back could not be filled again ("": it was)
    int released = 0;
    uint64_t release_host_memory() override { return ++released; }
    basalt::model::Result restore_host_memory() override {
        return refill_error.empty() ? basalt::model::Result{} : basalt::model::Result{basalt::model::Status::Error, refill_error};
    }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};
    bool saw_stop = false;
    bool stop_during_request = false;
    bool activate_on_request = false;
    bool finish_on_window = false;
    const char* end_on_window = nullptr;           // the window ends slot 0's request with this finish, as the engine does
    std::vector<std::pair<bool, size_t>> spills;   // every spill_to_disk(at_exit, limit) asked for
    std::string line_at_park;                      // the idle loop's park step queues this line, once

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override {
        if (finish_on_window && !bs.empty()) bs[0].active = false;
        if (end_on_window != nullptr) end_slot(0, end_on_window);
        return true;
    }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return true; }
    int woken = 0;   // the model's own WAKEs
    void sleep_command(bool down, std::string&, std::string&) override { woken += !down; }
    Flow run_request() override {
        if (stop_during_request) stop_request();
        saw_stop = stop_req.load();
        if (activate_on_request && !bs.empty()) bs[0].active = true;
        return Flow::next;
    }
    bool park_current(size_t, int64_t, bool) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        spills.emplace_back(at_exit, limit);
        return 0;
    }
    std::vector<std::pair<uint64_t, int>> pinned;   // every pin_to_disk(name, slot) asked for
    void pin_to_disk(uint64_t name, int slot) override { pinned.emplace_back(name, slot); }
    bool park_idle_engine(std::string&) override {
        if (!line_at_park.empty()) {
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(std::exchange(line_at_park, {}));
        }
        return false;
    }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

void test_between_requests_dispatch() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    // 1. Solo request finishes with no active batch slot -> fires once.
    rt.in_lines.push_back("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 2. Request that keeps a batch slot decoding -> does not fire yet.
    rt.activate_on_request = true;
    rt.in_lines.push_back("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 3. Control line while still decoding -> does not fire.
    rt.in_lines.push_back("BYIELD");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 4. Intermediate batch window keeps slot active -> does not fire.
    rt.finish_on_window = false;
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 5. Final batch window drains slot -> fires once.
    rt.finish_on_window = true;
    CHECK(rt.dispatch() == Flow::next);
    CHECK(!rt.bs[0].active);
    CHECK(rt.sess.between_calls == 2);

    // 6. QUIT does not fire between_requests (at_exit saves on exit).
    rt.in_lines.push_back("QUIT");
    CHECK(rt.dispatch() == Flow::quit);
    CHECK(rt.sess.between_calls == 2);
}

// pin= of a request that decodes in a batch slot: asked for once, after its last window; never for a cancelled one
void test_pin_of_a_batch_slot() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 4;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(2);
    const auto run = [&](const char* fin) {
        rt.pinned.clear();
        rt.bs[0].active = true;
        rt.bs[0].pin = 0xabc;
        rt.bs[0].ids = {1, 2, 3};
        rt.end_on_window = nullptr;
        CHECK(rt.dispatch() == Flow::next);
        CHECK(rt.pinned.empty());           // still decoding
        rt.end_on_window = fin;
        CHECK(rt.dispatch() == Flow::next);
        CHECK(!rt.bs[0].active && rt.pinned.empty());
        rt.end_on_window = nullptr;
        for (int i = 0; i < 2; ++i) {       // the next command, whatever it is, comes after the write
            rt.in_lines.push_back("BYIELD");
            CHECK(rt.dispatch() == Flow::next);
        }
    };
    run("length");
    CHECK(rt.pinned.size() == 1 && rt.pinned[0].first == 0xabc && rt.pinned[0].second == 0);
    run("cancel");
    CHECK(rt.pinned.empty());
}

void test_idle_step() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    // 1. Quiet: every step is taken, all of them before the park step (which queues the line that ends the wait).
    rt.sess.idle_left = 3;
    rt.line_at_park = "BYIELD";
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.idle_calls == 4 && rt.sess.idle_left == 0 && rt.line_at_park.empty());

    // 2. A line during the second step: no third one, and the park step is not reached.
    rt.sess.idle_calls = 0;
    rt.sess.idle_left = 1000;
    rt.line_at_park = "BYIELD";
    rt.sess.on_idle_step = [&] {
        if (rt.sess.idle_calls != 2) return;
        std::lock_guard<std::mutex> lk(rt.in_mu);
        rt.in_lines.push_back("GEN 1 1,2");
    };
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.idle_calls == 2 && !rt.line_at_park.empty());

    // 3. A line that waits already: no step. Nor while a slot decodes.
    rt.sess.on_idle_step = nullptr;
    rt.sess.idle_calls = 0;
    rt.in_lines.push_back("BYIELD");
    CHECK(rt.dispatch() == Flow::next && rt.sess.idle_calls == 0);
    rt.bs[0].active = true;
    CHECK(rt.dispatch() == Flow::next && rt.sess.idle_calls == 0);
}

basalt::core::SavedConversation conversation(std::vector<int32_t> ids) {
    basalt::core::SavedConversation s;
    s.live.ids = std::move(ids);
    s.live.state_a.resize(64, 7);
    return s;
}

void test_disk_writes() {
    basalt::program::CommonOptions opts{};
    opts.conversation_cache_min_tokens = 0;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_between_requests_test";
    std::filesystem::remove_all(dir);
    std::string err;
    CHECK(rt.disk.open(dir.string(), 1, 1ull << 30, err));
    rt.bs.resize(1);
    rt.bs[0].cached = true;   // an idle slot's conversation, not on disk
    rt.bs[0].ids = {1, 2, 3};

    // 1. Idle for over a second (the park step is reached, and ends the wait): nothing is written.
    rt.line_at_park = "BYIELD";
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.line_at_park.empty());
    CHECK(rt.spills.empty());

    // 2. Conversations leaving RAM (one evicted by another, one moved out for room) are written.
    rt.conversations.emplace(1ull << 30, 1);
    rt.conversations->set_spill(true);
    CHECK(rt.conversations->put(conversation({10, 11})));
    CHECK(rt.conversations->put(conversation({20, 21})));
    CHECK(!rt.admit_streamed(1ull << 60, {}));   // never admitted: every parked conversation leaves
    CHECK(rt.conversations->size() == 0);
    CHECK(rt.disk.stats().written == 2);

    // 3. A SLEEP writes the slots' conversations.
    rt.in_lines.push_back("SLEEP");
    CHECK(rt.dispatch() == Flow::next);
    CHECK((rt.spills == std::vector<std::pair<bool, size_t>>{{false, 1}}));

    // 4. A WAKE that cannot fill the RAM a deep SLEEP gave back (a short read) leaves the model asleep: no idle work, and a
    // request or an embedding ends the engine unanswered. A later WAKE that can serves again.
    rt.sess.refill_error = "short read";
    rt.in_lines.push_back("SLEEP DEEP");
    CHECK(rt.dispatch() == Flow::next && rt.sess.released == 1 && rt.asleep && rt.host_released);
    rt.woken = 0;
    rt.in_lines.push_back("WAKE");
    CHECK(rt.dispatch() == Flow::next && rt.woken == 0 && rt.asleep && rt.host_released);
    for (const char* line : {"GEN", "EMB 1"}) {
        rt.in_lines.push_back(line);
        CHECK(rt.dispatch() == Flow::error);
    }
    rt.sess.refill_error.clear();
    rt.in_lines.push_back("WAKE");
    CHECK(rt.dispatch() == Flow::next && rt.woken == 1 && !rt.asleep && !rt.host_released);

    // 5. The exit writes them too.
    rt.spills.clear();
    CHECK(rt.shutdown() == 0);
    CHECK((rt.spills == std::vector<std::pair<bool, size_t>>{{true, SIZE_MAX}}));
    std::filesystem::remove_all(dir);
}

void test_stop_dispatch() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    rt.stop_request();                                   // idle, stale
    rt.in_lines = {"GEN 1 1,2", "BYIELD", "GENI 1 file 3"};
    rt.stop_request();
    rt.stop_request();                                   // only the newest generation
    CHECK(!rt.stop_req.load());
    CHECK(rt.dispatch() == Flow::next && !rt.saw_stop);
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(!rt.stop_req.load());

    rt.in_lines.push_back("BGEN 42 1 3");                 // refused before run_request
    rt.stop_request();
    CHECK(rt.dispatch() == Flow::next && !rt.stop_req.load());
    rt.in_lines.push_back("GEN 1 @8");                    // rewritten framed prompt
    CHECK(rt.dispatch() == Flow::next && !rt.saw_stop);
    rt.stop_during_request = true;
    rt.in_lines.push_back("GEN 1 2");
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(!rt.stop_req.load());

    rt.stop_during_request = false;
    for (int i = 0; i < 2; ++i) {
        rt.in_lines.push_back("GEN 1 2");
        rt.stop_request();
    }
    for (int i = 0; i < 2; ++i) {
        rt.saw_stop = false;
        CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
        CHECK(!rt.stop_req.load());
    }

    rt.stdin_lost.store(true);
    rt.in_lines.push_back("GEN 1 2");
    rt.saw_stop = false;
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(rt.stop_req.load());                            // EOF outlives the request
}

}  // namespace

int main() {
    test_between_requests_dispatch();
    test_pin_of_a_batch_slot();
    test_idle_step();
    test_disk_writes();
    test_stop_dispatch();
    if (g_fail) return 1;
    std::printf("between_requests_test: ok\n");
    return 0;
}
