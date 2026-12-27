// tests/program/idle_copies_engine.cpp - an engine for idle_copies_test.py: the serve loop (Runtime: its input thread, dispatch, the idle waits and
// the console lines) around real Q2_0 copies (core/q2_experts.hpp) of a synthetic model.  CPU only.
//
// A request reads copies in windows until a round of the loader is out, then asks for their page-locking, which here takes 100 ms a part.  Its idle
// second slot can be lent, so that the idle loop waits for the lending's 20 s as the live engine does.
#include "../core/q2_toy_model.hpp"
#include "basalt/core/q2_experts.hpp"
#include "state.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;
using basalt::core::Q2Experts;

namespace {

struct FakeSession final : basalt::model::ModelSession {
    Q2Experts& q;
    explicit FakeSession(Q2Experts& copies) : q(copies) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void between_requests() override { q.rest(); }
    bool kv_lendable() const override { return true; }
};

struct CopiesRuntime final : Runtime {
    Q2Experts q;
    FakeSession sess{q};

    using Runtime::Runtime;
    int init_before_input() override { bs.resize(2); return 0; }
    int init_after_input() override {
        std::printf("READY 4096 stop\n");
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {}
    bool next_batch_window() override { return true; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return true; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override {
        for (int64_t k = 0; k < q2_toy::kAll; ++k) q.want(k / q2_toy::kExperts, k % q2_toy::kExperts);
        while (q.stats().held < 256 || q.stats().loading == 0) {
            q.window([](int64_t, int64_t) { return false; });
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
        { basalt::core::Q2Read read(q); }
        stats_tick(true);
        std::printf("T 65\nDONE 1 3 1.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0\n");
        std::fflush(stdout);
        return Flow::next;
    }
    bool park_current(size_t, int64_t, bool) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    void pin_to_disk(uint64_t, int) override {}
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
    void live_settings(std::vector<basalt::model::LiveSetting>& out) override {
        out.push_back({.key = "q2-cache-gib", .group = "cpu", .label = "copies", .help = "", .min = 0, .max = 1, .real = true,
                       .get = [this] { return q.gib(); }, .set = [this](double v) { return q.resize(v); }});
    }
    bool expert_copies(basalt::model::ModelSession::ExpertCopies& out) override {
        const auto s = q.stats();
        out = {.held = s.held, .room = s.room, .target = s.target, .experts = (uint64_t) q.experts(), .bytes = q.copy_bytes(), .linked = s.linked, .loading = s.loading,
               .loaded = s.loaded, .moving = s.moving};
        return true;
    }
};
}  // namespace

int main() {
    std::string err;
    if (!q2_toy::set_layout(err)) { std::fprintf(stderr, "the layout: %s\n", err.c_str()); return 1; }
    const std::string file = (std::filesystem::temp_directory_path() / ("idle_copies_engine_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf")).string();
    q2_toy::Pack pack;
    q2_toy::write_model(file, pack);
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    int code = 1;
    {
        CopiesRuntime rt(opts, model_file, err_s, nv, pv);
        if (rt.q.open({.path = file, .gib = q2_toy::gib(512), .heat_path = "", .node_share = 0.5, .freeze = false, .available = [] { return uint64_t(1) << 40; },
                       .hold = [](void*, uint64_t, std::string&) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); return true; }, .release = [](void*, uint64_t) {}}, pack, err))
            code = rt.execute();
        else std::fprintf(stderr, "the copies: %s\n", err.c_str());
    }
    std::filesystem::remove(file);
    return code;
}
