// src/models/mistral5/phase_test.cpp - the phase recorder's CPU contract (phase.hpp): the id list, host spans, counters and gauges
// into one M5PH line per window, nothing kept across windows, spans before a window in the next. No GPU (host spans only).
#include "models/mistral5/phase.hpp"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ph = basalt::models::mistral5::phase;

static std::vector<std::string> g_lines;
static void sink(const char* l) { g_lines.emplace_back(l); }

static int g_fail = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

int main() {
    // the list: unique names, every id of split.md's initial list present
    std::set<std::string> names;
    for (int i = 0; i < ph::kIds; ++i) names.insert(ph::name((ph::Id) i));
    CHECK((int) names.size() == ph::kIds);
    for (const char* want : {"pf.begin", "pf.lend", "pf.stage_h2d", "pf.peer_launch", "pf.peer_join", "pf.p2p_rows", "pf.router",
                             "pf.expert_gemm", "pf.gdp", "pf.sdsa", "pf.dense", "pf.kv_write", "pf.end_reclaim", "pf.chunk", "pf.cpu_rows",
                             "dw.stage", "dw.embed", "dw.gdp", "dw.sdsa_idx", "dw.kvt_select", "dw.kvt_fetch", "dw.sdsa_attend",
                             "dw.router", "dw.experts_gpu0", "dw.experts_peer", "dw.experts_cpu", "dw.shared", "dw.head", "dw.sample",
                             "dw.settle", "dw.mtp_draft", "dw.verify_accept", "dw.graph_launch", "dw.graph_capture", "dw.host_gap",
                             "kv.ensure", "kv.trim", "kv.lend", "kv.reclaim", "kv.hits_sink", "kv.hits_ring", "kv.hits_lru", "kv.miss",
                             "kv.bytes_pcie", "ex.promote", "ex.copies_card0", "ex.copies_card1"})
        CHECK(names.count(want) == 1);
    CHECK(std::strcmp(ph::name(ph::Id::none), "none") == 0);

    ph::force_on_for_test();
    ph::set_sink(sink);
    CHECK(ph::on());

    // a span before the window belongs to it
    { M5_PHASE_HOST(dw_settle); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    M5_WINDOW_BEGIN(dw, nullptr, 3, 4096);
    {
        M5_PHASE_HOST(kv_ensure);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    for (int i = 0; i < 4; ++i) { M5_PHASE_ID(i % 2 ? ph::Id::none : ph::Id::dw_router, nullptr); }
    M5_COUNT(kv_miss, 75);
    M5_COUNT(kv_miss, 25);
    M5_GAUGE(ex_copies_card0, 108);
    M5_GAUGE(ex_copies_card0, 110);
    M5_WINDOW_END(nullptr, 5, 2);
    CHECK(g_lines.size() == 1);
    const std::string& a = g_lines[0];
    std::fputs(a.c_str(), stdout);
    CHECK(a.rfind("M5PH {\"v\":1,\"k\":\"dw\",\"seq\":0,", 0) == 0);
    CHECK(has(a, "\"slot\":3,\"rows\":5,\"segs\":2,\"pos\":4096"));
    CHECK(has(a, "\"dw.settle\":[1,"));
    CHECK(has(a, "\"kv.ensure\":[1,"));
    CHECK(has(a, "\"dw.router\":[2,"));   // Id::none recorded nothing
    CHECK(has(a, "\"c\":{\"kv.miss\":100}"));
    CHECK(has(a, "\"g\":{\"ex.copies_card0\":110}"));
    CHECK(has(a, "\"gpu_ms\":-1.000"));   // no stream: no GPU span
    CHECK(a.back() == '\n');

    // the next window starts empty and carries the host gap
    M5_WINDOW_BEGIN(dw, nullptr, 0, 4100);
    M5_COUNT(pf_stage_h2d, 1 << 20);
    M5_WINDOW_END(nullptr, 1, 1);
    M5_WINDOW_END(nullptr, 1, 1);   // no window open: no line
    CHECK(g_lines.size() == 2);
    const std::string& b = g_lines[1];
    std::fputs(b.c_str(), stdout);
    CHECK(has(b, "\"k\":\"dw\",\"seq\":1,"));
    CHECK(has(b, "\"dw.host_gap\":[1,"));
    CHECK(!has(b, "kv.miss") && !has(b, "dw.settle") && !has(b, "ex.copies_card0"));
    CHECK(has(b, "\"c\":{\"pf.stage_h2d\":1048576}"));

    // a window that never ended (an error return) is dropped by the next begin, which counts it
    M5_WINDOW_BEGIN(dw, nullptr, 0, 4200);
    M5_COUNT(kv_miss, 9);
    M5_WINDOW_BEGIN(pf, nullptr, 1, 0);
    M5_WINDOW_END(nullptr, 64, 1);
    CHECK(g_lines.size() == 3);
    const std::string& c = g_lines[2];
    std::fputs(c.c_str(), stdout);
    CHECK(has(c, "\"k\":\"pf\",\"seq\":2,") && has(c, "\"ph.dropped\":1") && !has(c, "kv.miss"));

    std::printf("%s phase_test (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
