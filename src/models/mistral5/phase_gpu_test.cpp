// src/models/mistral5/phase_gpu_test.cpp - the phase recorder on a card (phase.hpp): a plain GPU span, a captured graph's span (not
// counted in the window that captured it, counted in each window that launches it, once), a span across windows. GPU (the owner's window).
#include "models/mistral5/phase.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace ph = basalt::models::mistral5::phase;

static std::vector<std::string> g_lines;
static void sink(const char* l) {
    g_lines.emplace_back(l);
    std::fputs(l, stdout);
}

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

int main() {
    ph::force_on_for_test();
    ph::set_sink(sink);
    cudaStream_t st = nullptr;
    void* buf = nullptr;
    const size_t bytes = 256u << 20;
    if (cudaStreamCreate(&st) != cudaSuccess || cudaMalloc(&buf, bytes) != cudaSuccess) {
        std::printf("FAIL phase_gpu_test: no device\n");
        return 1;
    }
    const auto work = [&] {
        for (int i = 0; i < 8; ++i) cudaMemsetAsync(buf, i, bytes, st);
    };
    // 1: a plain span
    M5_WINDOW_BEGIN(dw, st, 0, 0);
    { M5_PHASE(dw_router, st); work(); }
    M5_WINDOW_END(st, 1, 1);
    // 2: a capture under a tag (the window ran the work direct, as a composition's first window does)
    const uint64_t tag = ph::tag_of(42, 1);
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    M5_WINDOW_BEGIN(dw, st, 0, 1);
    { M5_PHASE(dw_shared, st); work(); }
    M5_GRAPH_TAG(tag);
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    { M5_PHASE(dw_experts_gpu0, st); work(); }
    { M5_PHASE(dw_head, st); work(); }
    CHECK(cudaStreamEndCapture(st, &g) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&ge, g, 0) == cudaSuccess);
    M5_WINDOW_END(st, 1, 1);
    // 3 and 4: windows that launch the graph
    for (int w = 0; w < 2; ++w) {
        M5_WINDOW_BEGIN(dw, st, 0, 2 + w);
        M5_GRAPH_TAG(tag);
        CHECK(cudaGraphLaunch(ge, st) == cudaSuccess);
        M5_WINDOW_END(st, 1, 1);
    }
    // 5: a window that does not launch it
    M5_WINDOW_BEGIN(dw, st, 0, 4);
    { M5_PHASE(dw_sample, st); work(); }
    M5_WINDOW_END(st, 1, 1);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(g_lines.size() == 5);
    if (g_lines.size() == 5) {
        CHECK(has(g_lines[0], "\"dw.router\":[1,") && !has(g_lines[0], "\"gpu_ms\":-1"));
        CHECK(has(g_lines[1], "\"dw.shared\":[1,") && !has(g_lines[1], "dw.experts_gpu0") && !has(g_lines[1], "dw.head"));
        for (int w = 2; w < 4; ++w) CHECK(has(g_lines[w], "\"dw.experts_gpu0\":[1,") && has(g_lines[w], "\"dw.head\":[1,"));
        CHECK(!has(g_lines[4], "dw.experts_gpu0") && has(g_lines[4], "\"dw.sample\":[1,"));
        for (const std::string& l : g_lines) CHECK(!has(l, "ph.dropped") && !has(l, "\"unread\""));
    }
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaFree(buf);
    cudaStreamDestroy(st);
    std::printf("%s phase_gpu_test (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
