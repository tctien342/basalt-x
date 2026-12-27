// tests/core/window_profile_test.cpp - serve/window_profile.hpp: which windows count, and the means of the answer.
#include "../../src/models/qwen4exp/serve/window_profile.hpp"

#include <cstdio>

using basalt::models::qwen4exp::serve::WindowProfile;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (ok) return;
    ++failed;
    std::fprintf(stderr, "FAIL %s\n", what);
}
static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

static WindowProfile::Window window(int rows, int kept, float ms) {
    WindowProfile::Window w;
    w.rows = rows; w.kept = kept; w.drafted = rows - 1; w.ms = ms;
    w.spans = {{WindowProfile::kGpu0, WindowProfile::kMixer, 0, 0, ms / 2}, {WindowProfile::kGpu0, WindowProfile::kWait, 1, ms / 2, ms},
               {WindowProfile::kCpu, WindowProfile::kCpuExperts, 1, 1, 3}};
    w.wait_cpu = ms / 2;
    return w;
}

int main() {
    WindowProfile p;
    check(!p.wanted() && has(p.json("ga", false), "\"layers\":2,\"want\":0,\"done\":0,\"on\":false,\"result\":null}"), "nothing asked");
    p.start(2, 2);
    p.add(window(4, 3, 90), 0);    // the first of four rows: its graph was captured in it
    check(p.done() == 0, "the first window of a row count is left out");
    p.add(window(4, 3, 30), 25);
    check(p.done() == 0, "a window a reply ended in is left out");
    p.add(window(4, 0, 30), 0);
    check(p.done() == 0, "a window that gave no token is left out");
    p.add(window(4, 3, 30), 0);
    p.add(window(2, 1, 99), 0);
    p.add(window(2, 1, 20), 0);
    check(p.done() == 2 && !p.wanted(), "two windows counted");
    p.add(window(4, 3, 30), 0);
    check(p.done() == 2, "no more than asked");
    const std::string j = p.json("ga", false);
    check(has(j, "\"windows\":2,\"ms\":25.000,\"rows\":3.000,\"tokens\":2.000,\"drafted\":2.000,\"wait_for\":{\"gpu1\":0.000,\"cpu\":12.500}"), "means");
    check(has(j, "{\"id\":\"mixer\",\"lane\":\"gpu0\",\"ms\":12.500,\"path\":true}") && has(j, "{\"id\":\"cpu\",\"lane\":\"cpu\",\"ms\":2.000,\"path\":false}"), "stages");
    check(has(j, "{\"id\":\"gpu0\",\"busy\":12.500,\"wait\":12.500}") && has(j, "{\"id\":\"cpu\",\"busy\":2.000,\"wait\":0.000}"), "lanes");
    check(has(j, "{\"kind\":\"attention\",\"mixer\":0.0000,\"router\":0.0000,\"shared\":0.0000,\"experts0\":0.0000,\"wait\":12.5000"), "layers");
    check(has(j, "{\"rows\":2,\"windows\":1,\"ms\":20.000,\"tokens\":1.000},{\"rows\":4,\"windows\":1,\"ms\":30.000,\"tokens\":3.000}"), "by rows");
    check(has(j, "[\"gpu0\",\"mixer\",0,0.000,") && j.find('\n') == std::string::npos, "sample, one line");
    p.start(1000, 2);
    check(p.want() == WindowProfile::kMax && p.done() == 0, "a new measurement starts empty");
    std::printf("window_profile_test: %s\n", failed ? "FAILED" : "ok");
    return failed != 0;
}
