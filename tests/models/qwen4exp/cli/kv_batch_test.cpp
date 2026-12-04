// tests/models/qwen4exp/cli/kv_batch_test.cpp - which --kv formats run their slots' rows in shared windows (the rest take turns)
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::cli::kv_has_batch_kernels;
    check(kv_has_batch_kernels("int8"), "int8 runs joint windows");
    check(kv_has_batch_kernels("fp16"), "fp16 runs joint windows");
    for (const char* kv : {"q4_0", "nvfp4", "k8v4", "k8v5"}) check(!kv_has_batch_kernels(kv), "a format without segment attention takes turns");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
