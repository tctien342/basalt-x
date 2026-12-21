// tests/models/qwen4exp/serve/loop_refusal_test.cpp - a looped request refused for want of device memory is named by the
// piece and the arena's reason under the bridge's `loop: model_busy:` prefix (a 503).  Host only.
#include "models/qwen4exp/serve/loop_refusal.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what, const std::string& got) {
    std::printf("%s %s: %s\n", ok ? "ok  " : "FAIL", what, got.c_str());
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::loop_busy_refusal;
    // the arena's own "model_busy: " is dropped: the bridge needs the prefix once, and names the piece first
    const std::string arena = loop_busy_refusal("the snapshot scratch (51200 KiB of device memory) on CUDA0",
                                                "model_busy: the arena on CUDA0 has 30 MiB free, 50 MiB wanted; held by looped (alloc) 40 MiB,");
    check(arena == "loop: model_busy: the snapshot scratch (51200 KiB of device memory) on CUDA0: the arena on CUDA0 has 30 MiB free, "
                   "50 MiB wanted; held by looped (alloc) 40 MiB,",
          "the arena's reason under the piece", arena);
    // no arena on the card: cudaMalloc's reason, no prefix to drop
    const std::string plain = loop_busy_refusal("the loop's weights on CUDA0", "no device memory");
    check(plain == "loop: model_busy: the loop's weights on CUDA0: no device memory", "a plain allocation's reason", plain);
    // an empty reason still reads as a reason
    const std::string bare = loop_busy_refusal("the looped window's graphs on CUDA0", "");
    check(bare == "loop: model_busy: the looped window's graphs on CUDA0: no room", "an empty reason", bare);
    // the bridge's prefix is always the first two words (serve/engine/process_lines.py request_err), and only there
    check(arena.rfind("loop: model_busy: ", 0) == 0 && plain.rfind("loop: model_busy: ", 0) == 0 &&
              bare.rfind("loop: model_busy: ", 0) == 0 && arena.find("model_busy:", 18) == std::string::npos &&
              plain.find("model_busy:", 18) == std::string::npos,
          "the bridge's prefix stands once", arena.substr(0, 17));
    return failures == 0 ? 0 : 1;
}
