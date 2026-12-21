// src/models/qwen4exp/serve/loop_refusal.hpp - the words of a looped allocation the LoRA arena (or the card) cannot give.
#pragma once

#include <string>

namespace basalt::models::qwen4exp::serve {

/// The ERR text of a looped request refused for want of device memory: `what` names the piece (the loop's weights, the
/// verifier's buffers, the snapshot scratch, the looped window's graphs) and `why` is the allocator's reason
/// (`lora_arena_alloc` / `lora_arena_graph_room`: "model_busy: ...", that prefix dropped; empty reads "no room").
/// `loop: model_busy:` is what the bridge answers as a 503 (serve/engine/process_lines.py); the request ends, the engine
/// serves on, and the next looped request retries.
inline std::string loop_busy_refusal(const std::string& what, const std::string& why) {
    static constexpr char kBusy[] = "model_busy: ";
    std::string tail = why;
    if (tail.rfind(kBusy, 0) == 0) tail.erase(0, sizeof kBusy - 1);
    if (tail.empty()) tail = "no room";
    return "loop: model_busy: " + what + ": " + tail;
}

}  // namespace basalt::models::qwen4exp::serve
