// src/program/serve/embed_stop.hpp - the STOP flag as an EMB command sees it (embed_command.cpp).
#pragma once

#include <atomic>

namespace basalt::program::serve {

// The bridge sends STOP when a consumer leaves a request early, and the flag stays set until the next GEN clears it
// (request_parse.cpp). That STOP belongs to the request it stopped: an EMB line that follows must not honour it, or every
// embedding after an early-ended reply is refused. Only a STOP that arrives during the command stops it. The flag is set
// again at the end when it was set at the start, so a request still running (EMB runs between decode windows) keeps its STOP.
class EmbedStopScope {
public:
    explicit EmbedStopScope(std::atomic<bool>& stop) : stop_(stop), stale_(stop.exchange(false)) {}
    ~EmbedStopScope() { if (stale_) stop_.store(true); }
    EmbedStopScope(const EmbedStopScope&) = delete;
    EmbedStopScope& operator=(const EmbedStopScope&) = delete;

private:
    std::atomic<bool>& stop_;
    bool stale_;
};

}  // namespace basalt::program::serve
