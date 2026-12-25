// src/program/serve/ple_pack_command.cpp - `PLEPACK ...`: the knowledge packs, on the server's side (the packs themselves are the
// model's: qwen4exp serve/ple_packs.cpp, where the commands are listed).  Between requests and windows, on the engine thread.
#include "state.hpp"

#include <cstdio>

namespace basalt::program::serve {

void Runtime::ple_pack_command(const std::string& line) {
    std::string reply;
    const basalt::model::Result r = slot_session(0).ple_pack_command(line.size() > 8 ? line.substr(8) : std::string(), reply);
    if (r.ok()) std::printf("PLEPACK %s\n", reply.c_str());
    else std::printf("ERR PLEPACK: %s\n", r.message.c_str());
    std::fflush(stdout);
}

// `EXPSET ...`: the expert sets, likewise (qwen4exp serve/expert_sets.cpp).
void Runtime::expert_set_command(const std::string& line) {
    std::string reply;
    const basalt::model::Result r = slot_session(0).expert_set_command(line.size() > 7 ? line.substr(7) : std::string(), reply);
    if (r.ok()) std::printf("EXPSET %s\n", reply.c_str());
    else std::printf("ERR EXPSET: %s\n", r.message.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
