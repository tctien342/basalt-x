// tests/models/qwen4exp/decode/session_request_test.cpp - a slot's solo view and its loop sessions start from another session (on one card slot 0's
// own): SessionState::take_request gives them everything the slot's request asks of its rows, and leaves nothing of the other one's. CPU only.
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdio>
#include <string>
#include <vector>

using basalt::core::SessionState;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
// every setting of a request, by name
struct Setting { const char* name; void (*ask)(SessionState&); bool (*asked)(const SessionState&); };
const std::vector<Setting> kSettings = {
    {"ucen", [](SessionState& s) { s.ucen = true; }, [](const SessionState& s) { return s.ucen; }},
    {"lora", [](SessionState& s) { s.lora = 5; }, [](const SessionState& s) { return s.lora == 5; }},
    {"lora weights", [](SessionState& s) { s.lora_w.w[0] = 0.25f; }, [](const SessionState& s) { return s.lora_w.w[0] == 0.25f; }},
    {"max thinking", [](SessionState& s) { s.wide = true; }, [](const SessionState& s) { return s.wide; }},
    {"adaptive K", [](SessionState& s) { s.adapt = 7; }, [](const SessionState& s) { return s.adapt == 7; }},
    {"quality mode", [](SessionState& s) { s.quality = 2; }, [](const SessionState& s) { return s.quality == 2; }},
    {"2-bit copies", [](SessionState& s) { s.q2miss = 2; }, [](const SessionState& s) { return s.q2miss == 2; }},
    {"2-bit copies alone", [](SessionState& s) { s.q2alone = true; }, [](const SessionState& s) { return s.q2alone; }},
    {"list of experts", [](SessionState& s) { s.experts = 3; }, [](const SessionState& s) { return s.experts == 3; }},
    {"context profile", [](SessionState& s) { s.rope_prof = 1; }, [](const SessionState& s) { return s.rope_prof == 1; }},
};
}  // namespace

int main() {
    for (const Setting& a : kSettings) {
        SessionState slot0, slot2;
        a.ask(slot2);
        SessionState view = slot0;       // as Engine::make_view begins
        view.take_request(slot2);
        check(a.asked(view), std::string(a.name) + ": asked for by the slot, its view has it");
        SessionState plain;
        a.ask(slot0);
        view = slot0;
        view.take_request(plain);
        check(!a.asked(view), std::string(a.name) + ": asked for by slot 0 alone, another slot's view has it not");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
