// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media, int64_t profile) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const uint32_t slot_profile = b == 0 && slot0_solo() && live_ok && !live.empty() ? cvec_cached : bs[b].cvec;
        if (profile >= 0 && slot_profile != (uint32_t) profile) continue;
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
        }
        out[b].match = match;
        out[b].turn = !media && match > 0 && match < out[b].held &&
                      (basalt::core::conversation_keeps_latest_turn(cks, match) ||
                       basalt::core::conversation_keeps_anchor(cks, match));
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    // PROMPTI [img] [mark=<token index>] <ids>: the mark is the token the reading request stops at with a kept checkpoint
    while (*at == ' ') ++at;
    if (std::strncmp(at, "mark=", 5) == 0) {
        char* after = nullptr;
        p.mark = std::strtoll(at + 5, &after, 10);
        at = after;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    if (p.mark != -1 && (p.mark < 1 || (size_t) p.mark >= n)) {
        std::printf("PROMPT ERR bad request: mark: 1 to the prompt's token count minus one (%lld of %zu tokens)\n", (long long) p.mark, n);
        std::fflush(stdout);
        return;
    }
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    char* end = nullptr;
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, &end, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    // the profile the request would read with (session_engine's cvec_wanted): ` ucen=1` and ` lora=<hex>` keys
    bool ucen = false, loop = false, rope = false;
    int pfbase = 0;
    uint32_t lora = 0;
    for (const char* k = end; (k = std::strchr(k, ' ')) != nullptr;) {
        ++k;
        if (std::strncmp(k, "ucen=1", 6) == 0) ucen = true;
        else if (std::strncmp(k, "lora=", 5) == 0) lora = (uint32_t) std::strtoul(k + 5, nullptr, 16);
        else if (std::strncmp(k, "loop=1", 6) == 0) loop = true;
        else if (std::strncmp(k, "rope_profile=1", 14) == 0) rope = true;
        else if (std::strncmp(k, "pfbase=", 7) == 0) pfbase = std::atoi(k + 7) & 3;
    }
    // (a looped / profiled request on a plain engine errors at its GEN)
    const uint32_t cv = conversation_profile(slot_session(0).has_ucen(), ucen, lora, slot_session(0).lora_kv_mask(),
                                             loop && slot_session(0).has_loop(), rope && slot_session(0).has_rope_profiles(), pfbase);
    const int64_t profile = !slot_session(0).has_ucen() && cv == 1u ? -1 : (int64_t) cv;   // (-1: nothing a profile separates)
    for (const SlotMeet& m : slot_meets(p.ids, p.media, profile))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
