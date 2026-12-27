// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"
#include "basalt/model/lora_weights.hpp"
#include "basalt/model/ple_packs.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media, int64_t profile, uint32_t wtag) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        // (one no tier takes counts as nothing held: a new conversation takes its slot before one that must be parked)
        const bool solo = b == 0 && slot0_solo() && live_ok && !live.empty();
        out[b].held = (solo ? live_keep : bs[b].keep) ? (int64_t) h->size() : 0;
        const uint32_t slot_profile = b == 0 && slot0_solo() && live_ok && !live.empty() ? cvec_cached : bs[b].cvec;
        const uint32_t slot_wtag = b == 0 && slot0_solo() && live_ok && !live.empty() ? wtag_cached : bs[b].wtag;
        if (!basalt::core::tag_serves(slot_wtag, wtag)) continue;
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
            // a prompt that parts from the conversation inside a message is another version of it: where its start can be
            // copied into another slot, it names this one no more than a shared system prompt does, and both are kept
            if (is_stride(c) && checkpoint_copies((int) b, cl)) continue;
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
        const auto it = prompts.find(handle);
        if (it != prompts.end())   // its request is gone: no read takes its rows along any more
            for (BSlot& sl : bs)
                if (sl.ride_to > 0 && sl.partial_prompt == it->second.ids) sl.ride_to = 0;
        // A read that gave way waits in its slot for the request holding `partial_owner`. Once that prompt is freed the
        // request has gone, unless it holds the same prompt again under a new handle (after a wait for KV room) and
        // the read waits for that one. Else the part read stays as the slot's idle conversation, for the pool to take.
        for (BSlot& sl : bs) {
            if (!sl.partial || sl.partial_owner == 0 || sl.partial_owner != handle) continue;
            auto again = prompts.end();
            if (it != prompts.end())
                again = std::find_if(prompts.begin(), prompts.end(), [&](const auto& p) {
                    return p.first != handle && p.second.media == it->second.media && p.second.ids == it->second.ids;
                });
            if (again != prompts.end()) sl.partial_owner = again->first;
            else sl.end_partial();
        }
        if (it != prompts.end()) prompts.erase(it);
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
    bool ucen = false, loop = false, rope = false, pmode = false;
    int qmode = default_qmode;
    uint32_t lora = 0;
    basalt::model::LoraWeights lweights;
    std::vector<basalt::model::PlePackUse> packs;
    uint64_t experts = 0;
    bool expreads = true;
    basalt::model::ModelSession::ExpertsKept expkeep;
    for (const char* k = end; (k = std::strchr(k, ' ')) != nullptr;) {
        ++k;
        if (std::strncmp(k, "ucen=1", 6) == 0) ucen = true;
        else if (std::strncmp(k, "lora=", 5) == 0) lora = (uint32_t) std::strtoul(k + 5, nullptr, 16);
        else if (std::strncmp(k, "lweights=", 9) == 0) {
            const char* v = k + 9;
            const char* e = v;
            while (*e != '\0' && *e != ' ') ++e;
            std::string werr;
            if (!basalt::model::lora_weights_parse(std::string(v, e), lweights, werr)) {
                std::printf("ERR lweights: %s\n", werr.c_str());
                std::fflush(stdout);
                return;
            }
        }
        else if (std::strncmp(k, "packs=", 6) == 0) {
            std::string why;
            if (!basalt::model::ple_packs_parse(std::string(k + 6, std::strcspn(k + 6, " ")), packs, why)) {
                std::printf("ERR packs: %s\n", why.c_str());
                std::fflush(stdout);
                return;
            }
        }
        else if (std::strncmp(k, "expkeep=", 8) == 0) expkeep = basalt::model::ModelSession::ExpertsKept::parse(k + 8);
        else if (std::strncmp(k, "experts=", 8) == 0) experts = std::strtoull(k + 8, nullptr, 16);
        else if (std::strncmp(k, "expreads=0", 10) == 0) expreads = false;
        else if (std::strncmp(k, "loop=1", 6) == 0) loop = true;
        else if (std::strncmp(k, "qmode=", 6) == 0) qmode = std::clamp(std::atoi(k + 6), 0, 2);
        else if (std::strncmp(k, "pmode=1", 7) == 0) pmode = true;
        else if (std::strncmp(k, "rope_profile=1", 14) == 0) rope = true;
    }
    if (!slot_session(0).has_quality_modes()) qmode = 0;
    const uint32_t want_wtag = basalt::core::mode_tag(basalt::core::experts_tag(basalt::model::ple_pack_tag(basalt::model::lora_weight_tag(lora, lweights), packs), basalt::core::experts_name(experts, expreads, expkeep.name())), qmode, pmode);
    const uint32_t kv = (lora & slot_session(0).lora_kv_mask()) << 1;
    const uint32_t lp = (loop && slot_session(0).has_loop() ? kLoopProfileBit : 0u) |
                        (rope && slot_session(0).has_rope_profiles() ? kRopeProfileBit : 0u);   // (a looped / profiled request on a plain engine errors at its GEN)
    const int64_t profile = slot_session(0).has_ucen() ? (int64_t) ((ucen ? 1u : 0u) | kv | lp)
                            : (kv | lp) != 0           ? (int64_t) (1u | kv | lp) : -1;
    for (const SlotMeet& m : slot_meets(p.ids, p.media, profile, want_wtag))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
