// src/program/serve/lora_command.cpp - the LoRA pool's commands and upkeep on the server's side (the pool itself is the model's:
// qwen4exp serve/lora_pool.cpp, through ModelSession::lora_*).
//
//   LORA                          -> LORA {"adapters":[{...},...]}      one line: every adapter's state
//   LORA LOAD <name> | UNLOAD <name> | ADD <name> <file> [pin] | RETIRE <name>
//                                 -> LORA OK <what happened>            or  ERR LORA: <why>
// Between requests and windows, on the engine thread.
#include "state.hpp"

#include "basalt/log.hpp"

#include <cstdio>

namespace basalt::program::serve {

// the adapters a running slot may still read (an idle slot names its adapters again at its next request: the pool loads them then)
uint32_t Runtime::lora_busy() {
    uint32_t m = 0;
    for (size_t b = 0; b < bs.size(); ++b)
        if (bs[b].active || bs[b].partial) m |= slot_session((int) b).lora_mask();
    return m;
}

void Runtime::lora_command(const std::string& line) {
    basalt::model::ModelSession& ses = slot_session(0);
    std::string reply;
    basalt::model::ModelSession::LoraRetired done;
    const basalt::model::Result r = ses.lora_command(line.size() > 5 ? line.substr(5) : std::string(), lora_busy(), reply, done);
    if (r.ok()) std::printf("LORA %s\n", reply.c_str());
    else std::printf("ERR LORA: %s\n", r.message.c_str());
    std::fflush(stdout);
    lora_purge(done);
}

void Runtime::lora_tick() {
    basalt::model::ModelSession& ses = slot_session(0);
    if (!ses.lora_tick_due()) return;
    // (a looped request under way keeps the lazy loop awake, also while it is held or waits for another's read)
    for (size_t b = 0; b < bs.size(); ++b)
        if (std::string e; (bs[b].active || bs[b].partial) && slot_session((int) b).looped()) (void) slot_session((int) b).loop_wake(e);
    basalt::model::ModelSession::LoraRetired done;
    ses.lora_tick(lora_busy(), done);
    lora_purge(done);
}

// A retired adapter's bit is free for another adapter: whatever was computed with its weights (the K/V of a conversation whose profile carries
// the bit) must not be matched by a later request that names the bit.  Slot caches and parked conversations whose profile has the bit
// drop (the others, every other adapter's and the base model's, stay).  The disk tier keeps its files: it matches a conversation only by the
// digest of the adapter files it was computed with (ConversationStore::set_profile_content), so another adapter in the bit never meets them.
void Runtime::lora_purge(const basalt::model::ModelSession::LoraRetired& done) {
    if (done.kv == 0) return;
    const uint32_t profile = done.kv << 1;
    size_t slots = 0;
    for (BSlot& sl : bs)
        if (sl.cached && (sl.cvec & profile) != 0) {
            sl.cached = false;
            sl.partial = false;
            sl.ids.clear();
            sl.imgs.clear();
            sl.checks.clear();
            sl.partial_prompt.clear();
            sl.partial_imgs.clear();
            ++slots;
        }
    if ((cvec_cached & profile) != 0) {
        live_ok = false;
        checks.clear();
    }
    finish_park_prefault(false);   // no job fills a block of the pool while its entries go
    size_t parked = 0, ram_bytes = 0;
    if (conversations) parked = conversations->drop_profile(profile, ram_bytes);
    basalt::log::info("basalt serve", "lora: retired adapter bits %x changed the K/V: %zu slot caches and %zu parked conversations (%zu MiB) "
                      "dropped", done.kv, slots, parked, ram_bytes >> 20);
    std::printf("CACHE conversations=%zu ram_mib=%zu disk_conversations=0 disk_mib=0\n", parked, ram_bytes >> 20);
    std::fflush(stdout);
    report_conversations();
}

}  // namespace basalt::program::serve
