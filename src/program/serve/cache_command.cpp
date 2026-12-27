// src/program/serve/cache_command.cpp - the engine's caches for the console: what each holds (`CACHE`) and emptying one
// (`CACHE RESET key`), between two windows.  The table is caches.hpp; the model adds its own rows (ModelSession::caches).
#include "caches.hpp"
#include "session_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::program::serve {

void Runtime::cache_command(const std::string& line) {
    if (caches_.rows.empty()) caches(caches_.rows);
    const double now = std::chrono::duration<double>(Clock::now() - caches_from_).count();
    const bool look = line == "CACHE";
    const std::string out = look ? caches_.json(now) : caches_.reset(line.substr(sizeof "CACHE RESET " - 1), slots_taken() || solo_busy, now);
    if (!look) basalt::log::info("basalt serve", "%s", out.c_str());
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
    if (look) return;
    report_conversations();
    stats_tick(true);
}

// The conversations of idle slots: their cells go back to the pool and their checkpoints with them; no tier takes them.
void SessionRuntime::drop_idle_slots() {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    const int active = active_;
    for (const auto& [since, b] : pool_idle(-1, true)) {
        set_active(b >= 0 ? b : 0);
        session().kv_trim(0);
        if (b >= 0) {
            BSlot& sl = bs[(size_t) b];
            sl.cached = false;
            sl.ids.clear();
            sl.imgs.clear();
            sl.checks.clear();
        } else {
            live_ok = false;
            live.clear();
            live_imgs.clear();
            checks.clear();
        }
        if (b == 0 && slot0_solo()) clear_solo_book();
    }
    set_active(active);
}

void SessionRuntime::caches(std::vector<basalt::model::CacheRow>& out) {
    using basalt::model::CacheUse;
    out.push_back({.key = "chats-gpu", .place = "vram",
                   .use = [this] {
                       const auto cells = physical_kv_pool();
                       CacheUse u;
                       u.bytes = sessions_[0]->cells_bytes((int64_t) (cells.total - cells.free));
                       u.room = sessions_[0]->cells_bytes((int64_t) cells.total);
                       u.entries = (int64_t) pool_idle(-1, true).size();
                       u.most = (int64_t) bs.size();
                       return u;
                   },
                   .reset = [this](bool) { drop_idle_slots(); return std::string(); }});
    if (conversations && conversations->enabled())
        out.push_back({.key = "chats-ram", .place = "ram",
                       .use = [this] {
                           CacheUse u;
                           u.bytes = conversations->bytes();
                           u.room = (uint64_t) std::max<int64_t>(0, o.conversation_cache_mib) << 20;
                           u.entries = (int64_t) conversations->size();
                           u.most = o.conversation_cache_slots;
                           const uint64_t now = basalt::core::conversation_monotonic_ns();
                           conversations->each([&](const basalt::core::SavedConversation& c) {
                               if (c.last_hit != 0) u.oldest_s = std::max(u.oldest_s, (double) (now - c.last_hit) / 1e9);
                           });
                           return u;
                       },
                       .reset = [this](bool) {
                           finish_park_prefault(false);   // no job fills a block of the pool while it is emptied
                           (void) conversations->clear();
                           (void) conversations->take_spilled();   // what leaves is not written to the disk tier
                           conversations->segment_pool().clear();
                           basalt::platform::release_free_heap();
                           return std::string();
                       }});
    if (disk.enabled()) {
        using Which = basalt::core::ConversationStore::Which;
        out.push_back({.key = "chats-ssd", .place = "ssd",
                       .use = [this] {
                           const auto s = disk.stats();
                           return CacheUse{.bytes = s.bytes - std::min(s.bytes, s.starts_bytes), .room = s.budget,
                                           .entries = (int64_t) (s.files - s.starts), .oldest_s = (double) s.oldest_s};
                       },
                       .reset = [this](bool) { (void) disk.clear(Which::kConversations); return std::string(); }});
        out.push_back({.key = "prompt-starts", .place = "ssd",
                       .use = [this] {
                           const auto s = disk.stats();
                           return CacheUse{.bytes = s.starts_bytes, .entries = (int64_t) s.starts, .oldest_s = (double) s.oldest_start_s};
                       },
                       .reset = [this](bool) { (void) disk.clear(Which::kStarts); return std::string(); }});
    }
    if (media_cache.budget() > 0)
        out.push_back({.key = "pictures", .place = "ram",
                       .use = [this] {
                           return CacheUse{.bytes = media_cache.bytes(), .room = media_cache.budget(), .entries = (int64_t) media_cache.size(),
                                           .hits = (int64_t) media_cache.hits(), .asked = (int64_t) media_cache.asked()};
                       },
                       .reset = [this](bool) { media_cache.clear(); return std::string(); }});
    slot_session(0).caches(out);
}

}  // namespace basalt::program::serve
