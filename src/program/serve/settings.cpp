// src/program/serve/settings.cpp - `SET`: the settings that change while the engine runs.  The model names its own
// (ModelSession::live_settings); the program layer's are here.  The lines and their answers: settings.hpp.
#include "session_runtime.hpp"
#include "expert_matrix_line.hpp"
#include "tier_loan_line.hpp"
#include "settings.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace basalt::program::serve {

// between two windows (and while idle), on the engine thread
void Runtime::set_command(const std::string& line) {
    if (settings_.empty()) {   // built once, at the first SET: each value is still the start's, so it is the default
        live_settings(settings_);
        for (basalt::model::LiveSetting& s : settings_) s.def = s.get();
    }
    const std::string out = line == "SET" ? settings_json(settings_) : settings_apply(settings_, line.substr(4));
    if (line != "SET") basalt::log::info("basalt serve", "%s -> %s", line.c_str(), out.c_str());
    for (const basalt::model::LiveSetting& s : settings_)
        if (!s.fact.empty() && line.rfind(std::string("SET ") + s.key + " ", 0) == 0) std::printf("INFO %s=%lld\n", s.fact.c_str(), (long long) s.get());
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

// the Engine page's expert matrix as it is now: between two windows, on the engine thread
void Runtime::experts_command() {
    basalt::core::ExpertMatrix m;
    const std::string out = expert_matrix(m) ? expert_matrix_json(m, ++experts_seq_) : std::string("{\"layers\":0}");
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

// the Engine page's Profile: between two windows, on the engine thread
void Runtime::profile_command(const std::string& line) {
    std::string out;
    const int windows = line == "PROFILE" ? -1 : std::max(0, std::atoi(line.c_str() + 8));
    std::printf("%s\n", window_profile(windows, out) ? out.c_str() : "{\"layers\":0}");
    std::fflush(stdout);
}

// the second card's expert tier lent, taken back or asked for (tier_loan_line.hpp)
void Runtime::peer_command(const std::string& line, bool busy) {
    std::printf("%s\n", peer_answer(*this, line, busy).c_str());
    std::fflush(stdout);
}

// a request that holds the serving thread (a solo run, a long prompt read) takes these lines between its own windows
void Runtime::answer_queued_console_lines() {
    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(in_mu);
        for (auto it = in_lines.begin(); it != in_lines.end();) {
            if (!is_set_line(*it) && *it != "EXPERTS" && !is_profile_line(*it) && !is_peer_line(*it) && *it != "CACHE") { ++it; continue; }
            lines.push_back(std::move(*it));
            it = in_lines.erase(it);
        }
    }
    for (const std::string& line : lines) {
        if (line == "EXPERTS") experts_command();
        else if (line == "CACHE") cache_command(line);
        else if (is_profile_line(line)) profile_command(line);
        else if (is_peer_line(line)) peer_command(line, true);
        else set_command(line);
    }
}

void SessionRuntime::set_sfx_min(int tokens) {
    sfx_min_ = tokens > 0 ? tokens : INT_MAX;   // off: no match is that long, so nothing is proposed
    if (sfx) sfx->set_min_match(sfx_min_);
    for (BSlot& sl : bs)
        if (sl.sfx) sl.sfx->set_min_match(sfx_min_);
}

void SessionRuntime::set_conversation_cache(int64_t mib, int slots) {
    finish_park_prefault(false);   // no job fills a block of the pool while it is emptied
    o.conversation_cache_mib = mib;
    o.conversation_cache_slots = slots;
    conversations->set_limits((size_t) mib << 20, (size_t) slots, bs.size());
    conversations->segment_pool().clear();
    for (auto& s : conversations->take_spilled())
        if (disk.enabled() && !disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec, s.wtag))
            disk.put(std::move(s), disk_queue_cap());
    basalt::platform::release_free_heap();
    report_conversations();
}

void SessionRuntime::live_settings(std::vector<basalt::model::LiveSetting>& out) {
    slot_session(0).live_settings(out);
    if (slot_session(0).has_quality_modes())
        out.push_back({.key = "quality-mode", .group = "cpu", .label = "Quality mode",
                       .help = "The mode of requests that name none and whose alias names none: 0 quality, 2 performance. "
                               "A reply keeps the mode it began with.",
                       .get = [this] { return (double) default_qmode; },
                       .set = [this](double v) { default_qmode = (int) v; return std::string(); },
                       .choices = {0, 2}});
    if (slot_session(0).decision_batch() > 0 && slot_session(0).has_quality_modes())
        out.push_back({.key = "decision-mode", .group = "cpu", .label = "Mode of quick decisions",
                       .help = "The mode of decisions that name none: 2 performance prefers experts on the graphics cards and leaves out light ones elsewhere, so the same "
                               "question may be answered differently at another time; 0 quality uses every expert.",
                       .get = [this] { return (double) default_dmode; },
                       .set = [this](double v) { default_dmode = (int) v; return std::string(); },
                       .choices = {0, 2}});
    if (lookup_on())
        out.push_back({.key = "suffix-draft", .group = "draft", .label = "Copy drafting: shortest match",
                       .help = "Drafts the text that followed an earlier copy of the last tokens; this many must match. "
                               "Lower drafts more often with more misses, 0 turns it off.",
                       .unit = "tokens", .min = 0, .max = 32,
                       .get = [this] { return sfx_min_ == INT_MAX ? 0.0 : (double) sfx_min_; },
                       .set = [this](double v) { set_sfx_min((int) v); return std::string(); }});
    if (conversations && conversations->enabled()) {
        std::ifstream meminfo(basalt::platform::meminfo_path());
        uint64_t ram = meminfo_total({std::istreambuf_iterator<char>(meminfo), std::istreambuf_iterator<char>()});
        if (ram == 0) ram = basalt::platform::total_physical_memory();
        basalt::platform::HostMemory host;
        if (basalt::platform::host_available_memory(host)) ram = std::min(ram, host.cgroup_limit);
        out.push_back({.key = "conversation-cache-mib", .group = "cache", .label = "Conversation cache in RAM",
                       .help = "Host RAM for conversations that left a slot, so their next turn is not read again. "
                               "Less frees RAM at once; the RAM guard still stops it from filling the machine.",
                       .unit = "MiB", .min = 512, .max = ram_cache_most_mib(o.conversation_cache_mib, ram), .step = 512,
                       .get = [this] { return (double) o.conversation_cache_mib; },
                       .set = [this](double v) { set_conversation_cache((int64_t) v, o.conversation_cache_slots); return std::string(); },
                       .note = [this] { return std::to_string(conversations->bytes() >> 20) + " MiB in use"; }});
        out.push_back({.key = "conversation-cache-slots", .group = "cache", .label = "Conversations kept in RAM",
                       .help = "The most conversations the RAM cache holds; the least recently used leave first.",
                       .min = 1, .max = 64,
                       .get = [this] { return (double) o.conversation_cache_slots; },
                       .set = [this](double v) { set_conversation_cache(o.conversation_cache_mib, (int) v); return std::string(); },
                       .note = [this] { return std::to_string(conversations->size()) + " held"; }});
    }
    if (conversations && conversations->enabled()) {
        const auto ages = [this] { if (disk.enabled()) disk.set_ages((int64_t) cache_idle_hours_ * 3600, (int64_t) cache_start_days_ * 86400); };
        out.push_back({.key = "conversation-cache-idle-hours", .group = "cache", .label = "Unused conversations leave the cache after",
                       .help = "A cached conversation nobody went on with for this long is deleted, in RAM and on disk; its next "
                               "message reads it all again. 0: only when the space is needed.",
                       .unit = "h", .min = 0, .max = 2160, .step = 1,
                       .get = [this] { return (double) cache_idle_hours_; },
                       .set = [this, ages](double v) { cache_idle_hours_ = (int) v; ages(); return std::string(); }});
        if (disk.enabled())
            out.push_back({.key = "conversation-cache-prompt-days", .group = "cache", .label = "Unused system prompts leave the cache after",
                           .help = "The system prompts and tools that new chats begin with, read ahead. They stay this long after their "
                                   "last use and are the last to go when the space is needed. 0: only then.",
                           .unit = "days", .min = 0, .max = 365, .step = 1,
                           .get = [this] { return (double) cache_start_days_; },
                           .set = [this, ages](double v) { cache_start_days_ = (int) v; ages(); return std::string(); },
                           .note = [this] { return std::to_string(disk.stats().starts) + " kept"; }});
    }
    if (disk.enabled()) {
        out.push_back({.key = "conversation-cache-disk-mib", .group = "cache", .label = "Conversation cache on disk",
                       .help = "Disk space for stored conversations; they outlive a restart. "
                               "Less deletes the least recently used files at once.",
                       .unit = "MiB", .min = 512, .max = 1 << 22, .step = 512,
                       .get = [this] { return (double) o.conversation_cache_disk_mib; },
                       .set = [this](double v) {
                           if (std::string why = disk.budget_refusal((uint64_t) v << 20); !why.empty()) return why;
                           o.conversation_cache_disk_mib = (int64_t) v;
                           disk.set_budget((uint64_t) v << 20);
                           report_conversations();
                           return std::string();
                       },
                       .note = [this] {
                           return std::to_string(disk.stats().bytes >> 20) + " MiB in use, at most " +
                                  std::to_string(disk.most_budget() >> 20) + " MiB fits";
                       }});
        out.push_back({.key = "conversation-cache-disk-queue-mib", .group = "cache", .label = "RAM for disk writes",
                       .help = "Host RAM that conversations on their way to the disk may hold at one time. "
                               "Less skips writes when several conversations leave together.",
                       .unit = "MiB", .min = 256, .max = 65536, .step = 256,
                       .get = [this] { return (double) o.conversation_cache_disk_queue_mib; },
                       .set = [this](double v) { o.conversation_cache_disk_queue_mib = (int64_t) v; return std::string(); }});
    }
    out.push_back({.key = "card-rest", .group = "guard", .label = "Rest of the graphics cards",
                   .help = "After each decode window or part of a prompt the engine waits this much of the time it took. The answers do not change.",
                   .unit = "%", .min = 0, .max = 200,
                   .get = [this] { return (double) card_rest_; },
                   .set = [this](double v) { card_rest_ = (int) v; return std::string(); }});
    out.push_back({.key = "aside-share", .group = "guard", .label = "Comparisons beside other requests: engine time",
                   .help = "While another request runs, all comparisons together get at most this part of the engine's time; reading their "
                           "prompts counts whole. The answers do not change. 0: no such limit. It takes the place of the limit in tokens.",
                   .unit = "%", .min = 0, .max = 50,
                   .get = [this] { return (double) row_budget.share(); },
                   .set = [this](double v) { row_budget.set_share((int) v); return std::string(); }});
    out.push_back({.key = "aside-tokens", .group = "guard", .label = "Comparisons beside other requests: tokens a second",
                   .help = "While another request runs, all comparisons together write about this many tokens a second; reading their prompts "
                           "is not counted. 0: no such limit. It takes the place of the limit in engine time.",
                   .unit = "tokens/s", .min = 0, .max = 1000,
                   .get = [this] { return (double) row_budget.tokens(); },
                   .set = [this](double v) { row_budget.set_tokens((int) v); return std::string(); }});
    out.push_back({.key = "conversation-idle-seconds", .group = "cache", .label = "Idle conversation expiry",
                   .help = "A conversation idle this long leaves its slot's KV memory and is restored from a cache at its "
                           "next turn. 0: never.",
                   .unit = "s", .min = 0, .max = 604800, .step = 60,
                   .get = [this] { return (double) o.conversation_idle_seconds; },
                   .set = [this](double v) { o.conversation_idle_seconds = (int) v; return std::string(); }});
}

}  // namespace basalt::program::serve
