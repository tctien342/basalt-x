// src/models/qwen4exp/serve/settings.cpp - the settings of Flash-Next's engine that `SET` changes between two windows.
// Only what is read at each use: nothing a captured graph, an allocation or the load's plan holds.  A new one is one row.
#include "session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace basalt::models::qwen4exp::serve {

void Session::live_settings(std::vector<basalt::model::LiveSetting>& out) {
    Engine& e = e_;
    if (e.drive.d.pool != nullptr)
        out.push_back({.key = "cpu-rest", .group = "guard", .label = "Rest of the CPU experts",
                       .help = "Each layer's work on the CPU waits this much of the time the work before it took, and less is read ahead. The answers do not change.",
                       .unit = "%", .min = 0, .max = 200,
                       .get = [&e] { return (double) e.drive.d.pool->rest(); },
                       .set = [&e](double v) { e.drive.d.pool->set_rest((int) v); return std::string(); }});
    if (e.drive.d.q2 != nullptr)
        out.push_back({.key = "ssd-rest", .group = "guard", .label = "Rest of the SSD",
                       .help = "The reads that refresh the 2-bit copies wait this much of the time they took. The model's own reads do not wait.",
                       .unit = "%", .min = 0, .max = 1000,
                       .get = [&e] { return (double) e.drive.d.q2->rest_percent(); },
                       .set = [&e](double v) { e.drive.d.q2->set_rest((int) v); return std::string(); }});
    // the adaptive expert tier, when the start turned it on (its usage counts and RAM places are sized then)
    if (!e.drive.d.usage.empty() && e.o.adapt_every > 0 && e.o.adapt_swaps > 0) {
        if (!light_layer_weights(basalt::kernels::cpu::expert_layout(), 0.5).empty())
            out.push_back({.key = "light-expert-cpu", .group = "cpu", .label = "Cheap experts on the CPU",
                           .help = "What the use of experts that are cheap for the CPU counts when places on the GPUs are given out. "
                                   "Lower leaves more of them to the CPU, 1 judges by use alone, 0 is off; it takes effect over the next expert swaps.",
                           .min = 0, .max = 1, .step = 0.05, .real = true,
                           .get = [&e] { return e.o.light_expert_cpu; },
                           .set = [&e](double v) {
                               e.o.light_expert_cpu = v;
                               e.layer_demand_ = light_layer_weights(basalt::kernels::cpu::expert_layout(), v);
                               e.ahead_ready_ = false;
                               return std::string();
                           }});
        out.push_back({.key = "adapt-every", .group = "cpu", .label = "Windows between expert swaps",
                       .help = "Every this many decode windows the most routed experts move to the GPUs. "
                               "Fewer follows the conversation sooner and copies more over PCIe.",
                       .unit = "windows", .min = 1, .max = 64,
                       .get = [&e] { return (double) e.o.adapt_every; },
                       .set = [&e](double v) { e.o.adapt_every = (int) v; e.ahead_ready_ = false; return std::string(); }});
        out.push_back({.key = "adapt-decay", .group = "cpu", .label = "Routing memory",
                       .help = "Share of the usage counts kept after each swap round. "
                               "More gives a steadier expert set, less follows a topic change sooner.",
                       .min = 0.1, .max = 0.99, .step = 0.01, .real = true,
                       .get = [&e] { return (double) (e.adapt_fast ? e.fast_decay : e.o.adapt_decay); },
                       .set = [&e](double v) {
                           e.o.adapt_decay = e.fast_decay = (float) v;
                           e.o.adapt_decay_set = true;
                           return std::string();
                       }});
        // the free RAM places for a round's evictions were made for kSatBoost x the start's count
        const int most = e.o.adapt_swaps * kSatBoost;
        out.push_back({.key = "adapt-swaps", .group = "cpu", .label = "Experts swapped a round",
                       .help = "The most experts one round moves to the first card. "
                               "More follows the routing faster and takes more PCIe and RAM bandwidth.",
                       .unit = "experts", .min = 1, .max = (double) most,
                       .get = [&e] { return (double) e.o.adapt_swaps; },
                       .set = [&e](double v) { e.o.adapt_swaps = (int) v; e.ahead_ready_ = false; return std::string(); }});
        if (e.peer.valid())
            out.push_back({.key = "peer-adapt-swaps", .group = "cpu", .label = "Experts swapped a round, second card",
                           .help = "The same for the second card. -1 follows the first card's count, 0 keeps its experts.",
                           .unit = "experts", .min = -1, .max = (double) most,
                           .get = [&e] { return (double) e.o.peer_adapt_swaps; },
                           .set = [&e](double v) { e.o.peer_adapt_swaps = (int) v; return std::string(); }});
    }
    if (!e.drive.d.usage.empty() && e.ver.has_modes()) {   // (the predictor's file comes after the start)
        out.push_back({.key = "expert-preload", .group = "cpu", .label = "Fetch an automatic list ahead",
                       .help = "When a reply runs with an automatic list of experts, those it will likely use move to the GPUs as it begins, and those outside "
                               "the list give their places first. The number is how many tokens of expected use count. 0 waits until an expert is used. "
                               "Only while one reply runs.",
                       .unit = "tokens", .min = 0, .max = 1024,
                       .get = [&e] { return (double) e.preload_list_; },
                       .set = [&e](double v) { e.preload_list_ = (int) v; return std::string(); }});
        out.push_back({.key = "expert-preload-all", .group = "cpu", .label = "Fetch experts ahead without a list",
                       .help = "The same for replies that run with all experts. None is left out, so the answers do not change for it.",
                       .unit = "tokens", .min = 0, .max = 1024,
                       .get = [&e] { return (double) e.preload_all_; },
                       .set = [&e](double v) { e.preload_all_ = (int) v; return std::string(); }});
    }
    if (e.src.kept() != nullptr && e.src.kept()->holds)
        out.push_back({.key = "fast-start", .group = "cpu", .label = "Fast restart",
                       .help = "The experts stay in RAM when the engine stops, so the next start checks them there and does not read them from the SSD. "
                               "Their RAM stays taken while the engine is stopped. Off: it is given back at the stop, and the next start reads the model file.",
                       .get = [&e] { return e.src.kept()->stays ? 1.0 : 0.0; },
                       .set = [&e](double v) { e.src.kept()->stays = v != 0; return std::string(); },
                       .choices = {0, 1}});
    if (e.q2_.started() && basalt::core::Q2Experts::kResizes)
        out.push_back({.key = "q2-cache-gib", .group = "cpu", .label = "RAM for 2-bit copies",
                       .help = "Experts that no GPU holds are computed by the CPU. This much RAM keeps small 2-bit copies of the ones missed most, "
                               "for replies and short prompts that may use them: more copies serve more misses. Less gives the RAM back at once and keeps "
                               "the most wanted copies, more fills up while replies run. 0 keeps none.",
                       .unit = "GiB", .min = 0, .max = std::ceil(e.q2_.most_gib()),
                       .get = [&e] { return e.q2_.gib(); },
                       .set = [&e](double v) { return e.q2_.resize(v); },
                       .note = [&e] {
                           const auto s = e.q2_.stats();
                           char t[96];
                           std::snprintf(t, sizeof t, "%.1f GiB of copies held, %.1f GiB would hold every expert",
                                         (double) (s.held * e.q2_.copy_bytes()) / 1073741824.0, e.q2_.most_gib());
                           return std::string(t);
                       }});
    if (e.q2_.on())
        out.push_back({.key = "q2-score", .group = "cpu", .label = "When a 2-bit copy may serve a miss",
                       .help = "For replies that allow it: how much a token's better-ranked experts weigh together before the next ones, when no GPU holds them, "
                               "may come from their 2-bit copy in RAM. Higher is closer to the full model and slower.",
                       .min = 0, .max = 1, .step = 0.05, .real = true,
                       .get = [&e] { return e.q2_.score; },
                       .set = [&e](double v) { e.q2_.score = v; return std::string(); }});
    if (e.q2_.on())
        out.push_back({.key = "q2-draft-cost", .group = "draft", .label = "Draft length with 2-bit copies",
                       .help = "How many drafts a window takes for a reply that uses 2-bit copies and runs alone: 1 by what a drafted token was measured to cost with them, "
                               "0 by the usual rule, made for misses at full weight.",
                       .get = [&e] { return (double) e.o.q2_draft_cost; },
                       .set = [&e](double v) { e.o.q2_draft_cost = (int) v; return std::string(); },
                       .choices = {0, 1}});
    // the MTP's window: its draft graphs and the verifier were captured for the start's length, so shorter only
    if (e.mtp_on && !e.df_on && !e.dm_on && e.S_mtp > 2)
        out.push_back({.key = "mtp-max-t", .group = "draft", .label = "Draft window",
                       .help = "The most tokens one decode window of the drafter takes (its drafts + 1). "
                               "Longer is faster when the drafts are right and wastes work when they are not.",
                       .unit = "tokens", .min = 2, .max = (double) e.S_mtp,
                       .get = [&e] { return (double) e.S_mtp; },
                       .set = [&e](double v) {
                           e.S_mtp = (int) v;
                           e.mtp.set_draft_limit((int) v - 1);
                           return std::string();
                       }});
    if (e.o.target_k_thinking_num > 0)
        out.push_back({.key = "target-k-thinking-num", .group = "thinking", .label = "Max thinking experts",
                       .help = "Routed experts per thinking token in the last layers. The start's count gives the best thinking; "
                               "0 uses the model's own count, which is faster.",
                       .unit = "experts",
                       .get = [&e] { return e.think_wide_off ? 0.0 : (double) e.o.target_k_thinking_num; },
                       .set = [&e](double v) { e.think_wide_off = v == 0; return std::string(); },
                       .choices = {0, (double) e.o.target_k_thinking_num}});
    // (a split read and --diag-fixed-experts give the CPU no prompt experts)
    if (!e.multi_gpu && !e.o.no_pool && !e.o.diag_fixed_experts)
        out.push_back({.key = "prefill-cpu-share", .group = "prompt", .label = "CPU share of prompt experts",
                       .help = "Share of the streamed experts the CPU computes while a prompt is read. "
                               "The best value depends on the CPU and the PCIe link; 0 leaves them all to the GPU.",
                       .min = 0, .max = 1, .step = 0.05, .real = true,
                       .get = [&e] { return e.o.prefill_cpu_share; },
                       .set = [&e](double v) { e.o.prefill_cpu_share = v; return std::string(); }});
    if (!e.multi_gpu && !e.o.no_pool && !e.o.diag_fixed_experts)
        out.push_back({.key = "prefill-link-cost", .group = "prompt", .label = "Cost of streaming a prompt expert",
                       .help = "How long the PCIe link takes for one expert, against the CPU's time for one row of it. The CPU and the "
                               "cards' links then share a short prompt's missing experts evenly. 0 uses the fixed CPU share.",
                       .min = 0, .max = 1000, .step = 5, .real = true,
                       .get = [&e] { return e.o.prefill_link_cost; },
                       .set = [&e](double v) { e.o.prefill_link_cost = v; return std::string(); }});
    if (e.o.batch > 1)
        out.push_back({.key = "prompt-decode-share", .group = "prompt", .label = "Replies' share during a prompt read",
                       .help = "While a long prompt is read, running replies get at most this share of its time. "
                               "More keeps them flowing and makes the read slower.",
                       .unit = "%", .min = 0, .max = 100,
                       .get = [this] { return (double) prefill_decode_share_pct(); },
                       .set = [&e](double v) { e.pd_share = (int) v; return std::string(); }});
    if (e.o.batch > 1 && e.peer.valid() && e.stages.empty())   // (measured up to 4,146 rows with members up to 2,117; two of 3,000 waited longer)
        out.push_back({.key = "prompt-joint-rows", .group = "prompt", .label = "Prompts read together",
                       .help = "Prompts that wait at the same time are read in one pass, up to this many new tokens together and 2,200 each. "
                               "0 reads them one after the other. A prompt for an alias with a LoRA adapter is always read alone.",
                       .unit = "tokens", .min = 0, .max = 4200, .step = 100,
                       .get = [&e] { return (double) e.joint_rows; },
                       .set = [&e](double v) { e.joint_rows = (int) v; return std::string(); },
                       .fact = "joint_rows"});
    if (e.o.batch > 1 && e.peer.valid() && !e.o.no_pool && basalt::core::exp_flag("ovl_beside", 0) > 0)
        out.push_back({.key = "prompt-turn-ms", .group = "prompt", .label = "Turns of a short prompt with replies",
                       .help = "A prompt of up to 2,000 new tokens takes the CPU and both cards' links for this long, then running replies "
                               "write one step. Longer reads it sooner and slows them more meanwhile. 0 reads it beside them, without the CPU.",
                       .unit = "ms", .min = 0, .max = 200, .step = 10,
                       .get = [&e] { return (double) e.turn_ms; },
                       .set = [&e](double v) { e.turn_ms = (int) v; return std::string(); }});
    if (e.o.batch > 1 && basalt::core::exp_flag("ovl_beside", 0) > 0)
        out.push_back({.key = "prompt-alone-rows", .group = "prompt", .label = "Short prompts read alone",
                       .help = "A prompt with at most this many new tokens is read at full speed while running replies wait. They write for "
                               "a second before the next one. 0 reads every prompt beside them.",
                       .unit = "tokens", .min = 0, .max = 8000, .step = 500,
                       .get = [this] { return (double) prefill_alone_max(); },
                       .set = [&e](double v) { e.alone_max = (int) v; return std::string(); }});
    if (e.lora_pool_on_)
        out.push_back({.key = "lora-idle-s", .group = "lora", .label = "Unload an idle LoRA after",
                       .help = "An adapter no request used for this long leaves VRAM and loads again at its next request. "
                               "0 keeps every adapter.",
                       .unit = "s", .min = 0, .max = 86400, .step = 60,
                       .get = [&e] { return (double) e.o.lora_idle_s; },
                       .set = [&e](double v) { e.o.lora_idle_s = (int) v; return std::string(); }});
}

}  // namespace basalt::models::qwen4exp::serve
