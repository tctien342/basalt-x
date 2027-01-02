// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace basalt::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kTopK = 10;                // the routed experts per token
constexpr float kRoutePriorBare = 0.5f;  // --route-prior alone: on the log probability

// The loop file's header (layout in serve/engine/loop.py): "BSLTLOOP", then u32 version, passes, core_start, core_end, hc, n_embd,
// rank_entry, rank_mix, n_mix, then mixer_layer[n_mix], omega and reserved[3] (reserved[1] = 1: the gates of every depth).  The rest is
// read and checked by kernels::loop_upload; this is what the load plan needs before it.
struct LoopHeader {
    uint32_t version = 0, passes = 0, core_start = 0, core_end = 0, hc = 0, n_embd = 0;
    bool all_depths = false;
    uintmax_t size = 0;
};

bool read_loop_header(const std::string& path, LoopHeader& h, std::string& why) {
    std::error_code ec;
    h.size = std::filesystem::file_size(path, ec);
    std::ifstream f(path, std::ios::binary);
    char raw[8 + 9 * 4];
    if (ec || !f.read(raw, sizeof raw) || std::memcmp(raw, "BSLTLOOP", 8) != 0) {
        why = "cannot read " + path + " as a loop file (.bsltloop)";
        return false;
    }
    uint32_t w[9];
    std::memcpy(w, raw + 8, sizeof w);
    h.version = w[0], h.passes = w[1], h.core_start = w[2], h.core_end = w[3], h.hc = w[4], h.n_embd = w[5];
    if (h.version != 1 && h.version != 2) {
        why = path + ": loop file version " + std::to_string(h.version) + " (this build runs 1 and 2)";
        return false;
    }
    if (h.core_start >= h.core_end) {
        why = path + ": an empty core";
        return false;
    }
    if (uint32_t every = 0; h.version == 2 && f.seekg((std::streamoff) (sizeof raw + ((size_t) w[8] + 2) * 4)) && f.read((char*) &every, 4))
        h.all_depths = every == 1;
    return true;
}

constexpr int64_t kLoopReplayMib = 64;   // what a looped start holds besides the files: replay rows, anchor/state rows, scratch, 2-3 more graphs per row count
constexpr int64_t kLoopPassMib = 40;     // and for each pass past the second: its replay rows and graphs

}  // namespace

bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, Options& o, int& code) {
    using model::Flag;
    basalt::core::Diag& diag = basalt::core::diagnostics();
    const std::string text = value.text != nullptr ? value.text : "";
    switch (row.id) {
    case Flag::dump_residual: o.dump_residual = text; break;
    case Flag::dump_mixed: o.dump_mixed = text; break;
    case Flag::dump_routing: o.dump_routing = text; break;
    case Flag::ple_row_cache: o.ple_row_cache = value.number; break;
    case Flag::ple_inflight: o.ple_inflight = (int) value.number; break;
    case Flag::ple_delay_us: o.ple_delay_us = value.real; break;
    case Flag::kv_pool_cells:
        o.kv_pool_cells = value.number;
        if (o.kv_pool_cells < 1 || o.kv_pool_cells > core::SharedKvPages::pool_cells) {
            basalt::log::error("basalt", "--kv-pool-cells expects 1..%u cells", core::SharedKvPages::pool_cells);
            { code = 2; return true; }
        }
        break;
    case Flag::target_k_thinking_num:
    case Flag::target_k_last_layer_num: {
        const bool experts = row.id == Flag::target_k_thinking_num;
        const int v = (int) value.number;
        if (experts ? (v != 0 && (v < 9 || v > 23)) : (v < 1 || v > 64)) {
            basalt::log::error("basalt", experts ? "--target-k-thinking-num expects 0 (off) or 9..23"
                                                 : "--target-k-last-layer-num expects 1..64");
            { code = 2; return true; }
        }
        (experts ? o.target_k_thinking_num : o.target_k_last_layer_num) = v;
        break;
    }
    case Flag::no_capture: o.no_capture = true; break;
    case Flag::no_pool: o.no_pool = true; break;
    case Flag::diag_main_card_bits: diag.main_card_bits = true; break;
    case Flag::diag_fixed_experts: o.diag_fixed_experts = true; break;
    case Flag::stage_timing: o.stage_timing = true; break;
    case Flag::graph_only: o.graph_only = true; o.generates = false; break;
    case Flag::gpu_only_full: o.gpu_only_full = true; break;
    case Flag::prefill: {
        const std::string v = args.next(row.name);
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        model::FlagValue n;   // auto:N or N: an integer
        if (v != "auto" && !model::read_number(row.name, v.c_str() + (o.prefill_auto ? 5 : 0), model::FlagKind::I64, n, code)) return true;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? n.number : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : n.number;
        break;
    }
    case Flag::vram_elastic: o.vram_elastic = true; break;
    case Flag::vram_segment_mib: o.vram_segment_mib = value.number; break;
    case Flag::prefill_until: o.prefill_until = value.number; break;
    case Flag::dump_final_r: o.dump_final_r = text; break;
    case Flag::spec_corrupt: o.spec_corrupt = (int) value.number; break;
    case Flag::mtp_window: o.mtp_window = value.number; break;
    case Flag::adapt_every: o.adapt_every = (int) value.number; o.adapt_every_given = true; break;
    case Flag::adapt_decay: o.adapt_decay = (float) value.real; o.adapt_decay_set = true; break;
    case Flag::prefill_cpu_share: o.prefill_cpu_share = value.real; break;
    case Flag::prefill_link_cost:
        if (!(value.real >= 0.0 && value.real <= 1000.0)) { basalt::log::error("basalt", "--prefill-link-cost: F must be in [0, 1000]"); code = 2; return true; }
        o.prefill_link_cost = value.real;
        break;
    case Flag::relaxed_drafting:   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { basalt::log::error("basalt", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
        break;
    case Flag::short_read: o.short_read = value.number; break;
    case Flag::decision_batch: o.decision_batch = std::clamp<long long>(value.number, 0LL, 16LL); break;
    case Flag::decision_cap: o.decision_cap = std::clamp<long long>(value.number, 64LL, 2048LL); break;
    case Flag::embed_batch: o.embed_batch = std::clamp<long long>(value.number, 0LL, 16LL); break;
    case Flag::embed_cap: o.embed_cap = std::clamp<long long>(value.number, 16LL, 1024LL); break;
    case Flag::drafter: o.drafter = text; break;
    case Flag::dmtp_weights: o.dmtp_weights = text; break;
    case Flag::draft_vocab: o.draft_vocab = text; break;
    case Flag::drafter_pack: o.drafter_pack = text; break;
    case Flag::ple_pack: o.ple_pack = text; break;
    case Flag::diag_tensor_link: o.tensor_link = text; break;
    case Flag::mtp_max_t: o.mtp_max_t = (int) value.number; break;
    case Flag::control_vector: o.cvec_files.push_back({text, 1.0f}); break;
    case Flag::control_vector_scaled: {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next(row.name));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                basalt::log::error("basalt", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
        break;
    }
    case Flag::control_vector_layer_range: {
        model::FlagValue first, last;
        if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, first, code)) return true;
        if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, last, code)) return true;
        o.cvec_first = (int) first.number;
        o.cvec_last = (int) last.number;
        break;
    }
    case Flag::cvec_mode: o.cvec_mode = text == "project" ? 0 : 1; break;   // add
    case Flag::cvec_dir: {
        const std::string d = args.next(row.name);
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) {
            model::FlagValue layer;
            if (!model::read_number(row.name, d.c_str() + 7, model::FlagKind::Int, layer, code)) return true;
            o.cvec_single = (int) layer.number;
        }
        else { basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
        break;
    }
    case Flag::adapt_swaps: o.adapt_swaps = (int) value.number; o.adapt_swaps_given = true; break;
    case Flag::peer_exclusive: o.peer_exclusive = true; o.peer_exclusive_given = true; break;
    case Flag::no_prompt_split: o.no_prompt_split = true; break;
    case Flag::peer_adapt_swaps: o.peer_adapt_swaps = (int) value.number; break;
    case Flag::resident_keep: o.resident_keep = text; break;
    case Flag::light_expert_cpu:
        if (!(value.real >= 0.0 && value.real <= 1.0)) { basalt::log::error("basalt", "--light-expert-cpu: F must be in [0, 1]"); code = 2; return true; }
        o.light_expert_cpu = value.real;
        break;
    case Flag::q2_experts: o.q2_experts = text; break;
    case Flag::q2_cache_gib:
        if (!(value.real >= 0.0)) { basalt::log::error("basalt", "--q2-cache-gib: G must be 0 or more (0: no copies)"); code = 2; return true; }
        o.q2_cache_gib = value.real;
        break;
    case Flag::q2_score:
        if (!(value.real >= 0.0 && value.real <= 1.0)) { basalt::log::error("basalt", "--q2-score: F must be in [0, 1]"); code = 2; return true; }
        o.q2_score = value.real;
        break;
    case Flag::cpu_node_share:
        if (!(value.real >= 0.0 && value.real < 1.0)) { basalt::log::error("basalt", "--cpu-node-share: F must be in [0, 1)"); code = 2; return true; }
        o.cpu_node_share = value.real;
        break;
    case Flag::gpu_stages: o.gpu_stages = true; break;
    case Flag::kv_disk: o.kv_disk = text; break;
    case Flag::shared_expert_arena: o.shared_expert_arena = text; break;
    case Flag::resident_cpu_experts: o.resident_cpu_experts = o.resident_cpu_explicit = true; break;
    case Flag::resident_experts:
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
        break;
    case Flag::stats: o.stats = true; break;
    case Flag::profile: diag.profile = true; break;
    case Flag::wait_stats: diag.wait_stats = true; break;
    case Flag::force_zero_doorbell: diag.zero_doorbell = true; break;
    case Flag::ucen_artifact: o.ucen_artifact = text; break;
    case Flag::lora: {   // NAME=FILE
        const std::string v = text;
        const size_t eq = v.find('=');
        bool ok = eq != std::string::npos && eq > 0 && eq + 1 < v.size();
        for (size_t i = 0; ok && i < eq; ++i)
            ok = std::isalnum((unsigned char) v[i]) || v[i] == '-' || v[i] == '_' || v[i] == '.';
        if (!ok) { basalt::log::error("basalt generate", "--lora needs NAME=FILE (NAME of letters, digits, '-', '_', '.')"); { code = 2; return true; } }
        o.lora_files.emplace_back(v.substr(0, eq), v.substr(eq + 1));
        break;
    }
    case Flag::lora_lazy: o.lora_lazy = true; break;
    case Flag::lora_pin: o.lora_pin.push_back(text); break;
    case Flag::lora_idle_s: o.lora_idle_s = (int) value.number; break;
    case Flag::lora_arena_mib: o.lora_arena_mib = text; break;
    case Flag::lora_r_cap: o.lora_r_cap = (int) value.number; break;
    case Flag::xlora_cache_mib: o.xlora_cache_mib = (int) value.number; break;
    case Flag::loop: o.loop_file = text; break;
    case Flag::loop_depth: o.loop_depth = (int) value.number; break;
    case Flag::loop_seats: o.loop_seats = (int) value.number; break;
    case Flag::loop_lora: {   // pass<p>=FILE or coda=FILE
        const std::string v = text;
        const size_t eq = v.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= v.size()) { basalt::log::error("basalt generate", "--loop-lora needs pass<p>=FILE or coda=FILE"); { code = 2; return true; } }
        o.loop_lora_files.emplace_back(v.substr(0, eq), v.substr(eq + 1));
        break;
    }
    case Flag::decode_timing: diag.decode_timing = true; break;
    case Flag::exp: {
        const std::string list = args.next(row.name);   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { basalt::log::error("basalt generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            if (kv.substr(0, eq) == "dmtp_case") diag.exp_case = kv.substr(eq + 1);   // a path, not a number
            else diag.exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
        break;
    }
    default: return false;
    }
    return true;
}

const model::KvFormats& kv_formats() {
    static const model::KvFormats formats = {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v4"}, {"k8v5", true}};
    return formats;
}

std::optional<int> finish_flags(Options& o) {
    if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt generate")) return code;
    if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
    if (o.diag_gpu_check) {
        basalt::log::error("basalt generate", "--diag-gpu-check does not run in Qwen3.8-Flash-Next's serving engine; tools/gpu_identity.py compares its greedy tokens");
        return 2;
    }
    if (o.loop_depth != 1 && o.loop_depth != 2 && o.loop_depth != 3) {
        basalt::log::error("basalt", "--loop-depth expects 1 (off), 2 or 3");
        return 2;
    }
    if (o.loop_depth > 1 && (o.loop_file.empty() || !o.serve)) {
        basalt::log::error("basalt", "--loop-depth %d needs --loop FILE and --serve (the loop runs in the batch slots)", o.loop_depth);
        return 2;
    }
    if (o.loop_depth == 1) o.loop_file.clear();   // off: a file given alone is not read
    if (o.loop_seats < 0 || o.loop_seats > 4) {
        basalt::log::error("basalt", "--loop-seats expects 0 (by the loop file) or 1 .. 4");
        return 2;
    }
    if (o.loop_depth > 1) {
        LoopHeader h;
        std::string why;
        if (!read_loop_header(o.loop_file, h, why)) {
            basalt::log::error("basalt", "--loop: %s", why.c_str());
            return 2;
        }
        if ((int) h.passes != o.loop_depth) {
            basalt::log::error("basalt", "--loop: the loop file runs %u passes, not --loop-depth %d", h.passes, o.loop_depth);
            return 2;
        }
        o.loop_version = (int) h.version;
        o.loop_core_lb = h.core_start;
        o.loop_core_hi = h.core_end;
        o.loop_all_depths = h.all_depths;
        // (--exp loop_p1: nothing of the loop loads at the start, the first looped request takes it from the LoRA arena: the cache keeps it)
        o.loop_late_bytes = basalt::core::exp_flag("loop_p1", 0) != 0 ? 0 : (int64_t) h.size + ((kLoopReplayMib + kLoopPassMib * (o.loop_depth - 2)) << 20);
        if (h.version != 2 && !o.loop_lora_files.empty()) {
            basalt::log::error("basalt", "--loop-lora: a version 1 loop file has no hidden adapters");
            return 2;
        }
        if (h.version == 2) {
            // the hidden adapters (pass 1 .. depth-1, the lesser depths' passes, then the coda: Options::loop_lora_bit), after every user
            // adapter so their bits come last: a request names only the user's
            std::error_code ec;
            o.loop_lora_first = (int) o.lora_files.size();
            std::vector<std::string> names;
            for (int p = 1; p < o.loop_depth; ++p) names.push_back(loop_lora_name(p));
            for (int d = 2; o.loop_all_depths && d < o.loop_depth; ++d)
                for (int p = 1; p < d; ++p) names.push_back(loop_lora_name(p, d));
            names.push_back(loop_lora_name(0));
            o.loop_lora_count = (int) names.size();
            for (const std::string& name : names) {
                const std::string want = name.substr(5);   // (without "loop-")
                const auto at = std::find_if(o.loop_lora_files.begin(), o.loop_lora_files.end(), [&](const auto& l) { return l.first == want; });
                if (at == o.loop_lora_files.end()) {
                    basalt::log::error("basalt", "--loop-lora %s=FILE is missing (a version 2 loop file at depth %d needs pass1..pass%d%s and coda)", want.c_str(),
                                       o.loop_depth, o.loop_depth - 1, o.loop_all_depths ? ", d<k>-pass<p> for each lesser depth k" : "");
                    return 2;
                }
                const uintmax_t sz = std::filesystem::file_size(at->second, ec);
                if (ec) {
                    basalt::log::error("basalt", "--loop-lora %s: cannot read %s", want.c_str(), at->second.c_str());
                    return 2;
                }
                if (std::any_of(o.lora_files.begin(), o.lora_files.begin() + o.loop_lora_first, [&](const auto& l) { return l.first == name; })) {
                    basalt::log::error("basalt", "--lora: the name %s is the loop's", name.c_str());
                    return 2;
                }
                o.lora_files.emplace_back(name, at->second);
                o.loop_late_bytes += (int64_t) sz;
            }
            if (o.loop_lora_files.size() != names.size()) {
                basalt::log::error("basalt", "--loop-lora: %zu given, this depth %d loop file takes %zu", o.loop_lora_files.size(), o.loop_depth, names.size());
                return 2;
            }
        }
    } else if (!o.loop_lora_files.empty()) {
        basalt::log::error("basalt", "--loop-lora needs --loop FILE and --loop-depth");
        return 2;
    }
    if (o.diag_batch_check) o.serve = true;   // the batch slots exist in the serving engine, which runs the check
    // every request is served in a slot; a K/V whose attention has no batch kernels (rotated 4-bit and K8Vx formats) runs
    // each slot's window on the verifier's solo path, the slots taking turns
    if (o.serve) o.batch = std::max(o.batch, 1);
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    char effect[128];
    if (o.relaxed_drafting > 0.0f) {
        std::snprintf(effect, sizeof effect, "--relaxed-drafting %g accepts draft tokens the model would not pick", (double) o.relaxed_drafting);
        o.lossy.push_back({"--relaxed-drafting", effect});
    }
    return model::finish_route_flags(o, kTopK, kRoutePriorBare, "basalt");
}

}  // namespace basalt::models::qwen4exp
