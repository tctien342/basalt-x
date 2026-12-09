// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <charconv>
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
// rank_entry, rank_mix, n_mix.  The rest is read and checked by kernels::loop_upload; this is what the load plan needs before it.
struct LoopHeader {
    uint32_t version = 0, passes = 0, core_start = 0, core_end = 0, hc = 0, n_embd = 0;
    uintmax_t size = 0;
};

bool read_loop_header(const std::string& path, LoopHeader& h, std::string& why) {
    std::error_code ec;
    h.size = std::filesystem::file_size(path, ec);
    std::ifstream f(path, std::ios::binary);
    char raw[8 + 6 * 4];
    if (ec || !f.read(raw, sizeof raw) || std::memcmp(raw, "BSLTLOOP", 8) != 0) {
        why = "cannot read " + path + " as a loop file (.bsltloop)";
        return false;
    }
    uint32_t w[6];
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
    return true;
}

constexpr int64_t kLoopReplayMib = 64;   // what a looped start holds besides the files: replay rows, anchor/state rows, scratch, 2-3 more graphs per row count

}  // namespace

bool parse_flag(const std::string& a, model::FlagArgs& args, Options& o, int& code) {
    if (model::parse_rope_flag(a, args, o.rope)) {}
    else if (model::parse_route_flag(a, args, o.route, code)) {}
    else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(args.next("--prompt-cache-every")));
    else if (a == "--dump-residual") o.dump_residual = args.next("--dump-residual");
    else if (a == "--dump-mixed") o.dump_mixed = args.next("--dump-mixed");
    else if (a == "--dump-routing") o.dump_routing = args.next("--dump-routing");
    else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
    else if (a == "--ple-row-cache") o.ple_row_cache = std::atoll(args.next("--ple-row-cache"));
    else if (a == "--ple-inflight") o.ple_inflight = std::atoi(args.next("--ple-inflight"));
    else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(args.next("--ple-delay-us"));
    else if (a == "--kv") o.kv = args.next("--kv");
    else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
    else if (a == "--kv-pool-cells") {
        const std::string v = args.next("--kv-pool-cells");
        const auto parsed = std::from_chars(v.data(), v.data() + v.size(), o.kv_pool_cells);
        if (parsed.ec != std::errc{} || parsed.ptr != v.data() + v.size() ||
            o.kv_pool_cells < 1 || o.kv_pool_cells > core::SharedKvPages::pool_cells) {
            basalt::log::error("basalt", "--kv-pool-cells expects 1..%u cells", core::SharedKvPages::pool_cells);
            code = 2;
        }
    }
    else if (a == "--target-k-thinking-num" || a == "--target-k-last-layer-num") {
        const bool experts = a == "--target-k-thinking-num";
        const int v = std::atoi(args.next(a.c_str()));
        if (experts ? (v != 0 && (v < 9 || v > 23)) : (v < 1 || v > 64)) {
            basalt::log::error("basalt", experts ? "--target-k-thinking-num expects 0 (off) or 9..23"
                                                 : "--target-k-last-layer-num expects 1..64");
            code = 2;
        }
        (experts ? o.target_k_thinking_num : o.target_k_last_layer_num) = v;
    }
    else if (a == "--no-capture") o.no_capture = true;
    else if (a == "--no-pool") o.no_pool = true;
    else if (a == "--diag-main-card-bits") basalt::core::diagnostics().main_card_bits = true;
    else if (a == "--diag-fixed-experts") o.diag_fixed_experts = true;
    else if (a == "--stage-timing") o.stage_timing = true;
    else if (a == "--graph-only") { o.graph_only = true; o.generates = false; }
    else if (a == "--gpu-only-full") o.gpu_only_full = true;
    else if (a == "--prefill") {
        const std::string v = args.next("--prefill");
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5) : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
    }
    else if (a == "--vram-elastic") o.vram_elastic = true;
    else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(args.next("--vram-segment-mib"));
    else if (a == "--prefill-until") o.prefill_until = std::atoll(args.next("--prefill-until"));
    else if (a == "--dump-final-r") o.dump_final_r = args.next("--dump-final-r");
    else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
    else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
    else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(args.next("--spec-corrupt"));
    else if (a == "--mtp-window") o.mtp_window = std::atoll(args.next("--mtp-window"));
    else if (a == "--adapt-every") { o.adapt_every = std::atoi(args.next("--adapt-every")); o.adapt_every_given = true; }
    else if (a == "--adapt-decay") { o.adapt_decay = (float) std::atof(args.next("--adapt-decay")); o.adapt_decay_set = true; }
    else if (a == "--prefill-cpu-share") o.prefill_cpu_share = std::atof(args.next("--prefill-cpu-share"));
    else if (a == "--relaxed-drafting") {   // the value is optional: a number in (0, 1] when one follows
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
    }
    else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(args.next("--short-read")));
    else if (a == "--decision-batch") o.decision_batch = std::clamp<long long>(std::atoll(args.next("--decision-batch")), 0LL, 16LL);
    else if (a == "--decision-cap") o.decision_cap = std::clamp<long long>(std::atoll(args.next("--decision-cap")), 64LL, 2048LL);
    else if (a == "--embed-batch") o.embed_batch = std::clamp<long long>(std::atoll(args.next("--embed-batch")), 0LL, 16LL);
    else if (a == "--embed-cap") o.embed_cap = std::clamp<long long>(std::atoll(args.next("--embed-cap")), 16LL, 1024LL);
    else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
    else if (a == "--drafter") {
        o.drafter = args.next("--drafter");
        if (o.drafter != "mtp" && o.drafter != "dflash2") { basalt::log::error("basalt", "--drafter: mtp or dflash2"); { code = 2; return true; } }
    }
    else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(args.next("--mtp-max-t")));
    else if (a == "--control-vector") o.cvec_files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next("--control-vector-scaled"));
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
    }
    else if (a == "--control-vector-layer-range") {
        o.cvec_first = std::atoi(args.next("--control-vector-layer-range"));
        o.cvec_last = std::atoi(args.next("--control-vector-layer-range"));
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.cvec_mode = 0;
        else if (m == "add") o.cvec_mode = 1;
        else { basalt::log::error("basalt", "--cvec-mode: add or project, got '%s'", m.c_str()); { code = 2; return true; } }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
        else { basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
    }
    else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(args.next("--adapt-swaps"));
    else if (a == "--peer-exclusive") { o.peer_exclusive = true; o.peer_exclusive_given = true; }
    else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = std::atoi(args.next("--peer-adapt-swaps"));
    else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
    else if (a == "--expert-profile-save-every")
        o.expert_profile_save_min = std::atof(args.next("--expert-profile-save-every"));
    else if (a == "--gpu-stages") o.gpu_stages = true;
    else if (a == "--mmap-experts") o.mmap_experts = true;
    else if (a == "--shared-expert-arena") o.shared_expert_arena = args.next("--shared-expert-arena");
    else if (a == "--resident-cpu-experts") o.resident_cpu_experts = o.resident_cpu_explicit = true;
    else if (a == "--resident-experts") {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    else if (a == "--stats") o.stats = true;
    else if (a == "--profile") basalt::core::diagnostics().profile = true;
    else if (a == "--wait-stats") basalt::core::diagnostics().wait_stats = true;
    else if (a == "--force-zero-doorbell") basalt::core::diagnostics().zero_doorbell = true;
    else if (a == "--ucen-artifact") o.ucen_artifact = args.next("--ucen-artifact");
    else if (a == "--lora") {
        const std::string v = args.next("--lora");   // NAME=FILE
        const size_t eq = v.find('=');
        bool ok = eq != std::string::npos && eq > 0 && eq + 1 < v.size();
        for (size_t i = 0; ok && i < eq; ++i)
            ok = std::isalnum((unsigned char) v[i]) || v[i] == '-' || v[i] == '_' || v[i] == '.';
        if (!ok) { basalt::log::error("basalt generate", "--lora needs NAME=FILE (NAME of letters, digits, '-', '_', '.')"); { code = 2; return true; } }
        o.lora_files.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    }
    else if (a == "--loop") o.loop_file = args.next("--loop");
    else if (a == "--loop-depth") o.loop_depth = std::atoi(args.next("--loop-depth"));
    else if (a == "--loop-seats") o.loop_seats = std::atoi(args.next("--loop-seats"));
    else if (a == "--loop-lora") {
        const std::string v = args.next("--loop-lora");   // pass<p>=FILE or coda=FILE
        const size_t eq = v.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= v.size()) { basalt::log::error("basalt generate", "--loop-lora needs pass<p>=FILE or coda=FILE"); { code = 2; return true; } }
        o.loop_lora_files.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    }
    else if (a == "--decode-timing") basalt::core::diagnostics().decode_timing = true;
    else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
    else if (a == "--exp") {
        const std::string list = args.next("--exp");   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { basalt::log::error("basalt generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
    }
    else return false;
    return true;
}

std::optional<int> finish_flags(Options& o) {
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
        o.loop_late_bytes = (int64_t) h.size + (kLoopReplayMib << 20);
        if (h.version != 2 && !o.loop_lora_files.empty()) {
            basalt::log::error("basalt", "--loop-lora: a version 1 loop file has no hidden adapters");
            return 2;
        }
        if (h.version == 2) {
            // the hidden adapters (pass 1 .. depth-1, then the coda), after every user adapter so their bits come last: a request names only the user's
            std::error_code ec;
            o.loop_lora_first = (int) o.lora_files.size();
            for (int p = 1; p <= o.loop_depth; ++p) {
                const int pass = p < o.loop_depth ? p : 0;
                const std::string want = pass > 0 ? "pass" + std::to_string(pass) : std::string("coda");
                const auto at = std::find_if(o.loop_lora_files.begin(), o.loop_lora_files.end(), [&](const auto& l) { return l.first == want; });
                if (at == o.loop_lora_files.end()) {
                    basalt::log::error("basalt", "--loop-lora %s=FILE is missing (a version 2 loop file at depth %d needs pass1..pass%d and coda)", want.c_str(),
                                       o.loop_depth, o.loop_depth - 1);
                    return 2;
                }
                const uintmax_t sz = std::filesystem::file_size(at->second, ec);
                if (ec) {
                    basalt::log::error("basalt", "--loop-lora %s: cannot read %s", want.c_str(), at->second.c_str());
                    return 2;
                }
                if (std::any_of(o.lora_files.begin(), o.lora_files.begin() + o.loop_lora_first, [&](const auto& l) { return l.first == loop_lora_name(pass); })) {
                    basalt::log::error("basalt", "--lora: the name %s is the loop's", loop_lora_name(pass).c_str());
                    return 2;
                }
                o.lora_files.emplace_back(loop_lora_name(pass), at->second);
                o.loop_late_bytes += (int64_t) sz;
            }
            if (o.loop_lora_files.size() != (size_t) o.loop_depth) {
                basalt::log::error("basalt", "--loop-lora: %zu given, a depth %d loop takes %d (pass1..pass%d, coda)", o.loop_lora_files.size(), o.loop_depth,
                                   o.loop_depth, o.loop_depth - 1);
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
