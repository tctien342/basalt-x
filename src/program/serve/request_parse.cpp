// src/program/serve/request_parse.cpp - request parse operations.
#include "err_line.hpp"
#include "request.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "../cli/tokens.hpp"
#include "logprobs.hpp"

#include <algorithm>

namespace basalt::program::serve {

Flow Request::parse() {
    {
        std::lock_guard<std::mutex> lock(runtime_.ram_stop_mu);
        runtime_.ram_stop_reason.clear();
    }
    runtime_.err.clear();
    if (!parse_begin()) { emit_err("%s", runtime_.err.c_str()); return Flow::error; }   // (batch windows swap the draft K/V)
    geni = runtime_.line.rfind("GENI ", 0) == 0;
    if (!geni && runtime_.line.rfind("GEN ", 0) != 0) {
        std::printf("ERR expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text\n");
        return Flow::next;
    }
    endp = nullptr;
    max_new = std::strtoll(runtime_.line.c_str() + (geni ? 5 : 4), &endp, 10);
    // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
    // only).  Absent keys keep today's behavior: greedy, no penalties.
    req_temperature = 0.0f;
    req_think_temperature = -1.0f;
    req_think_close = -1;
    req_think_close_seq[0] = req_think_close_seq[1] = req_think_close_seq[2] = req_think_close_seq[3] = -1;
    req_think_close_seq_n = 0;
    req_top_p = 1.0f;
    req_top_k = 0;    // absent: no top-k limit (the whole vocabulary)
    req_seed = 0;
    req_seed_given = false;   // absent: a seed from the clock
    req_min_p = 0.0f;
    req_penalty_repeat = 1.0f;
    req_penalty_freq = 0.0f;
    req_penalty_present = 0.0f;
    req_penalty_last_n = 0;
    // the horde/koboldcpp filters (tfs/typical/top_a/xtc) and the temperature stage (dynatemp + smoothing):
    // every one off by default; dynatemp is off while dyna_low == dyna_high
    req_tfs = 0.0f;
    req_typical = 0.0f;
    req_top_a = 0.0f;
    req_xtc_prob = 0.0f;
    req_xtc_thresh = 0.1f;
    req_dyna_low = 0.0f;
    req_dyna_high = 0.0f;
    req_dyna_exp = 1.0f;
    req_smooth_factor = 0.0f;
    req_smooth_curve = 1.0f;
    req_bias_present = false;
    req_reply = -1;         // reply=N: the ids past the first N are the reply this request continues, the server's close tokens included
    req_gprompt = -1;       // gprompt=N: the first N ids are the prompt, the rest tokens the request has already generated
    req_ucen = false;
    req_lora = 0;
    req_lora_w = basalt::model::LoraWeights{};
    req_lweights_text.clear();
    req_packs.clear();
    req_packs_text.clear();
    req_experts = 0;
    req_expkeep = {};
    req_expreads = true;
    req_adaptk = 0;
    req_q2miss = 0;
    req_q2alone = false;
    req_given.clear();
    req_pmode = false;
    req_loop = 0;
    req_runs = 0;
    req_run_scale = 0;
    req_rope = 0;
    req_cvec = 1;   // cvec=0|1: a loaded control vector for this request (on when absent)
    req_relax = default_relax();   // relax=P: this request's --relaxed-drafting (0 = exact)
    // ppl=K [ppl_t=T]: quality gate (basalt/program/ppl_gate.hpp) - chunk K of --ppl-base, the rest of
    // the chunk teacher-forced through verify windows of T tokens, every token committed; ppl_score=0 forces
    // the same tokens through the same windows without scoring or writing rows (a timing mode); ppl_force=1
    // drafts and sizes the windows as decoding does and judges the drafts against the chunk's tokens, so every
    // drafting rule writes the same text (a timing mode for drafting, rows not scored)
    req_ppl = -1;
    req_ppl_t = 3;
    req_ppl_score = 1;
    req_ppl_force = 0;
    // score=N [score_top=K]: the ids are a token stream scored from position N on (basalt/program/ppl_gate.hpp)
    req_score = -1;
    req_score_top = 20;
    req_logprobs = -1;   // logprobs=K (0..20): each sent pick's log probability and the row's K likeliest tokens
    req_lpids.clear();   // lpids=id,id,...: the log probabilities of these tokens instead (logprobs=0's P lines)
    req_wread = 1;       // wread=0|1: 0 reads the whole prompt through the prompt path (see SessionRequest::read_to)
    req_turn = 1;        // turn=0|1: 0 takes no turn checkpoint and no tail stops (the stops are root, mark, n-1)
    req_keep = 1;        // keep=0|1: 0 leaves the conversation in its slot only, no tier takes it
    req_aside = 0;       // aside=0|1: 1 is held to the limit of row_budget.hpp
    req_ride = false;
    req_mark = -1;       // mark=N: a checkpoint at prompt token N that the slot keeps
    req_pin = 0;         // pin=<hex>: keep the conversation on disk under this name (ConversationStore::pin)
    std::string lpids_text;
    bool lpids_given = false;
    req_clip = 0;   // clip=1: the cap follows the room left after tokenizing or respelling the prompt
    req_loop_mode = req_loop_phase = 0;
    req_loop_close = req_loop_tool = -1;
    req_think_wide = -1;
    req_think_hold = ThinkHold{};
    quality = QualityRows{};
    quality.mode = -1;   // (absent: the engine's own setting)
    std::string adapter_name;   // adapter=NAME: the adapter this request runs with
    auto req_script_filter = runtime_.o.script_filter;
    if (endp != nullptr) {   // GENI takes the same keys (image requests were always greedy); its
                             // embedding file path is the first token without an =
        for (;;) {
            while (*endp == ' ') ++endp;
            const char* start = endp;
            while (*endp != '\0' && *endp != ' ') ++endp;
            if (endp == start) break;
            const std::string tok(start, (size_t) (endp - start));
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
            const std::string key = tok.substr(0, eq);
            const float fv = std::strtof(tok.c_str() + eq + 1, nullptr);
            if (key == "logit_bias") { req_bias_text = tok.substr(eq + 1); req_bias_present = true; }
            else if (key == "grammar") req_grammar_text = tok.substr(eq + 1);
            else if (key == "script_filter") {
                const std::string val = tok.substr(eq + 1);
                if (val == "off") req_script_filter = basalt::program::CommonOptions::ScriptFilter::off;
                else if (val == "auto") req_script_filter = basalt::program::CommonOptions::ScriptFilter::auto_mode;
                else if (val == "ban-cjk") req_script_filter = basalt::program::CommonOptions::ScriptFilter::ban_cjk;
                else if (val == "ban-latin") req_script_filter = basalt::program::CommonOptions::ScriptFilter::ban_latin;
                else { std::printf("ERR script_filter: expected off, auto, ban-cjk or ban-latin\n"); return Flow::next; }
            }
            else if (key == "reply") req_reply = std::atoll(tok.c_str() + eq + 1);
            else if (key == "gprompt") req_gprompt = std::atoll(tok.c_str() + eq + 1);
            else if (key == "ucen") req_ucen = tok.substr(eq + 1) == "1";
            else if (key == "lora") req_lora = (uint32_t) std::strtoul(tok.c_str() + eq + 1, nullptr, 16);
            else if (key == "lweights") req_lweights_text = tok.substr(eq + 1);
            else if (key == "packs") req_packs_text = tok.substr(eq + 1);
            else if (key == "expkeep") req_expkeep = basalt::model::ModelSession::ExpertsKept::parse(tok.c_str() + eq + 1);
            else if (key == "q2miss") req_q2miss = std::clamp(std::atoi(tok.c_str() + eq + 1), 0, 2);
            else if (key == "q2alone") req_q2alone = tok.substr(eq + 1) == "1";
            else if (key == "pmode") req_pmode = tok.substr(eq + 1) == "1";
            else if (key == "given" && basalt::core::exp_flag("given", 0) != 0) {
                for (const char* at = tok.c_str() + eq + 1; *at != '\0';) {
                    char* end = nullptr;
                    const long id = std::strtol(at, &end, 10);
                    if (end == at || id < 0 || id >= runtime_.n_vocab) { std::printf("ERR given: expected token ids\n"); return Flow::next; }
                    req_given.push_back((int32_t) id);
                    at = *end == ',' ? end + 1 : end;
                }
                long long& want = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : max_new;   // a slot's request: its own max_new
                want = std::min<long long>(want, (long long) req_given.size());
            }
            else if (key == "adaptk") req_adaptk = std::max(0, std::atoi(tok.c_str() + eq + 1));
            else if (key == "experts") req_experts = std::strtoull(tok.c_str() + eq + 1, nullptr, 16);
            else if (key == "expreads") req_expreads = tok.substr(eq + 1) != "0";
            else if (key == "runs") req_runs = std::max(0, std::atoi(tok.c_str() + eq + 1));
            else if (key == "rscale" && basalt::core::exp_flag("given", 0) != 0) req_run_scale = fv;
            else if (key == "loop") req_loop = std::max(0, std::atoi(tok.c_str() + eq + 1));
            else if (key == "rope_profile") {
                req_rope = parse_rope_profile(std::string_view(tok).substr(eq + 1));
                if (req_rope < 0) {
                    std::printf("ERR rope_profile must be 0, 1 or 2\n");
                    return Flow::next;
                }
            }
            else if (key == "cvec") req_cvec = std::atoi(tok.c_str() + eq + 1);
            else if (key == "adapter") adapter_name = tok.substr(eq + 1);
            else if (key == "temperature") req_temperature = fv;
            else if (key == "think_temp") req_think_temperature = fv;
            else if (key == "think_close") req_think_close = std::atoi(tok.c_str() + eq + 1);
            else if (key == "think_close_seq") {
                const char* c = tok.c_str() + eq + 1;
                req_think_close_seq_n = 0;
                while (*c != 0 && req_think_close_seq_n < 4) {
                    req_think_close_seq[req_think_close_seq_n++] = (int32_t) std::atoi(c);
                    while (*c != 0 && *c != 44) ++c;   // 44: ,
                    if (*c == 44) ++c;
                }
            }
            else if (key == "top_p") req_top_p = fv;
            else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);
            else if (key == "min_p") req_min_p = fv;
            else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(tok.c_str() + eq + 1);
            else if (key == "penalty_repeat") req_penalty_repeat = fv;
            else if (key == "penalty_freq") req_penalty_freq = fv;
            else if (key == "penalty_present") req_penalty_present = fv;
            else if (key == "tfs") req_tfs = fv;
            else if (key == "typ") req_typical = fv;
            else if (key == "top_a") req_top_a = fv;
            else if (key == "xtc_p") req_xtc_prob = fv;
            else if (key == "xtc_t") req_xtc_thresh = fv;
            else if (key == "dyna_lo") req_dyna_low = fv;
            else if (key == "dyna_hi") req_dyna_high = fv;
            else if (key == "dyna_exp") req_dyna_exp = fv;
            else if (key == "sm_f") req_smooth_factor = fv;
            else if (key == "sm_c") req_smooth_curve = fv;
            else if (key == "seed") { req_seed = std::strtoull(tok.c_str() + eq + 1, nullptr, 10); req_seed_given = true; }
            else if (key == "relax") req_relax = fv;
            else if (key == "logprobs") req_logprobs = std::atoi(tok.c_str() + eq + 1);
            else if (key == "lpids") { lpids_text = tok.substr(eq + 1); lpids_given = true; }
            else if (key == "wread") req_wread = tok.substr(eq + 1) == "0" ? 0 : tok.substr(eq + 1) == "1" ? 1 : -1;
            else if (key == "turn") req_turn = tok.substr(eq + 1) == "0" ? 0 : tok.substr(eq + 1) == "1" ? 1 : -1;
            else if (key == "keep") req_keep = tok.substr(eq + 1) == "0" ? 0 : tok.substr(eq + 1) == "1" ? 1 : -1;
            else if (key == "aside") req_aside = tok.substr(eq + 1) == "0" ? 0 : tok.substr(eq + 1) == "1" ? 1 : -1;
            else if (key == "ride") req_ride = tok.substr(eq + 1) == "1";
            else if (key == "mark") req_mark = std::strtoll(tok.c_str() + eq + 1, nullptr, 10);
            else if (key == "pin") req_pin = std::strtoull(tok.c_str() + eq + 1, nullptr, 16);
            else if (key == "clip") req_clip = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl") req_ppl = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_t") req_ppl_t = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_score") req_ppl_score = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_force") req_ppl_force = std::atoi(tok.c_str() + eq + 1);
            else if (key == "score") req_score = std::atoll(tok.c_str() + eq + 1);
            else if (key == "score_top") req_score_top = std::atoi(tok.c_str() + eq + 1);
            else if (key == "loop_mode") req_loop_mode = std::atoi(tok.c_str() + eq + 1);
            else if (key == "loop_phase") req_loop_phase = std::atoi(tok.c_str() + eq + 1);
            else if (key == "loop_close") req_loop_close = std::atoi(tok.c_str() + eq + 1);
            else if (key == "qmode") { const int m = std::atoi(tok.c_str() + eq + 1); quality.mode = m < 0 ? 3 : m; }   // (3: refused below)
            else if (key == "prior") quality.prior = std::atoi(tok.c_str() + eq + 1);
            else if (key == "qcall") std::sscanf(tok.c_str() + eq + 1, "%d,%d", &quality.call_open, &quality.call_close);
            else if (key == "think_wide") req_think_wide = std::atoi(tok.c_str() + eq + 1);
            else if (key == "think_hold") {
                if (!ThinkHold::parse(tok.c_str() + eq + 1, req_think_hold)) {
                    std::printf("ERR think_hold: <tokens>,<close id>,<call id>,<0-3>\n");
                    return Flow::next;
                }
            }
            else if (key == "loop_tool") req_loop_tool = std::atoi(tok.c_str() + eq + 1);
            // unknown keys are skipped: the ids start at the first token without '='
        }
    }

    if (!req_lweights_text.empty()) {
        std::string werr;
        if (!basalt::model::lora_weights_parse(req_lweights_text, req_lora_w, werr)) {
            std::printf("ERR lweights: %s\n", werr.c_str());
            return Flow::next;
        }
    }
    if (!req_packs_text.empty()) {
        std::string why;
        if (!basalt::model::ple_packs_parse(req_packs_text, req_packs, why)) {
            std::printf("ERR packs: %s\n", why.c_str());
            return Flow::next;
        }
    }
    bool known = true;
    req_adapter = runtime_.adapter_id(adapter_name, known);
    if (!known) { std::printf("ERR adapter: no adapter has the name '%s'\n", adapter_name.c_str()); return Flow::next; }
    req_decode_only = runtime_.adapter_decode_only(req_adapter);
    decode_adapter_on = false;
    neutral_snap.reset();

    // a sampling value out of range is refused, never changed (the server refuses it first: config.checked_sampling)
    const char* bad = nullptr;
    if (!std::isfinite(req_temperature) || req_temperature < 0.0f) bad = "temperature: a number >= 0";
    else if (!std::isfinite(req_think_temperature) || req_think_temperature < -1.0f) bad = "think_temp: a number >= -1";
    else if (req_think_close < -1) bad = "think_close: an integer >= -1";
    else if (!(req_top_p > 0.0f && req_top_p <= 1.0f)) bad = "top_p: 0 < top_p <= 1";
    else if (req_top_k < -1) bad = "top_k: an integer >= 0 (0 or -1 = off)";
    else if (!(req_min_p >= 0.0f && req_min_p <= 1.0f)) bad = "min_p: 0 <= min_p <= 1";
    else if (req_penalty_last_n < 0 || req_penalty_last_n > runtime_.kPenaltyWindowCap)
        bad = "penalty_last_n: 0 to the engine's penalty window (4096)";
    else if (!std::isfinite(req_penalty_repeat) || req_penalty_repeat <= 0.0f) bad = "penalty_repeat: a number > 0";
    else if (!std::isfinite(req_penalty_freq) || !std::isfinite(req_penalty_present))
        bad = "penalty_freq, penalty_present: numbers";
    else if (!std::isfinite(req_tfs) || req_tfs < 0.0f || req_tfs > 1.0f) bad = "tfs: 0 <= tfs <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_typical) || req_typical < 0.0f || req_typical > 1.0f)
        bad = "typ: 0 <= typical <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_top_a) || req_top_a < 0.0f || req_top_a > 1.0f) bad = "top_a: 0 <= top_a <= 1";
    else if (!std::isfinite(req_xtc_prob) || req_xtc_prob < 0.0f || req_xtc_prob > 1.0f)
        bad = "xtc_p: 0 <= xtc_p <= 1";
    else if (!std::isfinite(req_xtc_thresh) || req_xtc_thresh < 0.0f || req_xtc_thresh > 0.5f)
        bad = "xtc_t: 0 <= xtc_t <= 0.5";
    else if (!std::isfinite(req_dyna_low) || !std::isfinite(req_dyna_high) || req_dyna_low < 0.0f || req_dyna_high < 0.0f)
        bad = "dyna_lo, dyna_hi: numbers >= 0";
    else if (!std::isfinite(req_dyna_exp) || req_dyna_exp < 0.0f) bad = "dyna_exp: a number >= 0";
    else if (!std::isfinite(req_smooth_factor) || req_smooth_factor < 0.0f) bad = "sm_f: a number >= 0";
    else if (!std::isfinite(req_smooth_curve)) bad = "sm_c: a number";
    else if (!runtime_.o.more_samplers &&
             ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
              req_xtc_prob > 0.0f || req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f))
        bad = "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    else if ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
             req_xtc_prob > 0.0f) {
        // the list filters run on the top_k survivors (koboldcpp's chain applies them after top_k too); the
        // wide path (top_k off or over 64) does not carry them
        if (req_top_k <= 0 || req_top_k > basalt::kernels::kSamplerNarrowMax)
            bad = "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64";
    } else if (req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f) {
        // dynatemp and smoothing reshape the list the pick softmaxes; the engine implements them on the
        // narrow path only (the same list scope), so they are refused on the wide path too
        if (req_top_k <= 0 || req_top_k > basalt::kernels::kSamplerNarrowMax)
            bad = "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    }
    else if (quality.mode > 2) bad = "qmode: 0..2";
    else if (quality.prior < 0 || quality.prior > 3) bad = "prior: 0..3";
    else if (!(req_relax >= 0.0f && req_relax <= 1.0f)) bad = "relax: 0..1";
    else if (req_logprobs < -1 || req_logprobs > kMaxTopLogprobs) bad = "logprobs: 0 to 20 alternatives";
    if (bad != nullptr) {
        std::printf("ERR sampling %s\n", bad);
        return Flow::next;
    }
    if (!runtime_.slot_session(0).has_quality_modes()) quality.mode = quality.prior = 0;   // the model has one mode: its cells are all the same
    else if (quality.mode < 0) quality.mode = req_ppl >= 0 || req_score >= 0 ? 0 : lpids_given && req_wread == 0 ? runtime_.default_dmode : runtime_.default_qmode;   // (a scored text is a check: in quality unless it asks)
    if (req_wread < 0) {
        std::printf("ERR sampling wread: 0 or 1\n");
        return Flow::next;
    }
    if (req_turn < 0) {
        std::printf("ERR sampling turn: 0 or 1\n");
        return Flow::next;
    }
    if (req_keep < 0) {
        std::printf("ERR sampling keep: 0 or 1\n");
        return Flow::next;
    }
    if (req_aside < 0) {
        std::printf("ERR sampling aside: 0 or 1\n");
        return Flow::next;
    }
    runtime_.admitting = req_aside == 1 ? Runtime::Admitting::aside : Runtime::Admitting::plain;
    runtime_.limit_turn();
    if (lpids_given) {
        std::string lerr;
        if (!parse_lpids(lpids_text, runtime_.n_vocab, req_lpids, lerr)) {
            req_lpids.clear();
            std::printf("ERR sampling lpids: %s\n", lerr.c_str());
            return Flow::next;
        }
        req_logprobs = 0;   // a P line for every sent pick; its alternatives are the asked ids
    }

    if (req_bias_present) {
        std::string bias_error;
        const bool slots_ok = runtime_.o.batch <= 0 || runtime_.slot_logit_bias();
        if (!slots_ok) bias_error = "continuous batching is not supported";
        const bool ok = slots_ok && basalt::core::parse_logit_bias(req_bias_text, (int) runtime_.n_vocab, req_bias, bias_error);
        if (!ok) { std::printf("ERR logit_bias: %s\n", bias_error.c_str()); return Flow::next; }
    }

    if (geni && endp != nullptr) {
        while (*endp == ' ') ++endp;
        // the path may contain spaces; the ids after it are one comma-separated token, so the last space separates them
        char* gap = std::strrchr(endp, ' ');
        if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
    }

    ids_ok = false;
    from_text = false;   // the ids came from a GENT request's text
    if (endp != nullptr) {
        while (*endp == ' ') ++endp;
        if (*endp == '@') {
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            const auto it = runtime_.gent_ids.find(std::strtoull(endp + 1, nullptr, 10));
            if (it != runtime_.gent_ids.end()) {
                ids.assign(it->second.begin(), it->second.end());
                runtime_.gent_ids.erase(runtime_.gent_ids.begin(), std::next(it));
                ids_ok = from_text = true;
            } else {
                pe = "the tokenized prompt is gone";
            }
        } else if (*endp == '#') {   // a prompt held by handle, then the ids this request adds after it
            char* after = nullptr;
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            held_handle = std::strtoull(endp + 1, &after, 10);
            const auto it = runtime_.prompts.find(held_handle);
            if (it == runtime_.prompts.end()) {
                pe = "the held prompt is gone";
            } else {
                ids.assign(it->second.ids.begin(), it->second.ids.end());
                if (req_mark < 0) req_mark = it->second.mark;   // the mark the prompt was held with (PROMPT ... mark=)
                std::vector<int64_t> more;
                ids_ok = *after != '+' || cli::parse_i64_list(after + 1, more, pe);
                // what follows the held prompt is the reply so far, unless reply=N says it began earlier (the held
                // prompt of a pass after a thinking budget holds the reply before the pass)
                if (!more.empty() && req_reply < 0) req_reply = (int64_t) it->second.ids.size();
                ids.insert(ids.end(), more.begin(), more.end());
            }
        } else {
            ids_ok = cli::parse_i64_list(endp, ids, pe);
        }
    }
    if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !ids_ok || ids.empty()) {
        const char* why = !pe.empty() ? pe.c_str() : (max_new >= 1 && ids_ok && ids.empty() ? "prompt is empty" : "max_new");
        std::printf("ERR bad request: %s\n", why);
        return Flow::next;
    }
    n = (int64_t) ids.size();
    if (req_mark >= 0 && (req_mark < 1 || req_mark >= n)) {   // (the last token is the first generated token's row, never a mark)
        std::printf("ERR bad request: mark: 1 to the prompt's token count minus one (%lld of %lld tokens)\n", (long long) req_mark, (long long) n);
        return Flow::next;
    }

    if (!req_grammar_text.empty() && runtime_.grammar_vocab) {
        std::string gerr;
        gguard = std::make_unique<basalt::program::grammar::Guard>(*runtime_.grammar_vocab);
        const size_t gp = req_gprompt > 0 && (size_t) req_gprompt < ids.size() ? (size_t) req_gprompt : ids.size();
        if (!gguard->begin(req_grammar_text, ids.data(), gp, gerr)) gguard.reset();
        else if (gp < ids.size() && gguard->on()) {
            const std::vector<int32_t> done(ids.begin() + (std::ptrdiff_t) gp, ids.end());
            constexpr int kScanChunk = 4096;
            bool bad = false;
            for (int off = 0; off < (int) done.size(); off += kScanChunk) {
                const int n_chunk = (std::min)(kScanChunk, (int) done.size() - off);
                if (gguard->scan(done.data() + off, n_chunk, 0) >= 0) {
                    bad = true;
                    break;
                }
                basalt::core::progress_beat();
            }
            if (bad) {
                gerr = "the tokens already generated do not satisfy the grammar";
                gguard.reset();
            }
        }
        else if (!gguard->on()) gguard.reset();
        if (!gerr.empty()) { std::printf("ERR grammar: %s\n", gerr.c_str()); return Flow::next; }
    } else if (!req_grammar_text.empty()) {
        basalt::log::warn("basalt grammar", "the request has a grammar but this engine runs with --grammar off; ignored");
    }
    size_t sg_start = ids.size() > 512 ? ids.size() - 512 : 0;
    uint16_t extra_scripts = 0;
    if (runtime_.o.turn_token >= 0) {
        for (size_t i = ids.size(); i-- > 0;) {
            if (ids[i] != runtime_.o.turn_token) continue;
            const int64_t next = (i + 1 < ids.size()) ? ids[i + 1] : -1;
            if ((runtime_.o.reply_role_token >= 0 && next == runtime_.o.reply_role_token) ||
                (runtime_.o.system_role_token >= 0 && next == runtime_.o.system_role_token))
                continue;
            sg_start = i;
            if (req_script_filter == CommonOptions::ScriptFilter::auto_mode && runtime_.script_vocab) {
                extra_scripts = translation_script(ids.data() + i + 1, ids.size() - i - 1, runtime_.o.reply_role_token >= 0,
                                                   [&](int32_t id) { return runtime_.token_bytes(id); });
            }
            break;
        }
        if (runtime_.o.system_role_token >= 0 && runtime_.script_vocab) {
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                if (ids[i] != runtime_.o.turn_token || ids[i + 1] != runtime_.o.system_role_token) continue;
                size_t sys_end = ids.size();
                for (size_t j = i + 2; j < ids.size(); ++j) {
                    if (ids[j] == runtime_.o.turn_token) { sys_end = j; break; }
                }
                extra_scripts |= runtime_.script_vocab->prompt_scripts(ids.data() + i, sys_end - i);
            }
        }
    }
    script_guard.begin(req_script_filter, runtime_.script_vocab.get(), ids.data() + sg_start, ids.size() - sg_start,
                       extra_scripts);

    quality.read(ids.data(), (int64_t) ids.size());
    grammar_resamples = 0;
    grammar_dead = false;
    runtime_.req_imgs.clear();
    if (geni && !runtime_.o.vision) { std::printf("ERR this engine was started without --vision or --vision-external\n"); return Flow::next; }

    return Flow::proceed;
}

}  // namespace basalt::program::serve
