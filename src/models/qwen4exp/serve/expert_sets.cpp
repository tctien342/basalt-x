// src/models/qwen4exp/serve/expert_sets.cpp - the `EXPSET` commands and the slots' side of the expert sets (expert_sets.hpp):
//
//   EXPSET                         -> EXPSET {"layers":48,"experts":512,"places":15,"sets":[{"digest":"..","fewest":256}]}
//   EXPSET ADD <digest> <file>     -> EXPSET OK ..     the file: layers x experts bytes, 1 = kept
//   EXPSET DROP <digest>           -> EXPSET OK ..     a reply that runs with it goes on; its place is given again once no slot names it
//   EXPSET PREDICTOR <file>        -> EXPSET OK ..     what chooses a reply's experts from its prompt (expert_keep.hpp)
//                                      or  ERR EXPSET: <why>
#include "expert_sets.hpp"

#include "basalt/model/ple_packs.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"
#include "engine.hpp"
#include "session.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// this slot's rows pick among the experts of place i
void Session::use_expert_place(int i) {
    for (size_t k = 0; k <= e_.stages.size(); ++k) e_.stage_state(k, b_).experts = (uint8_t) i;
    if ((size_t) b_ < e_.rviews.size()) e_.rviews[(size_t) b_].experts = (uint8_t) i;
    e_.loop_flags(b_);
}

Result Session::set_expert_set(uint64_t digest, bool reads) {
    const int i = e_.expert_sets_.find(digest);
    if (i < 0) return {Status::Refused, "experts: the set is not loaded"};
    e_.stage_state(0, b_).experts_reply = (uint8_t) (reads ? 0 : i);
    use_expert_place(reads ? i : 0);
    return {};
}

bool Session::can_choose_experts(const ExpertsKept& k) const {
    if (k.keep == 0) return true;
    const int64_t least = std::max<int64_t>(e_.g.n_expert_used, e_.o.target_k_thinking_num);
    return e_.keep_.loaded() && b_ < basalt::kernels::kSlotSets && k.keep >= least && k.keep <= e_.g.n_expert &&
           (k.least == 0 || (k.least >= least && k.least <= k.keep && k.keep <= k.most && k.most <= e_.g.n_expert));
}

void Session::set_experts_kept(const ExpertsKept& kept) {
    kept_ask_ = can_choose_experts(kept) ? kept : ExpertsKept{};
    reply_kept_ = 0;
    list_.end();
    looked_ = -1;
    left_run_ = -1;
    for (size_t k = 0; k <= e_.stages.size(); ++k) e_.stage_state(k, b_).left_out = 0;
    if ((size_t) b_ < e_.rviews.size()) e_.rview(b_).left_out = 0;
}

int Session::settings_left_out() {
    constexpr int kSure = 8;   // windows in a row: a single one can be too wide for a setting
    const bool alone = solo_now() && (size_t) b_ < e_.rviews.size();   // the first stage's lone windows run on, and mark, the slot's view
    int now = alone ? e_.rview(b_).left_out : e_.stage_state(0, b_).left_out;
    for (size_t k = 1; k <= e_.stages.size(); ++k) now |= e_.stage_state(k, b_).left_out;
    const bool first = left_run_ < 0;
    left_run_ = now == left_was_ && !first ? left_run_ + 1 : 0;   // (nothing left out any more is told too)
    left_was_ = now;
    if (first && left_said_ != 0) return left_said_ = 0;
    return left_run_ == kSure && now != left_said_ ? left_said_ = now : -1;
}

bool Session::can_adapt_k(int ask) const {
    const int ceiling = basalt::kernels::trim_ceiling(ask);
    return ask == 0 || (ask > 0 && ask < basalt::kernels::kAskEnd && e_.ver.has_modes() && e_.g.n_expert_used == basalt::kernels::kTrimOwn && b_ < basalt::kernels::kTrimSlots && ceiling >= basalt::kernels::kTrimOwn &&
                            ceiling <= std::max<int64_t>(basalt::kernels::kTrimOwn, e_.o.target_k_thinking_num));
}

void Session::set_adapt_k(int ask) {
    const uint8_t c = (uint8_t) (can_adapt_k(ask) ? ask : 0);
    for (size_t k = 0; k <= e_.stages.size(); ++k) e_.stage_state(k, b_).adapt = c;
    if ((size_t) b_ < e_.rviews.size()) e_.rviews[(size_t) b_].adapt = c;
}

// A window of a reply that uses Q2_0 copies: how much came from them and how its drafts paid, a line every so often.
void Engine::q2_note(int b, int drafts, int kept, float threshold) {
    if (const int own = stage_state(0, b >= 0 ? b : 0).q2miss; !q2_.on() || own == 0 || own == 3) return;
    ++q2w_.windows; q2w_.drafts += drafts; q2w_.kept += kept;
    if (q2w_.windows < 256) return;
    const auto s = q2_.stats();
    const auto& a = q2w_.at;
    const double w = (double) q2w_.windows, missed = std::max<double>(1.0, (double) (s.missed - a.missed));
    basalt::log::info("basalt q2", "%.0f windows: %.1f experts missed a window, %.0f%% light enough, %.0f%% from a copy (%llu of %llu places); drafts %.2f a window, %.2f kept, "
                      "%.0f%% of the tokens from drafted rows; threshold %.2f, %s", w, missed / w, 100.0 * (double) (s.allowed - a.allowed) / missed, 100.0 * (double) (s.used - a.used) / missed,
                      (unsigned long long) s.held, (unsigned long long) s.room, (double) q2w_.drafts / w, (double) q2w_.kept / w, 100.0 * (double) q2w_.kept / (double) (q2w_.kept + q2w_.windows), threshold, b == solo_b_ ? "alone" : "shared window");
    q2w_ = {};
    q2w_.at = s;
}

Engine::CopiesRead::CopiesRead(Engine& e, bool asked, int slot) : e_(e) {
    if (!asked || !e.q2_.started()) return;
    const char* const why = !e.stages.empty() ? "a layer split over the cards" : e.slot_looped(slot) ? "a looped conversation" : nullptr;
    if (why == nullptr) read_.emplace(e.q2_);
    static std::atomic<bool> said{false};
    if (read_ && read_->on()) e.sp.set_copies(&*read_);
    else if (!said.exchange(true)) basalt::log::info("basalt q2", "a short prompt in performance mode is read as in quality: %s", why != nullptr ? why : "the copies are off");
}

Engine::CopiesRead::~CopiesRead() {
    if (!read_) return;
    e_.sp.set_copies(nullptr);
    const uint64_t missed = read_->missed(), used = read_->used();
    read_.reset();   // (its counts join the totals)
    if (missed == 0) return;
    const auto t = e_.q2_.stats();
    basalt::log::info("basalt q2", "a short prompt in performance mode: %llu experts on no card, %.0f%% of them from a copy (%.0f%% since the start)", (unsigned long long) missed,
                      100.0 * (double) used / (double) missed, 100.0 * (double) t.read_used / (double) std::max<uint64_t>(1, t.read_missed));
}

int64_t Session::prompt_copies_rows() const { return e_.q2_.started() ? basalt::prefill::Prefill::stream_all_from() : 0; }

void Session::set_q2_misses(int rows) {
    const auto tell = [&](basalt::core::SessionState& s) { s.q2miss = (uint8_t) (rows & 3); s.q2alone = (rows & kQ2Alone) != 0; };
    for (size_t k = 0; k <= e_.stages.size(); ++k) tell(e_.stage_state(k, b_));
    if ((size_t) b_ < e_.rviews.size()) tell(e_.rviews[(size_t) b_]);
}

bool Session::experts_step(int64_t pos, ExpertsNow& now) {
    if (uint8_t& reply = e_.stage_state(0, b_).experts_reply; reply != 0) {   // the prompt is read, with all experts
        use_expert_place(reply);
        reply = 0;
    }
    const bool trims = e_.stage_state(0, b_).adapt != 0 || e_.stage_state(0, b_).quality != 0;
    if (!list_.on() && !trims && (reply_kept_ == 0 || looked_ >= 0)) {   // (a number that stays is told once)
        if (looked_ >= 0 || k_told_ == 0) return false;
        k_told_ = 0;   // the reply before in this slot left a number, and this one has none yet: max thinking trims nothing
        return true;
    }
    const int place = basalt::kernels::kExpertSets + 1 + b_;
    std::string err;
    uint64_t picks = 0, rows = 0;
    if (looked_ < 0) {   // the reply's first window: whatever an earlier one left is gone
        if (list_.on()) (void) basalt::kernels::expert_set_counts(place, nullptr, err);
        if (trims) basalt::kernels::route_trim_counts(b_, picks, rows);
        looked_ = pos;
        k_told_ = 0;
        now.kept = list_.on() ? list_.mean() : reply_kept_;
        return true;
    }
    if (pos - looked_ < ExpertList::kLook) return false;
    if (list_.on()) {
        const bool counted = basalt::kernels::expert_set_counts(place, &asked_, err), moved = counted && list_.look(asked_, (float) (pos - looked_));
        if (!counted || (moved && !basalt::kernels::expert_set_put(place, list_.table().data(), e_.g.n_layers, e_.g.n_expert, err))) {
            basalt::log::warn("basalt serve", "slot %d: its list of experts stays as it is: %s", b_, err.c_str());
            list_.end();
        } else if (moved && e_.preload_list_ > 0) {   // (what the last tokens asked for, sums to 1 a token and layer)
            (void) expect_experts(list_.table(), asked_, (float) (e_.preload_list_ * e_.g.n_expert_used) / (float) (pos - looked_));
        }
    }
    looked_ = pos;
    now.kept = list_.on() ? list_.mean() : reply_kept_;
    if (trims) basalt::kernels::route_trim_counts(b_, picks, rows);
    k_told_ = now.k = rows > 0 ? (float) ((double) picks / (double) rows) : 0.0f;
    return true;
}

int64_t Session::expect_experts(const std::vector<uint8_t>& table, const std::vector<float>& share, float picks) {
    if (e_.slots_running_ > 1 || e_.drive.d.usage.empty() || e_.host_res.size() != share.size()) return -1;
    int64_t away = 0;
    const int64_t E = e_.g.n_expert;
    for (size_t i = 0; i < share.size(); ++i)
        away += (table.empty() || table[i]) && e_.host_res[(size_t) (basalt::kernels::cpu::expert_layout().row((int64_t) i / E) * E) + i % (size_t) E] < 0 && !(e_.peer.valid() && e_.peer.has((int64_t) i / e_.g.n_expert, (int64_t) i % e_.g.n_expert));
    expect_usage(e_.drive.d.usage, by_row(table, E), by_row(share, E), picks);
    return away;
}

void Session::count_prompt_windows(bool begin, int64_t rows) {
    const int place = basalt::kernels::kExpertSets + 1 + b_;
    const size_t all = (size_t) (e_.g.n_layers * e_.g.n_expert);
    std::string err;
    if (begin) {
        counts_windows_ = kept_ask_.keep > 0 && basalt::kernels::expert_set_put(place, std::vector<uint8_t>(all, basalt::kernels::kCountPicks).data(), e_.g.n_layers, e_.g.n_expert, err) &&
                          basalt::kernels::expert_set_counts(place, nullptr, err);
        if (counts_windows_) use_expert_place(place);
        return;
    }
    if (!counts_windows_) return;
    counts_windows_ = false;
    use_expert_place(0);
    std::vector<float> n;
    if (rows <= 0 || !basalt::kernels::expert_set_counts(place, &n, err)) return;
    const double got = std::accumulate(n.begin(), n.end(), 0.0), due = (double) (rows * e_.g.n_layers * e_.g.n_expert_used);
    if (got != due) {
        basalt::log::warn("basalt serve", "slot %d: %.0f picks counted in %lld prompt rows, %.0f expected: they do not help to choose its experts", b_, got, (long long) rows, due);
        return;
    }
    if (e_.read_hist_.size() != all) e_.read_hist_.assign(all, 0u);
    for (size_t i = 0; i < all; ++i) e_.read_hist_[i] += (uint32_t) n[i];
    e_.read_hist_tokens_ += rows;
}

void Session::prompt_turn_begins() {
    turn_hist_.clear();
    turn_hist_tokens_ = 0;
    if (!e_.keep_.loaded()) return;
    if (!e_.drive.d.usage.empty() && e_.stages.empty() && !e_.sp.route_hist_peek(turn_hist_, turn_hist_tokens_)) turn_hist_.clear();
    if (e_.read_hist_.empty()) return;   // (its split parts)
    if (turn_hist_.empty()) turn_hist_.assign(e_.read_hist_.size(), 0u);
    for (size_t i = 0; i < turn_hist_.size(); ++i) turn_hist_[i] += e_.read_hist_[i];
    turn_hist_tokens_ += e_.read_hist_tokens_;
}

void Session::choose_experts(const int32_t* ids, int64_t n, int64_t turn) {
    if (!e_.keep_.loaded()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t bit = uint64_t{1} << b_;
    const bool shared = (e_.shared_counts_ & bit) != 0;
    e_.shared_counts_ &= ~bit;
    e_.keep_.add(ids, n, {std::move(prompt_hist_), prompt_hist_tokens_}, turn, {std::move(turn_hist_), turn_hist_tokens_}, shared);   // (for every request: the next one may go on from here with a choice)
    prompt_hist_.clear();
    prompt_hist_tokens_ = 0;
    turn_hist_.clear();
    turn_hist_tokens_ = 0;
    const int keep = kept_ask_.keep;
    if (keep == 0) {
        if (e_.preload_all_ > 0 && e_.slots_running_ <= 1 && e_.keep_.enough(n)) {
            std::vector<float> share;
            (void) e_.keep_.choose((int) e_.g.n_expert, (int) e_.g.n_expert_used, &share);
            const int64_t away = expect_experts({}, share, (float) (e_.preload_all_ * e_.g.n_expert_used));
            basalt::log::info("basalt serve", "slot %d: its experts are fetched ahead, %lld are on no card (%.1f ms)", b_, (long long) away, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return;
    }
    reply_kept_ = (float) e_.g.n_expert;
    looked_ = -1;
    if (!e_.keep_.enough(n)) {   // a list from nothing is the prior's, one from the template's end is that end's: neither suits the prompt
        use_expert_place(0);
        basalt::log::info("basalt serve", "slot %d: the reply runs with all experts: %s is known of what its prompt picked (%lld of %lld tokens)", b_,
                          e_.keep_.tokens() > 0 ? "too little" : "nothing", (long long) e_.keep_.tokens(), (long long) n);
        return;
    }
    std::vector<float> scores;
    std::vector<uint8_t> table = e_.keep_.choose(keep, (int) e_.g.n_expert_used, &scores);
    const int place = basalt::kernels::kExpertSets + 1 + b_;
    std::string err;
    if (!basalt::kernels::expert_set_put(place, table.data(), e_.g.n_layers, e_.g.n_expert, err)) {
        basalt::log::warn("basalt serve", "the reply runs with all experts: %s", err.c_str());
        return;
    }
    use_expert_place(place);
    reply_kept_ = (float) keep;
    const int64_t away = e_.preload_list_ > 0 ? expect_experts(table, scores, (float) (e_.preload_list_ * e_.g.n_expert_used)) : -1;
    if (kept_ask_.moves()) list_.begin(std::move(table), std::move(scores), e_.g.n_layers, e_.g.n_expert, kept_ask_.least, kept_ask_.most);
    basalt::log::info("basalt serve", "slot %d: %d experts a layer chosen from %lld prompt tokens (%lld in the last user turn) in %.1f ms, %lld of them on no card and fetched ahead (-1: not counted)", b_, keep, (long long) e_.keep_.tokens(),
                      (long long) e_.keep_.turn_tokens(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), (long long) away);
}

bool Session::has_expert_set(uint64_t digest) const { return e_.expert_sets_.find(digest) >= 0; }

Result Session::expert_set_command(const std::string& args, std::string& reply) {
    ExpertSets& sets = e_.expert_sets_;
    if (!e_.ver.has_modes()) return {Status::Refused, "this model's experts are not picked on the card"};
    const int64_t L = e_.g.n_layers, E = e_.g.n_expert;
    std::istringstream in(args);
    std::string verb, name, file;
    in >> verb >> name;
    if (verb.empty()) {
        reply = "{\"layers\":" + std::to_string(L) + ",\"experts\":" + std::to_string(E) + ",\"places\":" + std::to_string(basalt::kernels::kExpertSets) + ",\"predictor\":" + (e_.keep_.loaded() ? "true" : "false") + ",\"sets\":[";
        const char* sep = "";
        for (const ExpertSets::Place& p : sets.at) {
            if (p.digest == 0) continue;
            char hex[17];
            std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) p.digest);
            reply += sep + std::string("{\"digest\":\"") + hex + "\",\"fewest\":" + std::to_string(p.fewest) + "}";
            sep = ",";
        }
        reply += "]}";
        return {};
    }
    if (verb == "PREDICTOR") {
        std::getline(in >> std::ws, file);
        std::string why;
        if (!e_.keep_.load(name + (file.empty() ? "" : " " + file), L, E, why)) return {Status::Refused, "PREDICTOR: " + why};
        reply = "OK predictor";
        return {};
    }
    uint64_t digest = 0;
    if (!basalt::model::ple_digest_parse(name, digest) || digest == 0) return {Status::Refused, verb + ": a set is named by 16 hex digits"};
    const int have = sets.find(digest);
    if (verb == "DROP") {
        if (have < 1) return {Status::Refused, "DROP: no set " + name};
        sets.at[(size_t) have] = {};
        reply = "OK dropped " + name;
        return {};
    }
    std::getline(in >> std::ws, file);
    if (verb != "ADD" || file.empty()) return {Status::Refused, "ADD <digest> <file>, DROP <digest>"};
    if (have > 0) { reply = "OK already there " + name; return {}; }
    std::ifstream f(file, std::ios::binary);
    const std::vector<uint8_t> keep{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    if ((int64_t) keep.size() != L * E) return {Status::Refused, "ADD: the file has not " + std::to_string(L * E) + " bytes"};
    if (basalt::kernels::expert_set_digest(keep.data(), L * E) != digest) return {Status::Refused, "ADD: the file is not the set " + name};
    // a row has as many different experts as it picks, also when it thinks at max
    const int64_t least = std::max<int64_t>(e_.g.n_expert_used, e_.o.target_k_thinking_num);
    int64_t fewest = E;
    for (int64_t l = 0; l < L; ++l) {
        int64_t n = 0;
        for (int64_t e = 0; e < E; ++e) n += keep[(size_t) (l * E + e)] != 0;
        fewest = std::min(fewest, n);
    }
    if (fewest < least) return {Status::Refused, "ADD: a layer keeps " + std::to_string(fewest) + " experts, a token picks up to " + std::to_string(least)};
    // a free place that no slot's state names (an idle slot's names its last request's)
    std::vector<bool> named(sets.at.size());
    for (size_t b = 0; b < std::max<size_t>(e_.bslot_ss.size(), 1); ++b)
        for (const size_t i : {(size_t) e_.stage_state(0, (int) b).experts, (size_t) e_.stage_state(0, (int) b).experts_reply})
            if (i < named.size()) named[i] = true;   // (else its own, chosen one)
    for (size_t i = 1; i < sets.at.size(); ++i) {
        if (sets.at[i].digest != 0 || named[i]) continue;
        std::string why;
        if (!basalt::kernels::expert_set_put((int) i, keep.data(), L, E, why)) return {Status::Refused, "ADD: " + why};
        sets.at[i] = {digest, (int) fewest};
        reply = "OK set " + name;
        return {};
    }
    return {Status::Refused, "ADD: all " + std::to_string(basalt::kernels::kExpertSets) + " places are taken"};
}

}  // namespace basalt::models::qwen4exp::serve
