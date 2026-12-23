// src/models/qwen4exp/serve/ple_packs.cpp - see ple_packs.hpp; and the `PLEPACK` commands and the slots' side of them:
//
//   PLEPACK                                -> PLEPACK {"table":{..},"packs":[{..}],"sets":[{..}]}
//   PLEPACK ADD <digest> <file>            -> PLEPACK OK ..     the file is read in the background
//   PLEPACK SET <digest>:<strength>,...    -> PLEPACK OK ..     the set is mixed in the background
//   PLEPACK DROP <digest>                  -> PLEPACK OK ..
//                                             or  ERR PLEPACK: <why>
#include "ple_packs.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "engine.hpp"
#include "session.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sstream>

namespace basalt::models::qwen4exp::serve {
namespace {

using basalt::model::Result;
using basalt::model::Status;
using basalt::kernels::PlePack;
using basalt::kernels::PlePackSet;

template <class F>
bool ready(const F& f) { return f.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

std::string hex(uint64_t digest) {
    char b[20];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) digest);
    return b;
}

std::string text(const PlePacks::Uses& uses) {
    std::string s;
    for (const basalt::model::PlePackUse& u : uses) {
        char b[48];
        std::snprintf(b, sizeof b, "%s%s:%.9g", s.empty() ? "" : ",", hex(u.digest).c_str(), (double) u.strength);
        s += b;
    }
    return s;
}

// a reason as a JSON string (it holds a path and plain words)
std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += (unsigned char) c < 0x20 ? ' ' : c;
    }
    return o + "\"";
}

template <class Made>
std::string state(const std::shared_future<Made>& f, const char* waiting) {
    if (!ready(f)) return std::string("\"state\":\"") + waiting + "\"";
    return f.get().it != nullptr ? "\"state\":\"ready\"" : "\"state\":\"failed\",\"error\":" + json_string(f.get().err);
}

}  // namespace

void PlePacks::add(basalt::kernels::PleTable& table, uint64_t digest, const std::string& file) {
    if (const auto it = packs_.find(digest); it != packs_.end() && (!ready(it->second) || it->second.get().it != nullptr)) return;
    packs_[digest] = std::async(std::launch::async, [&table, digest, file] {
        Made<PlePack> m;
        m.it = PlePack::load(file, digest, table, m.err);
        if (m.it != nullptr) basalt::log::info("basalt ple", "pack %s: %zu rows from %s", hex(digest).c_str(), m.it->rows(), file.c_str());
        else basalt::log::warn("basalt ple", "pack %s: %s", hex(digest).c_str(), m.err.c_str());
        return m;
    }).share();
}

bool PlePacks::drop(uint64_t digest) {
    sets_.remove_if([&](const SetRow& s) {
        return std::any_of(s.uses.begin(), s.uses.end(), [&](const basalt::model::PlePackUse& u) { return u.digest == digest; });
    });
    return packs_.erase(digest) != 0;
}

bool PlePacks::prepare(basalt::kernels::PleTable& table, const Uses& uses, std::string& err) {
    if (const auto it = std::find_if(sets_.begin(), sets_.end(), [&](const SetRow& s) { return s.uses == uses; }); it != sets_.end()) {
        if (!ready(it->set) || it->set.get().it != nullptr) {
            sets_.splice(sets_.begin(), sets_, it);
            return true;
        }
        sets_.erase(it);   // a set that could not be made is tried again
    }
    std::vector<Pack> from;
    std::vector<float> strength;
    for (const basalt::model::PlePackUse& u : uses) {
        const auto it = packs_.find(u.digest);
        if (it == packs_.end()) { err = "the pack " + hex(u.digest) + " is not loaded"; return false; }
        from.push_back(it->second);
        strength.push_back(u.strength);
    }
    sets_.push_front({uses, std::async(std::launch::async, [&table, from, strength, name = text(uses)] {
        Made<PlePackSet> m;
        std::vector<std::shared_ptr<const PlePack>> packs;
        for (const Pack& f : from) {
            if (f.get().it == nullptr) { m.err = f.get().err; return m; }
            packs.push_back(f.get().it);
        }
        const auto t0 = std::chrono::steady_clock::now();
        m.it = PlePackSet::make(std::move(packs), strength, table, m.err);
        if (m.it != nullptr)
            basalt::log::info("basalt ple", "pack set %s: %zu rows, %zu mixed, %.0f ms", name.c_str(), m.it->rows(), m.it->mixed(),
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        else basalt::log::warn("basalt ple", "pack set %s: %s", name.c_str(), m.err.c_str());
        return m;
    }).share()});
    if (sets_.size() > kSetsKept) sets_.pop_back();
    return true;
}

PlePacks::Set PlePacks::get(basalt::kernels::PleTable& table, const Uses& uses, std::string& err) {
    if (!prepare(table, uses, err)) return nullptr;
    const Made<PlePackSet>& m = sets_.front().set.get();
    if (m.it == nullptr) err = m.err;
    return m.it;
}

std::string PlePacks::status(basalt::kernels::PleTable& table, const basalt::kernels::PleConsts& consts) {
    std::string err;
    if (identity_.empty()) identity_ = basalt::kernels::ple_table_identity(table, consts, err);
    std::string s = "{\"table\":" + (identity_.empty() ? "null,\"error\":" + json_string(err) : identity_) +
                    ",\"rule\":" + std::to_string(basalt::model::kPlePackRule) + ",\"packs\":[";
    const char* sep = "";
    for (const auto& [digest, f] : packs_) {
        s += sep + ("{\"digest\":\"" + hex(digest)) + "\"," + state(f, "loading");
        if (ready(f) && f.get().it != nullptr) {
            const PlePack& p = *f.get().it;
            s += ",\"rows\":" + std::to_string(p.rows()) + ",\"read\":" + std::to_string(p.read.load()) + ",\"used\":" + std::to_string(p.used.load());
        }
        s += "}";
        sep = ",";
    }
    s += "],\"sets\":[";
    sep = "";
    for (const SetRow& r : sets_) {
        s += sep + ("{\"packs\":\"" + text(r.uses)) + "\"," + state(r.set, "mixing");
        if (ready(r.set) && r.set.get().it != nullptr)
            s += ",\"rows\":" + std::to_string(r.set.get().it->rows()) + ",\"mixed\":" + std::to_string(r.set.get().it->mixed());
        s += "}";
        sep = ",";
    }
    return s + "]}";
}

// ---- the session's side

Result Session::ple_pack_set(const std::vector<basalt::model::PlePackUse>& uses, std::shared_ptr<const void>& set) {
    std::string e;
    set = e_.ple_packs_.get(e_.ple_table, uses, e);
    return set != nullptr ? Result{} : Result{Status::Refused, "packs: " + e};
}

void Session::set_ple_packs(std::shared_ptr<const void> set) {
    const auto* const packs = static_cast<const PlePackSet*>(set.get());
    for (size_t k = 0; k <= e_.stages.size(); ++k) e_.stage_state(k, b_).ple.packs = packs;
    if ((size_t) b_ < e_.rviews.size()) e_.rviews[(size_t) b_].ple.packs = packs;
    e_.loop_flags(b_);
    if (e_.ple_slot_sets_.size() <= (size_t) b_) e_.ple_slot_sets_.resize((size_t) b_ + 1);
    e_.ple_slot_sets_[(size_t) b_] = std::move(set);   // (the set it had goes only now that no view names it)
}

Result Session::ple_pack_command(const std::string& args, std::string& reply) {
    basalt::kernels::PleTable& table = e_.ple_table;
    if (!table.is_open()) return {Status::Refused, "this model has no n-gram table"};
    if (basalt::core::exp_flag("ple_dev", 0) != 0) return {Status::Refused, "--exp ple_dev reads the table on the card, past the packs"};
    std::istringstream in(args);
    std::string verb, name;
    in >> verb >> name;
    if (verb.empty()) {
        reply = e_.ple_packs_.status(table, e_.ss.ple.consts);
        return {};
    }
    std::string e;
    if (verb == "SET") {
        PlePacks::Uses uses;
        if (!basalt::model::ple_packs_parse(name, uses, e) || !e_.ple_packs_.prepare(table, uses, e)) return {Status::Refused, "SET: " + e};
        reply = "OK set " + text(uses);
        return {};
    }
    uint64_t digest = 0;
    if (!basalt::model::ple_digest_parse(name, digest)) return {Status::Refused, verb + ": a pack is named by 16 hex digits"};
    if (verb == "DROP") {
        if (!e_.ple_packs_.drop(digest)) return {Status::Refused, "DROP: no pack " + name};
        reply = "OK dropped " + name;
        return {};
    }
    std::string file;
    std::getline(in >> std::ws, file);
    if (verb != "ADD" || file.empty()) return {Status::Refused, "ADD <digest> <file>, SET <digest>:<strength>,..., DROP <digest>"};
    e_.ple_packs_.add(table, digest, file);
    reply = "OK reading " + name;
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
