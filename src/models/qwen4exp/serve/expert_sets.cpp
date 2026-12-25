// src/models/qwen4exp/serve/expert_sets.cpp - the `EXPERTS` commands and the slots' side of the expert sets (expert_sets.hpp):
//
//   EXPERTS                         -> EXPERTS {"layers":48,"experts":512,"places":15,"sets":[{"digest":"..","fewest":256}]}
//   EXPERTS ADD <digest> <file>     -> EXPERTS OK ..     the file: layers x experts bytes, 1 = kept
//   EXPERTS DROP <digest>           -> EXPERTS OK ..     a reply that runs with it goes on; its place is given again once no slot names it
//                                      or  ERR EXPERTS: <why>
#include "expert_sets.hpp"

#include "basalt/model/ple_packs.hpp"
#include "engine.hpp"
#include "session.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

Result Session::set_expert_set(uint64_t digest) {
    const int i = e_.expert_sets_.find(digest);
    if (i < 0) return {Status::Refused, "experts: the set is not loaded"};
    for (size_t k = 0; k <= e_.stages.size(); ++k) e_.stage_state(k, b_).experts = (uint8_t) i;
    if ((size_t) b_ < e_.rviews.size()) e_.rviews[(size_t) b_].experts = (uint8_t) i;
    e_.loop_flags(b_);
    return {};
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
        reply = "{\"layers\":" + std::to_string(L) + ",\"experts\":" + std::to_string(E) + ",\"places\":" + std::to_string(basalt::kernels::kExpertSets) + ",\"sets\":[";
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
    for (size_t b = 0; b < std::max<size_t>(e_.bslot_ss.size(), 1); ++b) named[e_.stage_state(0, (int) b).experts] = true;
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
