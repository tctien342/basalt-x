// src/models/qwen4exp/serve/ple_packs.hpp - the knowledge packs an engine holds (kernels/ple_pack.hpp) and the sets made of them.
//
// Every call is the engine thread's.  Files are read and sets are mixed on threads of their own: a window or a prompt never waits for
// one, except the admission of a request whose set is still being made (the server asks for a set before it lets an alias use it).
#pragma once

#include "basalt/models/qwen4exp/kernels/ple_pack.hpp"

#include <future>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels {
struct PleConsts;
}

namespace basalt::models::qwen4exp::serve {

class PlePacks {
public:
    using Set = std::shared_ptr<const basalt::kernels::PlePackSet>;
    using Uses = std::vector<basalt::model::PlePackUse>;

    /// Starts reading `file` as the pack `digest`; one that is there (or being read) stays, one that failed is read again.
    void add(basalt::kernels::PleTable& table, uint64_t digest, const std::string& file);
    /// Forgets the pack and the sets with it; a slot that still reads one keeps it alive until its next request.
    bool drop(uint64_t digest);
    /// Starts mixing the set, unless it is there.  False with the reason when a pack of it was never added.
    bool prepare(basalt::kernels::PleTable& table, const Uses& uses, std::string& err);
    /// The set, prepared if it is not and waited for; null with the reason.
    Set get(basalt::kernels::PleTable& table, const Uses& uses, std::string& err);
    /// `{"table":...,"packs":[...],"sets":[...]}` for the server.
    std::string status(basalt::kernels::PleTable& table, const basalt::kernels::PleConsts& consts);

private:
    template <class T>
    struct Made {   // a finished job: what it made, or why not
        std::shared_ptr<const T> it;
        std::string err;
    };
    using Pack = std::shared_future<Made<basalt::kernels::PlePack>>;
    using Mixed = std::shared_future<Made<basalt::kernels::PlePackSet>>;
    struct SetRow {
        Uses uses;
        Mixed set;
    };
    static constexpr size_t kSetsKept = 16;    // the least recently used goes first

    std::map<uint64_t, Pack> packs_;
    std::list<SetRow> sets_;                   // most recently used first
    std::string identity_;                     // the table's, read once
};

}  // namespace basalt::models::qwen4exp::serve
