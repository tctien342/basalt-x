// src/models/qwen4exp/load/repeats.cpp - see repeats.hpp.
#include "repeats.hpp"

#include "basalt/log.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {

struct Bytes {
    const uint8_t* p = nullptr;
    uint64_t n = 0;
    uint32_t type = 0;
    std::vector<uint64_t> shape;
    bool operator==(const Bytes& o) const { return type == o.type && shape == o.shape && n == o.n && std::memcmp(p, o.p, (size_t) n) == 0; }
};

}  // namespace

void find_runs(const basalt::GgufFile& f, basalt::core::ModelGeometry& g) {
    g.run_first = g.run_len = 0;
    g.runs_made = 0;
    // each layer's tensors by their name in the layer
    std::vector<std::map<std::string, Bytes>> at((size_t) g.n_layers);
    for (const basalt::TensorInfo& t : f.tensors()) {
        if (t.name.rfind("blk.", 0) != 0) continue;
        char* end = nullptr;
        const long l = std::strtol(t.name.c_str() + 4, &end, 10);
        if (end == nullptr || *end != '.' || l < 0 || l >= g.n_layers) continue;
        int elems = 0, bytes = 0;
        const uint64_t room = f.file_size() - f.data_start();
        if (!basalt::block_geometry(t, elems, bytes) || t.elements() % (uint64_t) elems != 0) return;
        Bytes b{nullptr, t.elements() / (uint64_t) elems * (uint64_t) bytes, t.type, t.shape};
        if (t.offset > room || b.n > room - t.offset) return;
        b.p = f.tensor_data(t);
        at[(size_t) l].emplace(end + 1, b);
    }
    // the first layer each layer is a copy of, itself when of none
    std::vector<int64_t> same((size_t) g.n_layers);
    int64_t first = -1, len = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        same[(size_t) l] = l;
        for (int64_t m = 0; m < l && same[(size_t) l] == l; ++m)
            if (same[(size_t) m] == m && !at[(size_t) l].empty() && at[(size_t) l] == at[(size_t) m]) same[(size_t) l] = m;
        if (first < 0 && same[(size_t) l] != l) { first = same[(size_t) l]; len = l - first; }
    }
    if (first < 0) return;
    int64_t end = first + len;
    while (end < g.n_layers && same[(size_t) end] == first + (end - first) % len) ++end;
    bool one = (end - first) % len == 0;
    for (int64_t l = end; l < g.n_layers; ++l) one = one && same[(size_t) l] == l;
    const int64_t made = (end - first) / len;
    if (!one || made > basalt::core::ModelGeometry::kMaxRuns) {
        basalt::log::info("basalt generate", "layers repeat in the pack, not as one block: they run as they stand");
        return;
    }
    g.run_first = first;
    g.run_len = len;
    g.runs_made = (int) made;
    basalt::log::info("basalt generate", "layers %lld to %lld stand %lld times in the pack: a request may run fewer (runs=1 .. %lld)",
                      (long long) first, (long long) (first + len - 1), (long long) made, (long long) made);
}

}  // namespace basalt::models::qwen4exp
