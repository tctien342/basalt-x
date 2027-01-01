// src/models/qwen4exp/load/repeats.cpp - see repeats.hpp.
#include "repeats.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

std::vector<int32_t> repeated_rows(const basalt::core::ModelGeometry& g, const basalt::kernels::cpu::ExpertLayout& lay) {
    if (g.runs_made < 2 || !lay.native || lay.n_layers != g.n_layers) return {};
    std::vector<int32_t> rows((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const int64_t r = g.run_of(l) > 0 ? g.run_first + (l - g.run_first) % g.run_len : l;
        rows[(size_t) l] = (int32_t) r;
        const auto &a = lay.fmt[(size_t) l], &b = lay.fmt[(size_t) r];
        if (lay.has_per_expert(l) || lay.has_per_expert(r) || lay.blob_bytes(l) != lay.blob_bytes(r) || a.gu_type != b.gu_type || a.up_type != b.up_type ||
            a.d_type != b.d_type || a.bytes != b.bytes || a.swiglu_limit != b.swiglu_limit)
            return {};
    }
    return rows;
}

namespace {
// What a result is about: the pack's experts as their writer hashed them, the file they stand in, and the layers.
std::string about(const basalt::core::ModelFile& pack, const std::vector<int32_t>& rows) {
    const auto* s = pack.find("experts");
    basalt::platform::FileIdentity id;
    const int fd = s != nullptr ? basalt::platform::open_fd_utf8(s->path) : -1;
    const bool known = fd >= 0 && basalt::platform::file_identity(fd, id);
    if (fd >= 0) basalt::platform::close_fd(fd);
    if (!known || std::all_of(s->sha256.begin(), s->sha256.end(), [](uint8_t b) { return b == 0; })) return {};
    std::string out = "basalt-repeats 1 ";
    for (const uint8_t b : s->sha256) { out += "0123456789abcdef"[b >> 4]; out += "0123456789abcdef"[b & 15]; }
    out += " " + std::to_string(s->bytes) + " " + std::to_string(id.bytes) + " " + std::to_string(id.mtime_ns);
    for (size_t l = 0; l < rows.size(); ++l)
        if (rows[l] != (int32_t) l) out += " " + std::to_string(l) + "=" + std::to_string(rows[l]);
    return out;
}

std::string first_line(const std::string& file) {
    std::ifstream f(file);
    std::string line;
    std::getline(f, line);
    return line;
}
}  // namespace

SameExperts compare_repeats(const basalt::core::ModelFile& pack, const std::vector<int32_t>& rows, const std::atomic<bool>& stop,
                            const std::function<bool()>& busy) {
    const basalt::kernels::cpu::ExpertLayout lay = basalt::kernels::cpu::expert_layout();   // a copy: std::exit destroys the process's own beside this thread
    const auto* s = pack.find("experts");
    const int fd = s != nullptr ? basalt::platform::open_fd_utf8(s->path) : -1;
    if (fd < 0) return SameExperts::Unknown;
    constexpr uint64_t kStep = 8ull << 20;
    std::vector<uint8_t> a((size_t) kStep), b((size_t) kStep);
    SameExperts out = SameExperts::Yes;
    for (size_t l = 0; out == SameExperts::Yes && l < rows.size(); ++l) {
        if (rows[l] == (int32_t) l) continue;
        const uint64_t at = s->offset + lay.layer_offset((int64_t) l), from = s->offset + lay.layer_offset(rows[l]), all = lay.layer_total_bytes((int64_t) l);
        for (uint64_t done = 0; out == SameExperts::Yes && done < all; done += kStep) {
            const uint64_t n = std::min(kStep, all - done);
            while (!stop.load() && busy && busy()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (stop.load() || !basalt::platform::pread_all(fd, a.data(), n, from + done) || !basalt::platform::pread_all(fd, b.data(), n, at + done))
                out = SameExperts::Unknown;
            else if (std::memcmp(a.data(), b.data(), (size_t) n) != 0)
                out = SameExperts::No;
            basalt::platform::advise_dontneed(fd, at + done, n);   // (the replies' own pages stay: theirs are mapped)
        }
    }
    basalt::platform::close_fd(fd);
    return out;
}

bool write_repeats(const std::string& file, const basalt::core::ModelFile& pack, const std::vector<int32_t>& rows, bool same) {
    const std::string what = about(pack, rows);
    if (what.empty()) return false;
    { std::ofstream f(file + ".tmp", std::ios::trunc); f << what << (same ? " same" : " differ") << "\n"; f.close(); if (!f) return false; }
    std::error_code ec;
    std::filesystem::rename(file + ".tmp", file, ec);
    return !ec;
}

void share_repeats(const basalt::core::ModelFile& pack, const basalt::core::ModelGeometry& g, const std::string& file) {
    const std::vector<int32_t> rows = repeated_rows(g, basalt::kernels::cpu::expert_layout());
    if (rows.empty() || file.empty() || basalt::core::exp_flag("share_experts", 1) == 0) return;
    const std::string what = about(pack, rows);
    if (what.empty() || first_line(file) != what + " same") return;
    basalt::kernels::cpu::expert_layout_share(rows);
    basalt::log::info("basalt generate", "layers %lld to %lld use the experts of layers %lld to %lld: one place for the same bytes",
                      (long long) (g.run_first + g.run_len), (long long) (g.run_first + g.run_len * g.runs_made - 1), (long long) g.run_first,
                      (long long) (g.run_first + g.run_len - 1));
}

RepeatsCheck::RepeatsCheck(const basalt::core::ModelFile& pack, const basalt::core::ModelGeometry& g, const std::string& file, std::function<bool()> busy) {
    const std::vector<int32_t> rows = repeated_rows(g, basalt::kernels::cpu::expert_layout());
    if (rows.empty() || file.empty()) return;
    const std::string what = about(pack, rows);
    if (what.empty() || first_line(file).rfind(what + " ", 0) == 0) return;
    work_ = std::thread([this, &pack, rows, file, busy = std::move(busy)] {
        basalt::platform::low_priority_thread_io();
        const auto t0 = std::chrono::steady_clock::now();
        const SameExperts same = compare_repeats(pack, rows, stop_, busy);
        if (same == SameExperts::Unknown) return;
        const bool kept = write_repeats(file, pack, rows, same == SameExperts::Yes);
        basalt::log::info("basalt serve", "the repeated layers' experts are %s (read in %.0f s, the waits for replies with it)%s", same == SameExperts::Yes ? "the same" : "not the same",
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                          !kept ? ": not noted" : same == SameExperts::Yes ? ": the next start keeps them once" : "");
    });
}

RepeatsCheck::~RepeatsCheck() {
    stop_ = true;
    if (work_.joinable()) work_.join();
}

}  // namespace basalt::models::qwen4exp
