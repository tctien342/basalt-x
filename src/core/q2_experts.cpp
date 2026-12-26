// src/core/q2_experts.cpp - see basalt/core/q2_experts.hpp.
#include "basalt/core/q2_experts.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace basalt::core {
using namespace basalt::kernels::cpu;

namespace {
constexpr int kQ2 = 42;   // ggml's Q2_0
constexpr uint64_t kPage = basalt::platform::DirectFile::alignment();
// the places page-locked at once: a whole number of pages for any place of a multiple of 64 bytes, so no copy lies in two parts
constexpr int64_t kLinkSlots = 768;

struct HeatHead { char magic[8] = {'Q', '2', 'H', 'E', 'A', 'T', '0', '1'}; uint64_t size = 0, hash = 0; int64_t n = 0; };

// SwiGLU rows [0, rows) of one expert for nt inputs
void gu_rows(const NativeFmt& f, const uint8_t* blob, const float* x, int nt, int rows, std::vector<float>& out) {
    out.assign((size_t) (nt * f.n_ff), 0.0f);
    std::vector<float*> to((size_t) nt);
    for (int t = 0; t < nt; ++t) to[(size_t) t] = out.data() + (size_t) t * f.n_ff;
    if (q2_native_kernels(f.gu_type)) {
        std::vector<ActQ> a((size_t) nt);
        std::vector<const ActQ*> ap((size_t) nt);
        for (int t = 0; t < nt; ++t) { act_quant_any(x + (size_t) t * f.n_embd, (int) f.n_embd, a[(size_t) t]); ap[(size_t) t] = &a[(size_t) t]; }
        std::vector<float> up(out.size());
        std::vector<float*> uo((size_t) nt);
        for (int t = 0; t < nt; ++t) uo[(size_t) t] = up.data() + (size_t) t * f.n_ff;
        q2_rows_any(blob, f.gu_row, (int) (f.n_embd / 64), ap.data(), nt, to.data(), 0, rows);
        q2_rows_any(blob + f.up_off, f.gu_row, (int) (f.n_embd / 64), ap.data(), nt, uo.data(), 0, rows);
        const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r) to[(size_t) t][r] = swiglu(glu, to[(size_t) t][r], uo[(size_t) t][r]);
        return;
    }
    const size_t stride = native_act_stride();
    std::vector<uint8_t> act((size_t) nt * stride + 64);
    uint8_t* const at = (uint8_t*) (((uintptr_t) act.data() + 63) / 64 * 64);
    std::vector<const void*> ap((size_t) nt);
    for (int t = 0; t < nt; ++t) { native_quant_act(f, x + (size_t) t * f.n_embd, at + (size_t) t * stride); ap[(size_t) t] = at + (size_t) t * stride; }
    native_gu_rows(f, blob, ap.data(), nt, to.data(), 0, rows);
}
}  // namespace

// The three ranges of an expert through unbuffered reads: nothing of the file stays in the file cache.
class ExpertReader {
public:
    ~ExpertReader() { if (buf_ != nullptr) basalt::platform::DirectFile::free_aligned(buf_); }
    bool open(const std::string& path, size_t part, std::string& err) {
        room_ = (part + 2 * kPage - 1) / kPage * kPage;
        buf_ = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(3 * room_);
        if (buf_ == nullptr) { err = "no memory for the reads"; return false; }
        return file_.open(path, err, 3);
    }
    bool read(const uint64_t (&at)[3], const size_t (&bytes)[3], uint8_t* const (&to)[3], std::string& err) {
        for (int p = 0; p < 3; ++p) {
            const uint64_t lo = at[p] / kPage * kPage, hi = (at[p] + bytes[p] + kPage - 1) / kPage * kPage;
            if (!file_.submit(lo, buf_ + (size_t) p * room_, (uint32_t) (hi - lo), (uint64_t) p, err)) return false;
        }
        for (int left = 3; left > 0;) {
            basalt::platform::Completion c[3];
            const int n = file_.wait(c, 3, -1);
            for (int i = 0; i < n; ++i) {
                if (c[i].tag > 2) continue;
                --left;
                const int p = (int) c[i].tag;
                const uint64_t skip = at[p] % kPage;
                if (!c[i].ok || c[i].bytes < skip + bytes[p]) { if (err.empty()) err = c[i].ok ? "the file ends early" : basalt::platform::os_error_text(c[i].os_error); continue; }
                std::memcpy(to[p], buf_ + (size_t) p * room_ + skip, bytes[p]);
            }
        }
        return err.empty();
    }
private:
    basalt::platform::DirectFile file_;
    uint8_t* buf_ = nullptr;
    size_t room_ = 0;
};

Q2Experts::~Q2Experts() {
    { std::lock_guard<std::mutex> l(m_); quit_ = true; }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    unlink();
}

bool Q2Experts::read_layout(const std::string& path, std::string& err) {
    const ExpertLayout& lay = expert_layout();
    n_layers_ = (int64_t) lay.fmt.size();
    n_expert_ = lay.n_expert;
    if (!lay.native || n_layers_ < 1) { err = "it needs a native pack"; return false; }
    try {
        const basalt::GgufFile f(path);
        source_size_ = f.file_size();
        for (int64_t l = 0; l < n_layers_; ++l) {
            const NativeFmt& own = lay.fmt[(size_t) l];
            NativeFmt q;
            if (!native_fmt(kQ2, kQ2, own.n_embd, own.n_ff, q, err, own.swiglu_limit)) return false;
            q.gate_softcap = own.gate_softcap; q.up_softcap = own.up_softcap; q.gelu = own.gelu;
            if (l > 0 && q.bytes != fmt_[0].bytes) { err = "the layers' experts differ in size"; return false; }
            fmt_.push_back(q);
            const char* const names[3] = {"gate", "up", "down"};
            for (int p = 0; p < 3; ++p) {
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + names[p] + "_exps.weight";
                const auto* t = f.find(name);
                const std::vector<uint64_t> want = {(uint64_t) (p < 2 ? own.n_embd : own.n_ff), (uint64_t) (p < 2 ? own.n_ff : own.n_embd), (uint64_t) n_expert_};
                if (t == nullptr || (int) t->type != kQ2 || t->shape != want) { err = name + " is missing, not Q2_0 or of another shape"; return false; }
                at_.push_back(f.data_start() + t->offset);
            }
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    // the file's head names every tensor: a cheap mark of which file the wants were counted for
    std::vector<uint8_t> head(4 << 20);
    FILE* const in = std::fopen(path.c_str(), "rb");
    const size_t got = in != nullptr ? std::fread(head.data(), 1, head.size(), in) : 0;
    if (in != nullptr) std::fclose(in);
    source_hash_ = 14695981039346656037ull;
    for (size_t i = 0; i < got; ++i) source_hash_ = (source_hash_ ^ head[i]) * 1099511628211ull;
    return got > 0;
}

bool Q2Experts::read_expert(ExpertReader& in, int32_t key, uint8_t* slot, std::string& err) const {
    const int64_t l = key / n_expert_, e = key % n_expert_;
    const NativeFmt& f = fmt_[(size_t) l];
    const size_t gu = f.gu_row * (size_t) f.n_ff, down = f.d_row * (size_t) f.n_embd;
    const uint64_t* const a = &at_[(size_t) l * 3];
    return in.read({a[0] + (uint64_t) e * gu, a[1] + (uint64_t) e * gu, a[2] + (uint64_t) e * down}, {gu, gu, down}, {slot, slot + f.up_off, slot + f.down_off}, err);
}

// A few copies against every expert of their layer in the pack: the same rows on the same inputs must agree best with the expert of the same number.
bool Q2Experts::same_model(ExpertSource& pack, std::string& err) const {
    constexpr int kInputs = 4, kRows = 64, kEach = 8;
    ExpertReader in;
    if (!in.open(path_, fmt_[0].gu_row * (size_t) fmt_[0].n_ff, err)) return false;
    std::mt19937 rng(7);
    std::vector<uint8_t> copy(slot_bytes_ + 64), whole((size_t) expert_layout().max_blob);
    uint8_t* const slot = (uint8_t*) (((uintptr_t) copy.data() + 63) / 64 * 64);
    for (const int64_t l : {(int64_t) 0, n_layers_ / 2 - 1, n_layers_ - 1}) {
        const NativeFmt& own = expert_layout().fmt[(size_t) l];
        std::vector<float> x((size_t) (kInputs * own.n_embd));
        for (float& v : x) v = std::normal_distribution<float>()(rng);
        std::vector<std::vector<float>> of((size_t) n_expert_);
        for (int64_t e = 0; e < n_expert_; ++e) {
            const uint8_t* b = pack.resident_blob(l, e);
            if (b == nullptr) { if (!pack.copy_blob(l, e, whole.data())) { err = "the pack's experts cannot be read"; return false; } b = whole.data(); }
            gu_rows(own, b, x.data(), kInputs, kRows, of[(size_t) e]);
        }
        for (int i = 0; i < kEach; ++i) {
            const int64_t e = (int64_t) (rng() % (uint64_t) n_expert_);
            if (!read_expert(in, (int32_t) (l * n_expert_ + e), slot, err)) return false;
            std::vector<float> mine;
            gu_rows(fmt_[(size_t) l], slot, x.data(), kInputs, kRows, mine);
            int64_t best = -1;
            double top = -2;
            for (int64_t o = 0; o < n_expert_; ++o) {
                double ab = 0, aa = 0, bb = 0;
                for (size_t k = 0; k < mine.size(); ++k) { ab += (double) mine[k] * of[(size_t) o][k]; aa += (double) mine[k] * mine[k]; bb += (double) of[(size_t) o][k] * of[(size_t) o][k]; }
                const double c = ab / std::sqrt(aa * bb + 1e-30);
                if (c > top) { top = c; best = o; }
            }
            if (best != e || top < 0.5) {
                char t[160];
                std::snprintf(t, sizeof t, "expert %lld of layer %lld is nearest to the pack's expert %lld (%.2f): another model or another order", (long long) e, (long long) l, (long long) best, top);
                err = t;
                return false;
            }
        }
    }
    return true;
}

bool Q2Experts::open(const Options& o, ExpertSource& pack, std::string& err) {
    path_ = o.path; heat_path_ = o.heat_path; freeze_ = o.freeze;
    if (!q2_native_kernels(kQ2)) { err = "this CPU has no kernel for Q2_0"; return false; }
    if (!read_layout(o.path, err)) return false;
    slot_bytes_ = (fmt_[0].bytes + 63) / 64 * 64;
    const int64_t all = n_layers_ * n_expert_;
    n_slots_ = std::min<int64_t>(all, (int64_t) (o.gib * 1073741824.0 / (double) slot_bytes_));
    if (n_slots_ < 1 && o.gib > 0) { err = "no room for one expert"; return false; }
    if (!same_model(pack, err)) return false;
    if (n_slots_ > 0 && (!ram_.allocate((uint64_t) n_slots_ * slot_bytes_, false, false) || ram_.data() == nullptr)) { err = "no memory for the copies"; return false; }
    base_ = (uint8_t*) ram_.data();
    map_.assign((size_t) all, -1);
    owner_.assign((size_t) n_slots_, -1);
    heat_.assign((size_t) all, 0.0);
    for (int64_t s = n_slots_; s-- > 0;) free_.push_back((int32_t) s);
    stats.places = (uint64_t) n_slots_;
    if (FILE* const f = heat_path_.empty() ? nullptr : std::fopen(heat_path_.c_str(), "rb")) {
        HeatHead h;
        std::vector<double> v((size_t) all);
        if (std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, HeatHead().magic, sizeof h.magic) == 0 && h.size == source_size_ && h.hash == source_hash_ &&
            h.n == all && std::fread(v.data(), sizeof(double), v.size(), f) == v.size())
            heat_ = std::move(v);
        std::fclose(f);
    }
    std::vector<std::pair<double, int32_t>> hot;
    for (int64_t k = 0; k < all; ++k) if (heat_[(size_t) k] > 0) hot.push_back({heat_[(size_t) k], (int32_t) k});
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::vector<Load> first;
    for (const auto& [h, k] : hot) { if (free_.empty()) break; first.push_back({free_.back(), k}); free_.pop_back(); }
    const size_t n = first.size();
    on_ = started_ = true;
    thread_ = std::thread([this, path = o.path, share = o.node_share] { run(path, share); });
    hand_out(std::move(first));
    if (freeze_) { while (state_.load(std::memory_order_acquire) == kBusy) std::this_thread::sleep_for(std::chrono::milliseconds(5)); take_in(); }
    basalt::log::info("basalt", "Q2_0 copies of missed experts: %lld places in %.1f GiB, %zu wanted before, from %s", (long long) n_slots_,
                      (double) n_slots_ * (double) slot_bytes_ / 1073741824.0, n, o.path.c_str());
    return on_;
}

void Q2Experts::hand_out(std::vector<Load> loads) {
    if (loads.empty()) return;
    { std::lock_guard<std::mutex> l(m_); round_ = std::move(loads); state_.store(kBusy, std::memory_order_release); }
    cv_.notify_all();
}

void Q2Experts::take_in() {
    const int st = state_.load(std::memory_order_acquire);
    if (st == kFailed) { stop(fail_); return; }
    if (st != kDone) return;
    for (const Load& l : round_) { map_[(size_t) l.key] = l.slot; owner_[(size_t) l.slot] = l.key; }
    stats.loaded += round_.size();
    stats.held += round_.size();
    round_.clear();
    state_.store(kIdle, std::memory_order_relaxed);
}

void Q2Experts::stop(const std::string& why) {
    if (!on_) return;
    on_ = false;
    std::fill(map_.begin(), map_.end(), -1);
    stats.held = 0;
    basalt::log::warn("basalt", "Q2_0 copies of missed experts are off, the pack's own weights serve every miss: %s", why.c_str());
}

Q2Read::Q2Read(Q2Experts& q) : q_(q) {
    std::lock_guard<std::mutex> l(q.use_);
    ++q.reads_;
    on_ = q.on_;
    if (on_ && !q.link_asked_) {
        q.link_asked_ = true;
        { std::lock_guard<std::mutex> m(q.m_); q.link_open_.store(true); }
        q.cv_.notify_all();
    }
}

Q2Read::~Q2Read() {
    std::lock_guard<std::mutex> l(q_.use_);
    --q_.reads_;
    q_.stats.read_missed += wants_.size();
    q_.stats.read_used += used_;
    q_.handed_.insert(q_.handed_.end(), wants_.begin(), wants_.end());
}

// Page-locks the next part of the copies.
void Q2Experts::link_part() {
    std::lock_guard<std::mutex> l(link_);
    if (!link_open_.load()) return;   // (taken back meanwhile)
    if (linked_slots_ >= n_slots_) { link_open_.store(false); return; }
    const int64_t n = std::min(kLinkSlots, n_slots_ - linked_slots_);
    std::string note;
    if (!hold_ram(base_ + (size_t) linked_slots_ * slot_bytes_, (uint64_t) n * slot_bytes_, note)) {
        link_open_.store(false);
        basalt::log::warn("basalt", "the Q2_0 copies are not page-locked (%lld of %lld places are): the cards read the pack's own weights for the others (%s)",
                          (long long) linked_slots_, (long long) n_slots_, note.c_str());
        return;
    }
    linked_slots_ += n;
    linked_.store(base_ + (size_t) linked_slots_ * slot_bytes_, std::memory_order_release);
    if (linked_slots_ == n_slots_) basalt::log::info("basalt", "the Q2_0 copies are page-locked: the cards read them over their links");
}

void Q2Experts::unlink() {
    std::lock_guard<std::mutex> l(link_);
    link_open_.store(false);
    linked_.store(nullptr, std::memory_order_release);
    for (int64_t s = 0; s < linked_slots_; s += kLinkSlots) release_ram(base_ + (size_t) s * slot_bytes_, (uint64_t) std::min(kLinkSlots, linked_slots_ - s) * slot_bytes_);
    linked_slots_ = 0;
    std::lock_guard<std::mutex> u(use_);
    link_asked_ = false;
}

void Q2Experts::window(const std::function<bool(int64_t, int64_t)>& on_card) {
    std::lock_guard<std::mutex> use(use_);
    if (reads_ > 0) return;
    take_in();
    const std::vector<int32_t> handed = std::exchange(handed_, {});
    if (!on_ || freeze_) return;
    for (const int32_t k : handed) heat_[(size_t) k] += unit_;
    unit_ *= std::exp2(1.0 / kHalfWindows);
    if (unit_ > 1e9) { for (double& h : heat_) h /= unit_; unit_ = 1; }
    ++windows_;
    if (state_.load(std::memory_order_relaxed) != kIdle || windows_ % (free_.empty() ? kRoundWindows : kRoundWindows / 8) != 0) return;
    const size_t most = free_.empty() ? kRoundLoads : std::min<size_t>(kFillLoads, free_.size());
    std::vector<std::pair<double, int32_t>> in;
    for (size_t k = 0; k < heat_.size(); ++k)
        if (heat_[k] > 0 && map_[k] < 0 && !on_card((int64_t) k / n_expert_, (int64_t) k % n_expert_)) in.push_back({heat_[k], (int32_t) k});
    const size_t n = std::min(most, in.size());
    std::partial_sort(in.begin(), in.begin() + (std::ptrdiff_t) n, in.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Load> loads;
    if (!free_.empty()) {
        for (size_t i = 0; i < n; ++i) { loads.push_back({free_.back(), in[i].second}); free_.pop_back(); }
    } else {
        std::vector<std::pair<double, int32_t>> out;   // what a card took over leaves first
        for (size_t s = 0; s < owner_.size(); ++s) {
            const int32_t k = owner_[s];
            out.push_back({on_card(k / n_expert_, k % n_expert_) ? 0.0 : heat_[(size_t) k], (int32_t) s});
        }
        std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) std::min(n, out.size()), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < std::min(n, out.size()) && in[i].first > kMargin * out[i].first; ++i) {
            const int32_t s = out[i].second;
            map_[(size_t) owner_[(size_t) s]] = -1;   // (nothing computes from it: the windows before this one are done)
            owner_[(size_t) s] = -1;
            --stats.held;
            loads.push_back({s, in[i].second});
        }
    }
    hand_out(std::move(loads));
}

void Q2Experts::run(const std::string& path, double node_share) {
    ExpertReader in;
    std::string err;
    bool ok = in.open(path, fmt_[0].gu_row * (size_t) fmt_[0].n_ff, err);
    const std::vector<basalt::platform::MemoryNode> nodes = basalt::platform::memory_nodes();
    if (ok && node_share > 0 && nodes.size() == 2) {   // the rows where the pool's threads that compute them are
        std::vector<RamSpan> spans[2];
        const NativeFmt& f = fmt_[0];
        for (int64_t s = 0; s < n_slots_; ++s) {
            uint8_t* const b = base_ + (size_t) s * slot_bytes_;
            const auto add = [&](uint8_t* p, size_t row, int64_t rows) {
                const size_t cut = (size_t) ExpertPool::node_rows((int) rows, node_share) * row;
                spans[0].push_back({p, cut});
                spans[1].push_back({p + cut, (size_t) rows * row - cut});
            };
            add(b, f.gu_row, f.n_ff); add(b + f.up_off, f.up_row, f.n_ff); add(b + f.down_off, f.d_row, f.n_embd);
        }
        uint64_t on_node[2] = {0, 0};
        if (!place_ram(nodes, spans, on_node)) basalt::log::warn("basalt", "the Q2_0 copies' rows are not all on their NUMA node");
    }
    for (;;) {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return quit_ || link_open_.load() || state_.load(std::memory_order_relaxed) == kBusy; });
        if (quit_) return;
        if (state_.load(std::memory_order_relaxed) != kBusy) {   // (a round of copies goes first)
            l.unlock();
            link_part();
            continue;
        }
        const std::vector<Load> loads = round_;
        l.unlock();
        for (size_t i = 0; ok && i < loads.size(); ++i) {
            ok = read_expert(in, loads[i].key, base_ + (size_t) loads[i].slot * slot_bytes_, err);
            if (std::lock_guard<std::mutex> q(m_); quit_) return;
        }
        if (!ok) { fail_ = "reading " + path + ": " + err; state_.store(kFailed, std::memory_order_release); return; }
        state_.store(kDone, std::memory_order_release);
    }
}

void Q2Experts::save() const {
    if (!on_ || heat_path_.empty() || freeze_) return;
    HeatHead h;
    h.size = source_size_; h.hash = source_hash_; h.n = (int64_t) heat_.size();
    std::vector<double> v = heat_;
    for (double& x : v) x /= unit_;
    const std::string tmp = heat_path_ + ".tmp";
    FILE* const f = std::fopen(tmp.c_str(), "wb");
    bool ok = f != nullptr && std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(v.data(), sizeof(double), v.size(), f) == v.size();
    ok = (f == nullptr || std::fclose(f) == 0) && ok;
    if (!ok || std::rename(tmp.c_str(), heat_path_.c_str()) != 0) basalt::log::warn("basalt", "what the Q2_0 copies are wanted for was not saved to %s", heat_path_.c_str());
}

}  // namespace basalt::core
