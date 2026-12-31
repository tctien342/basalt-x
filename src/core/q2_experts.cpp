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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace basalt::core {
using namespace basalt::kernels::cpu;

namespace {
constexpr int kQ2 = 42;   // ggml's Q2_0
constexpr uint64_t kPage = basalt::platform::DirectFile::alignment();

// The CPU time a copy saves by the pack's gate/up type, in the units of cpu_expert_cost: the pool took 20 us for a copy and 36 for an IQ4_XS expert
// (one token).  0: that type is not measured.
double saved_time(int gu_type) {
    const double own = cpu_expert_cost(gu_type), copy = cpu_expert_cost(23) * 20.0 / 36.0;
    return own > copy ? own - copy : 0;
}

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

// The three ranges of each expert through unbuffered reads: nothing of the file stays in the file cache.
class ExpertReader {
public:
    static constexpr int kExperts = 2;   ///< read at once: what is out when the n-gram table's reads come is soon done (give_way), at 1.2 GB/s
    struct Part { uint64_t at; size_t bytes; uint8_t* to; };
    ~ExpertReader() { if (buf_ != nullptr) basalt::platform::DirectFile::free_aligned(buf_); }
    bool open(const std::string& path, size_t part, std::string& err) {
        room_ = (part + 2 * kPage - 1) / kPage * kPage;
        buf_ = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(3 * kExperts * room_);
        if (buf_ == nullptr) { err = "no memory for the reads"; return false; }
        return file_.open(path, err, 3 * kExperts);
    }
    /// At most 3 x kExperts parts.  Every read that was queued has ended when it returns.
    bool read(const std::vector<Part>& parts, std::string& err) {
        int left = 0;
        for (const Part& p : parts) {
            const uint64_t lo = p.at / kPage * kPage, hi = (p.at + p.bytes + kPage - 1) / kPage * kPage;
            if (!file_.submit(lo, buf_ + (size_t) left * room_, (uint32_t) (hi - lo), (uint64_t) left, err)) break;
            ++left;
        }
        while (left > 0) {
            basalt::platform::Completion c[8];
            const int n = file_.wait(c, 8, -1);
            for (int i = 0; i < n; ++i) {
                if (c[i].tag >= parts.size()) continue;
                --left;
                const Part& p = parts[(size_t) c[i].tag];
                const uint64_t skip = p.at % kPage;
                if (!c[i].ok || c[i].bytes < skip + p.bytes) { if (err.empty()) err = c[i].ok ? "the file ends early" : basalt::platform::os_error_text(c[i].os_error); continue; }
                std::memcpy(p.to, buf_ + (size_t) c[i].tag * room_ + skip, p.bytes);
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

bool Q2Experts::read_experts(ExpertReader& in, const Load* loads, int n, uint8_t* base, std::string& err) const {
    std::vector<ExpertReader::Part> parts;
    for (int i = 0; i < n; ++i) {
        const int64_t l = loads[i].key / n_expert_;
        const uint64_t e = (uint64_t) (loads[i].key % n_expert_);
        const NativeFmt& f = fmt_[(size_t) l];
        const size_t gu = f.gu_row * (size_t) f.n_ff, down = f.d_row * (size_t) f.n_embd;
        const uint64_t* const a = &at_[(size_t) l * 3];
        uint8_t* const to = base + (size_t) loads[i].slot * slot_bytes_;
        parts.push_back({a[0] + e * gu, gu, to});
        parts.push_back({a[1] + e * gu, gu, to + f.up_off});
        parts.push_back({a[2] + e * down, down, to + f.down_off});
    }
    return in.read(parts, err);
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
            const Load one{0, (int32_t) (l * n_expert_ + e)};
            if (!read_experts(in, &one, 1, slot, err)) return false;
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

// The places `gib` has room for: whole parts, or every expert.
int64_t Q2Experts::slots_for(double gib) const {
    const double places = gib * 1073741824.0 / (double) slot_bytes_;
    return places >= (double) all_ ? all_ : (int64_t) places / kPart * kPart;
}

// The most of `want` places that leave the machine its RAM (`avail` bytes are available now), with the memory of `here` of them taken already.
int64_t Q2Experts::fitting(int64_t want, int64_t here, uint64_t avail) const {
    const uint64_t keep = kept();
    if (want <= here || avail == 0) return want;   // (0: the OS does not say)
    const int64_t more = avail > keep ? (int64_t) ((avail - keep) / slot_bytes_) : 0;
    return here + more >= want ? want : (here + more) / kPart * kPart;
}

bool Q2Experts::open(const Options& o, ExpertSource& pack, std::string& err) {
    path_ = o.path; heat_path_ = o.heat_path; freeze_ = o.freeze;
    available_ = o.available; hold_ = o.hold; release_ = o.release;
    if (!q2_native_kernels(kQ2)) { err = "this CPU has no kernel for Q2_0"; return false; }
    if (!read_layout(o.path, err)) return false;
    slot_bytes_ = (fmt_[0].bytes + 63) / 64 * 64;
    all_ = n_layers_ * n_expert_;
    const int64_t asked = slots_for(o.gib);
    if (asked < 1 && o.gib > 0) { err = "no room for " + std::to_string(kPart) + " experts"; return false; }
    if (!same_model(pack, err)) return false;
    n_slots_ = fitting(asked, 0, available_());
    gib_ = o.gib;
    if (n_slots_ < asked) {
        gib_ = std::floor((double) n_slots_ * (double) slot_bytes_ / 1073741824.0);
        basalt::log::warn("basalt", "Q2_0 copies of missed experts: %.1f GiB do not fit beside what runs on this machine, they start with %.0f GiB", o.gib, gib());
    }
    // the addresses for every expert; memory comes behind them when it is first written
    if (!ram_.allocate((uint64_t) (kResizes ? all_ : std::max<int64_t>(1, n_slots_)) * slot_bytes_, false, false) || ram_.data() == nullptr) { err = "no memory for the copies"; return false; }
    base_ = (uint8_t*) ram_.data();
    target_ = backed_ = n_slots_;
    room_ = wanted_ = (uint64_t) n_slots_;
    if (o.node_share > 0) {
        nodes_ = basalt::platform::memory_nodes();
        if (nodes_.size() != 2) nodes_.clear();
        node_share_ = o.node_share;
    }
    map_.assign((size_t) all_, -1);
    owner_.assign((size_t) all_, -1);
    heat_.assign((size_t) all_, 0.0);
    saves_.clear();
    for (int64_t l = 0; l < n_layers_; ++l) saves_.push_back(o.saves ? o.saves(l) : saved_time(expert_layout().fmt[(size_t) l].gu_type));
    if (std::find(saves_.begin(), saves_.end(), 0.0) != saves_.end()) saves_.assign((size_t) n_layers_, 1.0);   // (a format without a figure: the wants alone decide)
    for (int64_t s = n_slots_; s-- > 0;) free_.push_back((int32_t) s);
    if (FILE* const f = heat_path_.empty() ? nullptr : std::fopen(heat_path_.c_str(), "rb")) {
        HeatHead h;
        std::vector<double> v((size_t) all_);
        if (std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, HeatHead().magic, sizeof h.magic) == 0 && h.size == source_size_ && h.hash == source_hash_ &&
            h.n == all_ && std::fread(v.data(), sizeof(double), v.size(), f) == v.size())
            heat_ = std::move(v);
        std::fclose(f);
    }
    std::vector<std::pair<double, int32_t>> hot;
    for (int64_t k = 0; k < all_; ++k) if (heat_[(size_t) k] > 0) hot.push_back({worth((int32_t) k), (int32_t) k});
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    if (hot.size() > free_.size()) hot.resize(free_.size());
    for (size_t i = hot.size(); i-- > 0;) first_.push_back(hot[i].second);
    const size_t n = first_.size();
    on_ = started_ = true;
    nudged_ = moving_ = true;
    thread_ = std::thread([this, path = o.path] { run(path); });
    while (freeze_ && on()) {
        { std::lock_guard<std::mutex> l(use_); if (first_.empty() && state_.load() == kIdle) break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    basalt::log::info("basalt", "Q2_0 copies of missed experts: %lld places in %.1f GiB, %zu wanted before, from %s", (long long) n_slots_,
                      (double) n_slots_ * (double) slot_bytes_ / 1073741824.0, n, o.path.c_str());
    return on();
}

Q2Experts::Stats Q2Experts::stats() const {
    const auto at = [](const std::atomic<uint64_t>& v) { return v.load(std::memory_order_relaxed); };
    const bool moving = moving_.load(std::memory_order_acquire);
    return {.missed = at(missed_), .allowed = at(allowed_), .used = at(used_), .loaded = at(loaded_), .loading = at(loading_), .held = at(held_), .room = at(room_),
            .target = at(wanted_), .linked = (uint64_t) linked_slots_.load(std::memory_order_relaxed), .read_missed = at(read_missed_), .read_used = at(read_used_), .moving = moving};
}

void Q2Experts::nudge() {
    { std::lock_guard<std::mutex> l(m_); nudged_ = true; if (!ended_) moving_ = true; }
    cv_.notify_all();
}

void Q2Experts::hand_out(std::vector<Load> loads) {
    if (loads.empty()) return;
    uint64_t reads = 0;
    for (const Load& l : loads) reads += l.from < 0;
    loading_.store(reads, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> l(m_); round_ = std::move(loads); state_.store(kBusy, std::memory_order_release); }
    nudge();
}

bool Q2Experts::take_in() {
    const int st = state_.load(std::memory_order_acquire);
    if (st == kFailed && on()) { stop(fail_); return true; }
    if (st != kDone) return false;
    uint64_t reads = 0;
    for (const Load& l : round_) {
        map_[(size_t) l.key] = l.slot;
        owner_[(size_t) l.slot] = l.key;
        if (l.from < 0) { ++reads; continue; }
        owner_[(size_t) l.from] = -1;
        free_.push_back(l.from);
    }
    add(loaded_, reads);
    add(held_, reads);
    round_.clear();
    state_.store(kIdle, std::memory_order_relaxed);
    return true;
}

void Q2Experts::stop(const std::string& why) {
    if (!on()) return;
    on_ = false;
    std::fill(map_.begin(), map_.end(), -1);
    held_ = 0;
    loading_ = 0;
    basalt::log::warn("basalt", "Q2_0 copies of missed experts are off, the pack's own weights serve every miss: %s", why.c_str());
}

// Fewer places are wanted: the copies in the places that go which are wanted more than what the others hold move there, some a round.
void Q2Experts::move_down() {
    std::vector<std::pair<double, int32_t>> in, out;   // (worth, place)
    for (int64_t s = 0; s < n_slots_; ++s) {
        const int32_t k = owner_[(size_t) s];
        if (s < target_) out.push_back({k < 0 ? -1.0 : worth(k), (int32_t) s});
        else if (k >= 0) in.push_back({worth(k), (int32_t) s});
    }
    const size_t n = std::min({(size_t) kRoundLoads, in.size(), out.size()});
    std::partial_sort(in.begin(), in.begin() + (std::ptrdiff_t) n, in.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) n, out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Load> moves;
    for (size_t i = 0; i < n && in[i].first > out[i].first; ++i) {
        const int32_t to = out[i].second, from = in[i].second;
        if (int32_t& k = owner_[(size_t) to]; k >= 0) { map_[(size_t) k] = -1; k = -1; held_.fetch_sub(1, std::memory_order_relaxed); }
        moves.push_back({to, owner_[(size_t) from], from});   // (found where it was until the round is taken in)
    }
    std::vector<uint8_t> taken((size_t) target_, 0);
    for (const Load& m : moves) taken[(size_t) m.slot] = 1;
    free_.erase(std::remove_if(free_.begin(), free_.end(), [&](int32_t s) { return s < target_ && taken[(size_t) s] != 0; }), free_.end());
    hand_out(std::move(moves));
}

// What the loader finished is taken in; then the next step of a `resize`, or of the start's reads.
bool Q2Experts::settle() {
    bool did = take_in();
    if (!on() || state_.load(std::memory_order_relaxed) != kIdle) return did;
    if (target_ < n_slots_) {
        move_down();
        if (state_.load(std::memory_order_relaxed) != kIdle) return true;
        for (int64_t s = target_; s < n_slots_; ++s)
            if (int32_t& k = owner_[(size_t) s]; k >= 0) { map_[(size_t) k] = -1; k = -1; held_.fetch_sub(1, std::memory_order_relaxed); }
        free_.erase(std::remove_if(free_.begin(), free_.end(), [this](int32_t s) { return s >= target_; }), free_.end());
        n_slots_ = target_;
        did = true;
    } else if (const int64_t n = std::min(target_, backed_); n > n_slots_) {
        for (int64_t s = n; s-- > n_slots_;) free_.push_back((int32_t) s);
        n_slots_ = n;
        did = true;
    }
    room_.store((uint64_t) n_slots_, std::memory_order_relaxed);
    if (free_.empty()) first_.clear();
    std::vector<Load> loads;
    while (!first_.empty() && !free_.empty() && loads.size() < (size_t) kRoundLoads) {
        const int32_t k = first_.back();
        first_.pop_back();
        if (map_[(size_t) k] >= 0) continue;
        loads.push_back({free_.back(), k});
        free_.pop_back();
    }
    if (!loads.empty()) { hand_out(std::move(loads)); did = true; }
    return did;
}

std::string Q2Experts::resize(double gib) {
    const uint64_t avail = available_();
    std::lock_guard<std::mutex> l(use_);
    if (!on()) return "the copies are off since a read failed; a restart brings them back";
    const int64_t want = slots_for(gib);
    if (want != target_) {
        if (freeze_) return "the copies stay as they started (--exp q2_freeze)";
        // (without two nodes a place takes its memory with its first copy: what is not held is still to come)
        const int64_t here = nodes_.empty() ? std::min<int64_t>((int64_t) held_.load(), backed_) : backed_;
        if (const int64_t fits = want > target_ ? fitting(want, here, avail) : want; fits < want) {
            char t[200];
            std::snprintf(t, sizeof t, "not enough free RAM: at most %.0f GiB of copies would fit now, with %.0f GiB left to the machine",
                          std::floor((double) std::max(fits, target_) * (double) slot_bytes_ / 1073741824.0),
                          (double) kept() / 1073741824.0);
            return t;
        }
        target_ = want;
        wanted_.store((uint64_t) want, std::memory_order_relaxed);
    }
    gib_ = gib;
    nudge();
    return {};
}

std::string Q2Experts::forget() {
    std::unique_lock<std::mutex> l(use_);
    if (!on()) return "the copies are off since a read failed; a restart brings them back";
    if (freeze_) return "the copies stay as they started (--exp q2_freeze)";
    if (computing_ || reads_ > 0) return "a request computes from the copies";
    first_.clear();   // (what the start still had to read: the loader brings no more than its round)
    while (state_.load(std::memory_order_acquire) == kBusy) {
        l.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        l.lock();
        if (computing_ || reads_ > 0) return "a request computes from the copies";
    }
    (void) take_in();
    if (!on()) return "the copies are off since a read failed; a restart brings them back";
    std::fill(map_.begin(), map_.end(), -1);
    std::fill(owner_.begin(), owner_.end(), -1);
    free_.clear();
    for (int64_t s = n_slots_; s-- > 0;) free_.push_back((int32_t) s);
    held_ = 0;
    std::fill(heat_.begin(), heat_.end(), 0.0);
    unit_ = 1;
    handed_.clear();
    asked_ = false;
    if (!heat_path_.empty()) std::remove(heat_path_.c_str());
    l.unlock();
    nudge();   // (a resize may have waited for the round)
    return {};
}

void Q2Experts::rest() {
    { std::lock_guard<std::mutex> l(use_); computing_ = false; }
    nudge();
}

Q2Read::Q2Read(Q2Experts& q) : q_(q) {
    std::lock_guard<std::mutex> l(q.use_);
    ++q.reads_;
    on_ = q.on();
    if (on_ && !q.link_asked_) {
        q.link_asked_ = true;
        q.link_open_.store(true);
        q.nudge();
    }
}

Q2Read::~Q2Read() {
    std::lock_guard<std::mutex> l(q_.use_);
    --q_.reads_;
    q_.add(q_.read_missed_, wants_.size());
    q_.add(q_.read_used_, used_);
    q_.handed_.insert(q_.handed_.end(), wants_.begin(), wants_.end());
    q_.nudge();   // (a resize may have waited for the read)
}

// Page-locks the next part of the copies.  False: there is none.
bool Q2Experts::link_part() {
    int64_t end, wanted;
    { std::lock_guard<std::mutex> l(use_); end = backed_; wanted = target_; }
    std::lock_guard<std::mutex> l(link_);
    const int64_t from = linked_slots_.load();
    if (!link_open_.load() || from >= end) return false;   // (taken back meanwhile, or all done)
    const int64_t n = std::min(kPart, end - from);
    std::string note;
    if (!hold_(base_ + (size_t) from * slot_bytes_, (uint64_t) n * slot_bytes_, note)) {
        link_open_.store(false);
        basalt::log::warn("basalt", "the Q2_0 copies are not page-locked (%lld of %lld places are): the cards read the pack's own weights for the others (%s)",
                          (long long) from, (long long) end, note.c_str());
        return false;
    }
    linked_slots_ = from + n;
    linked_.store(base_ + (size_t) (from + n) * slot_bytes_, std::memory_order_release);
    if (from + n == wanted) basalt::log::info("basalt", "the Q2_0 copies are page-locked: the cards read them over their links");
    return true;
}

void Q2Experts::unlink() {
    std::lock_guard<std::mutex> l(link_);
    link_open_.store(false);
    linked_.store(nullptr, std::memory_order_release);
    const int64_t n = linked_slots_.load();
    for (int64_t s = 0; s < n; s += kPart) release_(base_ + (size_t) s * slot_bytes_, (uint64_t) std::min(kPart, n - s) * slot_bytes_);
    linked_slots_ = 0;
    std::lock_guard<std::mutex> u(use_);
    link_asked_ = false;
}

// Brings or frees the memory of one part after a `resize`.  False: all is as wanted.
bool Q2Experts::memory_part() {
    int64_t from, to;
    bool more;
    const uint64_t avail = available_();
    {
        std::lock_guard<std::mutex> l(use_);
        const int64_t used = std::max(n_slots_, target_);
        more = backed_ < target_;
        if (!on() || (!more && backed_ <= used)) return false;
        if (more) {
            from = backed_;
            to = std::min(from + kPart, target_);
            if (!nodes_.empty() && fitting(to, from, avail) < to) {   // (others took the RAM since `resize`)
                target_ = std::max(n_slots_, backed_);
                wanted_.store((uint64_t) target_, std::memory_order_relaxed);
                gib_ = std::floor((double) target_ * (double) slot_bytes_ / 1073741824.0);
                basalt::log::warn("basalt", "the Q2_0 copies stop growing at %lld places: the machine is short of free RAM", (long long) target_);
                return true;
            }
        } else {
            to = backed_;
            from = std::max(used, (to - 1) / kPart * kPart);
            backed_ = from;   // (before it goes: nothing is placed there from now on)
        }
    }
    if (more) {
        place(from, to, 1);
        std::lock_guard<std::mutex> l(use_);
        backed_ = to;
        return true;
    }
    {
        std::lock_guard<std::mutex> l(link_);
        if (linked_slots_.load() > from) {   // (parts are page-locked from the start on: this is the last one)
            linked_.store(base_ + (size_t) from * slot_bytes_, std::memory_order_release);
            release_(base_ + (size_t) from * slot_bytes_, (uint64_t) (to - from) * slot_bytes_);
            linked_slots_ = from;
        }
    }
    basalt::platform::drop_pages(base_ + (size_t) from * slot_bytes_, (uint64_t) (to - from) * slot_bytes_);
    return true;
}

// Gives the places [from, to) their memory, each row on the node whose threads compute it.  On one node it comes with the first copy.
void Q2Experts::place(int64_t from, int64_t to, int threads) {
    if (nodes_.empty() || from >= to) return;
    std::vector<RamSpan> spans[2];
    const NativeFmt& f = fmt_[0];
    for (int64_t s = from; s < to; ++s) {
        uint8_t* const b = base_ + (size_t) s * slot_bytes_;
        const auto add = [&](uint8_t* p, size_t row, int64_t rows) {
            const size_t cut = (size_t) ExpertPool::node_rows((int) rows, node_share_) * row;
            spans[0].push_back({p, cut});
            spans[1].push_back({p + cut, (size_t) rows * row - cut});
        };
        add(b, f.gu_row, f.n_ff); add(b + f.up_off, f.up_row, f.n_ff); add(b + f.down_off, f.d_row, f.n_embd);
    }
    uint64_t on_node[2] = {0, 0};
    if (!place_ram(nodes_, spans, on_node, threads))
        basalt::log::warn("basalt", "the Q2_0 copies' rows in the places %lld to %lld are not all on their NUMA node", (long long) from, (long long) to);
}

void Q2Experts::window(const std::function<bool(int64_t, int64_t)>& on_card) {
    std::lock_guard<std::mutex> use(use_);
    computing_ = true;
    if (reads_ > 0) return;
    if (settle()) nudge();
    const std::vector<int32_t> handed = std::exchange(handed_, {});
    if (!on() || freeze_) return;
    for (const int32_t k : handed) heat_[(size_t) k] += unit_;
    quiet_ = std::exchange(asked_, false) || !handed.empty() ? 0 : quiet_ + 1;
    if (quiet_ == 0) unit_ *= std::exp2(1.0 / kHalfWindows);
    if (unit_ > 1e9) { for (double& h : heat_) h /= unit_; unit_ = 1; }
    ++windows_;
    if (n_slots_ == 0 || state_.load(std::memory_order_relaxed) != kIdle || windows_ % kRoundWindows != 0 || (free_.empty() && quiet_ > kQuietWindows)) return;
    const size_t most = free_.empty() ? (size_t) kRoundLoads : std::min<size_t>(kRoundLoads, free_.size());
    std::vector<std::pair<double, int32_t>> in;
    for (size_t k = 0; k < heat_.size(); ++k)
        if (heat_[k] > 0 && map_[k] < 0 && !on_card((int64_t) k / n_expert_, (int64_t) k % n_expert_)) in.push_back({worth((int32_t) k), (int32_t) k});
    const size_t n = std::min(most, in.size());
    std::partial_sort(in.begin(), in.begin() + (std::ptrdiff_t) n, in.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Load> loads;
    if (!free_.empty()) {
        for (size_t i = 0; i < n; ++i) { loads.push_back({free_.back(), in[i].second}); free_.pop_back(); }
    } else {
        std::vector<std::pair<double, int32_t>> out;   // what a card took over leaves first
        for (int64_t s = 0; s < n_slots_; ++s) {
            const int32_t k = owner_[(size_t) s];
            out.push_back({on_card(k / n_expert_, k % n_expert_) ? 0.0 : worth(k), (int32_t) s});
        }
        std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) std::min(n, out.size()), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < std::min(n, out.size()) && in[i].first > kMargin * out[i].first; ++i) {
            const int32_t s = out[i].second;
            map_[(size_t) owner_[(size_t) s]] = -1;   // (nothing computes from it: the windows before this one are done)
            owner_[(size_t) s] = -1;
            held_.fetch_sub(1, std::memory_order_relaxed);
            loads.push_back({s, in[i].second});
        }
    }
    hand_out(std::move(loads));
}

bool Q2Experts::settle_at_rest() {
    std::lock_guard<std::mutex> l(use_);
    return !computing_ && reads_ == 0 && settle();
}

bool Q2Experts::give_way() {
    while (basalt::platform::urgent_readers.load(std::memory_order_acquire) > 0) {
        if (std::lock_guard<std::mutex> l(m_); quit_) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

void Q2Experts::run(const std::string& path) {
    ExpertReader in;
    std::string err;
    bool ok = in.open(path, fmt_[0].gu_row * (size_t) fmt_[0].n_ff, err);
    place(0, backed_, 8);
    for (;;) {
        std::vector<Load> loads;
        {
            std::unique_lock<std::mutex> l(m_);
            if (quit_) return;
            if (state_.load(std::memory_order_relaxed) == kBusy) loads = round_;   // (a round of copies goes first)
        }
        if (loads.empty()) {
            if (settle_at_rest() || memory_part() || link_part()) continue;
            std::unique_lock<std::mutex> l(m_);
            if (!nudged_) moving_.store(false, std::memory_order_release);
            cv_.wait(l, [&] { return quit_ || nudged_; });
            nudged_ = false;
            continue;
        }
        for (size_t i = 0, n; ok && i < loads.size(); i += n) {   // (a round reads, or it moves copies)
            if (loads[i].from < 0 && !give_way()) return;
            const auto t0 = std::chrono::steady_clock::now();
            n = loads[i].from >= 0 ? 1 : std::min<size_t>(ExpertReader::kExperts, loads.size() - i);
            if (loads[i].from >= 0) std::memcpy(base_ + (size_t) loads[i].slot * slot_bytes_, base_ + (size_t) loads[i].from * slot_bytes_, slot_bytes_);
            else {
                struct Reading {   // (writes of the conversation store wait for it)
                    Reading() { basalt::platform::expert_readers.fetch_add(1, std::memory_order_acq_rel); }
                    ~Reading() { basalt::platform::expert_readers.fetch_sub(1, std::memory_order_acq_rel); }
                } reading;
                if ((ok = read_experts(in, &loads[i], (int) n, base_, err))) loading_.fetch_sub(n, std::memory_order_relaxed);
            }
            std::unique_lock<std::mutex> q(m_);
            if (const int rest = rest_percent(); rest > 0 && loads[i].from < 0) cv_.wait_for(q, (std::chrono::steady_clock::now() - t0) * rest / 100, [&] { return quit_; });
            if (quit_) return;
        }
        if (!ok) { fail_ = "reading " + path + ": " + err; state_.store(kFailed, std::memory_order_release); settle_at_rest(); std::lock_guard<std::mutex> l(m_); ended_ = true; moving_ = false; return; }
        state_.store(kDone, std::memory_order_release);
    }
}

void Q2Experts::save() const {
    if (!on() || heat_path_.empty() || freeze_) return;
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
