// tests/core/q2_experts_test.cpp - the Q2_0 copies of missed experts (core/q2_experts.hpp) on a synthetic model: their RAM grows and shrinks while
// the engine runs.  CPU only: what page-locks the copies is the test's own.
//
// After every step each copy that `find` answers must have its expert's bytes, also through a `Q2Read` that is open over a resize and while a round of
// the loader is out; places that go give their RAM back; a size the free RAM does not allow is refused and changes nothing.
#include "q2_toy_model.hpp"

#include "basalt/core/q2_experts.hpp"
#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using basalt::core::Q2Experts;
using basalt::core::Q2Read;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using namespace q2_toy;

int64_t rss_anon() {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);)
        if (line.rfind("RssAnon:", 0) == 0) return std::atoll(line.c_str() + 8) * 1024;
    return -1;
}

// what is page-locked, and whether every part was let go before another took its place
struct Locks {
    std::mutex m;
    std::map<uintptr_t, uint64_t> held;
    bool ok = true;
    bool hold(void* p, uint64_t n) { std::lock_guard<std::mutex> l(m); ok = ok && (uintptr_t) p % 4096 == 0 && held.emplace((uintptr_t) p, n).second; return true; }
    void release(void* p, uint64_t n) { std::lock_guard<std::mutex> l(m); const auto at = held.find((uintptr_t) p); ok = ok && at != held.end() && at->second == n; if (at != held.end()) held.erase(at); }
    uint64_t bytes() { std::lock_guard<std::mutex> l(m); uint64_t n = 0; for (const auto& h : held) n += h.second; return n; }
};

struct Rig {
    Pack& pack;
    std::string file, heat;
    Locks locks;
    std::atomic<uint64_t> avail{1ull << 40};
    std::function<double(int64_t)> saves;
    std::unique_ptr<Q2Experts> q;
    Rig(Pack& p, std::string f) : pack(p), file(std::move(f)), heat(file + ".heat") {}
    bool open(double g, double share, bool freeze = false) {
        q = std::make_unique<Q2Experts>();
        std::string err;
        const bool ok = q->open({.path = file, .gib = g, .heat_path = heat, .node_share = share, .freeze = freeze, .saves = saves, .available = [this] { return avail.load(); },
                                 .hold = [this](void* p, uint64_t n, std::string&) { return locks.hold(p, n); }, .release = [this](void* p, uint64_t n) { locks.release(p, n); }}, pack, err);
        if (!ok) std::printf("  open: %s\n", err.c_str());
        return ok;
    }
    void want(int64_t from, int64_t to) { for (int64_t k = from; k < to; ++k) for (int64_t n = 0; n < kAll - k; ++n) q->want(k / kExperts, k % kExperts); }   // the lower, the more wanted
    void window() { q->window([](int64_t, int64_t) { return false; }); }
    template <class F> bool until(F done, bool windows, int ms = 20000) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (!done()) {
            if (std::chrono::steady_clock::now() > end) return false;
            if (windows) window();
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
        return true;
    }
    // the copies found, -1 when one has other bytes than its expert
    template <class Q> int64_t right(const Q& from) const {
        int64_t n = 0;
        for (int64_t k = 0; k < kAll; ++k)
            if (const uint8_t* c = from.find(k / kExperts, k % kExperts)) { if (std::memcmp(c, pack.at(k), kBytes) != 0) return -1; ++n; }
        return n;
    }
    int64_t held() const { return (int64_t) q->stats().held; }
    int64_t room() const { return (int64_t) q->stats().room; }
    bool rests() { return until([&] { return !q->stats().moving; }, false); }
};

void sizes(Pack& pack, const std::string& file, double share) {
    std::printf("%s\n", share > 0 ? "rows over two nodes" : "rows on one node");
    std::filesystem::remove(file + ".heat");
    Rig r(pack, file);
    check(r.open(gib(200), share), "it opens");
    Q2Experts& q = *r.q;
    check(r.room() == 192 && q.stats().target == 192 && q.experts() == kAll && q.copy_bytes() == kBytes, "200 places are whole parts of 64: 192");
    r.want(0, 600);
    check(r.until([&] { return r.held() == 192; }, true) && r.right(q) == 192, "the wanted copies fill them");
    std::vector<const uint8_t*> before;
    for (int64_t k = 0; k < 192; ++k) before.push_back(q.find(k / kExperts, k % kExperts));

    check(q.resize(gib(710)).empty(), "more RAM is taken");
    check(r.until([&] { return r.held() == 600; }, true) && r.room() == 704 && r.right(q) == 600, "704 places, the 600 wanted copies are all there");
    bool same = true;
    for (int64_t k = 0; k < 192; ++k) same = same && before[(size_t) k] == q.find(k / kExperts, k % kExperts);
    check(same && q.stats().loaded == 600, "every copy of before kept its place, none was read again");

    // a read is open: nothing it may find changes
    auto read = std::make_unique<Q2Read>(q);
    check(r.until([&] { return q.stats().linked == 704; }, true) && r.locks.bytes() == 704 * kBytes, "a read has the copies page-locked");
    const int64_t rss = rss_anon();
    check(q.resize(gib(130)).empty() && q.stats().target == 128, "less RAM is taken while the read is open");
    for (int i = 0; i < 300; ++i) { r.window(); std::this_thread::sleep_for(std::chrono::microseconds(300)); }
    bool linked = true;
    for (int64_t k = 0; k < 600; ++k) linked = linked && read->linked(read->find(k / kExperts, k % kExperts));
    check(r.room() == 704 && r.right(*read) == 600 && linked && r.locks.bytes() == 704 * kBytes, "until it ends every copy stays where it was, page-locked");
    q.rest();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(r.room() == 704 && r.right(*read) == 600, "also with no window running");
    read.reset();
    check(q.stats().moving && r.rests() && r.room() == 128 && r.held() == 128 && r.locks.bytes() == 128 * kBytes && q.stats().linked == 128,
          "then it shrinks without a window: 128 places, the parts behind them let go; `moving` until then");
    r.window();   // (only a window or a read may look)
    int64_t best = 0;
    for (int64_t k = 0; k < 128; ++k) best += q.find(k / kExperts, k % kExperts) != nullptr;
    check(r.held() == 128 && r.right(q) == 128 && best == 128 && q.stats().loaded == 600, "the 128 most wanted copies were kept, moved in RAM");
    check(r.until([&] { return rss - rss_anon() > (int64_t) (0.95 * 472 * (double) kBytes); }, false, 3000), "the RAM is back: " + std::to_string((rss - rss_anon()) >> 20) + " MiB of " + std::to_string((472 * kBytes) >> 20));

    check(q.resize(0).empty() && r.until([&] { return r.room() == 0 && r.locks.bytes() == 0; }, true) && r.right(q) == 0 && r.held() == 0, "down to none, in windows");
    for (int i = 0; i < 200; ++i) r.window();
    check(r.right(q) == 0 && r.until([&] { return rss - rss_anon() > (int64_t) (0.95 * 600 * (double) kBytes); }, false, 3000), "none stays, all their RAM is back");
    r.want(600, kAll);
    check(q.resize(1).empty() && r.until([&] { return r.held() == kAll; }, true) && r.right(q) == kAll && r.room() == kAll, "and back to every expert");
    check(r.until([&] { return q.stats().linked == (uint64_t) kAll; }, false), "the new places are page-locked as well");
    q.unlink();
    check(r.locks.bytes() == 0 && q.stats().linked == 0 && r.right(q) == kAll, "taken back as before a sleep");

    // a round of the loader is out
    check(q.resize(gib(130)).empty() && r.until([&] { return r.room() == 128; }, true), "small again");
    check(q.resize(1).empty() && r.until([&] { return q.stats().loading > 0; }, true) && q.resize(gib(70)).empty(), "less RAM while copies are being read");
    bool good = true;
    check(r.until([&] { good = good && r.right(q) >= 0; return r.room() == 64; }, true) && good && r.until([&] { return r.held() == 64; }, true) && r.right(q) == 64, "every copy found on the way is right, 64 stay");

    // the free RAM
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // (what still goes back counts as taken)
    const uint64_t free = Q2Experts::kKeptFree + 300 * kBytes;
    r.avail = free;
    const std::string why = q.resize(1);
    check(why.find("not enough free RAM: at most 0 GiB") == 0 && q.stats().target == 64 && q.gib() == gib(70), "refused with what would fit: " + why);
    check(q.resize(gib(64 + 256)).empty() && r.until([&] { return r.held() == 320; }, true) && r.right(q) == 320, "what fits is taken");
    r.avail = Q2Experts::kKeptFree / 2;
    check(q.resize(gib(130)).empty() && r.until([&] { return r.room() == 128; }, true), "less is never refused");
    check(r.locks.ok, "each part was page-locked and let go once");
    r.want(0, kAll);   // (a want of long ago counts less, by the windows since: how many there were is the machine's speed)
    q.save();

    // the next start
    r.avail = 1ull << 40;
    check(r.open(gib(200), share) && r.until([&] { return r.held() == 192; }, false), "a start reads what was wanted before, without a window");
    r.window();
    int64_t top = 0;
    for (int64_t k = 0; k < 192; ++k) top += r.q->find(k / kExperts, k % kExperts) != nullptr;
    check(top == 192 && r.right(*r.q) == 192, "the most wanted ones");
    r.avail = Q2Experts::kKeptFree + 100 * kBytes;
    check(r.open(gib(200), share) && r.room() == 64 && r.q->gib() == 0, "a start with little free RAM takes what fits");
    r.avail = 1ull << 40;
    check(r.open(gib(200), share, true) && r.held() == 192, "a frozen start waits for its copies");
    check(!r.q->resize(1).empty() && r.q->resize(gib(200)).empty() && r.room() == 192, "and refuses another size, not its own");
    check(r.open(0, share) && r.room() == 0 && r.q->resize(gib(100)).empty() && r.until([&] { return r.room() == 64; }, false), "a start without places grows");
}

// which copies stand here: by the time they save, and as wanted by the replies that take copies
void ranking(Pack& pack, const std::string& file) {
    std::filesystem::remove(file + ".heat");
    Rig r(pack, file);
    r.saves = [](int64_t layer) { return layer == 0 ? 1.0 : 3.0; };
    if (!r.open(gib(64), 0)) { check(false, "it opens"); return; }
    const auto want = [&](int64_t layer, int times) { for (int64_t e = 0; e < 64; ++e) for (int i = 0; i < times; ++i) r.q->want(layer, e); };
    const auto held = [&](int64_t layer) { int n = 0; for (int64_t e = 0; e < 64; ++e) n += r.q->find(layer, e) != nullptr; return n; };
    want(0, 20); want(1, 10);
    check(r.until([&] { return r.held() == 64; }, true) && held(1) == 64, "copies that save three times the time stand before ones wanted twice as often");
    for (int i = 0; i < 5 * (int) Q2Experts::kHalfWindows; ++i) r.window();
    want(2, 5);
    for (int i = 0; i < 2560; ++i) { r.window(); if (i % 16 == 0) std::this_thread::sleep_for(std::chrono::microseconds(300)); }
    check(held(1) == 64 && r.right(*r.q) == 64, "windows that ask for no copy do not age the wants");
    const uint64_t loaded = r.q->stats().loaded;   // a card takes 32 of the experts: their places would go to others
    for (int i = 0; i < 2560; ++i) { r.q->window([](int64_t l, int64_t e) { return l == 1 && e < 32; }); if (i % 16 == 0) std::this_thread::sleep_for(std::chrono::microseconds(300)); }
    check(r.q->stats().loaded == loaded && held(1) == 64, "and replace none");
    want(2, 10);
    check(r.until([&] { return held(2) == 64; }, true) && r.right(*r.q) == 64, "what is worth more takes their places");

    basalt::platform::urgent_readers = 1;   // the n-gram table is being read
    const uint64_t before = r.q->stats().loaded;
    want(3, 60);
    for (int i = 0; i < 300; ++i) { r.window(); std::this_thread::sleep_for(std::chrono::microseconds(300)); }
    check(r.q->stats().loaded == before && r.q->stats().loading == 64, "the n-gram table's reads go first: no copy is read beside them");
    basalt::platform::urgent_readers = 0;
    check(r.until([&] { return held(3) == 64; }, true) && r.right(*r.q) == 64, "then the round goes on");
    basalt::platform::urgent_readers = 1;
    want(0, 2000);
    check(r.until([&] { return r.q->stats().loading > 0; }, true), "a round waits");
    r.q.reset();
    check(true, "and the engine can end meanwhile");
    basalt::platform::urgent_readers = 0;
}

// forget(): no copy and no want is left, here or for the next start, whatever the loader was at; then the copies come as on a first start
void forgetting(Pack& pack, const std::string& file) {
    std::filesystem::remove(file + ".heat");
    Rig r(pack, file);
    if (!r.open(gib(200), 0)) { check(false, "it opens"); return; }
    r.want(0, kAll);
    r.window();
    check(!r.q->forget().empty(), "refused between a window and its rest");
    check(r.until([&] { return r.held() == 192; }, true) && r.right(*r.q) == 192, "192 copies");
    r.q->save();
    r.q->rest();
    { Q2Read read(*r.q); check(!r.q->forget().empty() && r.right(read) == 192, "refused while a read computes from them, which keeps them all"); }
    check(r.q->forget().empty() && r.held() == 0 && r.right(*r.q) == 0 && r.room() == 192 && !std::filesystem::exists(file + ".heat"), "forgotten, with the file of the wants; the places stay");
    for (int i = 0; i < 40; ++i) r.window();
    check(r.rests() && r.held() == 0, "nothing comes back by itself");
    bool ok = true;
    for (int i = 0; i < 12; ++i) {   // (a round may be out at any of these)
        r.want(i * 7, i * 7 + 120);
        for (int w = 0; w < 5 + i; ++w) r.window();
        r.q->rest();
        ok = ok && r.q->forget().empty() && r.held() == 0 && r.right(*r.q) == 0;
    }
    r.want(300, 340);
    check(ok && r.until([&] { return r.held() == 40; }, true) && r.right(*r.q) == 40 && r.q->find(300 / kExperts, 300 % kExperts) != nullptr, "asked for again, the new wants alone bring copies");
}

// sizes at random beside windows, and reads on another thread that look at every copy
void beside(Pack& pack, const std::string& file, double share) {
    std::filesystem::remove(file + ".heat");
    Rig r(pack, file);
    if (!r.open(gib(300), share)) { check(false, "it opens"); return; }
    r.want(0, kAll);
    std::atomic<bool> stop{false};
    std::atomic<int64_t> bad{0}, reads{0};
    std::thread reader([&] {
        while (!stop) {
            {
                Q2Read read(*r.q);
                const int64_t n = r.right(read);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                bad += n < 0 || r.right(read) != n;
                ++reads;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
    });
    std::mt19937 rng(5);
    int64_t windows = 0, wrong = 0, sizes = 0;
    double longest = 0;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < end) {
        if (rng() % 12 == 0) { wrong += !r.q->resize(gib((int64_t) (rng() % (kAll + 200)))).empty(); ++sizes; }
        const auto t = std::chrono::steady_clock::now();
        r.window();
        longest = std::max(longest, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        for (int i = 0; i < 60; ++i) {   // what a window computes from
            const int64_t k = (int64_t) (rng() % kAll);
            r.q->want(k / kExperts, k % kExperts);
            if (const uint8_t* c = r.q->find(k / kExperts, k % kExperts)) wrong += std::memcmp(c, pack.at(k), kBytes) != 0;
        }
        ++windows;
        if (rng() % 40 == 0) { r.q->rest(); std::this_thread::sleep_for(std::chrono::milliseconds(rng() % 12)); }
    }
    stop = true;
    reader.join();
    char t[200];
    std::snprintf(t, sizeof t, "%lld sizes in %lld windows beside %lld reads: every copy right; a window's start took %.2f ms at most", (long long) sizes, (long long) windows, (long long) reads.load(), longest);
    check(wrong == 0 && bad == 0 && reads > 20 && r.locks.ok, t);
}
}  // namespace

int main() {
    std::string err;
    if (!set_layout(err)) { std::printf("the layout: %s\n", err.c_str()); return 1; }
    const std::string file = std::string(BASALT_TEST_TMPDIR) + "/q2_experts_test.gguf";
    Pack pack;
    write_model(file, pack);
    for (const double share : {0.0, 0.5}) { sizes(pack, file, share); beside(pack, file, share); }

    ranking(pack, file);
    forgetting(pack, file);

    // the file breaks while the engine runs
    {
        std::filesystem::remove(file + ".heat");
        Rig r(pack, file);
        const bool ok = r.open(gib(300), 0);
        std::filesystem::resize_file(file, 4096);
        r.want(0, kAll);
        check(ok && r.until([&] { return !r.q->on(); }, true) && r.held() == 0 && r.right(*r.q) == 0 && !r.q->resize(1).empty() && r.q->started(), "a read that fails ends the copies, and their size cannot change");
        r.q->rest();
        check(!r.q->stats().moving, "and nothing moves any more");
    }
    std::filesystem::remove(file);
    std::filesystem::remove(file + ".heat");
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
