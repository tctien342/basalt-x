// src/train/experts.cpp - the C ABI (experts.h): opens the pack, sorts a call's rows by expert, deals them to the cards and the CPU.
#include "experts.h"

#include "experts.hpp"
#include "experts_card.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/ggml/ggml.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace basalt::train {

Pack::~Pack() {
    if (fd >= 0) ::close(fd);
}

void Pack::open(const std::string& p) {
    path = p;
    core::ModelFile mf;
    std::string err;
    if (!mf.open(p, err) || !mf.load_meta(err)) throw std::runtime_error(err);
    const core::Json* kv = mf.meta().get("gguf_kv");
    const core::Json* arch = kv != nullptr ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr) throw std::runtime_error(p + ": no general.architecture");
    auto num = [&](const char* key) {
        const core::Json* j = kv->get(arch->s + "." + key);
        if (j == nullptr || !j->is_number()) throw std::runtime_error(p + ": no " + arch->s + "." + key);
        return j->i64();
    };
    n_expert = num("expert_count");
    n_embd = num("embedding_length");
    n_ff = num("expert_feed_forward_length");
    // the products' tiles and kernels assume these
    if (n_embd % 256 != 0 || n_ff % 64 != 0 || n_ff > 1024) throw std::runtime_error(p + ": experts of an unsupported shape");

    const core::ModelFile::Section* ex = mf.find("experts");
    std::vector<uint8_t> text;
    if (ex == nullptr || !mf.read("experts.layout", text, err)) throw std::runtime_error(p + ": no routed experts " + err);
    std::istringstream lines(std::string(text.begin(), text.end()));
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        std::string first;
        in >> first;
        LayerFormat f;
        int up = -1;
        if (first == "e" || !(in >> f.gu_type >> f.d_type >> f.offset >> f.bytes) || std::to_string(layers.size()) != first ||
            ((in >> up) && up != f.gu_type))
            throw std::runtime_error(p + ": experts of mixed types in one layer are not supported");
        if (!cpu_supported(f.gu_type, f.d_type))
            throw std::runtime_error(p + ": expert types " + std::to_string(f.gu_type) + " / " + std::to_string(f.d_type) + " are not supported");
        f.gu_row = ggml_row_size((ggml_type) f.gu_type, n_embd);
        f.d_row = ggml_row_size((ggml_type) f.d_type, n_ff);
        f.down_off = 2 * (size_t) n_ff * f.gu_row;
        if (f.down_off + (size_t) n_embd * f.d_row != f.bytes) throw std::runtime_error(p + ": an expert's size does not match its types");
        if (f.offset + (uint64_t) n_expert * f.bytes > ex->bytes) throw std::runtime_error(p + ": the experts section is too short");
        f.offset += ex->offset;
        layers.push_back(f);
    }
    n_layers = (int64_t) layers.size();
    auto view = platform::MappedFile::open_ro(p, &err);
    if (!view) throw std::runtime_error(err);
    map = std::move(*view);
    fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + p);
}

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// What an expert that lives on no card costs, to balance the CPU against streaming it (this machine: 28 AVX2 threads, PCIe 3.0 x8).
// Constants, not measurements of the run: the same call must take the same path every time to give the same bits.
constexpr double kStreamBytesPerS = 4.4e9;
constexpr double kCpuRowS[2] = {20e-6, 34e-6};        // forward, backward: seconds of the whole pool a row
constexpr double kCpuExpertS[2] = {180e-6, 290e-6};   // and an expert (its weights' decoding)

}  // namespace
}  // namespace basalt::train

using namespace basalt::train;

struct bt_engine {
    Pack pack;
    std::unique_ptr<ThreadPool> pool;
    int64_t max_tokens = 0, max_k = 0;
    std::vector<std::unique_ptr<Card>> cards;
    std::vector<double> speed;           // of streaming to each card, from its attach: the cards share the streamed experts by it
    std::unique_ptr<HostRows> host_x, host_g;           // the call's inputs, for the parts that do not hold them
    std::vector<std::unique_ptr<HostRows>> host_sum;    // each card's sum, then the CPU's
    std::vector<float> cpu_sum;
    std::mutex mu;
    std::string error;
    double cpu_s = 0, call_s = 0;
    int64_t cpu_rows = 0, tokens = 0;
    std::vector<CardStats> past;         // of released cards
    std::vector<std::vector<int32_t>> rows_of;   // [layer][expert] rows at the layer's last call: what its next one is expected to want

    void release() {
        for (size_t i = 0; i < cards.size(); ++i) {
            if (cards[i] == nullptr) continue;
            if (past.size() <= i) past.resize(i + 1);
            const CardStats& s = cards[i]->stats();
            past[i].run_s += s.run_s;
            past[i].stream_s += s.stream_s;
            past[i].rows += s.rows;
            past[i].bytes += s.bytes;
        }
        std::vector<std::future<void>> f;   // a card's memory is freed by its driver context: side by side
        for (auto& c : cards) f.push_back(std::async(std::launch::async, [&c] { c.reset(); }));
        for (auto& i : f) i.get();
        cards.clear();
        speed.clear();
        host_x.reset();
        host_g.reset();
        host_sum.clear();
    }

    void run(Call& c, const int32_t* ids, const float* weights, const float* x, const float* g_y, float* out, int device);
};

void bt_engine::run(Call& c, const int32_t* ids, const float* weights, const float* x, const float* g_y, float* out, int device) {
    const double t0 = now();
    const int64_t T = c.T, k = c.k, E = pack.n_expert, N = pack.n_embd;
    if (c.layer < 0 || c.layer >= pack.n_layers || T <= 0 || T > max_tokens || k <= 0 || k > max_k)
        throw std::runtime_error("a call outside the engine's limits");
    int home = -1;
    for (size_t i = 0; i < cards.size(); ++i)
        if (cards[i]->device() == device) home = (int) i;
    if (device >= 0 && home < 0) throw std::runtime_error("the tensors are on a card that is not attached");

    // the rows by expert, a token's picks ascending inside one
    std::vector<int32_t> start;
    for (int64_t i = 0; i < T * k; ++i)
        if (ids[i] < 0 || ids[i] >= E) throw std::runtime_error("an expert id out of range");
    rows_by_token(ids, T * k, E, start, c.pick);
    c.token.resize((size_t) (T * k));
    c.weight.resize((size_t) (T * k));
    for (size_t r = 0; r < c.pick.size(); ++r) {
        c.token[r] = c.pick[r] / (int32_t) k;
        c.weight[r] = weights[c.pick[r]];
    }

    for (auto& i : cards) i->arrive(c.layer, start);

    // resident experts (and those streamed ahead) to their cards; of the others the ones with the fewest rows to the CPU, until it would take longer than the cards
    std::vector<std::vector<ExpertRows>> deal(cards.size());
    std::vector<ExpertRows> rest;
    for (int64_t e = 0; e < E; ++e) {
        const ExpertRows r{(int32_t) e, start[(size_t) e], start[(size_t) e + 1] - start[(size_t) e]};
        if (r.count == 0) continue;
        size_t i = 0;
        while (i < cards.size() && !cards[i]->resident(c.layer, e)) ++i;
        (i < cards.size() ? deal[i] : rest).push_back(r);
    }
    std::vector<ExpertRows> cpu;
    if (cards.empty()) {
        cpu = std::move(rest);
    } else {
        std::stable_sort(rest.begin(), rest.end(), [](const ExpertRows& a, const ExpertRows& b) { return a.count < b.count; });
        const double stream = (double) pack.layers[(size_t) c.layer].bytes / kStreamBytesPerS / (double) cards.size();
        double cpu_t = 0;
        size_t i = 0;
        for (; i < rest.size(); ++i) {
            cpu_t += (double) rest[i].count * kCpuRowS[c.backward] + kCpuExpertS[c.backward];
            if (cpu_t > stream * (double) (rest.size() - i - 1)) break;
        }
        cpu.assign(rest.begin(), rest.begin() + (std::ptrdiff_t) i);
        std::vector<double> dealt(cards.size(), 0);   // seconds of streaming, relative
        for (; i < rest.size(); ++i) {
            size_t to = 0;
            for (size_t n = 1; n < cards.size(); ++n)
                if (dealt[n] + 1 / speed[n] < dealt[to] + 1 / speed[to]) to = n;
            dealt[to] += 1 / speed[to];
            deal[to].push_back(rest[i]);
        }
    }

    // Every card on a thread of its own, the CPU on this one.  The home part (the owner of x and of the result) sends the inputs to the
    // others through `host_x` and `host_g` and adds their sums.
    std::vector<HostRows*> shared, sums;
    if (!cards.empty()) {
        for (HostRows* h : {host_x.get(), host_g.get()}) shared.push_back(h);
        for (auto& h : host_sum) shared.push_back(h.get());
    }
    for (HostRows* h : shared) h->restart();
    for (size_t i = 0; i < cards.size(); ++i)
        if ((int) i != home && !deal[i].empty()) sums.push_back(host_sum[i].get());
    if (home >= 0 && !cpu.empty()) sums.push_back(host_sum.back().get());
    const bool send = !sums.empty();
    std::vector<std::future<void>> running;
    for (size_t i = 0; i < cards.size(); ++i) {
        const bool own = (int) i == home;
        if (deal[i].empty() && !own) continue;
        running.push_back(std::async(std::launch::async, [&, i, own] {
            Card& card = *cards[i];
            try {
                card.run(c, deal[i], [&] {
                    for (Card::Input w : {Card::X, Card::G}) {
                        if (w == Card::G && !c.backward) break;
                        HostRows& rows = w == Card::X ? *host_x : *host_g;
                        if (own) card.input(w, w == Card::X ? x : g_y, T, send ? &rows : nullptr);
                        else card.input(w, rows, T);
                    }
                });
                if (own) card.result(T, sums, out);
                else card.result(T, *host_sum[i]);
            } catch (...) {
                for (HostRows* h : shared) h->fail();
                throw;
            }
        }));
    }
    std::exception_ptr bad;
    try {
        if (home < 0 && !cards.empty()) {
            pack_rows(x, T, N, host_x->v, host_x->scale, *pool);
            host_x->written(T);
            if (c.backward) {
                pack_rows(g_y, T, N, host_g->v, host_g->scale, *pool);
                host_g->written(T);
            }
        }
        float* mine = out;   // the CPU's sum: the caller's memory, or rows for the home card
        if (home >= 0) {
            cpu_sum.resize((size_t) (T * N));
            mine = cpu_sum.data();
        }
        if (home < 0 || !cpu.empty()) pool->run(T, [&](int64_t t, int) { std::memset(mine + t * N, 0, (size_t) N * 4); });
        if (!cpu.empty()) {
            RowView xv{x, nullptr, nullptr}, gv{g_y, nullptr, nullptr};
            if (home >= 0) {
                host_x->wait(T);
                if (c.backward) host_g->wait(T);
                xv = {nullptr, host_x->v, host_x->scale};
                gv = {nullptr, host_g->v, host_g->scale};
            }
            const double c0 = now();
            cpu_run(pack, c, cpu, xv, gv, mine, *pool);
            cpu_s += now() - c0;
            for (const ExpertRows& r : cpu) cpu_rows += r.count;
            if (home >= 0) {
                pack_rows(mine, T, N, host_sum.back()->v, host_sum.back()->scale, *pool);
                host_sum.back()->written(T);
            }
        }
        if (home < 0)
            for (HostRows* h : sums) {
                h->wait(T);
                add_rows(h->v, h->scale, T, N, out, *pool);
            }
    } catch (...) {
        bad = std::current_exception();
        for (HostRows* h : shared) h->fail();
    }
    for (auto& f : running) {
        try {
            f.get();
        } catch (...) {
            bad = std::current_exception();
        }
    }
    if (bad) std::rethrow_exception(bad);

    // The bus is idle until the next call: the experts it is expected to want, those with the most rows first.  A backward pass follows the
    // forward pass of the same rows, so there they are known.
    std::vector<int32_t>& mine = rows_of[(size_t) c.layer];
    mine.resize((size_t) E);
    for (size_t e = 0; e < (size_t) E; ++e) mine[e] = start[e + 1] - start[e];
    if (c.then >= 0 && c.then < pack.n_layers && !rows_of[(size_t) c.then].empty() && !cards.empty()) {
        const std::vector<int32_t>& n = rows_of[(size_t) c.then];
        for (auto& i : cards) i->arrive(-1, {});   // this call's are done with: they are resident no more
        std::vector<int32_t> want;
        for (int32_t e = 0; e < (int32_t) E; ++e)
            if (n[(size_t) e] > 0 && std::none_of(cards.begin(), cards.end(), [&](auto& i) { return i->resident(c.then, e); })) want.push_back(e);
        std::stable_sort(want.begin(), want.end(), [&](int32_t a, int32_t b) { return n[(size_t) a] > n[(size_t) b]; });
        std::vector<std::vector<int32_t>> to(cards.size());
        for (size_t i = 0; i < std::min(want.size(), cards.size() * (size_t) Card::kAhead); ++i) to[i % cards.size()].push_back(want[i]);
        for (size_t i = 0; i < cards.size(); ++i) cards[i]->ahead(c.then, to[i]);
    }
    tokens += T;
    call_s += now() - t0;
}

namespace {
template <class F>
int guarded(bt_engine* e, F&& f) {
    std::lock_guard<std::mutex> lk(e->mu);
    try {
        e->pack.begin_call();
        f();
        e->pack.end_call();
        return 0;
    } catch (const std::exception& x) {
        e->error = x.what();
        return -1;
    }
}
}  // namespace

extern "C" {

bt_engine* bt_open(const char* pack, int threads, int64_t max_tokens, int64_t max_k, char* err, size_t err_bytes) {
    try {
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("bmi2")) throw std::runtime_error("this CPU has no AVX2 and BMI2");
        if (threads < 1 || max_tokens < 1 || max_k < 1) throw std::runtime_error("threads, max_tokens and max_k must be positive");
        auto e = std::make_unique<bt_engine>();
        e->pack.open(pack);
        e->rows_of.resize((size_t) e->pack.n_layers);
        e->pool = std::make_unique<ThreadPool>(threads);
        e->max_tokens = max_tokens;
        e->max_k = max_k;
        return e.release();
    } catch (const std::exception& x) {
        if (err != nullptr && err_bytes > 0) {
            std::strncpy(err, x.what(), err_bytes - 1);
            err[err_bytes - 1] = 0;
        }
        return nullptr;
    }
}

int bt_ram(bt_engine* e, const char* file) {
    return guarded(e, [&] {
        for (auto& c : e->cards) c->arrive(-1, {});
        e->pack.take_ram(file, *e->pool);
    });
}

void bt_close(bt_engine* e) {
    if (e == nullptr) return;
    e->release();
    delete e;
}

const char* bt_error(const bt_engine* e) { return e->error.c_str(); }

int bt_shape(const bt_engine* e, int64_t out[4]) {
    out[0] = e->pack.n_layers;
    out[1] = e->pack.n_expert;
    out[2] = e->pack.n_embd;
    out[3] = e->pack.n_ff;
    return 0;
}

int bt_layer(const bt_engine* e, int64_t layer, int64_t out[3]) {
    if (layer < 0 || layer >= e->pack.n_layers) return -1;
    const LayerFormat& f = e->pack.layers[(size_t) layer];
    out[0] = f.gu_type;
    out[1] = f.d_type;
    out[2] = (int64_t) f.bytes;
    return 0;
}

int bt_attach(bt_engine* e, int n_cards, const int* devices, const int8_t* home) {
    return guarded(e, [&] {
        e->release();
        if (n_cards < 1) throw std::runtime_error("no card to attach");
        std::vector<std::vector<int32_t>> resident((size_t) n_cards);
        for (int64_t i = 0; i < e->pack.n_layers * e->pack.n_expert; ++i)
            if (home[i] >= 0 && home[i] < n_cards) resident[(size_t) home[i]].push_back((int32_t) i);
        try {
            e->cards.resize((size_t) n_cards);
            std::vector<std::future<void>> f;
            for (int i = 0; i < n_cards; ++i)
                f.push_back(std::async(std::launch::async, [&, i] {
                    e->cards[(size_t) i] = std::make_unique<Card>(devices[i], e->pack, resident[(size_t) i], e->max_tokens, e->max_k);
                }));
            std::exception_ptr bad;
            for (auto& i : f) {
                try {
                    i.get();
                } catch (...) {
                    bad = std::current_exception();
                }
            }
            if (bad) std::rethrow_exception(bad);
            for (auto& c : e->cards) e->speed.push_back(c->load_rate());
            if (std::count(e->speed.begin(), e->speed.end(), 0.0) > 0) e->speed.assign(e->cards.size(), 1);
            e->host_x = std::make_unique<HostRows>(e->max_tokens, e->pack.n_embd);
            e->host_g = std::make_unique<HostRows>(e->max_tokens, e->pack.n_embd);
            for (int i = 0; i <= n_cards; ++i) e->host_sum.push_back(std::make_unique<HostRows>(e->max_tokens, e->pack.n_embd));
        } catch (...) {
            e->release();
            throw;
        }
    });
}

int bt_release(bt_engine* e) {
    return guarded(e, [&] { e->release(); });
}

int bt_forward(bt_engine* e, int64_t layer, int64_t T, int64_t k, const int32_t* ids, const float* weights, const float* x, float* y,
               int device, int64_t then) {
    return guarded(e, [&] {
        Call c;
        c.layer = layer;
        c.T = T;
        c.k = k;
        c.then = then;
        e->run(c, ids, weights, x, nullptr, y, device);
    });
}

int bt_backward(bt_engine* e, int64_t layer, int64_t T, int64_t k, const int32_t* ids, const float* weights, const float* x,
                const float* g_y, float* g_x, float* g_w, int device, int64_t then) {
    return guarded(e, [&] {
        Call c;
        c.layer = layer;
        c.T = T;
        c.k = k;
        c.backward = true;
        c.g_w = g_w;
        c.then = then;
        e->run(c, ids, weights, x, g_y, g_x, device);
    });
}

int bt_weights(bt_engine* e, int64_t layer, int64_t expert, float* gate_up, float* down) {
    return guarded(e, [&] {
        const Pack& p = e->pack;
        if (layer < 0 || layer >= p.n_layers || expert < 0 || expert >= p.n_expert) throw std::runtime_error("no such expert");
        const LayerFormat& f = p.layers[(size_t) layer];
        dequant_tile(f.gu_type, p.blob(layer, expert), f.gu_row, 0, 2 * p.n_ff, 0, p.n_embd, gate_up);
        dequant_tile(f.d_type, p.blob(layer, expert) + f.down_off, f.d_row, 0, p.n_embd, 0, p.n_ff, down);
    });
}

int bt_stats(const bt_engine* e, double* out, int n) {
    std::vector<double> v{e->cpu_s, (double) e->cpu_rows};
    for (size_t i = 0; i < 2; ++i) {
        CardStats s = i < e->past.size() ? e->past[i] : CardStats{};
        if (i < e->cards.size()) {
            const CardStats& a = e->cards[i]->stats();
            s.run_s += a.run_s;
            s.stream_s += a.stream_s;
            s.rows += a.rows;
            s.bytes += a.bytes;
        }
        v.insert(v.end(), {s.run_s, (double) s.rows, s.stream_s, (double) s.bytes});
    }
    v.insert(v.end(), {e->call_s, (double) e->tokens});
    const int m = std::min(n, (int) v.size());
    std::copy_n(v.begin(), m, out);
    return m;
}

}  // extern "C"
