// tests/models/qwen4exp/tp_slice_test.cpp - the tensor-parallel halves of a core layer's dense weights: a card's rows or
// columns of every cut tensor, and that two cards' matvecs make the whole one (row cuts concatenate, column cuts add up).
// Synthetic int8 / bf16 / f32 tensors of the A3b widths, then the real pack's layers 12 (GDN) and 15 (QSA) if the file is there
// (the first argument or the production pack; exit 77 without it). Host only, no CUDA.
#include "basalt/core/model_file.hpp"
#include "models/qwen4exp/load/tp_slice.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL   %s\n", what.c_str());
        ++failures;
    }
}
static void say(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Planes {
    std::vector<uint8_t> codes, scales;
};

static double value(const TpTensor& t, const Planes& p, int64_t r, int64_t c) {
    const size_t i = (size_t) (r * t.row_len() + c);
    switch (t.store) {
        case TpStore::I8Row: {
            float s;
            std::memcpy(&s, p.scales.data() + (size_t) r * 4, 4);
            return (double) s * (double) (int8_t) p.codes[i];
        }
        case TpStore::Bf16: {
            uint16_t b;
            std::memcpy(&b, p.codes.data() + i * 2, 2);
            const uint32_t u = (uint32_t) b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        case TpStore::F32: {
            float f;
            std::memcpy(&f, p.codes.data() + i * 4, 4);
            return f;
        }
        case TpStore::Fp8Row: break;   // only ever replicated; compared as bytes
    }
    return 0;
}

static std::vector<double> matvec(const TpTensor& t, const Planes& p, const std::vector<double>& x) {
    std::vector<double> y((size_t) t.rows(), 0.0);
    for (int64_t r = 0; r < t.rows(); ++r) {
        double a = 0;
        for (int64_t c = 0; c < t.row_len(); ++c) a += value(t, p, r, c) * x[(size_t) c];
        y[(size_t) r] = a;
    }
    return y;
}

static Planes random_planes(const TpTensor& t, std::mt19937_64& rng) {
    Planes p;
    p.codes.resize((size_t) (t.rows() * t.row_len()) * t.code_bytes());
    p.scales.resize((size_t) t.rows() * t.scale_bytes());
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(1e-3f, 1e-1f);
    if (t.store == TpStore::I8Row || t.store == TpStore::Fp8Row) {
        for (uint8_t& b : p.codes) b = (uint8_t) (rng() & 0xff);
        if (t.store == TpStore::I8Row)
            for (uint8_t& b : p.codes) b = (uint8_t) (int8_t) ((int) (b % 255) - 127);
        for (uint8_t& b : p.scales) b = (uint8_t) (rng() & 0xff);
    }
    if (t.store == TpStore::I8Row)
        for (int64_t r = 0; r < t.rows(); ++r) {
            const float s = ud(rng);
            std::memcpy(p.scales.data() + (size_t) r * 4, &s, 4);
        }
    for (int64_t i = 0; t.store == TpStore::F32 && i < t.rows() * t.row_len(); ++i) {
        const float f = nd(rng);
        std::memcpy(p.codes.data() + (size_t) i * 4, &f, 4);
    }
    for (int64_t i = 0; t.store == TpStore::Bf16 && i < t.rows() * t.row_len(); ++i) {
        const float f = nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        const uint16_t b = (uint16_t) (u >> 16);
        std::memcpy(p.codes.data() + (size_t) i * 2, &b, 2);
    }
    return p;
}

static std::vector<int64_t> flatten(const std::vector<core::GdnRun>& runs) {
    std::vector<int64_t> v;
    for (const core::GdnRun& r : runs)
        for (int64_t i = 0; i < r.len; ++i) v.push_back(r.start + i);
    return v;
}

// One tensor: the cards' halves tile the cut axis, pack to the half's bytes, and (cut tensors) match the whole's matvec on
// `trials` random vectors. Returns the worst relative error of a column cut's partial sums.
static double check_tensor(const TpGeom& g, const TpTensor& t, const Planes& whole, std::mt19937_64& rng, int trials) {
    const std::string what = t.name + (t.store == TpStore::I8Row ? " (i8)" : "");
    TpHalf h[2] = {tp_half(g, t, 0), tp_half(g, t, 1)};
    check(h[0].ok && h[1].ok, what + ": halves " + h[0].why + h[1].why);
    if (!h[0].ok || !h[1].ok) return 0;
    Planes ph[2];
    for (int c = 0; c < 2; ++c) {
        const TpTensor& ht = h[c].t;
        check(ht.name == t.name && ht.store == t.store && ht.split == t.split, what + ": the half keeps name, store and cut");
        ph[c].codes.assign((size_t) (ht.rows() * ht.row_len()) * ht.code_bytes() + 16, 0xA5);
        ph[c].scales.assign((size_t) ht.rows() * ht.scale_bytes() + 16, 0xA5);
        tp_apply(t, h[c], whole.codes.data(), whole.scales.data(), ph[c].codes.data(), ph[c].scales.data());
        bool guard = true;
        for (size_t i = ph[c].codes.size() - 16; i < ph[c].codes.size(); ++i) guard = guard && ph[c].codes[i] == 0xA5;
        for (size_t i = ph[c].scales.size() - 16; i < ph[c].scales.size(); ++i) guard = guard && ph[c].scales[i] == 0xA5;
        check(guard, what + ": the packing writes exactly the half's bytes");
        ph[c].codes.resize(ph[c].codes.size() - 16);
        ph[c].scales.resize(ph[c].scales.size() - 16);
    }
    if (t.cls() == TpClass::Replicated) {
        check(h[0].t.bytes() == t.bytes() && ph[0].codes == whole.codes && ph[1].codes == whole.codes &&
                  ph[0].scales == whole.scales && ph[1].scales == whole.scales,
              what + ": replicated, both cards hold the whole bytes");
        return 0;
    }
    const bool cols = t.cls() == TpClass::SlicedCols;
    const std::vector<int64_t> i0 = flatten(h[0].runs), i1 = flatten(h[1].runs);
    const int64_t extent = cols ? t.ne0 : t.rows();
    std::vector<int> seen((size_t) extent, 0);
    for (int64_t i : i0) ++seen[(size_t) i];
    for (int64_t i : i1) ++seen[(size_t) i];
    bool tiled = i0.size() == i1.size() && (int64_t) (i0.size() + i1.size()) == extent;
    for (int s : seen) tiled = tiled && s == 1;
    check(tiled, what + ": the two cards' runs tile the cut axis once");
    check(h[0].t.bytes() == h[1].t.bytes() && h[0].t.bytes() * 2 == t.bytes() + (cols ? (uint64_t) t.rows() * t.scale_bytes() : 0),
          what + ": half bytes (a column cut keeps every row scale on both cards)");
    double worst = 0;
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int k = 0; k < trials; ++k) {
        std::vector<double> x((size_t) t.row_len());
        for (double& v : x) v = nd(rng);
        const std::vector<double> yf = matvec(t, whole, x);
        if (!cols) {
            bool same = true;
            for (int c = 0; c < 2; ++c) {
                const std::vector<double> yh = matvec(h[c].t, ph[c], x);
                const std::vector<int64_t>& rows = c == 0 ? i0 : i1;
                for (size_t i = 0; i < rows.size(); ++i) same = same && yh[i] == yf[(size_t) rows[i]];
            }
            check(same, what + ": each card's rows are the whole's rows");
        } else {
            std::vector<double> y(yf.size(), 0.0);
            for (int c = 0; c < 2; ++c) {
                const std::vector<int64_t>& idx = c == 0 ? i0 : i1;
                std::vector<double> xh;
                for (int64_t i : idx) xh.push_back(x[(size_t) i]);
                const std::vector<double> yh = matvec(h[c].t, ph[c], xh);
                for (size_t r = 0; r < y.size(); ++r) y[r] += yh[r];
            }
            double amax = 1e-300, err = 0;
            for (double v : yf) amax = std::max(amax, std::fabs(v));
            for (size_t r = 0; r < y.size(); ++r) err = std::max(err, std::fabs(y[r] - yf[r]));
            worst = std::max(worst, err / amax);
        }
    }
    check(worst < 1e-12, what + ": the partial sums add up to the whole (rel " + std::to_string(worst) + ")");
    return worst;
}

static const char* store_name(TpStore s) {
    switch (s) {
        case TpStore::I8Row: return "int8-row";
        case TpStore::Fp8Row: return "fp8-row";
        case TpStore::Bf16: return "bf16";
        case TpStore::F32: return "f32";
    }
    return "?";
}
static const char* class_name(TpClass c) {
    switch (c) {
        case TpClass::SlicedRows: return "SLICED_ROWS";
        case TpClass::SlicedCols: return "SLICED_COLS";
        case TpClass::Replicated: return "REPLICATED";
    }
    return "?";
}
static std::string shape(const TpTensor& t) {
    return t.ne1 > 0 ? std::to_string(t.ne0) + "x" + std::to_string(t.ne1) : std::to_string(t.ne0);
}

static void print_layer(const TpGeom& g, int layer) {
    std::printf("\nlayer %d (%s): name | store | shape (ne0 x ne1) | class | half shape | bytes whole | bytes per card\n", layer,
                tp_is_qsa(layer) ? "QSA" : "GDN");
    uint64_t whole = 0, card = 0;
    for (const TpTensor& t : tp_layer_tensors(g, layer)) {
        const TpHalf h = tp_half(g, t, 0);
        std::printf("  %-34s %-8s %-11s %-12s %-11s %10llu %10llu\n", t.name.c_str(), store_name(t.store), shape(t).c_str(),
                    class_name(t.cls()), shape(h.t).c_str(), (unsigned long long) t.bytes(), (unsigned long long) h.t.bytes());
        whole += t.bytes();
        card += h.t.bytes();
    }
    std::printf("  total whole %llu, per card %llu\n", (unsigned long long) whole, (unsigned long long) card);
}

// ---- the real pack
struct IndexRow {
    int kind = 0;
    uint64_t src_off = 0, src_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
};

static std::string key_of(const std::string& name, TpStore s, int64_t ne0, int64_t ne1) {
    return name + " " + store_name(s) + " " + std::to_string(ne0) + "x" + std::to_string(ne1);
}

static int real_pack(const TpGeom& g, const std::string& path, std::mt19937_64& rng) {
    core::ModelFile mf;
    std::string err;
    if (!mf.open(path, err) || !mf.load_meta(err)) {
        say(false, ("the pack opens: " + err).c_str());
        return 1;
    }
    const core::FileRange dense = mf.range("dense"), di_range = mf.range("dense_i8");
    std::vector<uint8_t> idx_bytes;
    if (dense.empty() || di_range.empty() || !mf.read("dense.index", idx_bytes, err)) {
        say(false, ("the pack has dense, dense_i8 and dense.index: " + err).c_str());
        return 1;
    }
    std::map<std::string, IndexRow> index;
    {
        const std::string text(idx_bytes.begin(), idx_bytes.end());
        size_t at = 0;
        while (at < text.size()) {
            size_t end = text.find('\n', at);
            if (end == std::string::npos) end = text.size();
            const std::string line = text.substr(at, end - at);
            at = end + 1;
            if (line.empty() || line[0] == '#') continue;
            char name[256] = {0};
            int file = 0;
            IndexRow r;
            unsigned long long so = 0, sb = 0, d0 = 0, d1 = 0;
            long long n0 = 0, n1 = 0;
            if (std::sscanf(line.c_str(), "%255s %d %d %llu %llu %llu %llu %lld %lld", name, &file, &r.kind, &so, &sb, &d0, &d1, &n0,
                            &n1) != 9)
                continue;
            r.src_off = so, r.src_bytes = sb, r.ne0 = n0, r.ne1 = n1;
            index[name] = r;
        }
    }
    const core::Json* di = mf.meta().get("dense_i8");
    const core::Json* hc = mf.meta().get("hc_fp8");
    const core::Json* di_t = di != nullptr ? di->get("tensors") : nullptr;
    const core::Json* hc_t = hc != nullptr ? hc->get("tensors") : nullptr;
    say(di_t != nullptr && hc_t != nullptr && !index.empty(), "the pack states dense.index, meta.dense_i8 and meta.hc_fp8");
    if (di_t == nullptr || hc_t == nullptr) return 1;

    for (int layer : {12, 15}) {
        const std::string pre = "blk." + std::to_string(layer) + ".";
        std::set<std::string> in_pack, listed;
        std::map<std::string, const core::Json*> i8;
        for (const auto& [name, r] : index)
            if (name.rfind(pre, 0) == 0 && (r.kind == 2 || r.kind == 4))
                in_pack.insert(key_of(name, r.kind == 2 ? TpStore::F32 : TpStore::Bf16, r.ne0, r.ne1));
        for (const auto& [name, e] : di_t->members)
            if (name.rfind(pre, 0) == 0) {
                in_pack.insert(key_of(name, TpStore::I8Row, (int64_t) e.get("in")->u64(), (int64_t) e.get("out")->u64()));
                i8[name] = &e;
            }
        for (const auto& [name, e] : hc_t->members)
            if (name.rfind(pre, 0) == 0)
                in_pack.insert(key_of(name, TpStore::Fp8Row, (int64_t) e.get("cols")->u64(), (int64_t) e.get("rows")->u64()));
        // a kind-0 index row is the placeholder of an int8 tensor
        bool placeholders = true;
        for (const auto& [name, r] : index)
            if (name.rfind(pre, 0) == 0 && r.kind == 0) placeholders = placeholders && i8.count(name) == 1;
        say(placeholders, "every index row without bytes has its int8 copy");
        const std::vector<TpTensor> tensors = tp_layer_tensors(g, layer);
        for (const TpTensor& t : tensors) listed.insert(key_of(t.name, t.store, t.ne0, t.ne1));
        std::string missing, extra;
        for (const std::string& k : in_pack)
            if (!listed.count(k)) missing += "\n    pack only: " + k;
        for (const std::string& k : listed)
            if (!in_pack.count(k)) extra += "\n    listed only: " + k;
        std::printf("layer %d: %zu tensors in the pack, %zu classified%s%s\n", layer, in_pack.size(), listed.size(), missing.c_str(),
                    extra.c_str());
        say(missing.empty() && extra.empty(), "every tensor of the layer is classified, with the pack's type and shape");

        // the cut tensors, real bytes
        double worst = 0;
        int n = 0;
        for (const TpTensor& t : tensors) {
            if (t.cls() == TpClass::Replicated) continue;
            Planes p;
            p.codes.resize((size_t) (t.rows() * t.row_len()) * t.code_bytes());
            p.scales.resize((size_t) t.rows() * t.scale_bytes());
            bool read = false;
            if (t.store == TpStore::I8Row) {
                const core::Json& e = *i8.at(t.name);
                read = core::read_range_at(di_range, e.get("offset")->u64(), p.codes.data(), p.codes.size(), err) &&
                       core::read_range_at(di_range, e.get("scales_offset")->u64(), p.scales.data(), p.scales.size(), err);
            } else {
                const IndexRow& r = index.at(t.name);
                read = r.src_bytes == p.codes.size() && core::read_range_at(dense, r.src_off, p.codes.data(), p.codes.size(), err);
            }
            check(read, t.name + ": read from the pack " + err);
            if (!read) continue;
            if (t.store == TpStore::F32 || t.store == TpStore::Bf16) {   // a plausible weight, not noise
                bool finite = true;
                for (int64_t i = 0; i < t.rows() * t.row_len(); ++i) finite = finite && std::isfinite(value(t, p, i / t.row_len(), i % t.row_len()));
                check(finite, t.name + ": finite values");
            }
            worst = std::max(worst, check_tensor(g, t, p, rng, 4));
            ++n;
        }
        std::printf("layer %d: %d cut tensors from the pack, 4 vectors each, worst partial-sum relative error %.3g\n", layer, n, worst);
    }
    return 0;
}

int main(int argc, char** argv) {
    std::mt19937_64 rng(20261206);
    const TpGeom g = tp_geom(kA3b);
    say(g.even() && g.h_k == 16 && g.h_v == 32 && g.s == 128 && g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && g.ff == 512 &&
            g.embd == 2048 && g.idx_dim == 128 && g.hc_lr == 256 && g.hc_width() == 8192,
        "A3b widths: 16 key / 32 value heads of 128, 16 query / 2 KV heads of 256, ff 512");

    // the cuts' shapes
    {
        TpTensor qkv, q, out;
        for (const TpTensor& t : tp_layer_tensors(g, 12)) {
            if (t.name == "blk.12.attn_qkv.weight") qkv = t;
            if (t.name == "blk.12.ssm_out.weight") out = t;
        }
        for (const TpTensor& t : tp_layer_tensors(g, 15))
            if (t.name == "blk.15.attn_q.weight") q = t;
        const TpHalf hq = tp_half(g, qkv, 1), ho = tp_half(g, out, 1), hqs = tp_half(g, q, 1);
        say(hq.ok && hq.t.ne0 == 2048 && hq.t.ne1 == 4096 && hq.runs.size() == 4 && hq.runs[0].start == 8 * 128 && hq.runs[1].start == (16 + 8) * 128 &&
                hq.runs[2].start == 2 * 16 * 128 + 8 * 128 && hq.runs[3].start == 2 * 16 * 128 + (16 + 8) * 128,
            "GDN qkv, card 1: q, k and the two value-head runs of key heads 8..15");
        say(ho.ok && ho.t.ne0 == 2048 && ho.t.ne1 == 2048 && ho.runs.size() == 2 && ho.runs[0].start == 8 * 128 && ho.runs[0].len == 8 * 128,
            "GDN out projection, card 1: columns of its value heads");
        say(hqs.ok && hqs.t.ne1 == 4096 && hqs.runs.size() == 1 && hqs.runs[0].start == 4096 && hqs.runs[0].len == 4096,
            "QSA q, card 1: the 8 {q, gate} head blocks of KV head 1");
    }

    // (a) synthetic tensors of the real geometry: a GDN layer and a QSA layer (their shared expert included)
    for (int layer : {12, 15}) {
        double worst = 0;
        int cut = 0, repl = 0;
        for (const TpTensor& t : tp_layer_tensors(g, layer)) {
            const Planes p = random_planes(t, rng);
            worst = std::max(worst, check_tensor(g, t, p, rng, 2));
            (t.cls() == TpClass::Replicated ? repl : cut)++;
        }
        std::printf("synthetic layer %d: %d cut and %d replicated tensors, worst partial-sum relative error %.3g\n", layer, cut, repl, worst);
    }
    {   // the shared expert: gate and up cut by rows, down by columns
        int rows = 0, cols = 0;
        for (const TpTensor& t : tp_layer_tensors(g, 12)) {
            if (t.name.find("shexp") == std::string::npos) continue;
            rows += t.cls() == TpClass::SlicedRows, cols += t.cls() == TpClass::SlicedCols;
        }
        say(rows == 2 && cols == 1, "shared expert: gate and up cut by rows, down by columns");
    }

    print_layer(g, 12);
    print_layer(g, 15);
    uint64_t repl_total = 0, cut_total = 0;
    for (int l = 12; l < 28; ++l)
        for (const TpTensor& t : tp_layer_tensors(g, l)) {
            if (t.cls() == TpClass::Replicated) repl_total += t.bytes();
            else cut_total += tp_half(g, t, 0).t.bytes();
        }
    std::printf("\nlayers 12..27, per card: replicated %llu bytes, cut %llu bytes (raw, without the pack's 256-byte plane padding)\n",
                (unsigned long long) repl_total, (unsigned long long) cut_total);

    // (b) the real pack
    const std::string path = argc > 1 ? argv[1] : "/srv/qwen38-models/qwen4-35b-a3b-nvfp4-v070/Qwen4-35B-A3B-NVFP4.basalt";
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        std::printf("SKIP   no pack at %s\n", path.c_str());
        std::printf("%s\n", failures ? "FAILED" : "synthetic passed");
        return failures ? 1 : 77;
    }
    if (real_pack(g, path, rng) != 0) ++failures;
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
