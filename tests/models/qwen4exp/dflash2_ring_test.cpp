// tests/models/qwen4exp/dflash2_ring_test.cpp - the DFlash2 drafter's rings on the device after what a slot goes through: every
// row a draft may read is, bit for bit or within a rounding, the row of a session that read the same text from its start.  A
// draft is a function of those rows, its anchor and its position.
//
//     qwen4exp_dflash2_ring_test PACK.basalt      (the pack's drafter only, about 1 GB of one card; made-up taps)
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;

namespace basalt::core {
struct Dflash2RingTestAccess {
    static const uint16_t* ring(const Dflash2Drafter& d, int sess) { return d.rings_[(size_t) sess][0].k; }
};
}  // namespace basalt::core

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}
int fail(const std::string& what) { std::printf("dflash2_ring_test: %s\n", what.c_str()); return 1; }

struct Rig {
    Dflash2Drafter d;
    std::string err;
    bool ok = true;

    // the taps of text `text` at position p: every session that reads the text gets the same rows
    std::vector<float> taps(int text, int64_t p, int n) const {
        const int64_t ld = d.tap_ld();
        std::vector<float> v((size_t) (n * ld));
        for (int i = 0; i < n; ++i) {
            uint32_t x = (uint32_t) (text * 1000003 + p + i) * 2654435761u + 1;
            for (int64_t k = 0; k < ld; ++k) {
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                v[(size_t) (i * ld + k)] = (float) ((int) (x >> 16) - 32768) / 16384.0f;
            }
        }
        return v;
    }
    void commit(int lane, int sess, int text, int64_t pos, int rows, int kept) {
        const std::vector<float> v = taps(text, pos, kept), junk = taps(99, pos, rows);
        std::vector<float> all = junk;
        std::copy(v.begin(), v.end(), all.begin());
        ok = ok && cudaMemcpy(d.taps(lane), all.data(), all.size() * 4, cudaMemcpyDefault) == cudaSuccess;
        const int row0 = 0;
        ok = ok && (lane == 1 ? d.commit(1, sess, 0, rows, pos, nullptr, err)
                              : rows == kept || pos % 2 ? d.commit(0, sess, 0, rows, pos, nullptr, err)
                                                       : d.commit_window(&sess, &row0, &kept, &pos, 1, nullptr, err));
        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    }
    void read(int sess, int text, int64_t from, int64_t to) {   // as a prompt read: the chunk's last rows
        d.rewind_to(sess, from);
        const int nt = (int) std::min<int64_t>(to - from, Dflash2Drafter::kTapRows);
        commit(1, sess, text, to - nt, nt, nt);
    }
    void windows(int sess, int text, int64_t from, int64_t to) {   // windows of 8 rows that keep 1 to 8 of them
        for (int64_t p = from, k = 0; p < to; ++k) {
            const int kept = (int) std::min<int64_t>(1 + (k * 5) % 8, to - p);
            commit(0, sess, text, p, 8, kept);
            p += kept;
        }
    }
    // the rows a draft of `sess` at `pos` may read, beside the same positions of session `ref`; their count, the worst difference
    int64_t compare(int sess, int ref, int64_t pos, double& worst) {
        const int64_t lo = std::max({d.held(sess).floor(pos), pos - d.config().window, (int64_t) 0});
        ok = ok && d.held(ref).floor(pos) <= lo;
        worst = apart(sess, ref, lo, pos);
        return pos - lo;
    }
    // the worst relative difference of a head's row between two sessions' cells of positions [lo, pos)
    double apart(int sess, int ref, int64_t lo, int64_t pos) {
        const Dflash2Config& c = d.config();
        const int64_t cap = Dflash2Drafter::ring_cells(c);
        const size_t values = (size_t) (d.ring_set_bytes() / 2);
        std::vector<uint16_t> a(values), b(values);
        ok = ok && cudaMemcpy(a.data(), Dflash2RingTestAccess::ring(d, sess), values * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(b.data(), Dflash2RingTestAccess::ring(d, ref), values * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        const auto f = [](uint16_t h) {
            const int e = (h >> 10) & 31, m = h & 1023;
            const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
            return h & 0x8000 ? -v : v;
        };
        double worst = 0;
        const size_t planes = (size_t) c.layers * 2, one = values / planes;   // a plane: [cell][kv head][128] (dense_ops.hpp, attn_qk_prepare)
        for (size_t p = 0; p < planes; ++p)
            for (size_t h = 0; h < (size_t) c.n_kv; ++h)
                for (int64_t q = lo; q < pos; ++q) {
                    const size_t at = p * one + ((size_t) (q % cap) * (size_t) c.n_kv + h) * (size_t) c.head_dim;
                    double diff = 0, norm = 0;
                    for (int k = 0; k < c.head_dim; ++k) {
                        const double x = f(a[at + (size_t) k]), y = f(b[at + (size_t) k]);
                        diff += (x - y) * (x - y);
                        norm += y * y;
                    }
                    worst = std::max(worst, std::sqrt(diff / std::max(norm, 1e-12)));
                }
        return worst;
    }
    void same(const std::string& what, int sess, int ref, int64_t pos, int64_t want) {
        double worst = 0;
        const int64_t n = compare(sess, ref, pos, worst);
        check(ok && n == want && worst < 0.01, what + ": " + std::to_string(n) + " rows (expected " + std::to_string(want) +
                                                   "), worst relative difference " + std::to_string(worst) + (err.empty() ? "" : ", " + err));
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return fail("usage: qwen4exp_dflash2_ring_test PACK.basalt");
    ModelFile mf;
    std::string err;
    if (!mf.open(argv[1], err) || !mf.load_meta(err)) return fail("the pack does not open: " + err);
    const Json* kv = mf.meta().get("gguf_kv");
    const Json* e = kv ? kv->get("qwen4exp.embedding_length") : nullptr;
    const Json* b = kv ? kv->get("qwen4exp.block_count") : nullptr;
    const ModelFile::Section* sec = mf.find("dflash2");
    if (e == nullptr || b == nullptr || sec == nullptr) return fail("the pack has no DFlash2 drafter");
    ModelGeometry g;
    g.n_embd = e->i64();
    g.n_layers = b->i64();
    Rig r;
    if (!r.d.load(mf.range("dflash2"), mf.range("mtp/draft_vocab"), mf.meta(), g, 4, 16, err)) return fail("load: " + err);
    for (int s = 1; s < 4; ++s)
        if (!r.d.rings_for(s, err)) return fail(err);
    const int64_t W = r.d.config().window;
    enum { kX = 1, kY = 2 };

    r.read(0, kX, 0, 6000);   // the reference: text X read whole
    r.same("a session beside itself", 0, 0, 6000, W);

    r.read(1, kY, 0, 5000);   // a slot that held chat Y takes X back from RAM at 3000
    r.d.forget_before(1, 3000);
    r.same("restored", 1, 0, 3000, 0);
    r.read(2, kX, 0, 3000);   // what a draft would read there without the floor: the cells of chat Y
    const double foreign = r.apart(1, 2, 2952, 3000);
    check(r.ok && foreign > 0.5, "the cells below a restored position are another chat's: difference " + std::to_string(foreign));
    r.windows(1, kX, 3000, 3200);
    r.read(2, kX, 0, 3200);
    r.same("restored, 200 tokens on", 1, 2, 3200, 200);
    r.read(1, kX, 3200, 4000);
    r.read(2, kX, 3200, 4000);
    r.same("restored, 1000 tokens on", 1, 2, 4000, 1000);
    r.windows(1, kX, 4000, 6000);
    r.same("restored, 3000 tokens on", 1, 0, 6000, W);

    r.read(1, kY, 6000, 7000);   // X goes on with an answer that is thrown away, then back to 6000
    r.d.rewind_to(1, 6000);
    const int64_t cap = Dflash2Drafter::ring_cells(r.d.config());
    r.same("rewound by 1000", 1, 0, 6000, 6000 - (7000 - cap));

    r.d.forget_before(2, 0);   // another slot is lent X up to 5500 by session 0, which has run on to 6000
    if (!r.d.copy_rings(0, 2, 5500, err)) return fail(err);
    r.same("lent at 5500", 2, 0, 5500, 5500 - (6000 - Dflash2Drafter::kTapRows));   // (a read commits its last kTapRows rows)
    r.windows(2, kX, 5500, 6000);
    r.same("lent, 500 tokens on", 2, 0, 6000, W);
    if (!r.d.copy_rings(0, 3, 2000, err)) return fail(err);
    r.same("lent below what the lender holds", 3, 0, 2000, 0);

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
