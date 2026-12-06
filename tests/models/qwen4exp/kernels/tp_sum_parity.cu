// tests/models/qwen4exp/kernels/tp_sum_parity.cu - the cross-card sums of tp_sum.hpp on two GPUs (needs P2P; exit 77 without):
//   decode   rows 1, 2, 4, 8 x fp32 / bf16 wire x 4 / 8 blocks: a captured graph (epoch + 32 chained sums, the sum of step i feeds the
//            partial of step i + 1) replayed 1000 times on both cards at once; both cards' results equal each other and the host's
//            same-order arithmetic bit for bit, no timeout; prints the median microseconds per sum (with the chain kernel)
//   timeout  a graph on one card only (the peer never arrives) gives up after ~200 ms with an error, no hang
//   prefill  [C][2048] chunks of 1024 / 4096 rows in 1 / 8 sub-chunks (and 1000 rows in 3, in place), bf16 wire through the copy engines
//   tp_sum_parity [DEV_A DEV_B]       default devices 0 and 1
#include "basalt/models/qwen4exp/kernels/tp_sum.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int kWidth = 2048, kSums = 32, kReplays = 1000;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

uint16_t to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
float rbf(float f) {
    const uint32_t u = (uint32_t) to_bf16(f) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

// x <- x / 4 + base: the cheap step between two sums (exact multiply, one add, so host and device agree bitwise)
__global__ void chain_kernel(float* x, const float* base, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fadd_rn(__fmul_rn(x[i], 0.25f), base[i]);
}

std::vector<float> random_vec(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> d(-2.f, 2.f);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
float* upload(const std::vector<float>& v) {
    float* d = nullptr;
    ck(cudaMalloc(&d, v.size() * 4), "malloc");
    ck(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload");
    return d;
}
std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost), "download");
    return v;
}
float med(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class F>
cudaGraphExec_t capture(int dev, cudaStream_t s, F&& fn) {
    ck(cudaSetDevice(dev), "device");
    cudaGraph_t g;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "begin capture");
    try {
        fn();
    } catch (...) {
        cudaGraph_t junk = nullptr;
        cudaStreamEndCapture(s, &junk);
        if (junk) cudaGraphDestroy(junk);
        cudaGetLastError();
        throw;
    }
    ck(cudaStreamEndCapture(s, &g), "end capture");
    cudaGraphExec_t ex;
    ck(cudaGraphInstantiate(&ex, g, 0), "instantiate");
    cudaGraphDestroy(g);
    ck(cudaGraphUpload(ex, s), "upload graph");   // a first launch must not be slow: a sum spins for its peer
    ck(cudaStreamSynchronize(s), "graph upload sync");
    return ex;
}

struct Card {
    int dev = 0;
    cudaStream_t s = nullptr;
    float *x = nullptr, *base = nullptr;   // the running partial [n], the per-step bases [kSums][n]
    std::vector<float> hbase;
};

// ---- decode ----
bool decode_case(TpSumSide* side, Card* c, TpSumWire wire, int rows, int blocks, std::mt19937& rng) {
    const int n = rows * kWidth;
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(c[i].dev), "device");
        c[i].hbase = random_vec(rng, (size_t) kSums * n);
        ck(cudaMalloc(&c[i].x, (size_t) n * 4), "malloc");
        c[i].base = upload(c[i].hbase);
    }
    cudaGraphExec_t ex[2];
    for (int i = 0; i < 2; ++i) {
        ex[i] = capture(c[i].dev, c[i].s, [&] {
            ck(cudaMemcpyAsync(c[i].x, c[i].base, (size_t) n * 4, cudaMemcpyDeviceToDevice, c[i].s), "x0");
            tp_sum_epoch(side[i], c[i].s);
            for (int k = 0; k < kSums; ++k) {
                tp_sum_rows(side[i], c[i].x, c[i].x, rows, kWidth, k, kSums, blocks, c[i].s);
                if (k + 1 < kSums) chain_kernel<<<(n + 255) / 256, 256, 0, c[i].s>>>(c[i].x, c[i].base + (size_t) (k + 1) * n, n);
            }
        });
    }
    // the host's arithmetic: the same adds in the same order (bf16 wire: both operands rounded)
    std::vector<float> p[2] = {std::vector<float>(c[0].hbase.begin(), c[0].hbase.begin() + n), std::vector<float>(c[1].hbase.begin(), c[1].hbase.begin() + n)};
    std::vector<float> ref(n);
    for (int k = 0; k < kSums; ++k) {
        for (int j = 0; j < n; ++j) {
            ref[j] = wire == TpSumWire::BF16 ? rbf(p[0][j]) + rbf(p[1][j]) : p[0][j] + p[1][j];
            for (int i = 0; i < 2; ++i) if (k + 1 < kSums) p[i][j] = ref[j] * 0.25f + c[i].hbase[(size_t) (k + 1) * n + j];
        }
    }
    std::vector<cudaEvent_t> ev(2 * kReplays);
    ck(cudaSetDevice(c[0].dev), "device");
    for (cudaEvent_t& e : ev) ck(cudaEventCreate(&e), "event");
    bool first_ok = true;
    for (int r = 0; r < kReplays; ++r) {
        for (int i = 0; i < 2; ++i) {   // back to back: the second card's launch follows the first's at once
            ck(cudaSetDevice(c[i].dev), "device");
            if (i == 0) ck(cudaEventRecord(ev[2 * r], c[0].s), "event");
            ck(cudaGraphLaunch(ex[i], c[i].s), "launch");
            if (i == 0) ck(cudaEventRecord(ev[2 * r + 1], c[0].s), "event");
        }
        if (r == 0) {   // the first replay on its own
            for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(c[i].dev), "device"); ck(cudaStreamSynchronize(c[i].s), "sync"); }
            first_ok = same_bits(download(c[0].x, n), ref) && same_bits(download(c[1].x, n), ref);
        }
    }
    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(c[i].dev), "device"); ck(cudaStreamSynchronize(c[i].s), "sync"); }
    std::vector<float> ms(kReplays);
    for (int r = 0; r < kReplays; ++r) ck(cudaEventElapsedTime(&ms[r], ev[2 * r], ev[2 * r + 1]), "elapsed");
    for (cudaEvent_t e : ev) cudaEventDestroy(e);
    const std::vector<float> r0 = download(c[0].x, n), r1 = download(c[1].x, n);
    const bool ident = same_bits(r0, r1), match = same_bits(r0, ref);
    const unsigned e0 = tp_sum_error(side[0]), e1 = tp_sum_error(side[1]);
    const bool ok = ident && match && first_ok && e0 == 0 && e1 == 0;
    std::printf("RESULT decode wire=%s rows=%d blocks=%d us_per_sum=%.2f identical=%d host_ref=%d first_replay=%d err=%u/%u %s\n",
                wire == TpSumWire::BF16 ? "bf16" : "fp32", rows, blocks, med(ms) * 1000.f / kSums, ident, match, first_ok, e0, e1, ok ? "ok" : "FAIL");
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(c[i].dev), "device");
        cudaGraphExecDestroy(ex[i]);
        cudaFree(c[i].x);
        cudaFree(c[i].base);
    }
    return ok;
}

// ---- timeout: the peer never replays ----
bool timeout_case(int dev_a, int dev_b, cudaStream_t sa) {
    TpSumSide a, b;
    std::string err;
    if (!tp_sum_init(a, b, dev_a, dev_b, 8, kWidth, TpSumWire::F32, 0, err)) throw std::runtime_error(err);
    ck(cudaSetDevice(dev_a), "device");
    float* x = nullptr;
    ck(cudaMalloc(&x, (size_t) 8 * kWidth * 4), "malloc");
    ck(cudaMemset(x, 0, (size_t) 8 * kWidth * 4), "memset");
    cudaGraphExec_t ex = capture(dev_a, sa, [&] {
        tp_sum_epoch(a, sa);
        tp_sum_rows(a, x, x, 8, kWidth, 0, 1, 4, sa);
    });
    ck(cudaSetDevice(dev_a), "device");
    const auto t0 = std::chrono::steady_clock::now();
    ck(cudaGraphLaunch(ex, sa), "launch");
    ck(cudaStreamSynchronize(sa), "sync");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const unsigned ea = tp_sum_error(a), eb = tp_sum_error(b);
    const bool ok = ms > 150.0 && ms < 600.0 && ea != 0 && eb == 0;
    std::printf("RESULT timeout elapsed_ms=%.1f err_a=%u err_b=%u %s\n", ms, ea, eb, ok ? "ok" : "FAIL");
    cudaGraphExecDestroy(ex);
    cudaFree(x);
    tp_sum_free(a, b);
    return ok;
}

// ---- prefill ----
bool prefill_case(TpSumSide* side, Card* c, int rows, int sub, bool in_place, std::mt19937& rng) {
    const size_t n = (size_t) rows * kWidth;
    std::vector<float> h[2] = {random_vec(rng, n), random_vec(rng, n)}, ref(n);
    for (size_t j = 0; j < n; ++j) ref[j] = rbf(h[0][j]) + rbf(h[1][j]);
    float *part[2], *out[2];
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(c[i].dev), "device");
        part[i] = upload(h[i]);
        out[i] = part[i];
        if (!in_place) ck(cudaMalloc(&out[i], n * 4), "malloc");
    }
    const int reps = in_place ? 1 : 13;   // an in-place sum destroys its input: one run per upload
    std::vector<float> ms;
    bool ok = true;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(c[i].dev), "device"); tp_sum_chunk_send(side[i], part[i], rows, kWidth, sub, c[i].s); }
        for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(c[i].dev), "device"); tp_sum_chunk_add(side[i], out[i], rows, kWidth, sub, c[i].s); }
        for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(c[i].dev), "device"); ck(cudaStreamSynchronize(c[i].s), "sync"); }
        if (r >= 3 || reps == 1) ms.push_back((float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (r < 2 || r == reps - 1) {   // the first two and the last: a stale peer buffer from the previous call would show here
            const std::vector<float> o0 = download(out[0], n), o1 = download(out[1], n);
            ok = ok && same_bits(o0, ref) && same_bits(o1, ref);
        }
    }
    std::printf("RESULT prefill rows=%d sub=%d in_place=%d ms=%.3f identical_to_host_ref=%d %s\n", rows, sub, in_place, med(ms), ok, ok ? "ok" : "FAIL");
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(c[i].dev), "device");
        cudaFree(part[i]);
        if (!in_place) cudaFree(out[i]);
    }
    return ok;
}

int run(int dev_a, int dev_b) {
    std::mt19937 rng(20261206);
    Card c[2];
    c[0].dev = dev_a;
    c[1].dev = dev_b;
    for (Card& k : c) {
        ck(cudaSetDevice(k.dev), "device");
        ck(cudaStreamCreateWithFlags(&k.s, cudaStreamNonBlocking), "stream");
    }
    bool pass = true;
    for (TpSumWire wire : {TpSumWire::F32, TpSumWire::BF16}) {
        TpSumSide side[2];
        std::string err;
        if (!tp_sum_init(side[0], side[1], dev_a, dev_b, 8, kWidth, wire, 0, err)) throw std::runtime_error(err);
        for (int rows : {1, 2, 4, 8})
            for (int blocks : {4, 8}) pass = decode_case(side, c, wire, rows, blocks, rng) && pass;
        tp_sum_free(side[0], side[1]);
    }
    pass = timeout_case(dev_a, dev_b, c[0].s) && pass;
    {
        TpSumSide side[2];
        std::string err;
        if (!tp_sum_init(side[0], side[1], dev_a, dev_b, 8, kWidth, TpSumWire::F32, 4096, err)) throw std::runtime_error(err);
        for (int rows : {1024, 4096})
            for (int sub : {1, 8}) pass = prefill_case(side, c, rows, sub, false, rng) && pass;
        pass = prefill_case(side, c, 1000, 3, false, rng) && pass;
        pass = prefill_case(side, c, 1000, 3, true, rng) && pass;
        tp_sum_free(side[0], side[1]);
    }
    for (Card& k : c) { ck(cudaSetDevice(k.dev), "device"); cudaStreamDestroy(k.s); }
    return pass ? 0 : 1;
}

}   // namespace

int main(int argc, char** argv) {
    int dev_a = 0, dev_b = 1, ndev = 0;
    if (argc >= 2 && (!std::strcmp(argv[1], "--help") || (argc != 3))) {   // before any CUDA call
        std::printf("usage: tp_sum_parity [DEV_A DEV_B]   (default devices 0 and 1; needs two GPUs with P2P, exit 77 otherwise)\n");
        return argc == 2 && !std::strcmp(argv[1], "--help") ? 0 : 2;
    }
    if (argc >= 3) { dev_a = std::atoi(argv[1]); dev_b = std::atoi(argv[2]); }
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2 || dev_a == dev_b || dev_a >= ndev || dev_b >= ndev) {
        std::printf("tp_sum_parity: needs two GPUs, skipped\n");
        return 77;
    }
    int p01 = 0, p10 = 0;
    cudaDeviceCanAccessPeer(&p01, dev_a, dev_b);
    cudaDeviceCanAccessPeer(&p10, dev_b, dev_a);
    if (!p01 || !p10) {
        std::printf("tp_sum_parity: no P2P between devices %d and %d, skipped\n", dev_a, dev_b);
        return 77;
    }
    int rc = 1;
    try {
        rc = run(dev_a, dev_b);
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
    }
    std::printf("%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
