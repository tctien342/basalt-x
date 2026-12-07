// tests/models/qwen4exp/kernels/idx_f16_overlap.cpp - how much does storing the indexer's pooled keys as fp16 move the
// top-512 block selection?
//
//     build/idx_f16_overlap [--selftest] [--queries N] [--seed S] [--keys FILE]
//
// For each context length N (128K, 256K, 512K cells: N / 4 pooled blocks) it draws one set of pooled keys and a few
// decode queries, then selects the 512 best blocks (the engine's 2048 cells) twice:
//   * fp32 keys: the scores on the host (double accumulation of the fp32 products, relu per head, summed over heads);
//   * fp16 keys: the scores of the engine's own kernel (qsa_block_scores) on the keys rounded to fp16 bits.
// and prints the overlap of the two sets, per N: the mean and the worst over the queries.  Selection is by score,
// ties to the lower block, over the completed blocks.  The fp16 side's scores are also checked against the host's
// scores of the same fp16 keys (kernel consistency: relative to the largest score, 1e-4).
//
// The default data is random but shaped like the indexer's: a block key is the mean of four RMS-normed cell keys that
// share a drifting topic direction, so neighbouring blocks correlate; a query is an RMS-normed draw leaning towards a few
// blocks' keys, which makes the score row peaked like a real one.  --keys FILE: the keys come from a dump instead - raw
// little-endian float32 rows of idx_dim, as many as the file holds (N is capped at 4 x rows); the queries lean towards
// them the same way.  --selftest: one small N, exit status 1 only when the kernel disagrees with the host (the overlap is
// reported, not asserted).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

constexpr int kTop = 512;   // blocks: the engine's 2048-cell selection

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 256), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

void rms_norm(float* v, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) v[i] * v[i];
    const float f = (float) (1.0 / std::sqrt(ss / n + 1e-6));
    for (int i = 0; i < n; ++i) v[i] *= f;
}

// the blocks `[0, n)` of `score` ordered by (score descending, index ascending): the first kTop of them
std::vector<int> top_blocks(const std::vector<float>& score, int64_t n) {
    std::vector<int> idx((size_t) n);
    std::iota(idx.begin(), idx.end(), 0);
    auto better = [&](int a, int b) { return score[(size_t) a] != score[(size_t) b] ? score[(size_t) a] > score[(size_t) b] : a < b; };
    std::nth_element(idx.begin(), idx.begin() + kTop, idx.end(), better);
    idx.resize(kTop);
    std::sort(idx.begin(), idx.end());
    return idx;
}

double overlap(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> common;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
    return 100.0 * (double) common.size() / (double) a.size();
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    int nq = 4;
    unsigned seed = 1;
    std::string keys_file;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--queries" && i + 1 < argc) nq = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (unsigned) std::atoi(argv[++i]);
        else if (a == "--keys" && i + 1 < argc) keys_file = argv[++i];
        else { std::fprintf(stderr, "usage: idx_f16_overlap [--selftest] [--queries N] [--seed S] [--keys FILE]\n"); return 2; }
    }
    if (nq < 1 || nq > 8) { std::fprintf(stderr, "--queries takes 1..8\n"); return 2; }

    const k::QsaShapes S = k::qsa_real_shapes();
    const int D = (int) S.idx_dim, H = (int) S.idx_n_head, R = (int) S.idx_block;
    if (D != 128 || H != 4 || R != 4) { std::fprintf(stderr, "idx_f16_overlap: geometry %d x %d x %d is not 128 x 4 x 4\n", D, H, R); return 2; }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) { std::printf("no CUDA device: skipped\n"); return 77; }

    std::vector<float> file_keys;
    if (!keys_file.empty()) {
        FILE* f = std::fopen(keys_file.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", keys_file.c_str()); return 2; }
        std::fseek(f, 0, SEEK_END);
        const long bytes = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        file_keys.resize((size_t) bytes / 4 / D * D);
        if (std::fread(file_keys.data(), 4, file_keys.size(), f) != file_keys.size()) { std::fprintf(stderr, "short read\n"); return 2; }
        std::fclose(f);
        std::printf("keys from %s: %zu rows of %d\n", keys_file.c_str(), file_keys.size() / D, D);
    }

    std::vector<int64_t> sizes = selftest ? std::vector<int64_t>{32768} : std::vector<int64_t>{131072, 262144, 524288};
    int bad = 0;
    std::printf("%-10s %-9s %-26s %s\n", "cells N", "blocks", "top-512 overlap fp32 vs fp16", "kernel vs host fp16 (rel. to max score)");
    for (int64_t N : sizes) {
        int64_t nb = N / R;                  // completed blocks (n_kv = N, the tail is empty)
        if (!file_keys.empty()) nb = std::min<int64_t>(nb, (int64_t) (file_keys.size() / D));
        const int64_t n_kv = nb * R;
        if (nb <= kTop) { std::printf("%-10lld too few blocks (%lld)\n", (long long) N, (long long) nb); continue; }
        const int64_t max_blocks = nb + 2;
        std::mt19937 rng(seed * 7919u + (unsigned) N);
        std::normal_distribution<float> nd(0.f, 1.f);

        // the keys, fp32 as the indexer produced them (before the fp16 store)
        std::vector<float> key((size_t) (nb + 1) * D);
        if (!file_keys.empty()) {
            std::copy(file_keys.begin(), file_keys.begin() + (size_t) nb * D, key.begin());
        } else {
            std::vector<float> topic((size_t) D), cell((size_t) D);
            for (auto& x : topic) x = nd(rng);
            for (int64_t b = 0; b < nb; ++b) {
                if (b % 64 == 0) {   // the topic drifts
                    for (auto& x : topic) x = 0.9f * x + 0.44f * nd(rng);
                    rms_norm(topic.data(), D);
                }
                float* kb = key.data() + (size_t) b * D;
                std::fill(kb, kb + D, 0.f);
                for (int c = 0; c < R; ++c) {
                    for (int i = 0; i < D; ++i) cell[(size_t) i] = 0.8f * topic[(size_t) i] + 0.6f * nd(rng);
                    rms_norm(cell.data(), D);
                    for (int i = 0; i < D; ++i) kb[i] += cell[(size_t) i] / (float) R;
                }
                rms_norm(kb, D);
            }
        }
        for (int i = 0; i < D; ++i) key[(size_t) nb * D + i] = nd(rng);   // the spare key (block n_bid: not selectable)
        rms_norm(key.data() + (size_t) nb * D, D);

        // the keys as stored: fp16 bits, and what they read back as
        std::vector<uint16_t> bits(key.size());
        std::vector<float> key16(key.size());
        for (size_t i = 0; i < key.size(); ++i) {
            bits[i] = k::f16_from_f32(key[i]);
            key16[i] = k::f32_from_f16(bits[i]);
        }

        // the queries: RMS-normed, leaning towards a few blocks' keys (a peaked score row)
        std::vector<float> q((size_t) nq * H * D);
        for (int i = 0; i < nq; ++i)
            for (int h = 0; h < H; ++h) {
                float* qh = q.data() + ((size_t) i * H + h) * D;
                for (int j = 0; j < D; ++j) qh[j] = nd(rng);
                for (int r = 0; r < 3; ++r) {
                    const float* kb = key.data() + (size_t) (rng() % (uint32_t) nb) * D;
                    for (int j = 0; j < D; ++j) qh[j] += 1.5f * kb[j];
                }
                rms_norm(qh, D);
            }

        // the engine's kernel on the fp16 keys
        const std::vector<uint16_t> dead_bits(bits.begin() + (size_t) nb * D, bits.end());
        uint16_t* d_pooled = upload(bits);
        uint16_t* d_dead = upload(dead_bits);
        float* d_q = upload(q);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) k::qsa_step_fill(steps.data() + (size_t) i * k::kStepCount, n_kv - 1, S);
        int32_t* d_steps = upload(steps);
        float* d_scores = nullptr;
        ck(cudaMalloc(&d_scores, (size_t) nq * max_blocks * 4 + 256), "malloc scores");
        k::qsa_block_scores(d_pooled, D, d_dead, d_q, d_steps, nq, max_blocks, S, d_scores, nullptr);
        ck(cudaDeviceSynchronize(), "scores");
        std::vector<float> gpu((size_t) nq * max_blocks);
        ck(cudaMemcpy(gpu.data(), d_scores, gpu.size() * 4, cudaMemcpyDeviceToHost), "download");
        ck(cudaFree(d_pooled), "free"); ck(cudaFree(d_dead), "free"); ck(cudaFree(d_q), "free");
        ck(cudaFree(d_steps), "free"); ck(cudaFree(d_scores), "free");

        double sum = 0, worst = 100.0, kernel_err = 0;
        for (int i = 0; i < nq; ++i) {
            std::vector<float> s32((size_t) nb), s16((size_t) nb);
            for (int64_t b = 0; b < nb; ++b) {
                double a32 = 0, a16 = 0;
                for (int h = 0; h < H; ++h) {
                    const float* qh = q.data() + ((size_t) i * H + h) * D;
                    double d32 = 0, d16 = 0;
                    for (int j = 0; j < D; ++j) {
                        d32 += (double) qh[j] * (double) key[(size_t) b * D + j];
                        d16 += (double) qh[j] * (double) key16[(size_t) b * D + j];
                    }
                    a32 += d32 > 0 ? d32 : 0;
                    a16 += d16 > 0 ? d16 : 0;
                }
                s32[(size_t) b] = (float) a32;
                s16[(size_t) b] = (float) a16;
            }
            std::vector<float> g((size_t) nb);
            double mx = 1e-30;
            for (int64_t b = 0; b < nb; ++b) {
                g[(size_t) b] = gpu[(size_t) i * max_blocks + b];
                mx = std::max(mx, (double) std::fabs(s16[(size_t) b]));
            }
            for (int64_t b = 0; b < nb; ++b) kernel_err = std::max(kernel_err, std::fabs((double) g[(size_t) b] - s16[(size_t) b]) / mx);
            const double ov = overlap(top_blocks(s32, nb), top_blocks(g, nb));
            sum += ov;
            worst = std::min(worst, ov);
        }
        const bool kernel_ok = kernel_err <= 1e-4;
        if (!kernel_ok) ++bad;
        std::printf("%-10lld %-9lld mean %6.2f%%  worst %6.2f%% (%d q)   %.2e %s\n", (long long) n_kv, (long long) nb, sum / nq,
                    worst, nq, kernel_err, kernel_ok ? "" : "*** the kernel disagrees with the host ***");
    }
    return bad ? 1 : 0;
}
