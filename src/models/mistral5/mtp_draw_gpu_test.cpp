// src/models/mistral5/mtp_draw_gpu_test.cpp - mtp_draw (kernels.hpp) on a GPU: the proposal is the row's kMtpQ best logits (ties: the
// lower id), weighed by the softmax at the row's temperature with min_p's cut; a temperature of 0 picks the best; the picks follow q
// (many rows of one logit row, each its own drafted position, i.e. its own Philox number).
//
//     mistral5_mtp_draw_gpu_test [--device D]        exit 0 only when every check passes
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace m5 = basalt::models::mistral5;

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
    fails += ok ? 0 : 1;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

struct Out {
    std::vector<int32_t> pick, ids;
    std::vector<float> p;
};

Out run(const std::vector<float>& logits, int rows, int64_t V, const std::vector<m5::MtpDraw>& draw, const std::vector<int32_t>& pos) {
    float* d_l = nullptr;
    m5::MtpDraw* d_d = nullptr;
    int32_t *d_pos = nullptr, *d_pick = nullptr, *d_ids = nullptr;
    float* d_p = nullptr;
    cudaMalloc(&d_l, logits.size() * 4);
    cudaMalloc(&d_d, draw.size() * sizeof(m5::MtpDraw));
    cudaMalloc(&d_pos, pos.size() * 4);
    cudaMalloc(&d_pick, (size_t) rows * 4);
    cudaMalloc(&d_ids, (size_t) rows * m5::kMtpQ * 4);
    cudaMalloc(&d_p, (size_t) rows * m5::kMtpQ * 4);
    cudaMemcpy(d_l, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, draw.data(), draw.size() * sizeof(m5::MtpDraw), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
    m5::mtp_draw(d_l, rows, V, d_d, d_pos, d_pick, d_ids, d_p, nullptr);
    Out o;
    o.pick.resize((size_t) rows);
    o.ids.resize((size_t) rows * m5::kMtpQ);
    o.p.resize((size_t) rows * m5::kMtpQ);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL  CUDA: %s\n", cudaGetErrorString(e));
        ++fails;
    }
    cudaMemcpy(o.pick.data(), d_pick, o.pick.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o.ids.data(), d_ids, o.ids.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o.p.data(), d_p, o.p.size() * 4, cudaMemcpyDeviceToHost);
    for (void* q : {(void*) d_l, (void*) d_d, (void*) d_pos, (void*) d_pick, (void*) d_ids, (void*) d_p}) cudaFree(q);
    return o;
}

// The host's proposal of one row: the kMtpQ best (value desc, id asc) and their weights.
void reference(const float* l, int64_t V, const m5::MtpDraw& d, std::vector<int32_t>& ids, std::vector<float>& q) {
    std::vector<int32_t> ord((size_t) V);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + m5::kMtpQ, ord.end(), [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    ids.assign(ord.begin(), ord.begin() + m5::kMtpQ);
    q.assign(m5::kMtpQ, 0.0f);
    double z = 0;
    for (int j = 0; j < m5::kMtpQ; ++j) {
        float x = j == 0 ? 1.0f : 0.0f;
        if (d.temperature > 0.0f && j > 0) {
            x = std::exp((l[ids[(size_t) j]] - l[ids[0]]) / d.temperature);
            if (x < d.min_p) x = 0.0f;
        }
        q[(size_t) j] = x;
        z += x;
    }
    for (float& x : q) x = (float) (x / z);
}
}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--device") == 0) cudaSetDevice(std::atoi(argv[i + 1]));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    // 1. the vocabulary's size, four rows of four draws, ties among the best
    {
        const int64_t V = 131072;
        const int rows = 4;
        std::vector<float> l((size_t) rows * V);
        for (float& x : l) x = nd(rng);
        for (int r = 0; r < rows; ++r) {   // ties at the top: three columns share the best value
            float* row = l.data() + (size_t) r * V;
            const float top = *std::max_element(row, row + V) + 1.0f;
            row[V - 5] = top, row[17] = top, row[40000] = top;
        }
        const std::vector<m5::MtpDraw> draw = {{0.0f, 0.0f, 1}, {1.0f, 0.0f, 2}, {0.5f, 0.05f, 3}, {2.0f, 0.005f, 4}};
        const std::vector<int32_t> pos = {10, 11, 12, 13};
        const Out o = run(l, rows, V, draw, pos);
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> ids;
            std::vector<float> q;
            reference(l.data() + (size_t) r * V, V, draw[(size_t) r], ids, q);
            bool same_ids = true, same_q = true;
            for (int j = 0; j < m5::kMtpQ; ++j) {
                same_ids = same_ids && o.ids[(size_t) r * m5::kMtpQ + j] == ids[(size_t) j];
                same_q = same_q && std::fabs(o.p[(size_t) r * m5::kMtpQ + j] - q[(size_t) j]) <= 1e-5f + 1e-4f * q[(size_t) j];
            }
            check(same_ids, "row " + std::to_string(r) + ": the proposal's ids are the 16 best (ties: the lower id first: 17, 40000, V-5)");
            check(same_q, "row " + std::to_string(r) + ": q is the softmax at the row's temperature with min_p's cut");
            int j = 0;
            while (j < m5::kMtpQ && ids[(size_t) j] != o.pick[(size_t) r]) ++j;
            check(j < m5::kMtpQ && q[(size_t) j] > 0.0f, "row " + std::to_string(r) + ": the pick is in the proposal with q > 0");
            if (r == 0) check(o.pick[0] == 17, "temperature 0: the pick is the best (the lowest tied id)");
        }
    }
    // 2. the picks follow q: one logit row of 1000 copied into 32768 rows, each drafting its own position
    {
        const int64_t V = 1000;
        const int rows = 32768;
        std::vector<float> one((size_t) V);
        for (float& x : one) x = nd(rng) * 0.5f;
        std::vector<float> l((size_t) rows * V);
        for (int r = 0; r < rows; ++r) std::copy(one.begin(), one.end(), l.begin() + (size_t) r * V);
        const m5::MtpDraw d{1.0f, 0.01f, 12345};
        std::vector<m5::MtpDraw> draw((size_t) rows, d);
        std::vector<int32_t> pos((size_t) rows);
        std::iota(pos.begin(), pos.end(), 100);
        const Out o = run(l, rows, V, draw, pos);
        std::vector<int32_t> ids;
        std::vector<float> q;
        reference(one.data(), V, d, ids, q);
        std::vector<double> cnt(m5::kMtpQ, 0.0);
        int outside = 0;
        for (int r = 0; r < rows; ++r) {
            int j = 0;
            while (j < m5::kMtpQ && ids[(size_t) j] != o.pick[(size_t) r]) ++j;
            if (j == m5::kMtpQ || q[(size_t) j] == 0.0f) ++outside;
            else cnt[(size_t) j] += 1;
        }
        double worst = 0;
        for (int j = 0; j < m5::kMtpQ; ++j) {
            const double e = rows * (double) q[(size_t) j];
            if (e <= 0) continue;
            worst = std::max(worst, std::fabs(cnt[(size_t) j] - e) / std::sqrt(e * (1 - q[(size_t) j]) + 1e-9));
        }
        check(outside == 0, "32768 draws: every pick in the proposal with q > 0 (" + std::to_string(outside) + " outside)");
        check(worst < 5.0, "32768 draws: each id's count within 5 sigma of rows * q (worst " + std::to_string(worst) + " sigma)");
    }
    std::printf("mtp_draw_gpu_test: %s\n", fails == 0 ? "PASS" : ("FAIL (" + std::to_string(fails) + ")").c_str());
    return fails == 0 ? 0 : 1;
}
