// tests/kernels/cpu/pool_numa_bench.cpp - the CPU expert pool's decode-sized layers (a few experts x 1-2 tokens, a
// GPU-like gap between them) on synthetic blobs of Flash-Next's geometry (IQ3_XXS gate/up, Q5_0 down) in an arena far
// larger than the L3 caches, its pages on the last L3 group's NUMA node (as the live LXC prefers the GPUs' node): time
// per layer against the worker count. CPU only.
//
//     SWEEP_WORKERS=31,23,15 build/pool_numa_bench [blobs=1024] [layers=3000] [workers=0 (auto)]
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/cpu.hpp"

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <fstream>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace P = basalt::platform;

namespace {
constexpr int H = 2560, FF = 640, MAXT = cpu::MAXT;

int node_of_cpu(int cpu) {
    for (int n = 0; n < 64; ++n)
        if (std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/node" + std::to_string(n) + "/cpulist").good()) return n;
    return -1;
}

void prefer_node(void* p, size_t bytes, int node) {   // mbind MPOL_PREFERRED
    if (node < 0) return;
    const unsigned long mask = 1ul << node;
    syscall(SYS_mbind, p, (unsigned long) bytes, 1, &mask, 65ul, 0u);
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void fill_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto scales = [&](size_t off, size_t len, int type) {
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t d = (uint16_t) (0x2800 + (p[off + b] & 0xff));
            std::memcpy(p + off + b, &d, 2);
        }
    };
    scales(0, 2 * f.up_off, f.gu_type);
    scales(f.down_off, f.bytes - f.down_off, f.d_type);
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int NB = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int LAYERS = argc > 2 ? std::atoi(argv[2]) : 3000;
    const int given = argc > 3 ? std::atoi(argv[3]) : 0;
    const auto groups = P::cpu_l3_groups();
    std::vector<int> gnode;
    for (const auto& g : groups) gnode.push_back(node_of_cpu(g.front()));
    std::printf("L3 groups %zu:", groups.size());
    for (size_t g = 0; g < groups.size(); ++g) std::printf(" [%zu cpus, node %d]", groups[g].size(), gnode[g]);
    std::printf("\n");
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q5_0, H, FF, f, err)) {
        std::printf("native_fmt: %s\n", err.c_str());
        return 1;
    }
    const size_t stride = (f.bytes + 63) & ~(size_t) 63;
    const size_t total = stride * (size_t) NB;
    std::printf("blob %zu bytes, %d blobs, %.2f GiB\n", f.bytes, NB, total / 1073741824.0);
    std::vector<uint8_t> nact((size_t) MAXT * cpu::kNativeActBytes);
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(H);
        for (int t = 0; t < MAXT; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(f, x.data(), nact.data() + (size_t) t * cpu::kNativeActBytes);
        }
    }
    const int W = given > 0 ? given : cpu::start_pool_workers(0, false, cpu::PoolAffinity::All).workers;
    std::vector<std::vector<float>> out((size_t) 16 * MAXT, std::vector<float>(H));

    // pages of the arena on group 1's node (as the live engine's LXC prefers), floating workers: the
    // worker count against the layer's size. SWEEP_WORKERS: a comma list of active worker counts.
    uint8_t* a = (uint8_t*) mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED) { std::printf("mmap failed\n"); return 1; }
    // 4 KiB pages as the engine's RAM experts have them; BENCH_THP=1: 2 MiB transparent huge pages
    const bool thp = std::getenv("BENCH_THP") != nullptr && std::atoi(std::getenv("BENCH_THP")) == 1;
    madvise(a, total, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    std::printf("pages: %s\n", thp ? "2 MiB (THP)" : "4 KiB");
    prefer_node(a, total, gnode.back());
    for (int b = 0; b < NB; ++b) fill_blob(a + (size_t) b * stride, f, (uint64_t) b + 1);
    cpu::ExpertPool pool(W);
    pool.straggle_on = true;   // the phase stamps
    std::mt19937 rng(11);
    auto list = [](const char* q, const char* def) {
        std::vector<int> v;
        for (q = q ? q : def; *q;) {
            v.push_back(std::atoi(q));
            while (*q && *q != ',') ++q;
            if (*q) ++q;
        }
        return v;
    };
    for (int w : list(std::getenv("SWEEP_WORKERS"), "31,15"))
        {
            pool.set_active_workers(w);
            std::printf("workers %d + host\n", pool.active_workers());
            for (auto shape : {std::pair<int, int>{1, 1}, {2, 1}, {2, 2}, {5, 1}, {5, 2}, {12, 2}}) {
                const int n = shape.first, nt = shape.second;
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                std::vector<double> us;
                const double w0 = pool.ms_ph_wake, g0 = pool.ms_ph_gu, d0 = pool.ms_ph_down, s0 = pool.ms_ph_seen,
                             st0 = pool.ms_straggle;
                const int64_t b0 = pool.ph_batches;
                for (int l = 0; l < LAYERS; ++l) {
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = a + (size_t) (rng() % (uint32_t) NB) * stride;
                        j.nt = nt;
                        for (int t = 0; t < nt; ++t) {
                            j.nact[t] = nact.data() + (size_t) t * cpu::kNativeActBytes;
                            j.out[t] = out[(size_t) e * MAXT + (size_t) t].data();
                        }
                    }
                    const double t0 = now_us();
                    if (pool.start_split_multi_native(f, jobs.data(), n)) pool.finish_split_multi_native();
                    us.push_back(now_us() - t0);
                    const double gap = now_us() + 150;   // the GPU's part of a layer: the workers spin meanwhile
                    while (now_us() < gap) {}
                }
                std::sort(us.begin(), us.end());
                double mean = 0;
                for (double v : us) mean += v;
                mean /= (double) us.size();
                std::printf("  %2d experts x %d tok: mean %7.1f us  p50 %7.1f  p90 %7.1f  (%.1f GB/s at mean)\n", n, nt, mean,
                            us[us.size() / 2], us[us.size() * 9 / 10], (double) n * (double) f.bytes / (mean * 1e3));
                const double nb = (double) (std::max)((int64_t) 1, pool.ph_batches - b0);
                std::printf("      phases us: wake %6.1f  gate/up+quant %6.1f  down %6.1f  seen %5.1f  (straggle %5.1f, %lld batches)\n",
                            (pool.ms_ph_wake - w0) * 1e3 / nb, (pool.ms_ph_gu - g0) * 1e3 / nb, (pool.ms_ph_down - d0) * 1e3 / nb,
                            (pool.ms_ph_seen - s0) * 1e3 / nb, (pool.ms_straggle - st0) * 1e3 / nb, (long long) (pool.ph_batches - b0));
            }
        }
    munmap(a, total);
    return 0;
}
