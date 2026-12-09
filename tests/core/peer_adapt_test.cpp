// The peer tier's swap round, as the landing-gated cadence (--peer-adapt-every) relies on it: a round leaves its
// copies pending and visible in incoming(), a second round before landing never picks them again, apply_pending lands
// them with the source bytes, and the next round after landing picks the next candidates.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace basalt::core;
constexpr int dim = 256, layers = 2, experts = 6, resident = 3;

void check(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

// Experts in page-locked memory (the peer copies only from such sources); expert i holds the byte i + 1.
class PinnedSource : public ExpertSource {
public:
    PinnedSource(size_t bytes) : bytes_(bytes) {
        for (int i = 0; i < layers * experts; ++i) {
            void* p = nullptr;
            check(cudaHostAlloc(&p, bytes, cudaHostAllocPortable) == cudaSuccess, "cudaHostAlloc");
            std::memset(p, i + 1, bytes);
            blobs_.push_back((uint8_t*) p);
        }
    }
    ~PinnedSource() override {
        for (uint8_t* p : blobs_) cudaFreeHost(p);
    }
    const uint8_t* blob(int64_t layer, int64_t expert) override { return blobs_[(size_t) (layer * experts + expert)]; }
    bool pinned(int64_t, int64_t) const override { return true; }

private:
    size_t bytes_;
    std::vector<uint8_t*> blobs_;
};

std::vector<size_t> sorted(std::vector<size_t> v) {
    std::sort(v.begin(), v.end());
    return v;
}

void run(size_t bytes) {
    std::string err;
    PinnedSource src(bytes);
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(resident, (int64_t) bytes), err), err);
    for (int e = 0; e < resident; ++e) {   // layer 0: experts 0..2 resident, one slot each
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, bytes);
    }
    check(peer.read_wait(err), err);

    const std::vector<int32_t> main(layers * experts, -1);   // the main card holds nothing
    std::vector<float> usage(layers * experts, 0);
    auto bytes_ok = [&](int e) {
        const int32_t slot = peer.residency()[(size_t) e];
        check(slot >= 0, "expert " + std::to_string(e) + " not resident");
        std::vector<uint8_t> read(bytes);
        peer.slot_out(slot, read.data(), 0, bytes);
        check(peer.read_wait(err), err);
        check(std::memcmp(read.data(), src.blob(0, e), bytes) == 0, "slot bytes differ from the source of expert " + std::to_string(e));
    };

    // a: two candidates (gain well over 1.5 against the least-used residents 0 and 1) are swapped in
    usage[0] = 0; usage[1] = 1; usage[2] = 5;
    usage[3] = 50; usage[4] = 40; usage[5] = 30;
    check(!peer.has_pending(), "pending before any round");
    check(peer.adapt(usage.data(), main.data(), 2, err), err);
    check(peer.has_pending(), "no pending refill after a round with candidates");
    check(sorted(peer.incoming()) == std::vector<size_t>({3, 4}), "incoming is not exactly the swapped-in experts");
    check(!peer.has(0, 0) && !peer.has(0, 1) && peer.has(0, 2), "victims still resident or the kept expert gone");
    check(!peer.has(0, 3) && !peer.has(0, 4), "swapped-in experts resident before landing");
    check(peer.swaps() == 2, "swap count after the first round");

    // b: a round before landing never picks an in-flight candidate again: only expert 5 is new
    check(peer.adapt(usage.data(), main.data(), 3, err), err);
    const std::vector<size_t> in = sorted(peer.incoming());
    check(in == std::vector<size_t>({3, 4, 5}), "a second round re-picked an in-flight expert (or missed the new one)");
    check(peer.swaps() == 3, "swap count grew by more than the new pick");

    // c: landing makes them resident, with the source bytes; an idle tier's non-waiting apply is a no-op
    peer.apply_pending(true);
    check(!peer.has_pending(), "pending after landing");
    for (int e : {3, 4, 5}) { check(peer.has(0, e), "landed expert not resident"); bytes_ok(e); }
    check(!peer.has(0, 0) && !peer.has(0, 1) && !peer.has(0, 2), "an evicted expert came back");
    const std::vector<int32_t> before = peer.residency();
    peer.apply_pending(false);
    check(!peer.has_pending() && peer.residency() == before, "apply_pending(false) on an idle tier changed it");

    // d: after landing, the next round takes the next candidates (0 and 1 are hot now; 3 and 4 are the coldest)
    std::fill(usage.begin(), usage.end(), 0.0f);
    usage[0] = 60; usage[1] = 55; usage[3] = 0; usage[4] = 1; usage[5] = 9;
    check(peer.adapt(usage.data(), main.data(), 2, err), err);
    check(sorted(peer.incoming()) == std::vector<size_t>({0, 1}), "the round after landing did not pick the next candidates");
    check(!peer.has(0, 3) && !peer.has(0, 4) && peer.has(0, 5), "wrong victims in the round after landing");
    peer.apply_pending(true);
    for (int e : {0, 1, 5}) { check(peer.has(0, e), "second-round expert not resident"); bytes_ok(e); }
    check(peer.swaps() == 5 && !peer.has_pending(), "final swap count or pending");
    peer.close();
}
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    try {
        using namespace basalt::kernels::cpu;
        NativeFmt fmt;
        std::string err;
        check(native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, dim, dim, fmt, err), err);
        std::string layout;
        for (int l = 0; l < layers; ++l)
            layout += std::to_string(l) + " " + std::to_string(GGML_TYPE_Q4_K) + " " + std::to_string(GGML_TYPE_Q4_K) + " " +
                      std::to_string(l * experts * fmt.bytes) + " " + std::to_string(fmt.bytes) + "\n";
        check(expert_layout_load_text(layout, layers, experts, err, dim, dim), err);
        run(fmt.bytes);
        std::puts("peer swap round: pending, no re-pick before landing, landed bytes and the next round passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "peer_adapt_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
