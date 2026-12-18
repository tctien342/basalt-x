// tests/prefill/peer_share_hooks_test.cpp - the share's optional hooks (Layer::x_planes, Layer::run_launch, Launch's scratch) are
// off by default and the buffers' sizes do not depend on them (host only: the default path's contract for the models that
// do not use them).
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <cstdio>

using basalt::prefill::PeerShare;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static PeerShare::Dims dims(int64_t n_embd, int64_t n_ff, int max_tokens, int top_k, int n_expert, size_t stride) {
    PeerShare::Dims d;
    d.n_embd = n_embd;
    d.n_ff = n_ff;
    d.group_bytes = stride * (size_t) d.launch_experts;
    d.act_bytes = basalt::prefill::mmq::q8_bytes(max_tokens, n_embd);
    d.max_tokens = max_tokens;
    d.max_rows = (int64_t) max_tokens * top_k;
    d.n_expert = n_expert;
    return d;
}

int main() {
    // a layer and a launch a caller fills in as before leave the hooks off
    PeerShare::Layer L;
    CHECK(L.x_planes == nullptr && L.x_bytes == 0);
    CHECK(!L.run_launch && !L.stage && !L.act && !L.act_quant);
    PeerShare::Launch l;
    CHECK(l.gu == nullptr && l.hq == nullptr);
    // the buffers' sizes (golden values: the layout the share had before the hooks, which do not change it)
    const PeerShare::Dims a = dims(768, 2048, 16384, 8, 512, 3342336);
    const PeerShare::Dims b = dims(4096, 1536, 8192, 8, 128, 6291456);
    CHECK(PeerShare::main_bytes(a) == 4194304ull && PeerShare::peer_bytes(a) == 98775808ull && PeerShare::host_bytes(a) == 30987320ull);
    CHECK(PeerShare::main_bytes(b) == 10485760ull && PeerShare::peer_bytes(b) == 189792768ull && PeerShare::host_bytes(b) == 89420344ull);
    if (g_fail == 0) std::printf("peer_share_hooks_test: PASS\n");
    return g_fail ? 1 : 0;
}
