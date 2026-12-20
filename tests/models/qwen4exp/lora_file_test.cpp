// tests/models/qwen4exp/lora_file_test.cpp - the engine's LoRA file (lora_file.hpp): what it loads, what it lists without
// loading, and what it refuses (host only).
#include "basalt/models/qwen4exp/lora_file.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct File {
    std::vector<char> b;
    template <class T> File& put(T v) {
        const char* p = reinterpret_cast<const char*>(&v);
        b.insert(b.end(), p, p + sizeof v);
        return *this;
    }
    File& header(uint32_t count, uint32_t version = 1) {
        b.insert(b.end(), "BSLTLORA", "BSLTLORA" + 8);
        return put(version).put(count);
    }
    File& module(uint32_t kind, int32_t layer, uint32_t rank, uint32_t in, uint32_t out, float scale, uint16_t fill = 0x3F80) {
        put(kind).put(layer).put(rank).put(in).put(out).put(scale);
        for (size_t i = 0; i < (size_t) rank * in + (size_t) out * rank; ++i) put(fill);
        return *this;
    }
};

int main() {
    const int64_t N = 8, V = 12, L = 4;
    lora::Adapter a;
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 0.5f);
        check(lora::parse("m", f.b, N, V, L, a).empty(), "a head module loads");
        check(a.runnable() && !a.kv_affecting(), "a head-only adapter runs and leaves the K/V alone");
        check(a.modules.size() == 1 && a.modules[0].a.size() == 2 * N && a.modules[0].b.size() == V * 2 &&
                  a.modules[0].scale == 0.5f && a.modules[0].a[0] == 0x3F80,
              "its A, B and scale as written");
        check(lora::parse("m", f.b, N, -1, L, a).empty(), "the head width may be left to the head's card");
    }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f).module(lora::kQ, 3, 2, N, 16, 1.0f);
        check(lora::parse("x", f.b, N, V, L, a).empty(), "a layer module is read");
        check(a.runnable() && a.kv_affecting(), "a layer module runs and changes the K/V");
        check(a.modules[1].a.size() == 2 * N && a.modules[1].b.size() == 16 * 2, "a layer module keeps its weights");
    }
    auto refused = [&](File f, const char* what) {
        const std::string why = lora::parse("bad", f.b, N, V, L, a);
        check(!why.empty(), what);
        if (!why.empty()) std::printf("      (%s)\n", why.c_str());
    };
    { File f; f.b = {'N', 'O', 'P', 'E'}; refused(f, "refused: not the magic"); }
    { File f; f.header(1, 2).module(lora::kHead, -1, 2, N, V, 1.0f); refused(f, "refused: another version"); }
    { File f; f.header(0); refused(f, "refused: no modules"); }
    { File f; f.header(1).module(99, 0, 2, N, V, 1.0f); refused(f, "refused: an unknown kind"); }
    { File f; f.header(1).module(lora::kHead, -1, 0, N, V, 1.0f); refused(f, "refused: rank 0"); }
    { File f; f.header(1).module(lora::kHead, -1, 257, N, V, 1.0f); refused(f, "refused: rank above 256"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N + 1, V, 1.0f); refused(f, "refused: a head of another width"); }
    { File f; f.header(1).module(lora::kHead, 3, 2, N, V, 1.0f); refused(f, "refused: a head with a layer"); }
    { File f; f.header(1).module(lora::kQ, (int32_t) L, 2, N, 16, 1.0f); refused(f, "refused: a layer past the model"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, std::nanf("")); refused(f, "refused: a NaN scale"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f, 0x7FC0); refused(f, "refused: a NaN weight"); }
    {   // in_proj_a / in_proj_b are runnable modules since cd2d8901c (the delta enters the GDN gate kernels)
        File f;
        f.header(2).module(lora::kGdnA, 0, 2, N, 32, 1.0f).module(lora::kGdnB, 0, 2, N, 32, 1.0f);
        check(lora::parse("ab", f.b, N, V, L, a).empty() && a.runnable(), "in_proj_a / in_proj_b modules load and run");
    }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f, 0x7F80); refused(f, "refused: an infinite weight"); }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f).module(lora::kHead, -1, 2, N, V, 1.0f);
        refused(f, "refused: a module twice");
    }
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f);
        f.b.pop_back();
        refused(f, "refused: truncated weights");
    }
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f).put((uint8_t) 0);
        refused(f, "refused: trailing bytes");
    }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f);
        refused(f, "refused: fewer modules than the count");
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}
