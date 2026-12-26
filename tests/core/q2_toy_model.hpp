// tests/core/q2_toy_model.hpp - a small synthetic model for tests of the Q2_0 copies (core/q2_experts.hpp): the pack's experts and the GGUF with them.
#pragma once
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace q2_toy {
inline constexpr int64_t kLayers = 4, kExperts = 256, kEmbd = 640, kFf = 320, kAll = kLayers * kExperts;
inline constexpr size_t kGu = kEmbd / 64 * 18 * kFf, kDown = kFf / 64 * 18 * kEmbd, kBytes = 2 * kGu + kDown;
inline double gib(int64_t places) { return ((double) places + 0.5) * (double) kBytes / 1073741824.0; }

// the pack: the same experts as the file's, in blobs of gate, up and down
struct Pack : basalt::core::ExpertSource {
    std::vector<uint8_t> all = std::vector<uint8_t>((size_t) kAll * kBytes);
    const uint8_t* at(int64_t k) const { return all.data() + (size_t) k * kBytes; }
    const uint8_t* blob(int64_t l, int64_t e) override { return at(l * kExperts + e); }
    const uint8_t* resident_blob(int64_t l, int64_t e) const override { return at(l * kExperts + e); }
};

template <class T> inline void put(std::vector<uint8_t>& b, T v) { b.insert(b.end(), (const uint8_t*) &v, (const uint8_t*) &v + sizeof v); }

inline void write_model(const std::string& path, Pack& pack) {
    std::mt19937_64 rng(11);
    for (size_t i = 0; i < pack.all.size(); i += 18) {
        const uint16_t scale = 0x3000;
        const uint64_t codes[2] = {rng(), rng()};
        std::memcpy(&pack.all[i], &scale, 2);
        std::memcpy(&pack.all[i + 2], codes, 16);
    }
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3); put<uint64_t>(b, (uint64_t) kLayers * 3); put<uint64_t>(b, 0);
    uint64_t off = 0;
    const auto padded = [](uint64_t n) { return (n + 31) / 32 * 32; };
    for (int64_t l = 0; l < kLayers; ++l)
        for (int p = 0; p < 3; ++p) {
            const std::string name = "blk." + std::to_string(l) + ".ffn_" + (p == 0 ? "gate" : p == 1 ? "up" : "down") + "_exps.weight";
            put<uint64_t>(b, name.size());
            b.insert(b.end(), name.begin(), name.end());
            put<uint32_t>(b, 3);
            put<uint64_t>(b, (uint64_t) (p < 2 ? kEmbd : kFf)); put<uint64_t>(b, (uint64_t) (p < 2 ? kFf : kEmbd)); put<uint64_t>(b, (uint64_t) kExperts);
            put<uint32_t>(b, 42);
            put<uint64_t>(b, off);
            off += padded((p < 2 ? kGu : kDown) * (uint64_t) kExperts);
        }
    b.resize(padded(b.size()));
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    for (int64_t l = 0; l < kLayers; ++l)
        for (int p = 0; p < 3; ++p) {
            const size_t n = p < 2 ? kGu : kDown;
            for (int64_t e = 0; e < kExperts; ++e) out.write((const char*) pack.at(l * kExperts + e) + (size_t) p * kGu, (std::streamsize) n);
            const std::vector<char> zero(padded(n * (uint64_t) kExperts) - n * (size_t) kExperts, 0);
            out.write(zero.data(), (std::streamsize) zero.size());
        }
}

/// The engine's expert layout is this model's.
inline bool set_layout(std::string& err) {
    std::string layout = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(kExperts) + ", total " + std::to_string((uint64_t) kAll * kBytes) + ")\n";
    for (int64_t l = 0; l < kLayers; ++l) layout += std::to_string(l) + " 42 42 " + std::to_string((uint64_t) (l * kExperts) * kBytes) + " " + std::to_string(kBytes) + "\n";
    return basalt::kernels::cpu::expert_layout_load_text(layout, kLayers, kExperts, err, kEmbd, kFf);
}
}  // namespace q2_toy
