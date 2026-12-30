// tests/models/qwen4exp/kernels/rope_profiles_test.cpp - rope context profiles (rope_scaling.hpp), host only.
//
// The profile of a row rides in bits 30 and 29 of its rotary position word.  What a kernel needs from that is small and exact:
//   1. the word helpers round-trip and never touch the position;
//   2. a one-scaling set (no profiles) hands the word back UNCHANGED and the base constants - the engine without
//      `rope_context_profiles` computes what it always did, even for a word that happens to have bit 30 set;
//   3. a two-profile set picks the row's constants and strips the bit, and the angle a row gets is bit for bit the one
//      its own scaling gives alone (profile 0 = identity = today's unscaled angle, profile 1 = YaRN);
//   4. a set whose scalings disagree on the frequency base is refused (the kernels share one `theta_scale`);
//   5. a three-profile set does the same for native, YaRN x2 and YaRN x4, at every position a 1M context can stage.
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

using namespace basalt::kernels;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

RopeScaling yarn2() {
    RopeScaling y;
    y.type = RopeScalingType::YaRN;
    y.factor = 2.0;
    y.ext_factor = 1.0;
    y.orig_ctx = 262144;
    return y;
}
}  // namespace

int main() {
    // 1. the word
    for (const int32_t pos : {0, 1, 4095, 262143, 524287, 8 * 524288 + 17}) {
        expect(rope_word(pos, 0) == pos, "profile 0 leaves the word as the position");
        expect(rope_word_pos(rope_word(pos, 1)) == pos, "profile 1 keeps the position");
        expect(rope_word_profile(rope_word(pos, 1)) == 1 && rope_word_profile(rope_word(pos, 0)) == 0, "the profile reads back");
        expect(rope_word(pos, 1) > 0, "the word stays a positive int32");
    }

    const RopeScaling native, yarn = yarn2();
    // 2. no profiles: the base constants, the word untouched (bit 30 included)
    {
        const RopeProfiles one(yarn);
        const RopeKernelPair k = rope_kernel_pair(one, 64);
        expect(!k.mixed && !one.mixed(), "a bare scaling is not mixed");
        int32_t w = rope_word(1000, 1);
        const RopeKernelArgs& a = k.pick(w);
        expect(w == rope_word(1000, 1), "a one-scaling set does not strip the word");
        expect(same_bits(a.freq_scale, yarn.kernel_args(64).freq_scale) && same_bits(a.attn_factor, yarn.kernel_args(64).attn_factor),
               "a one-scaling set uses its base constants");
    }
    // 3. two profiles: per row, bit for bit the angle of the row's own scaling
    {
        const RopeProfiles two(native, &yarn);
        const RopeKernelPair k = rope_kernel_pair(two, 64);
        expect(k.mixed == 1 && two.mixed(), "the set is mixed");
        const float theta_scale = std::pow((float) native.freq_base, -2.0f / 64);
        for (const int32_t pos : {0, 7, 12345, 262143, 262144, 400000, 524287})
            for (int pair = 0; pair < 32; pair += 3)
                for (int prof = 0; prof < 2; ++prof) {
                    int32_t w = rope_word(pos, prof);
                    const RopeKernelArgs& a = k.pick(w);
                    expect(w == pos, "the profile bit is stripped");
                    const float extrap = (float) w * std::pow(theta_scale, (float) pair);
                    float c, s, rc, rs;
                    rope_scaled_angle(extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, c, s);
                    const RopeKernelArgs own = (prof ? yarn : native).kernel_args(64);
                    rope_scaled_angle(extrap, own.freq_scale, own.corr_low, own.corr_high, own.ext_factor, own.attn_factor, pair, rc, rs);
                    expect(same_bits(c, rc) && same_bits(s, rs), "a row's angle is its own scaling's, bit for bit");
                    if (prof == 0) {   // profile 0 is the unscaled angle of the engine before profiles
                        expect(same_bits(c, std::cos(extrap) * 1.0f) && same_bits(s, std::sin(extrap) * 1.0f),
                               "profile 0 is the plain cos/sin");
                    }
                }
        // observability: YaRN really differs from native at a long position (else the checks above prove nothing)
        const RopeKernelArgs a0 = k.a0, a1 = k.a1;
        float c0, s0, c1, s1;
        rope_scaled_angle(400000.0f, a0.freq_scale, a0.corr_low, a0.corr_high, a0.ext_factor, a0.attn_factor, 31, c0, s0);
        rope_scaled_angle(400000.0f, a1.freq_scale, a1.corr_low, a1.corr_high, a1.ext_factor, a1.attn_factor, 31, c1, s1);
        expect(!same_bits(c0, c1) || !same_bits(s0, s1), "the two profiles rotate differently");
        expect(rope_scaling_invalid(two) == nullptr, "a valid pair");
    }
    // 4. one base
    {
        RopeScaling other = yarn;
        other.freq_base = native.freq_base * 2;
        expect(rope_scaling_invalid(RopeProfiles(native, &other)) != nullptr, "two bases are refused");
    }
    // 5. three profiles
    {
        // the largest position a word carries: the last cell of the last image range of a 1M context (load/weights.cpp: a range
        // is the context and 64 cells), and a window past it
        constexpr int64_t kTop = (int64_t) (kMropeSlots + 1) * (4 * kRopeProfileOrigCells + 64) + 4096;
        static_assert(kTop < (1 << 24) && kTop <= kRopePositionMask, "a position reaches a profile bit");
        const RopeScaling y2 = rope_profile_yarn(native.freq_base, 2), y4 = rope_profile_yarn(native.freq_base, 4);
        const RopeKernelArgs want2 = yarn.kernel_args(64), got2 = y2.kernel_args(64);
        expect(std::memcmp(&want2, &got2, sizeof want2) == 0, "profile 1 of three is the run scaling YaRN x2 over 262144");
        const RopeScaling* own[] = {&native, &y2, &y4};
        const RopeProfiles three(native, &y2, &y4);
        expect(rope_scaling_invalid(three) == nullptr, "a valid set of three");
        const RopeKernelPair k = rope_kernel_pair(three, 64);
        expect(k.mixed == 2, "the set holds two alternatives");
        const float theta_scale = std::pow((float) native.freq_base, -2.0f / 64);
        for (const int32_t pos : {0, 7, 262143, 262144, 524287, 524288, 786433, 1048575, 1048576 + 64, (int32_t) kTop})
            for (int prof = 0; prof < 3; ++prof) {
                expect(rope_word(pos, prof) >= 0 && rope_word_profile(rope_word(pos, prof)) == prof && rope_word_pos(rope_word(pos, prof)) == pos,
                       "a word gives back its position and its profile");
                // the fused kernels take the image offset as a difference of words and add it to other cells
                expect(rope_word(pos, prof) - pos + (pos / 2) == rope_word(pos / 2, prof), "an offset between words keeps the profile");
                for (int pair = 0; pair < 32; ++pair) {
                    int32_t w = rope_word(pos, prof);
                    const RopeKernelArgs& a = k.pick(w);
                    expect(w == pos, "the profile bits are stripped");
                    const RopeKernelArgs alone = own[prof]->kernel_args(64);
                    const float extrap = (float) w * std::pow(theta_scale, (float) pair);
                    float c, s, rc, rs;
                    rope_scaled_angle(extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, c, s);
                    rope_scaled_angle(extrap, alone.freq_scale, alone.corr_low, alone.corr_high, alone.ext_factor, alone.attn_factor, pair, rc, rs);
                    expect(same_bits(c, rc) && same_bits(s, rs), "a row's angle is its own scaling's, bit for bit");
                }
            }
        float c2, s2, c4, s4;
        rope_scaled_angle(900000.0f, k.a1.freq_scale, k.a1.corr_low, k.a1.corr_high, k.a1.ext_factor, k.a1.attn_factor, 31, c2, s2);
        rope_scaled_angle(900000.0f, k.a2.freq_scale, k.a2.corr_low, k.a2.corr_high, k.a2.ext_factor, k.a2.attn_factor, 31, c4, s4);
        expect(!same_bits(c2, c4) || !same_bits(s2, s4), "x2 and x4 rotate differently");
        RopeScaling other = y4;
        other.freq_base *= 2;
        expect(rope_scaling_invalid(RopeProfiles(native, &y2, &other)) != nullptr, "a third base is refused");
        expect(rope_scaling_invalid(RopeProfiles(native, nullptr, &y4)) != nullptr, "profile 2 without profile 1 is refused");
    }
    if (failures == 0) std::printf("rope_profiles_test: ok\n");
    return failures == 0 ? 0 : 1;
}
