// src/kernels/cpu/q2_avx2_rows.inc - the Q2_0 expert rows in 256-bit lanes, several tokens at once.
//
// Included by q2_avx2.cpp (BASALT_Q2_VNNI 0: `maddubs` and `madd`) and q2_avx2_vnni.cpp (BASALT_Q2_VNNI 1: the AVX-VNNI
// instruction that does both), which name the exported function through BASALT_Q2_EXPORT.
//
// A step takes two weight blocks (128 codes, 32 bytes).  The codes are never put back in value order: bits 2k..2k+1 of
// every byte are plane k, and the quantizer left the activation in the same order (ActQ::plane).  Each plane is brought
// to bits 2..3, so three shifts and four masks decode the step for every token, and the sums carry a factor 4 that
// ActQ::scale4 takes out.  The planes' products, less the -1 code offset (ActQ::sum4), add up in 16-bit lanes (at most
// 4 * 8 * 3 * 127), so a step has one widening and one float multiply-add per token, and a row one horizontal sum.  The
// integer sums are exact on both builds, so the two give the same bits, and every token has its own accumulator with
// the same order of additions, so a row's value does not depend on the tokens beside it.

namespace basalt::kernels::cpu {
namespace {

// [d of the block at p] x 4, [d of the block at q] x 4: each load takes the fp16 scale and three code halfwords, which
// the shuffle drops.
inline __m256 q2_scales(const uint8_t* p, const uint8_t* q) {
    const __m128 a = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) p));
    const __m128 b = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) q));
    return _mm256_shuffle_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1),
                             _mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1), 0);
}

struct Q2Codes {   // the four planes, each as 4 * (0..3)
    __m256i p0, p1, p2, p3;
};

inline Q2Codes q2_codes(__m256i v) {
    const __m256i m = _mm256_set1_epi8(0x0C);
    return {_mm256_and_si256(_mm256_slli_epi16(v, 2), m), _mm256_and_si256(v, m),
            _mm256_and_si256(_mm256_srli_epi16(v, 2), m), _mm256_and_si256(_mm256_srli_epi16(v, 4), m)};
}

// 4 * sum (code - 1) * q over each int32 lane's sixteen codes (chunk c of the step: lanes 2c and 2c + 1).
inline __m256i q2_dot(const Q2Codes& w, const int8_t* plane, const int16_t* sum4) {
    const __m256i* q = (const __m256i*) plane;
    const __m256i corr = _mm256_load_si256((const __m256i*) sum4), ones = _mm256_set1_epi16(1);
#if BASALT_Q2_VNNI
    __m256i a = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w.p0, q[0]);
    a = _mm256_dpbusd_avx_epi32(a, w.p1, q[1]);
    a = _mm256_dpbusd_avx_epi32(a, w.p2, q[2]);
    a = _mm256_dpbusd_avx_epi32(a, w.p3, q[3]);
    return _mm256_sub_epi32(a, _mm256_madd_epi16(corr, ones));
#else
    const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(w.p0, q[0]), _mm256_maddubs_epi16(w.p1, q[1]));
    const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(w.p2, q[2]), _mm256_maddubs_epi16(w.p3, q[3]));
    return _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(a, b), corr), ones);
#endif
}

inline float hsum8(__m256 acc) {
    const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int NT>
void rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out, int r0, int r1) {
    constexpr size_t kStep = 2 * BB;   // two blocks
    const int steps = nblocks / 2;
    for (int r = r0; r < r1; ++r) {
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        const uint8_t* p = w + (size_t) r * row_bytes;
        const auto step = [&](int s, __m256i v, __m256 d) {
            const Q2Codes c = q2_codes(v);
            for (int t = 0; t < NT; ++t) {
                const __m256i dot = q2_dot(c, a[t]->plane + (size_t) s * 128, a[t]->sum4 + (size_t) s * 16);
                const __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(dot), _mm256_load_ps(a[t]->scale4 + (size_t) s * 8));
                acc[t] = _mm256_fmadd_ps(d, x, acc[t]);
            }
        };
        for (int s = 0; s < steps; ++s, p += kStep) {
            const __m128i lo = _mm_loadu_si128((const __m128i*) (p + 2));
            step(s, _mm256_inserti128_si256(_mm256_castsi128_si256(lo), _mm_loadu_si128((const __m128i*) (p + BB + 2)), 1),
                 q2_scales(p, p + BB));
        }
        if (nblocks & 1)   // the last block alone: the quantizer left zeros in the step's upper half
            step(steps, _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i*) (p + 2))), q2_scales(p, p));
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(acc[t]);
    }
}

}  // namespace

void BASALT_Q2_EXPORT(q2_0_gguf_rows_multi_avx2)(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
                                                 int nt, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = nt - t0 < MAXT ? nt - t0 : MAXT;
        switch (k) {
            case 1: rows<1>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 2: rows<2>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 3: rows<3>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 4: rows<4>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 5: rows<5>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 6: rows<6>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 7: rows<7>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            case 8: rows<8>(w, row_bytes, nblocks, a + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
