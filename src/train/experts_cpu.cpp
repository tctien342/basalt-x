// src/train/experts_cpu.cpp - the experts on the CPU: AVX2 products of FP32 rows with weights dequantised a tile at a time.
//
// A tile (64 weight rows x 256 columns, or 32 x n_ff of the down matrix) fits the L2 cache together with the rows it is multiplied by;
// every row of a chunk reads it before the next is made.  Nothing of an expert is kept in FP32.  A chunk of a few rows costs its weights'
// decoding, so it takes tiles of whole weight rows, which read the blob in order.
#include "experts.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#define BASALT_IQ_BMI2 1
#include "kernels/cpu/iq_avx2_decode.inc"

namespace basalt::train {
namespace {

using kernels::cpu::Fmt32;
using kernels::cpu::h2f;
using kernels::cpu::u16;

BASALT_FORCEINLINE void store32(__m256i v8, __m256 lo, __m256 hi, float* out) {
    const __m128i a = _mm256_castsi256_si128(v8), b = _mm256_extracti128_si256(v8, 1);
    _mm256_storeu_ps(out, _mm256_mul_ps(lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a))));
    _mm256_storeu_ps(out + 8, _mm256_mul_ps(lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8)))));
    _mm256_storeu_ps(out + 16, _mm256_mul_ps(hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b))));
    _mm256_storeu_ps(out + 24, _mm256_mul_ps(hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8)))));
}

template <int TY>
void row_256(const uint8_t* row, int64_t c0, int64_t cols, float* out) {
    for (int64_t c = 0; c < cols; c += 256) {
        const uint8_t* b = row + (c0 + c) / 256 * Fmt32<TY>::bytes;
        const float d = h2f(u16(b)) * Fmt32<TY>::K;
        for (int s = 0; s < 8; ++s) {
            __m256i g, sgn, sc;
            Fmt32<TY>::decode(b, s >> 1, s & 1, g, sgn, sc);
            const float a = d * (float) (int16_t) _mm256_extract_epi16(sc, 0), e = d * (float) (int16_t) _mm256_extract_epi16(sc, 8);
            store32(_mm256_sign_epi8(g, sgn), _mm256_set1_ps(a), _mm256_set1_ps(e), out + c + 32 * s);
        }
    }
}

void row_iq4_nl(const uint8_t* row, int64_t c0, int64_t cols, float* out) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl), m4 = _mm_set1_epi8(15);
    for (int64_t c = 0; c < cols; c += 32) {
        const uint8_t* b = row + (c0 + c) / 32 * sizeof(block_iq4_nl);
        const __m128i q = _mm_loadu_si128((const __m128i*) (b + 2));
        const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(q, m4));
        const __m128i hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        const __m256 d = _mm256_set1_ps(h2f(u16(b)));
        store32(_mm256_set_m128i(hi, lo), d, d, out + c);
    }
}

void row_q5_0(const uint8_t* row, int64_t c0, int64_t cols, float* out) {
    // a nibble and a fifth bit: value = code - 16, so a clear bit is 0xF0 above the nibble
    const __m256i byte_of = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
    const __m256i bit = _mm256_set1_epi64x((int64_t) 0x8040201008040201), high = _mm256_set1_epi8((char) 0xF0);
    const __m128i m4 = _mm_set1_epi8(15);
    for (int64_t c = 0; c < cols; c += 32) {
        const uint8_t* b = row + (c0 + c) / 32 * sizeof(block_q5_0);
        int32_t bits;
        std::memcpy(&bits, b + 2, 4);
        const __m128i q = _mm_loadu_si128((const __m128i*) (b + 6));
        const __m256i low = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4));
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(bits), byte_of), bit), bit);
        const __m256 d = _mm256_set1_ps(h2f(u16(b)));
        store32(_mm256_or_si256(low, _mm256_andnot_si256(set, high)), d, d, out + c);
    }
}

// Half of each UE4M3 code's value, as ggml decodes an NVFP4 scale (ggml_ue4m3_to_fp32): 0x7F, a NaN, is 0 and the top bit is ignored.
const std::array<float, 128> kUe4m3Half = [] {
    std::array<float, 128> v{};
    for (int x = 1; x < 0x7F; ++x) v[(size_t) x] = std::ldexp(x < 8 ? (float) x : (float) (8 + x % 8), std::max(x / 8, 1) - 11);
    return v;
}();

void row_q2_0(const uint8_t* row, int64_t c0, int64_t cols, float* out) {
    // 8 codes of 2 bits a vector: value = code - 1
    const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), m2 = _mm256_set1_epi32(3), one = _mm256_set1_epi32(1);
    for (int64_t c = 0; c < cols; c += 64) {
        const uint8_t* b = row + (c0 + c) / 64 * sizeof(block_q2_0);
        const __m256 d = _mm256_set1_ps(h2f(u16(b)));
        for (int i = 0; i < 8; ++i) {
            const __m256i code = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(u16(b + 2 + 2 * i)), shift), m2);
            _mm256_storeu_ps(out + c + 8 * i, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(code, one))));
        }
    }
}

void row_nvfp4(const uint8_t* row, int64_t c0, int64_t cols, float* out) {
    // sub-block s of a block: values 0..7 are the low nibbles of its 8 bytes, 8..15 the high ones; without the matrix's own FP32 factor
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_fp4), m4 = _mm_set1_epi8(15);
    for (int64_t c = 0; c < cols; c += QK_NVFP4) {
        const block_nvfp4* b = (const block_nvfp4*) row + (c0 + c) / QK_NVFP4;
        for (int s = 0; s < QK_NVFP4 / QK_NVFP4_SUB; s += 2) {
            const __m128i q = _mm_loadu_si128((const __m128i*) (b->qs + 8 * s));
            const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            store32(_mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)), _mm256_set1_ps(kUe4m3Half[b->d[s] & 0x7F]),
                    _mm256_set1_ps(kUe4m3Half[b->d[s + 1] & 0x7F]), out + c + QK_NVFP4_SUB * s);
        }
    }
}

using RowFn = void (*)(const uint8_t*, int64_t, int64_t, float*);
RowFn row_fn(int type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return row_256<18>;
        case GGML_TYPE_IQ3_S: return row_256<21>;
        case GGML_TYPE_IQ2_S: return row_256<22>;
        case GGML_TYPE_IQ4_XS: return row_256<23>;
        case GGML_TYPE_IQ4_NL: return row_iq4_nl;
        case GGML_TYPE_Q5_0: return row_q5_0;
        case GGML_TYPE_Q2_0: return row_q2_0;
        case GGML_TYPE_NVFP4: return row_nvfp4;
        default: return nullptr;
    }
}

BASALT_FORCEINLINE float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// out[i][j] += <x_i, w_j>
template <int NX>
void dot_rows(const float* x, int64_t ldx, const float* w, int64_t ldw, int64_t n, float* out, int64_t ldo) {
    __m256 acc[NX][4];
    for (auto& r : acc)
        for (auto& a : r) a = _mm256_setzero_ps();
    for (int64_t c = 0; c < n; c += 8) {
        __m256 xv[NX];
        for (int i = 0; i < NX; ++i) xv[i] = _mm256_loadu_ps(x + i * ldx + c);
        for (int j = 0; j < 4; ++j) {
            const __m256 wv = _mm256_loadu_ps(w + j * ldw + c);
            for (int i = 0; i < NX; ++i) acc[i][j] = _mm256_fmadd_ps(xv[i], wv, acc[i][j]);
        }
    }
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < 4; ++j) out[i * ldo + j] += hsum(acc[i][j]);
}
// out [rows][wrows] += x [rows][n] . w [wrows][n]^T  (wrows a multiple of 4)
void mul_wt(const float* x, int64_t ldx, int64_t rows, const float* w, int64_t wrows, int64_t n, float* out, int64_t ldo) {
    for (int64_t j = 0; j < wrows; j += 4) {
        int64_t i = 0;
        for (; i + 3 <= rows; i += 3) dot_rows<3>(x + i * ldx, ldx, w + j * n, n, n, out + i * ldo + j, ldo);
        if (rows - i == 2) dot_rows<2>(x + i * ldx, ldx, w + j * n, n, n, out + i * ldo + j, ldo);
        if (rows - i == 1) dot_rows<1>(x + i * ldx, ldx, w + j * n, n, n, out + i * ldo + j, ldo);
    }
}

template <int NR>
void panel(const float* g, int64_t ldg, const float* w, int64_t wrows, int64_t ldw, float* out, int64_t ldo) {
    __m256 a[NR], b[NR];
    for (int r = 0; r < NR; ++r) {
        a[r] = _mm256_loadu_ps(out + r * ldo);
        b[r] = _mm256_loadu_ps(out + r * ldo + 8);
    }
    for (int64_t f = 0; f < wrows; ++f) {
        const __m256 w0 = _mm256_loadu_ps(w + f * ldw), w1 = _mm256_loadu_ps(w + f * ldw + 8);
        for (int r = 0; r < NR; ++r) {
            const __m256 s = _mm256_broadcast_ss(g + r * ldg + f);
            a[r] = _mm256_fmadd_ps(s, w0, a[r]);
            b[r] = _mm256_fmadd_ps(s, w1, b[r]);
        }
    }
    for (int r = 0; r < NR; ++r) {
        _mm256_storeu_ps(out + r * ldo, a[r]);
        _mm256_storeu_ps(out + r * ldo + 8, b[r]);
    }
}
// out [rows][n] += g [rows][wrows] . w [wrows][n]  (n a multiple of 16)
void mul_w(const float* g, int64_t ldg, int64_t rows, const float* w, int64_t wrows, int64_t n, float* out, int64_t ldo) {
    for (int64_t c = 0; c < n; c += 16) {
        int64_t r = 0;
        for (; r + 6 <= rows; r += 6) panel<6>(g + r * ldg, ldg, w + c, wrows, n, out + r * ldo + c, ldo);
        for (; r + 2 <= rows; r += 2) panel<2>(g + r * ldg, ldg, w + c, wrows, n, out + r * ldo + c, ldo);
        if (r < rows) panel<1>(g + r * ldg, ldg, w + c, wrows, n, out + r * ldo + c, ldo);
    }
}

constexpr int64_t kChunk = 128;    // rows of one expert computed together
constexpr int64_t kFew = 8;        // rows up to which a gate/up tile is whole weight rows
constexpr int64_t kGuRows = 64, kGuCols = 256, kDownRows = 32;
constexpr int64_t kWave = 8192;    // rows whose outputs are held before they are added to their tokens

void load(const RowView& v, int64_t width, int64_t t, int64_t c0, int64_t n, float* dst) {
    if (v.f32 != nullptr) {
        std::memcpy(dst, v.f32 + t * width + c0, (size_t) n * 4);
        return;
    }
    const __m256 s = _mm256_set1_ps(v.scale[t]);
    const uint16_t* p = v.f16 + t * width + c0;
    for (int64_t c = 0; c < n; c += 8)
        _mm256_storeu_ps(dst + c, _mm256_mul_ps(s, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (p + c)))));
}

struct Scratch {
    std::vector<float> x, w, gu, v, in;
};

struct Chunk {
    int32_t expert;
    int64_t begin, count;   // rows of the call
    int64_t slot;           // its first row in the wave's output buffer
};

// the chunk's outputs (forward) or input gradients (backward) into out [count][n_embd]
void run_chunk(const Pack& p, const Call& c, const Chunk& ch, const RowView& x, const RowView& g_y, Scratch& s, float* out) {
    const LayerFormat& f = p.layers[(size_t) c.layer];
    const int64_t N = p.n_embd, F = p.n_ff, R = ch.count;
    const uint8_t* blob = p.blob(c.layer, ch.expert);
    const int32_t* tok = c.token.data() + ch.begin;
    const int64_t cols = R <= kFew ? N : kGuCols, rows = R <= kFew ? 8 : kGuRows;   // a gate/up tile
    const float* weight = c.weight.data() + ch.begin;
    s.x.resize((size_t) std::max(kChunk * kGuCols, kFew * N));
    s.w.resize((size_t) std::max({kGuRows * kGuCols, 8 * N, kDownRows * F}));
    s.gu.assign((size_t) (R * 2 * F), 0.0f);
    for (int64_t c0 = 0; c0 < N; c0 += cols) {
        for (int64_t r = 0; r < R; ++r) load(x, N, tok[r], c0, cols, s.x.data() + r * cols);
        for (int64_t r0 = 0; r0 < 2 * F; r0 += rows) {
            dequant_tile(f.gu_type, blob, f.gu_row, r0, rows, c0, cols, f.scale(blob, r0 < F ? 0 : 1), s.w.data());
            mul_wt(s.x.data(), cols, R, s.w.data(), rows, cols, s.gu.data() + r0, 2 * F);
        }
    }
    std::memset(out, 0, (size_t) (R * N) * 4);
    const uint8_t* down = blob + f.down_off;
    if (!c.backward) {
        for (int64_t r = 0; r < R; ++r) {
            const float* gu = s.gu.data() + r * 2 * F;
            float* h = s.gu.data() + r * F;   // in place: row r's h lies at or before its gate half
            for (int64_t i = 0; i < F; ++i) h[i] = weight[r] * (gu[i] / (1.0f + std::exp(-gu[i])) * gu[F + i]);
        }
        for (int64_t r0 = 0; r0 < N; r0 += kDownRows) {
            dequant_tile(f.d_type, down, f.d_row, r0, kDownRows, 0, F, f.scale(blob, 2), s.w.data());
            mul_wt(s.gu.data(), F, R, s.w.data(), kDownRows, F, out + r0, N);
        }
        return;
    }
    s.v.assign((size_t) (R * F), 0.0f);   // down^T g_y
    std::vector<float>& gy = s.in;
    gy.resize((size_t) (R * std::max(N, 2 * F)));
    for (int64_t r = 0; r < R; ++r) load(g_y, N, tok[r], 0, N, gy.data() + r * N);
    for (int64_t r0 = 0; r0 < N; r0 += kDownRows) {
        dequant_tile(f.d_type, down, f.d_row, r0, kDownRows, 0, F, f.scale(blob, 2), s.w.data());
        mul_w(gy.data() + r0, N, R, s.w.data(), kDownRows, F, s.v.data(), F);
    }
    for (int64_t r = 0; r < R; ++r) {
        const float* gu = s.gu.data() + r * 2 * F;
        const float* v = s.v.data() + r * F;
        float* in = s.in.data() + r * 2 * F;
        double gw = 0.0;
        for (int64_t i = 0; i < F; ++i) {
            const float g = gu[i], u = gu[F + i], sg = 1.0f / (1.0f + std::exp(-g));
            gw += (double) (v[i] * (g * sg * u));
            in[i] = weight[r] * v[i] * (sg * (1.0f + g * (1.0f - sg)) * u);
            in[F + i] = weight[r] * v[i] * (g * sg);
        }
        c.g_w[c.pick[(size_t) (ch.begin + r)]] = (float) gw;
    }
    for (int64_t c0 = 0; c0 < N; c0 += cols)
        for (int64_t r0 = 0; r0 < 2 * F; r0 += rows) {
            dequant_tile(f.gu_type, blob, f.gu_row, r0, rows, c0, cols, f.scale(blob, r0 < F ? 0 : 1), s.w.data());
            mul_w(s.in.data() + r0, 2 * F, R, s.w.data(), rows, cols, out + c0, N);
        }
}

}  // namespace

bool cpu_supported(int gu_type, int d_type) {
    if ((gu_type == GGML_TYPE_NVFP4) != (d_type == GGML_TYPE_NVFP4)) return false;   // no pack mixes it, and the factors behind it are for all three
    return row_fn(gu_type) != nullptr && row_fn(d_type) != nullptr;
}

void dequant_tile(int type, const uint8_t* w, size_t row_bytes, int64_t r0, int64_t rows, int64_t c0, int64_t cols, float scale, float* out) {
    const RowFn fn = row_fn(type);
    const size_t skip = ggml_row_size((ggml_type) type, c0), len = ggml_row_size((ggml_type) type, cols);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* row = w + (size_t) (r0 + r) * row_bytes;
        if (len < row_bytes)   // a strided walk: ask for the same columns a few rows ahead (a prefetch past the blob does nothing)
            for (size_t b = 0; b < len; b += 64) _mm_prefetch((const char*) (row + 6 * row_bytes + skip + b), _MM_HINT_T0);
        float* o = out + r * cols;
        fn(row, c0, cols, o);
        if (scale != 1.0f)
            for (int64_t c = 0; c < cols; ++c) o[c] *= scale;
    }
}

void rows_by_token(const int32_t* token, int64_t rows, int64_t T, std::vector<int32_t>& start, std::vector<int32_t>& row) {
    start.assign((size_t) T + 1, 0);
    row.resize((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) ++start[(size_t) token[r] + 1];
    for (int64_t t = 0; t < T; ++t) start[(size_t) t + 1] += start[(size_t) t];
    std::vector<int32_t> at(start.begin(), start.end() - 1);
    for (int64_t r = 0; r < rows; ++r) row[(size_t) at[(size_t) token[r]]++] = (int32_t) r;
}

void cpu_run(const Pack& pack, const Call& c, const std::vector<ExpertRows>& experts, const RowView& x, const RowView& g_y, float* out,
             ThreadPool& pool) {
    const int64_t N = pack.n_embd;
    std::vector<Chunk> chunks;
    for (const ExpertRows& e : experts)
        for (int64_t a = 0; a < e.count; a += kChunk) chunks.push_back({e.expert, e.begin + a, std::min(kChunk, e.count - a), 0});
    std::vector<Scratch> scratch((size_t) pool.size());
    std::vector<float> held;
    std::vector<int32_t> token, start, row;
    for (size_t a = 0; a < chunks.size();) {
        size_t b = a;
        int64_t rows = 0;
        while (b < chunks.size() && rows + chunks[b].count <= kWave) {
            chunks[b].slot = rows;
            rows += chunks[b++].count;
        }
        held.resize((size_t) (rows * N));
        token.resize((size_t) rows);
        for (size_t i = a; i < b; ++i)
            std::copy_n(c.token.data() + chunks[i].begin, chunks[i].count, token.data() + chunks[i].slot);
        std::vector<size_t> order(b - a);   // long chunks first
        for (size_t i = 0; i < order.size(); ++i) order[i] = a + i;
        std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) { return chunks[i].count > chunks[j].count; });
        pool.run((int64_t) order.size(), [&](int64_t i, int w) {
            const Chunk& ch = chunks[order[(size_t) i]];
            run_chunk(pack, c, ch, x, g_y, scratch[(size_t) w], held.data() + ch.slot * N);
        });
        rows_by_token(token.data(), rows, c.T, start, row);
        constexpr int64_t kSpan = 32;
        pool.run((c.T + kSpan - 1) / kSpan, [&](int64_t i, int) {
            for (int64_t t = i * kSpan; t < std::min(c.T, (i + 1) * kSpan); ++t)
                for (int32_t j = start[(size_t) t]; j < start[(size_t) t + 1]; ++j) {
                    const float* src = held.data() + (int64_t) row[(size_t) j] * N;
                    float* dst = out + t * N;
                    for (int64_t n = 0; n < N; ++n) dst[n] += src[n];
                }
        });
        a = b;
    }
}

void pack_rows(const float* src, int64_t T, int64_t width, uint16_t* dst, float* scale, ThreadPool& pool) {
    const __m256 mag = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    pool.run(T, [&](int64_t t, int) {
        const float* p = src + t * width;
        __m256 m = _mm256_setzero_ps();
        for (int64_t c = 0; c < width; c += 8) m = _mm256_max_ps(_mm256_and_ps(mag, _mm256_loadu_ps(p + c)), m);
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, m);
        const float amax = *std::max_element(lanes, lanes + 8);
        scale[t] = amax;
        const __m256 inv = _mm256_set1_ps(amax > 0.0f ? 1.0f / amax : 0.0f);
        for (int64_t c = 0; c < width; c += 8)
            _mm_storeu_si128((__m128i*) (dst + t * width + c),
                             _mm256_cvtps_ph(_mm256_mul_ps(inv, _mm256_loadu_ps(p + c)), _MM_FROUND_TO_NEAREST_INT));
    });
}

void add_rows(const uint16_t* src, const float* scale, int64_t T, int64_t width, float* dst, ThreadPool& pool) {
    pool.run(T, [&](int64_t t, int) {
        const __m256 s = _mm256_set1_ps(scale[t]);
        const uint16_t* p = src + t * width;
        float* d = dst + t * width;
        for (int64_t c = 0; c < width; c += 8)
            _mm256_storeu_ps(d + c, _mm256_fmadd_ps(s, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (p + c))), _mm256_loadu_ps(d + c)));
    });
}

// ---------------------------------------------------------------- the pool
void run_on(const std::vector<int>& cpus) {
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof set, &set);   // a hint: a thread that may not move computes the same
}

ThreadPool::ThreadPool(int threads, const std::vector<int>& cpus) {
    for (int i = 1; i < threads; ++i)
        workers_.emplace_back([this, i, cpus] {
            run_on(cpus);
            uint64_t seen = 0;
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                wake_.wait(lk, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
                lk.unlock();
                drain(i);
                lk.lock();
            }
        });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
}

void ThreadPool::drain(int worker) {
    std::unique_lock<std::mutex> lk(mu_);
    while (next_ < n_) {
        // a claim takes a share of what is left, so short items do not meet at the lock
        const int64_t a = next_, n = std::max<int64_t>(1, (n_ - next_) / (4 * size()));
        next_ += n;
        const auto* fn = fn_;
        lk.unlock();
        for (int64_t i = a; i < a + n; ++i) (*fn)(i, worker);
        lk.lock();
        left_ -= n;
        if (left_ == 0) idle_.notify_all();
    }
}

void ThreadPool::run(int64_t n, const std::function<void(int64_t, int)>& fn) {
    if (n <= 0) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        n_ = left_ = n;
        next_ = 0;
        ++round_;
    }
    wake_.notify_all();
    drain(0);
    std::unique_lock<std::mutex> lk(mu_);
    idle_.wait(lk, [&] { return left_ == 0; });
    n_ = next_ = 0;
}

}  // namespace basalt::train
