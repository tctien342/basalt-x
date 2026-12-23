// src/models/qwen4exp/kernels/ple_pack.cpp - see include/basalt/models/qwen4exp/kernels/ple_pack.hpp.
#include "basalt/models/qwen4exp/kernels/ple_pack.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/platform/sha256.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr size_t kHeader = 128;
constexpr uint64_t kManifestMax = 1u << 20;
constexpr const char* kTensor = "per_layer_token_embd.weight";
constexpr size_t kBlock = 34;            // a Q8_0 block: f16 scale, 32 x i8
constexpr size_t kReadRows = 4096;       // stock rows asked for at once

template <class T>
T word(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

bool finite_scales(const uint8_t* row, uint32_t row_bytes) {
    for (uint32_t b = 0; b < row_bytes; b += kBlock)
        if ((word<uint16_t>(row + b) & 0x7C00u) == 0x7C00u) return false;
    return true;
}

}  // namespace

uint32_t PlePack::row_id(size_t i) const { return (uint32_t) word<uint64_t>(data() + i * record_); }

std::shared_ptr<const PlePack> PlePack::load(const std::string& path, uint64_t digest, const PleTable& table, std::string& err) {
    const auto bad = [&](const std::string& why) {
        err = path + ": " + why;
        return std::shared_ptr<const PlePack>();
    };
    const uint32_t row_bytes = table.row_bytes();
    if (std::strcmp(table.format(), "Q8_0") != 0) return bad(std::string("this model's table is ") + table.format() + ", packs are for Q8_0 tables");
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(platform::open_file_utf8(path, "rb"), &std::fclose);
    if (!f) return bad("cannot be opened");
    uint8_t h[kHeader];
    if (std::fread(h, 1, sizeof h, f.get()) != sizeof h || std::memcmp(h, "PLEOVLY1", 8) != 0) return bad("not a PLEOVLY1 file");
    if (word<uint16_t>(h + 8) != 1) return bad("a version this engine does not know");
    if (word<uint32_t>(h + 12) != (uint32_t) GGML_TYPE_Q8_0 || word<uint64_t>(h + 16) != (uint64_t) table.head_dim() ||
        word<uint64_t>(h + 24) != row_bytes)
        return bad("made for another table: rows of " + std::to_string(word<uint64_t>(h + 16)) + " values, " +
                   std::to_string(word<uint64_t>(h + 24)) + " bytes; this model's have " + std::to_string(table.head_dim()) + ", " +
                   std::to_string(row_bytes));
    if (h[119] != 0 || std::strcmp((const char*) h + 56, kTensor) != 0) return bad("made for another tensor");
    const uint64_t n = word<uint64_t>(h + 32), manifest = word<uint64_t>(h + 40);
    if (n < 1 || n > PLE_PACK_ROWS_MAX) return bad("holds " + std::to_string(n) + " rows (1 to " + std::to_string(PLE_PACK_ROWS_MAX) + ")");
    if (manifest > kManifestMax) return bad("its manifest is larger than 1 MiB");
    auto p = std::make_shared<PlePack>();
    p->digest_ = digest;
    p->rows_ = (size_t) n;
    p->record_ = PLE_PACK_ID_BYTES + row_bytes;
    p->records_.resize(p->rows_ * p->record_);
    if (std::fseek(f.get(), (long) (kHeader + manifest), SEEK_SET) != 0 ||
        std::fread(p->records_.data(), 1, p->records_.size(), f.get()) != p->records_.size() || std::fgetc(f.get()) != EOF)
        return bad("its size is not what its header says");
    for (size_t i = 0; i < p->rows_; ++i) {
        const uint64_t id = word<uint64_t>(p->data() + i * p->record_);
        if (id >= table.rows()) return bad("row " + std::to_string(id) + " is outside the table");
        if (i > 0 && id <= p->row_id(i - 1)) return bad("its row ids do not ascend");
        if (!finite_scales(p->row(i), row_bytes)) return bad("row " + std::to_string(id) + " is not finite");
    }
    uint64_t have = 0;
    if (!model::ple_digest_parse(platform::sha256_hex(p->records_).substr(0, 16), have) || have != digest)
        return bad("its rows are not the ones its digest names");
    return p;
}

void ple_pack_mix(const uint8_t* stock, const uint8_t* const* rows, const float* strength, size_t n, int hd, uint8_t* out) {
    static const ggml_from_float_t encode = ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref;
    for (int b = 0; b < hd / 32; ++b) {
        const size_t at = (size_t) b * kBlock;
        float base[32], v[32], sum[32];
        dequantize_q8_0(stock + at, base);
        std::copy(base, base + 32, sum);
        for (size_t p = 0; p < n; ++p) {
            dequantize_q8_0(rows[p] + at, v);
            for (int j = 0; j < 32; ++j) sum[j] += strength[p] * (v[j] - base[j]);
        }
        encode(sum, out + at, 32);
    }
}

std::shared_ptr<const PlePackSet> PlePackSet::make(std::vector<std::shared_ptr<const PlePack>> packs, const std::vector<float>& strength,
                                                   PleTable& table, std::string& err) {
    auto s = std::make_shared<PlePackSet>();
    s->packs_ = std::move(packs);
    // every (row, pack), by row and then in the packs' order
    struct At { uint32_t row; uint32_t pack; uint32_t i; };
    std::vector<At> at;
    for (size_t p = 0; p < s->packs_.size(); ++p)
        for (size_t i = 0; i < s->packs_[p]->rows(); ++i) at.push_back({s->packs_[p]->row_id(i), (uint32_t) p, (uint32_t) i});
    std::sort(at.begin(), at.end(), [](const At& a, const At& b) { return a.row != b.row ? a.row < b.row : a.pack < b.pack; });
    std::vector<size_t> first;               // where each row's entries start in `at`, and the end
    std::vector<uint32_t> mixed;             // the rows that need the rule, by their place in `first`
    for (size_t i = 0; i < at.size(); ++i)
        if (i == 0 || at[i].row != at[i - 1].row) first.push_back(i);
    s->rows_ = first.size();
    first.push_back(at.size());
    for (size_t r = 0; r < s->rows_; ++r)
        if (first[r + 1] - first[r] > 1 || strength[at[first[r]].pack] != 1.0f) mixed.push_back((uint32_t) r);
    const size_t rb = table.row_bytes();
    s->mixed_n_ = mixed.size();
    s->mixed_.resize(mixed.size() * rb);
    std::vector<uint8_t> stock(std::min(mixed.size(), kReadRows) * rb);
    std::vector<uint32_t> ids;
    for (size_t m = 0; m < mixed.size(); m += kReadRows) {
        const size_t n = std::min(kReadRows, mixed.size() - m);
        ids.clear();
        for (size_t j = 0; j < n; ++j) ids.push_back(at[first[mixed[m + j]]].row);
        if (!table.raw_rows(ids.data(), n, stock.data(), err)) return nullptr;
        for (size_t j = 0; j < n; ++j) {
            const uint8_t* rows[model::kPlePacks];
            float w[model::kPlePacks];
            size_t k = 0;
            for (size_t i = first[mixed[m + j]]; i < first[mixed[m + j] + 1]; ++i, ++k) {
                rows[k] = s->packs_[at[i].pack]->row(at[i].i);
                w[k] = strength[at[i].pack];
            }
            ple_pack_mix(stock.data() + j * rb, rows, w, k, table.head_dim(), s->mixed_.data() + (m + j) * rb);
        }
    }
    size_t cap = 16;
    while (cap < 2 * s->rows_) cap *= 2;
    s->index_.resize(cap);
    s->mask_ = cap - 1;
    for (size_t r = 0, m = 0; r < s->rows_; ++r) {
        const At& a = at[first[r]];
        Entry e;
        e.row = a.row;
        for (size_t i = first[r]; i < first[r + 1]; ++i) e.from |= 1u << at[i].pack;
        if (m < mixed.size() && mixed[m] == r) e.bytes = s->mixed_.data() + m++ * rb;
        else e.bytes = s->packs_[a.pack]->row(a.i);
        size_t i = s->place(e.row);
        while (s->index_[i].bytes != nullptr) i = (i + 1) & s->mask_;
        s->index_[i] = e;
    }
    return s;
}

void PlePackSet::apply(const PleTable& table, const uint32_t* rows, size_t n, float* out) const {
    uint64_t used[model::kPlePacks] = {};
    const size_t hd = (size_t) table.head_dim();
    for (size_t i = 0; i < n; ++i) {
        const Entry* const e = entry(rows[i]);
        if (e == nullptr) continue;
        table.decode_row(rows[i], e->bytes, out + i * hd);
        for (size_t p = 0; p < packs_.size(); ++p) used[p] += (e->from >> p) & 1u;
    }
    for (size_t p = 0; p < packs_.size(); ++p) {
        packs_[p]->read.fetch_add(n, std::memory_order_relaxed);
        packs_[p]->used.fetch_add(used[p], std::memory_order_relaxed);
    }
}

std::string ple_table_identity(PleTable& table, const PleConsts& consts, std::string& err) {
    constexpr uint32_t kSample = 4096;
    const uint64_t step = table.rows() / kSample;
    std::vector<uint32_t> ids(kSample);
    for (uint32_t i = 0; i < kSample; ++i) ids[i] = (uint32_t) (i * step);
    std::string raw((size_t) kSample * table.row_bytes(), '\0');
    if (!table.raw_rows(ids.data(), kSample, (uint8_t*) raw.data(), err)) return {};
    const auto list = [](const uint64_t* v, int n) {
        std::string s;
        for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return "[" + s + "]";
    };
    return "{\"rows\":" + std::to_string(table.rows()) + ",\"width\":" + std::to_string(table.head_dim()) + ",\"type\":\"" + table.format() +
           "\",\"multipliers\":" + list(consts.mult, NGRAM_SIZE) + ",\"head_sizes\":" + list(consts.vocab, PLE_N_HEADS) +
           ",\"sample_sha256\":\"" + platform::sha256_hex(raw) + "\"}";
}

}  // namespace basalt::kernels
