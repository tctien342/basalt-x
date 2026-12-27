// src/program/tokenizer/library.cpp - the engine's tokenizer as a shared library, for the Python server
// (serve/util/native_tokenizer.py): a plain C interface over program::Tokenizer. Text and offsets are UTF-8 bytes.
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/glm_forms.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

namespace {

using basalt::program::Tokenizer;

struct Rule {
    const char* name;
    Tokenizer::PreTokenize split;
    bool ignore_merges;
};

// the rules by the name a pack's tokenizer.json gives; the server reads the other packs with tools/tokenizer.py
constexpr Rule kRules[] = {
    {"qwen35", basalt::program::tokenizer::pretok_qwen35, false},
    {"qwen4", basalt::program::tokenizer::pretok_qwen35, true},
    {"glm4", basalt::program::tokenizer::pretok_glm4, false},
};

struct Handle {
    Tokenizer tokenizer;
    std::mutex one;              // a Tokenizer encodes for one thread at a time
    std::vector<int32_t> ids;    // the last encode's
};

void put_error(const std::string& what, char* err, size_t room) {
    if (room == 0) return;
    const size_t n = std::min(what.size(), room - 1);
    std::memcpy(err, what.data(), n);
    err[n] = 0;
}

}  // namespace

#define API __attribute__((visibility("default")))

extern "C" {

API int basalt_tokenizer_knows(const char* rule) {
    for (const Rule& r : kRules)
        if (std::strcmp(r.name, rule) == 0) return 1;
    return 0;
}

/// Null with `err` on an unknown rule or a malformed table.
API void* basalt_tokenizer_new(const char* rule, const char* vocab, size_t vocab_size, const char* merges, size_t merges_size,
                         const char* types, size_t types_size, char* err, size_t err_room) {
    for (const Rule& r : kRules) {
        if (std::strcmp(r.name, rule) != 0) continue;
        auto h = std::make_unique<Handle>();
        h->tokenizer.set_pretokenize(r.split);
        h->tokenizer.set_ignore_merges(r.ignore_merges);
        std::string why;
        if (h->tokenizer.load({vocab, vocab_size}, {merges, merges_size}, {types, types_size}, why)) return h.release();
        put_error(why, err, err_room);
        return nullptr;
    }
    put_error(std::string("unknown pre-tokenizer ") + rule, err, err_room);
    return nullptr;
}

API void basalt_tokenizer_free(void* handle) { delete (Handle*) handle; }

/// The number of ids of `text`, -1 with `err`. Up to `out_room` of them are written to `out`: a caller whose room was too
/// small calls again. `spans`: begin and end of each stretch whose literals stay text; `cuts`: ascending.
API long long basalt_tokenizer_encode(void* handle, const char* text, size_t size, int parse_special,
                         const size_t* spans, size_t n_spans, const size_t* cuts, size_t n_cuts,
                         int32_t* out, size_t out_room, char* err, size_t err_room) {
    Handle& h = *(Handle*) handle;
    std::vector<Tokenizer::Span> plain(n_spans);
    for (size_t i = 0; i < n_spans; ++i) plain[i] = {spans[2 * i], spans[2 * i + 1]};
    const std::vector<size_t> at(cuts, cuts + n_cuts);
    std::lock_guard<std::mutex> lock(h.one);
    h.ids.clear();
    std::string why;
    if (!h.tokenizer.encode({text, size}, parse_special != 0, plain, at, h.ids, why)) {
        put_error(why, err, err_room);
        return -1;
    }
    std::copy_n(h.ids.begin(), std::min(h.ids.size(), out_room), out);
    return (long long) h.ids.size();
}

API size_t basalt_tokenizer_size(void* handle) { return ((Handle*) handle)->tokenizer.vocab_size(); }

/// The bytes of one token; `id` is inside the vocabulary.
API const char* basalt_tokenizer_bytes(void* handle, int32_t id, size_t* size) {
    const std::string& b = ((Handle*) handle)->tokenizer.token_bytes(id);
    *size = b.size();
    return b.data();
}

}  // extern "C"
