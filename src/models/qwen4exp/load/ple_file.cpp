// src/models/qwen4exp/load/ple_file.cpp - another pack's n-gram table in place of the model's own (ple_file.hpp).
#include "ple_file.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <algorithm>
#include <exception>

namespace basalt::models::qwen4exp {

std::string ple_table_misfit(const GgufFile& own, const GgufFile& other) {
    constexpr const char* kTable = "per_layer_token_embd.weight";
    const TensorInfo *a = own.find(kTable), *b = other.find(kTable);
    if (a == nullptr) return "the model has no n-gram table";
    if (b == nullptr) return "the pack has no n-gram table";
    if (a->shape != b->shape) {
        const auto text = [](const TensorInfo& t) {
            std::string s;
            for (const uint64_t n : t.shape) s += (s.empty() ? "" : " x ") + std::to_string(n);
            return s;
        };
        return "its n-gram table is " + text(*b) + ", the model's " + text(*a);
    }
    kernels::PleConsts ca, cb;
    if (const std::string e = kernels::ple_consts_from_meta(own, ca); !e.empty()) return "the model: " + e;
    if (const std::string e = kernels::ple_consts_from_meta(other, cb); !e.empty()) return "the pack: " + e;
    const char* differ = !std::ranges::equal(ca.mult, cb.mult)       ? "layer_multipliers"
                         : !std::ranges::equal(ca.vocab, cb.vocab)   ? "head_vocab_sizes"
                         : !std::ranges::equal(ca.offset, cb.offset) ? "head_offsets"
                         : ca.eos != cb.eos                          ? "eos_token_id"
                                                                     : nullptr;
    // the hash does not read it, but it says which token stands for a picture in the rows
    const auto image = [](const GgufFile& g) { const MetaValue* v = g.get("qwen4exp.ple.image_token_id"); return v != nullptr ? (int64_t) v->u : -1; };
    if (differ == nullptr && image(own) != image(other)) differ = "image_token_id";
    return differ == nullptr ? std::string() : std::string("its n-gram table is hashed otherwise: qwen4exp.ple.") + differ + " differs from the model's";
}

bool take_ple_pack(const std::string& model, const std::string& pack, std::string& err) {
    core::ModelFile other;
    if (!other.open(pack, err) || !other.load_meta(err) || !other.register_gguf_view(err)) return false;
    try {
        err = ple_table_misfit(GgufFile(model), GgufFile(pack));
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (!err.empty()) err = pack + ": " + err;
    return err.empty();
}

}  // namespace basalt::models::qwen4exp
