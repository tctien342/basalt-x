// src/models/qwen4exp/load/lora_read.cpp - see include/basalt/models/qwen4exp/lora_read.hpp.
#include "basalt/models/qwen4exp/lora_read.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>

namespace basalt::models::qwen4exp::lora {

std::string read(const basalt::core::ModelGeometry& g, const std::string& name, const std::string& path, int bit,
                 int64_t head_vocab, Read& out) {
    out = Read{};
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!in.is_open() || bytes.empty()) return "cannot read " + path;
    Adapter a;
    const std::string why = parse(name, bytes, g.n_embd, -1, g.n_layers, a, g.n_expert, g.n_ff);
    if (!why.empty()) return why;
    out.digest = basalt::core::conversation_store_hash(bytes.data(), bytes.size(), 1);
    out.modules = a.modules.size();
    out.runnable = a.runnable();
    if (!out.runnable) {
        for (const Module& m : a.modules)
            if (!kind_runs(m.kind) && out.not_run.find(kind_name(m.kind)) == std::string::npos)
                out.not_run += std::string(out.not_run.empty() ? "" : ", ") + kind_name(m.kind);
        return {};
    }
    for (Module& m : a.modules) {
        const std::string kn = kind_name(m.kind);
        if (out.kinds.find(kn) == std::string::npos) out.kinds += std::string(out.kinds.empty() ? "" : ",") + kn;
        if (m.kind != kHead) {
            // the projection's widths and layer type, as the windows and prefill chunks read and write them
            const bool qsa = basalt::core::is_qsa_layer(g, m.layer);
            const int64_t N = g.n_embd, NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
            const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, FF = g.n_ff;
            int64_t wi = -1, wo = -1;
            switch (m.kind) {
                case kQ: if (qsa) { wi = N; wo = NH * 2 * HD; } break;
                case kK: case kV: if (qsa) { wi = N; wo = NKV * HD; } break;
                case kO: if (qsa) { wi = NH * HD; wo = N; } break;
                case kGdnQkv: if (!qsa) { wi = N; wo = C; } break;
                case kGdnZ: if (!qsa) { wi = N; wo = ZV; } break;
                case kGdnOut: if (!qsa) { wi = ZV; wo = N; } break;
                case kGdnA: case kGdnB: if (!qsa) { wi = N; wo = g.ssm_v_heads; } break;   // one value per value head
                case kRouter: wi = N; wo = g.n_expert; break;
                case kShGate: case kShUp: wi = N; wo = FF; break;
                case kShDown: wi = FF; wo = N; break;
                case kExpGateUp: wi = N; wo = 2 * FF; break;   // the routed experts (parse checked the geometry and the expert count)
                case kExpDown: wi = FF; wo = N; break;
                default: break;
            }
            if ((int64_t) m.in != wi || (int64_t) m.out != wo)
                return std::string(kind_name(m.kind)) + " of layer " + std::to_string(m.layer) + " is " + std::to_string(m.out) + " x " +
                       std::to_string(m.in) + ", the model's is " + std::to_string(wo) + " x " + std::to_string(wi) +
                       (wi < 0 ? " (no such projection there)" : "");
            basalt::kernels::LoraModuleHost h;
            h.kind = (int) m.kind; h.layer = m.layer; h.bit = bit; h.rank = (int) m.rank;
            h.in = (int) m.in; h.out = (int) m.out; h.scale = m.scale;
            h.a = std::move(m.a);
            h.b = std::move(m.b);
            h.n_expert = m.n_expert;
            h.x = std::move(m.x);
            out.layers.push_back(std::move(h));
            continue;
        }
        if (head_vocab >= 0 && (int64_t) m.out != head_vocab) return "its head is of another width than the others'";
        head_vocab = m.out;
        out.head_vocab = m.out;
        basalt::kernels::LoraHeadHost h;
        h.bit = bit;
        h.rank = (int) m.rank;
        h.scale = m.scale;
        h.a = std::move(m.a);
        h.b = std::move(m.b);
        h.x = std::move(m.x);
        out.heads.push_back(std::move(h));
    }
    return {};
}

}  // namespace basalt::models::qwen4exp::lora
