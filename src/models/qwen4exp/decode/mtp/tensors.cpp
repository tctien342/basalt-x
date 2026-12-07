#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::hc(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "fp8") return (const uint16_t*) t.dev;
    return bf16(name);
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::expert_format(const MtpFiles& files, const ModelGeometry& g, ExpertFormat& out, std::string& err) {
    out = ExpertFormat{};
    const uint64_t have = files.experts.size();
    if (files.experts_layout.empty()) {   // the legacy pack: Q2_0 blobs, as many as the section holds
        out.blob = basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff);
        out.n_expert = out.blob > 0 && have >= out.blob ? (int64_t) (have / out.blob) : g.n_expert;
        return true;
    }
    std::vector<uint8_t> raw;
    if (!read_file(files.experts_layout, raw)) { err = "mtp: cannot read " + files.experts_layout.path; return false; }
    // one layer; the expert count is the section's (a header may also state it), so any is accepted here and checked below
    basalt::kernels::cpu::ExpertLayout L;
    if (!basalt::kernels::cpu::expert_layout_parse(std::string(raw.begin(), raw.end()), 1, 1, err, g.n_embd, g.n_ff, L)) {
        err = "mtp/experts.layout: " + err;
        return false;
    }
    const basalt::kernels::cpu::NativeFmt& f = L.fmt[0];
    constexpr int kNvfp4 = 40;   // ggml type
    if (f.gu_type != kNvfp4 || f.d_type != kNvfp4 || (f.up_type != -1 && f.up_type != kNvfp4)) {
        err = "mtp/experts.layout: the drafter's experts must be NVFP4 (ggml type 40) for gate, up and down, the layout has " +
              std::to_string(f.gu_type) + "/" + std::to_string(f.d_type) + "/" + std::to_string(f.up_type);
        return false;
    }
    if (!basalt::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type)) {
        err = "mtp/experts.layout: this engine has no GPU expert kernels for NVFP4 experts of " + std::to_string(f.n_embd) + " x " +
              std::to_string(f.n_ff);
        return false;
    }
    const uint64_t blob = L.bytes[0];
    if (blob == 0 || have == 0 || have % blob != 0) {
        err = "mtp: " + files.experts.path + " holds " + std::to_string(have) + " bytes, not a whole number of the layout's " +
              std::to_string(blob) + "-byte blobs";
        return false;
    }
    out.nvfp4 = true;
    out.blob = blob;
    out.n_expert = (int64_t) (have / blob);
    if (L.n_expert != 1 && L.n_expert != out.n_expert) {   // a header that states a count states it for this section
        err = "mtp/experts.layout: its header says " + std::to_string(L.n_expert) + " experts, the section holds " +
              std::to_string(out.n_expert);
        return false;
    }
    out.fmt = f;
    out.lay = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    if (out.lay.bytes != blob) { err = "mtp/experts.layout: the blob size does not match the formats' layout"; return false; }
    return true;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the blob holds no down or up matrix; their FP8 rows beside it
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) == 0)
                dense += (((uint64_t) c.rows * c.cols + 255) & ~255ull) + (((uint64_t) c.rows * 2 + 255) & ~255ull);
    } else if (basalt::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    ExpertFormat xf;
    if (!expert_format(files, g, xf, err)) return false;
    out = dense + (uint64_t) g.n_expert * xf.blob;
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    ExpertFormat xf;
    std::string err;
    // a layout that does not read leaves the count: plan_bytes() and load() refuse it with the reason
    if (expert_format(files, g, xf, err) && xf.blob > 0 && files.experts.size() >= xf.blob) d.n_expert = xf.n_expert;
    return d;
}

}
