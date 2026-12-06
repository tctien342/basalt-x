// src/models/qwen4exp/load/tp_weights.cpp - see tp_weights.hpp.
#include "tp_weights.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <map>
#include <set>
#include <vector>

namespace basalt::models::qwen4exp {

using basalt::core::FileRange;
using basalt::core::WeightRef;

void TpWeights::release() {
    const basalt::core::OnDevice on(dev);
    for (void** p : {&arena, &block, &fp8})
        if (*p != nullptr) cudaFree(*p), *p = nullptr;
    arena_bytes = block_bytes = fp8_bytes = cut_bytes = 0;
}

namespace {

uint64_t room(uint64_t n) { return (n + DenseI8::kAlign - 1) / DenseI8::kAlign * DenseI8::kAlign; }

/// A tensor of the block: the whole as the pack holds it, the card's part of it, and where it lies (codes, then scales).
struct Part {
    TpTensor whole;
    TpHalf half;
    uint64_t at = 0;
    uint64_t codes() const { return (uint64_t) half.t.rows() * (uint64_t) half.t.row_len() * half.t.code_bytes(); }
    uint64_t scales() const { return (uint64_t) half.t.rows() * half.t.scale_bytes(); }
    uint64_t bytes() const { return room(codes()) + room(scales()); }
};

/// The names of the pack's dense index (the first field of each row).
bool index_names(const FileRange& index, std::set<std::string>& names, std::string& err) {
    std::vector<uint8_t> raw;
    if (!basalt::core::read_range(index, raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    for (size_t at = 0; at < text.size();) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        char name[256];
        if (text[at] != '#' && std::sscanf(text.c_str() + at, "%255s", name) == 1) names.insert(name);
        at = nl + 1;
    }
    return true;
}

bool fail(std::string& err, const std::string& what) {
    err = "tp weights: " + what;
    return false;
}

}  // namespace

bool tp_weights_load(const basalt::core::ModelFile& mf, const basalt::core::PackFiles& pack, const DenseI8& i8, const TpGeom& g,
                     int half, int64_t lb, int64_t le, int dev, void* q8_1, basalt::core::WeightTable& wt,
                     basalt::core::LoadPlan& reads, TpWeights& out, std::string& err) {
    if (half < 0 || half >= kTpCards || lb >= le) return fail(err, "no such card or layer range");
    const basalt::core::OnDevice on(dev);
    out.dev = dev;

    // ---- what the stage holds: every cut tensor and every int8 copy of the layers, in the order of the block
    std::vector<Part> parts;
    std::set<std::string> classified, skip;
    uint64_t block_bytes = 0;
    for (int64_t l = lb; l < le; ++l)
        for (const TpTensor& t : tp_layer_tensors(g, (int) l)) {
            classified.insert(t.name);
            if (t.cls() == TpClass::Replicated && t.store != TpStore::I8Row) continue;   // the arena's or hc_fp8's
            Part p;
            p.whole = t;
            p.half = tp_half(g, t, half);
            if (!p.half.ok) return fail(err, p.half.why);
            p.at = block_bytes;
            block_bytes += p.bytes();
            if (t.cls() != TpClass::Replicated) skip.insert(t.name);   // read below, not by the table's load
            parts.push_back(std::move(p));
        }
    // every other row of the index is skipped (metadata only); a row of the layers that nothing classified is a repack
    std::set<std::string> names;
    if (!index_names(pack.index, names, err)) return fail(err, "cannot read the dense index: " + err);
    for (const std::string& n : names) {
        const int64_t l = DenseI8::layer_of(n);
        if (l < lb || l >= le) skip.insert(n);
        else if (!classified.count(n)) return fail(err, n + " is in the dense index but the slicer does not know it");
    }

    // ---- the replicated rows: the arena of the table's load, the hyper-connection FP8 rows
    if (!basalt::core::WeightTable::pool_bytes(pack, out.arena_bytes, err, &skip)) return false;
    if (out.arena_bytes > 0 && cudaMalloc(&out.arena, out.arena_bytes) != cudaSuccess)
        return fail(err, "no room for " + std::to_string(out.arena_bytes >> 20) + " MiB of replicated weights");
    if (!wt.load(pack, out.arena, out.arena_bytes, err, &skip, true, &reads)) return false;
    if (basalt::core::hc_fp8_loaded()) {
        out.fp8_bytes = basalt::core::hc_fp8_bytes(lb, le);
        if (out.fp8_bytes > 0 && cudaMalloc(&out.fp8, out.fp8_bytes) != cudaSuccess)
            return fail(err, "no room for " + std::to_string(out.fp8_bytes >> 20) + " MiB of FP8 hyper-connection matrices");
        if (!basalt::core::hc_fp8_place(wt, lb, le, (uint8_t*) out.fp8, reads, err)) return false;
    }

    // ---- the block: each tensor read whole, cut on the host, uploaded
    out.block_bytes = block_bytes;
    if (block_bytes > 0 && cudaMalloc(&out.block, block_bytes) != cudaSuccess)
        return fail(err, "no room for " + std::to_string(block_bytes >> 20) + " MiB of cut weights");
    std::map<std::string, const DenseI8::Tensor*> i8_by_name;
    for (const DenseI8::Tensor& t : i8.tensors()) i8_by_name[t.name] = &t;
    const FileRange i8_range = mf.range(i8.section());
    for (const Part& p : parts) {
        const TpTensor& w = p.whole;
        const bool is_i8 = w.store == TpStore::I8Row;
        const WeightRef* ref = wt.find(w.name);
        if (ref == nullptr) return fail(err, w.name + " is not in the weight table");
        std::vector<uint8_t> codes((size_t) ((uint64_t) w.rows() * (uint64_t) w.row_len() * w.code_bytes())), scales((size_t) w.rows() * w.scale_bytes());
        if (ref->ne0 != w.ne0 || ref->ne1 != w.ne1)
            return fail(err, w.name + " is " + std::to_string(w.ne0) + " x " + std::to_string(w.ne1) + " for the slicer, " +
                                 std::to_string(ref->ne0) + " x " + std::to_string(ref->ne1) + " in the pack");
        if (is_i8) {
            const auto it = i8_by_name.find(w.name);
            if (it == i8_by_name.end()) return fail(err, w.name + " has no int8 copy in the pack");
            const DenseI8::Tensor& t = *it->second;
            if (t.in != (uint64_t) w.ne0 || t.out != (uint64_t) w.ne1 || t.in % 128 != 0 || t.out % 128 != 0)
                return fail(err, w.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in dense_i8");
            if (i8_range.empty() || !basalt::core::read_range_at(i8_range, t.offset, codes.data(), codes.size(), err) ||
                !basalt::core::read_range_at(i8_range, t.scales_offset, scales.data(), scales.size(), err))
                return fail(err, w.name + ": " + err);
        } else {
            if (ref->src_bytes != codes.size() || ref->file_id < 0 || ref->file_id > 3 || pack.files[ref->file_id].empty() ||
                !basalt::core::read_range_at(pack.files[ref->file_id], ref->src_off, codes.data(), codes.size(), err))
                return fail(err, w.name + ": " + (err.empty() ? "its bytes are not the slicer's" : err));
        }
        std::vector<uint8_t> up((size_t) p.bytes(), 0);
        tp_apply(w, p.half, codes.data(), scales.empty() ? nullptr : scales.data(), up.data(), up.data() + room(p.codes()));
        if (cudaMemcpy((uint8_t*) out.block + p.at, up.data(), up.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail(err, w.name + ": the upload failed");
        const uint8_t* codes_dev = (const uint8_t*) out.block + p.at;
        if (w.cls() != TpClass::Replicated) {
            out.cut_bytes += p.half.t.bytes();
            if (!wt.reshape(w.name, p.half.t.ne0, p.half.t.ne1, is_i8 ? ref->bytes : p.half.t.bytes()))
                return fail(err, w.name + " is not in the weight table");
        }
        if (is_i8) {
            // decode reads the int8 form as a native int8-row matrix, the scales right after the codes
            wt.set_i8(w.name, codes_dev, codes_dev + room(p.codes()));
            if (q8_1 != nullptr && basalt::core::NativeDense::projection_name(w.name) &&
                !wt.set_native(w.name, codes_dev, basalt::kernels::kNativeI8Row, q8_1))
                return fail(err, w.name + " also has GGUF blocks loaded");
        } else if (!wt.rebind(w.name, codes_dev)) {
            return fail(err, w.name + " is not in the weight table");
        }
    }
    return true;
}

}  // namespace basalt::models::qwen4exp
