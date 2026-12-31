"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}
NGRAM = "per_layer_token_embd.weight"
# Flash-Next's widths, by which a GGUF of this architecture under another name is known (Agnes-3.1-Pro has the same with 56 layers)
FLASH_KEYS = {"embedding_length": 2560, "attention.head_count": 24, "attention.head_count_kv": 2, "attention.key_length": 256, "expert_count": 512,
              "expert_used_count": 10, "expert_feed_forward_length": 640, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 48,
              "hyper_connection.count": 4, "hyper_connection.low_rank": 320, "attention.indexer.head_count": 4, "attention.indexer.key_length": 128}
AGNES_LAYERS = 56
# rope.scaling.* beside type, factor and original_context_length: the values that say what the engine does anyway
ROPE_KNOBS = {"yarn_beta_fast": (32,), "yarn_beta_slow": (1,), "yarn_ext_factor": (1, -1), "attn_factor": (1, 0), "yarn_attn_factor": (1, -1, 0)}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the vision encoder reads the projector's matrices as BF16/F32, llama.cpp writes them as F16 (pack_vision)
    vision_projector_types = True
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes.
        A GGUF that carries the model's next-n (MTP) layers as its last blocks has them left out first (drop_nextn)."""
        kv = self.drop_nextn(model, self.known_name(model, kv))
        self.check_rope(kv)
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    @staticmethod
    def known_name(model, kv):
        """A GGUF that calls the architecture otherwise (a converter's own name for Agnes-3.1-Pro): with exactly Flash-Next's widths its keys are
        read, and stored, as qwen4exp's; one with other widths is refused. A name without hyper-connection keys is none of this family."""
        said = kv.get("general.architecture")
        if said in (None, "qwen4exp") or ("agnes" not in str(said).lower() and f"{said}.hyper_connection.count" not in kv):
            return kv
        wrong = [f"{k} {kv.get(f'{said}.{k}', 'missing')} (not {v})" for k, v in FLASH_KEYS.items() if kv.get(f"{said}.{k}") != v]
        if wrong or not kv.get(f"{said}.block_count"):
            from model_sections import ConvertError
            raise ConvertError(f"general.architecture {said!r} is not known, and it is not Flash-Next under another name: "
                               + (", ".join(wrong) or "no block_count"))

        def renamed(md):
            out = {"qwen4exp" + k[len(said):] if k.startswith(said + ".") else k: v for k, v in md.items()}
            return {**out, "general.architecture": "qwen4exp"} if "general.architecture" in out else out
        for g in model.files:
            new = renamed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: architecture {said!r} has Flash-Next's widths: read as qwen4exp, {kv[f'{said}.block_count']} layers", flush=True)
        return renamed(kv)

    @staticmethod
    def check_rope(kv):
        """The pack's RoPE keys are type, factor and original_context_length: whatever else a GGUF says about a stretched RoPE is refused, not lost.
        Agnes-3.1-Pro's is YaRN x4 at every position; a file of its shape that does not say so was written by a converter that dropped it."""
        from model_sections import ConvertError
        pre = "qwen4exp.rope.scaling."
        kind = kv.get(pre + "type", "none")
        for k, v in kv.items():
            if not k.startswith(pre) or k[len(pre):] in ("type", "factor", "original_context_length", "finetuned"):
                continue
            if v not in ROPE_KNOBS.get(k[len(pre):], ()):
                raise ConvertError(f"{k} {v}: the engine reads no such key from a pack, its RoPE would be another one")
        if kind != "none" and (kind not in ("linear", "yarn") or not kv.get(pre + "factor") or not kv.get(pre + "original_context_length")):
            raise ConvertError(f"{pre}type {kind!r}: linear or yarn, with factor and original_context_length, is what the engine reads")
        if kind == "none" and kv.get("qwen4exp.block_count") == AGNES_LAYERS and kv.get("qwen4exp.embedding_length") == FLASH_KEYS["embedding_length"]:
            raise ConvertError(f"{AGNES_LAYERS} layers are Agnes-3.1-Pro's, whose RoPE is YaRN x4 over 262144 positions, and the GGUF has no {pre}type: "
                               "give --rope-yarn 4:262144")

    @staticmethod
    def drop_nextn(model, kv):
        """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
        blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
        drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
        and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
        nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
        Returns the metadata as the rest of the conversion reads it."""
        k, n = int(kv.get("qwen4exp.nextn_predict_layers", 0) or 0), int(kv.get("qwen4exp.block_count", 0) or 0)
        from model_sections import ConvertError
        markers = {int(m[1]) for name in model.where if (m := re.match(r"blk\.(\d+)\.nextn\.", name))}
        for block in sorted(markers):
            if not n - k <= block < n:
                raise ConvertError(f"blk.{block} has next-n tensors outside the {k} declared draft blocks of {n}")
        if k <= 0:
            return kv
        if k >= n:
            raise ConvertError(f"qwen4exp.nextn_predict_layers {k} leaves no main layer of block_count {n}")
        drop = set(range(n - k, n))
        layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
        for L in sorted(drop):
            if L not in markers:
                raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
        gone = [name for name in model.where if layer(name) in drop]
        for name in gone:
            del model.where[name]

        def trimmed(md):
            out = {}
            for key, v in md.items():
                if key == "qwen4exp.nextn_predict_layers":
                    continue
                if key == "qwen4exp.block_count":
                    v = n - k
                # PLE arrays index heads, n-gram positions or selected layers, never the block table.
                elif (key.startswith("qwen4exp.") and not key.startswith("qwen4exp.ple.")
                      and isinstance(v, list) and len(v) == n):
                    v = v[:n - k]
                out[key] = v
            return out
        # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
        for g in getattr(model, "files", ()):
            new = trimmed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
              f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
        return trimmed(kv)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        if m := re.search(r"agnes-3[.-]1-pro(?:[-.](.+))?$", gguf_stem(first_gguf), re.I):
            return "Agnes-3.1-Pro" + (f" {m[1]}" if m[1] else "")
        tag = re.search(r"flash-next[-.](.+)$", gguf_stem(first_gguf), re.I)
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        return f"Qwen3.8-Flash-Next {tag.group(1)}" if tag else "Qwen3.8-Flash-Next"


register(Qwen4Exp())
