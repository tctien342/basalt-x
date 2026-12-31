"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section; and what
--sections-from takes from a pack built from the checkpoint.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
    BASALT_QWEN4_GGUF_DIR=<dir with moe/moe.gguf, nople/nople.gguf, dense/dense.gguf> ...   # also converts the real tiny GGUFs
    (those come from ~/poc/qwen4/mk_gguf.py: tiny transformers checkpoints through llama.cpp's convert_hf_to_gguf.py at 74e7f4465)"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import convert  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}
        self.files = []


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0), TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


class FakeFile:
    def __init__(self, metadata):
        self.metadata = dict(metadata)


class NextnTest(unittest.TestCase):
    """Unsloth's and bartowski's Qwen4 GGUFs carry the next-n draft layer as the last block (block_count 41); the pack leaves it
    out and reads as llama.cpp's own 40-block split of the same model."""
    MD = {**KV, "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1,
          "qwen4exp.attention.recurrent_layers": [True, False, True], "qwen4exp.attention.compress_ratios": [0, 4, 0],
          "qwen4exp.ple.layers": [1], "qwen4exp.ple.head_offsets": [0, 7, 14]}

    def tensors(self, last_has_nextn=True):
        t = [TensorInfo(f"blk.{l}.ffn_gate_exps.weight", [64, 16, 4], 8, "Q8_0", 100 * l) for l in range(3)]
        t += [TensorInfo("blk.2.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 500), TensorInfo("output.weight", [64, 8], 8, "Q8_0", 900)]
        if last_has_nextn:
            t.append(TensorInfo("blk.2.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 700))
        return t

    def model(self, tensors, files=2):
        m = FakeModel(tensors)
        # the first shard holds the model's keys, the others their split keys only
        m.files = [FakeFile(self.MD)] + [FakeFile({"split.no": i}) for i in range(1, files)]
        return m

    def test_the_last_block_leaves_and_the_metadata_reads_without_it(self):
        m = self.model(self.tensors())
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertEqual(set(m.where), {"blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "output.weight"})
        md = m.files[0].metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", md)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [True, False])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4])
        # lists that are not per layer keep their length, even one as long as the layer count
        self.assertEqual(md["qwen4exp.ple.layers"], [1])
        self.assertEqual(md["qwen4exp.ple.head_offsets"], [0, 7, 14])
        self.assertEqual(m.files[1].metadata, {"split.no": 1})

    def test_the_kept_layers_still_split_their_merged_weights(self):
        t = self.tensors() + [TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000)]
        m = self.model(t)
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertLessEqual({"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}, set(m.where))

    def test_a_gguf_without_nextn_is_untouched(self):
        md = {k: v for k, v in self.MD.items() if k != "qwen4exp.nextn_predict_layers"}
        m = self.model(self.tensors(last_has_nextn=False))
        m.files[0].metadata = dict(md)
        A.for_architecture("qwen4exp").split_source(m, dict(md))
        self.assertIn("blk.2.ffn_gate_exps.weight", m.where)
        self.assertEqual(m.files[0].metadata, md)

    def test_nextn_marker_in_a_main_block_is_refused_before_mutation(self):
        m = self.model(self.tensors() + [TensorInfo("blk.1.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 800)])
        with self.assertRaisesRegex(S.ConvertError, "blk.1"):
            A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertIn("blk.2.nextn.eh_proj.weight", m.where)

    def test_a_last_block_without_nextn_tensors_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors(last_has_nextn=False)), dict(self.MD))

    def test_no_main_layer_left_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors()), {**self.MD, "qwen4exp.nextn_predict_layers": 3})


class AgnesGgufTest(unittest.TestCase):
    """A GGUF of Agnes-3.1-Pro (Flash-Next's keys, 56 layers, a YaRN RoPE, no draft layer) and what a Flash-Next pack gives it. The tensors are tiny:
    the converter reads widths from the keys only. No such GGUF was at hand when this was written."""
    SCALE = {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.original_context_length": 262144}
    TABLE = np.random.default_rng(3).standard_normal((512, 64)).astype(np.float32)

    def setUp(self):
        self.t = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.patched("load_vision_helper", lambda: None)
        self.patched("export_tokenizer", self.tokenizer)
        self.base()

    def patched(self, name, new):
        self.addCleanup(setattr, convert, name, getattr(convert, name))
        setattr(convert, name, new)

    @staticmethod
    def tokenizer(first, out_dir):
        d = Path(out_dir) / "tokenizer"
        d.mkdir(parents=True, exist_ok=True)
        tokens = GGUFFile(first).metadata["tokenizer.ggml.tokens"]
        for name, text in (("vocab.json", json.dumps({t: i for i, t in enumerate(tokens)})), ("merges.txt", ""), ("token_type.json", "[]"),
                           ("tokenizer.json", "{}"), ("chat_template.jinja", "{{ x }}")):
            (d / name).write_text(text)
        return sorted(d.iterdir())

    def table(self, kind="Q8_0", noise=0.0):
        import quant_codecs
        v = self.TABLE + noise * np.random.default_rng(4).standard_normal(self.TABLE.shape).astype(np.float32)
        return bytes({"Q8_0": quant_codecs.q8_0, "IQ4_NL": quant_codecs.iq4_nl}[kind](v))

    def writer(self, arch="qwen4exp", layers=56, scale=SCALE, ple=(7, 11), table=("Q8_0", None), **change):
        g = GGUFWriter()
        g.add("general.architecture", arch)
        keys = {**A.qwen4exp.FLASH_KEYS, "block_count": layers, "ple.layers": [1], "ple.head_vocab_sizes": list(ple), **(scale or {}), **change}
        for k, v in keys.items():
            g.add(f"{arch}.{k}", v, "f32" if isinstance(v, float) else "u32" if type(v) is int else None)
        g.add("tokenizer.ggml.tokens", ["a", "b", "<|agnes_bos|>" if layers == 56 else "[PAD2]"])
        g.add("tokenizer.chat_template", "{{ x }}")
        x = np.ones((4, 4), dtype=np.float32)
        g.add_f32("token_embd.weight", x)
        for l in range(layers):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", x)
            for role in ("gate", "up", "down"):
                g.add_f32(f"blk.{l}.ffn_{role}_exps.weight", np.full((2, 2, 4), l + (role == "up") / 2, dtype=np.float32))
        if table:
            g.add_raw("per_layer_token_embd.weight", [64, 512], table[0], table[1] or self.table(table[0]))
        return g

    def base(self):
        self.pack(self.writer(layers=48, scale=None).write(self.t / "fn.gguf"), "fn0.basalt", no_vision=True)
        w, old = ModelWriter(str(self.t / "fn.basalt")), ModelFile(str(self.t / "fn0.basalt"))
        meta = {**json.loads(old.read("meta")), "mtp": {"expert_format": "q2_0"}, "vision": {"mmproj": "vision/mmproj"}, "dflash2": {}}
        for n in old.names():
            if n != "meta":
                w.add_bytes(n, bytes(old.read(n)))
        for n, data in (("mtp/dense", b"d" * 64), ("mtp/dense.index", b"eh_proj.weight 4 1 8 0 16\n"), ("mtp/experts", b"e" * 64), ("vision/mmproj", b"flash-next's"), ("dflash2", b"f" * 64)):
            w.add_bytes(n, data)
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()

    def pack(self, gguf, out="new.basalt", **kw):
        a = dict(gguf=[str(gguf)], mmproj=None, out=str(self.t / out), mtp_source=None, mtp_dense=None, draft_vocab=None, name="x", compat_bf16=False,
                 no_vision=False, force=True, sections_from=None, **{})
        with contextlib.redirect_stdout(io.StringIO()) as log:
            convert.convert(type("Args", (), {**a, **kw})())
        self.log = log.getvalue()
        m = ModelFile(str(self.t / out))
        return m, json.loads(m.read("meta"))

    def refused(self, text, gguf, **kw):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises((SystemExit, S.ConvertError)) as e:
            self.pack(gguf, **kw)
        self.assertRegex(err.getvalue() + str(e.exception), text)

    def fn(self, **kw):
        return {"sections_from": str(self.t / "fn.basalt"), "no_vision": True, **kw}

    def test_the_draft_layer_of_flash_next_and_its_own_vision(self):
        gguf = self.writer().write(self.t / "a.gguf")
        (self.t / "mm.gguf").write_bytes(b"its own")
        m, meta = self.pack(gguf, **self.fn(no_vision=False, mmproj=str(self.t / "mm.gguf")))
        kv = meta["gguf_kv"]
        self.assertEqual((kv["qwen4exp.block_count"], *(kv["qwen4exp." + k] for k in self.SCALE)), (56, "yarn", 4.0, 262144))
        self.assertEqual((m.read("mtp/dense"), m.read("vision/mmproj"), meta["mtp"]), (b"d" * 64, b"its own", {"expert_format": "q2_0"}))
        self.assertEqual((meta["sections_from"]["copied"], "dflash2" in m.names(), "dflash2" in meta), (["mtp/dense", "mtp/dense.index", "mtp/experts"], False, False))
        self.assertEqual(len([x for x in m.read("experts.layout").decode().splitlines() if x[0] != "#"]), 56)
        self.refused("only its draft layer fits", gguf, sections_from=str(self.t / "fn.basalt"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(self.t / "new.basalt"), [str(gguf)], 2))

    def test_a_pack_of_the_same_model_still_gives_its_vision(self):
        gguf = self.writer(layers=48, scale=None).write(self.t / "f.gguf")
        m, meta = self.pack(gguf, sections_from=str(self.t / "fn.basalt"))
        self.assertEqual((m.read("vision/mmproj"), m.read("dflash2")), (b"flash-next's", b"f" * 64))
        self.refused("do not combine it with --mmproj or --no-vision", gguf, **self.fn())

    def test_another_name_with_flash_nexts_widths(self):
        _, meta = self.pack(self.writer(arch="agnes_pro").write(self.t / "a.gguf"), no_vision=True)
        self.assertEqual((meta["gguf_kv"]["general.architecture"], meta["gguf_kv"]["qwen4exp.rope.scaling.type"]), ("qwen4exp", "yarn"))
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("agnes")])
        self.refused("expert_count 256", self.writer(arch="agnes_pro", expert_count=256).write(self.t / "b.gguf"), no_vision=True)

    def test_a_rope_is_never_lost(self):
        bare = self.writer(scale=None).write(self.t / "a.gguf")
        self.refused("--rope-yarn 4:262144", bare, no_vision=True)
        _, meta = self.pack(bare, no_vision=True, rope_yarn="4:262144")
        self.assertEqual([meta["gguf_kv"]["qwen4exp." + k] for k in self.SCALE], ["yarn", 4.0, 262144])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(self.t / "new.basalt"), [str(bare)], 2))
        stated = self.writer().write(self.t / "b.gguf")
        self.refused("states its RoPE scaling itself", stated, no_vision=True, rope_yarn="4:262144")
        for more in ({"rope.scaling.yarn_beta_fast": 16.0}, {"rope.scaling.yarn_log_multiplier": 0.1}, {"rope.scaling.type": "longrope"}):
            self.refused("RoPE would be another one|is what the engine reads", self.writer(**more).write(self.t / "c.gguf"), no_vision=True)
        self.pack(self.writer(**{"rope.scaling.yarn_beta_fast": 32.0, "rope.scaling.finetuned": True}).write(self.t / "d.gguf"), no_vision=True)

    def test_the_n_gram_table_of_flash_next(self):
        mine = lambda m, meta: m.read("gguf")[meta["tensors"][S.NGRAM]["offset"]:][:meta["tensors"][S.NGRAM]["bytes"]]
        for table, says in ((("Q8_0", None), "the same bytes"), (("IQ4_NL", None), "512 rows, IQ4_NL in the GGUF"), (None, "not compared")):
            gguf = self.writer(table=table).write(self.t / "a.gguf")
            m, meta = self.pack(gguf, **self.fn(ngram_from_base=True))
            self.assertIn(says, meta["sections_from"]["ngram_table"])
            self.assertEqual((meta["tensors"][S.NGRAM]["type"], bytes(mine(m, meta))), ("Q8_0", self.table()))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(verify_pack.verify(str(self.t / "new.basalt"), [str(gguf)], 2))
        self.refused("give --ngram-from-base", gguf, **self.fn())
        for w, text in ((self.writer(table=("Q8_0", self.table(noise=0.01))), "both Q8_0"), (self.writer(table=("IQ4_NL", self.table("IQ4_NL", noise=1.0))), "another table"),
                        (self.writer(ple=(7, 13)), "head_vocab_sizes")):
            self.refused(text, w.write(self.t / "b.gguf"), **self.fn(ngram_from_base=True))

    def test_the_shard_of_the_table_may_be_missing(self):
        def shard(no, tensors, total):
            g = self.writer(table=None) if no == 0 else GGUFWriter()
            for k, v in (("split.no", no), ("split.count", 3), ("split.tensors.count", total)):
                g.add(k, v, "u16" if k != "split.tensors.count" else "i32")
            for n in tensors:
                g.add_f32(n, np.ones((4, 4), dtype=np.float32))
            return g.write(self.t / f"s-0000{no + 1}-of-00003.gguf")
        first = shard(0, [], 4 * 56 + 3)
        shard(2, ["output.weight"], 4 * 56 + 3)
        self.refused("missing model shards", first, **self.fn())
        _, meta = self.pack(first, **self.fn(ngram_from_base=True))
        self.assertIn("output.weight", meta["tensors"])
        first = shard(0, [], 4 * 56 + 4)
        self.refused("held more than per_layer_token_embd", first, **self.fn(ngram_from_base=True))


@unittest.skipUnless(os.environ.get("BASALT_QWEN4_GGUF_DIR"), "set BASALT_QWEN4_GGUF_DIR to convert llama.cpp's tiny Qwen4 GGUFs")
class TinyGgufTest(unittest.TestCase):
    def convert(self, kind):
        d = Path(os.environ["BASALT_QWEN4_GGUF_DIR"]) / kind / f"{kind}.gguf"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.basalt"
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--gguf", str(d), "--out",
                                  str(out), "--no-vision"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            index = {line.split()[0] for line in mf.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
            return set(mf.names()), meta, index | set(meta["tensors"])

    def test_moe_with_ple(self):
        names, meta, tensors = self.convert("moe")
        self.assertIn("experts", names)
        self.assertLessEqual({"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
                              "blk.3.hc_attn_down.weight", "blk.3.hc_ffn_inject.weight", "per_layer_token_embd.weight"}, tensors)
        self.assertFalse([n for n in tensors if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "qwen4")

    def test_without_ple(self):
        names, meta, tensors = self.convert("nople")
        self.assertNotIn("per_layer_token_embd.weight", tensors)
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.")])

    def test_dense_has_no_experts_section(self):
        names, meta, tensors = self.convert("dense")
        self.assertFalse([n for n in names if n.startswith("experts")])
        self.assertLessEqual({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.3.ffn_down.weight"}, tensors)
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "qwen4exp")
        self.assertEqual(meta["gguf_kv"]["qwen4exp.feed_forward_length"], 384)


class SameTokensTest(unittest.TestCase):
    """--sections-from: the base pack's token list against the GGUF's."""

    def test_unused_ids_may_be_named_either_way(self):
        pack = ["a", "b", "<|reserved_token_2|>", "<|reserved_token_3|>"]
        gguf = ["a", "b", "[PAD2]", "[PAD3]"]
        self.assertTrue(convert.same_tokens(pack, gguf))
        self.assertTrue(convert.same_tokens(gguf, pack))
        self.assertTrue(convert.same_tokens(pack, list(pack)))
        self.assertFalse(convert.same_tokens(pack, ["a", "b", "[PAD3]", "[PAD2]"]))   # the id must match the name
        self.assertFalse(convert.same_tokens(pack, ["a", "c", "[PAD2]", "[PAD3]"]))
        self.assertFalse(convert.same_tokens(pack, gguf[:3]))
        self.assertFalse(convert.same_tokens(["a", "[PAD1]"], ["a", "x"]))
        self.assertFalse(convert.same_tokens(None, gguf))
        self.assertTrue(convert.same_tokens(None, None))


class MtpLostTest(unittest.TestCase):
    """--sections-from a --one-copy pack: its MTP layer's hyper-connection matrices are only in hc_fp8, which is not copied."""

    def pack(self, path, index_rows, hc_tensors):
        w = ModelWriter(str(path))
        w.add_bytes("mtp/dense", b"\0" * 64)
        w.add_bytes("mtp/dense.index", "".join(f"{n} bf16 1 8 0 16\n" for n in index_rows).encode())
        meta = {"format": 2, "name": "base"}
        if hc_tensors is not None:
            meta["hc_fp8"] = {"tensors": {n: {} for n in hc_tensors}}
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        m = ModelFile(str(path))
        return m, json.loads(m.read("meta"))

    def test_matrices_only_hc_fp8_holds_are_lost(self):
        mix = ["mtp.attn_hyper_connection.input_mix_weight_down.weight", "mtp.attn_hyper_connection.input_mix_weight_up.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # --one-copy: the index has the norms only, hc_fp8 the matrices
            m, meta = self.pack(d / "one_copy.basalt", ["attn_hyper_connection.hc_norm.weight"], mix + ["blk.0.hc_attn_down.weight"])
            self.assertEqual(convert.mtp_lost_matrices(m, meta), mix)
            # --hc-fp8 without --one-copy: the layer keeps its own copies, so the MTP drafter still runs
            m, meta = self.pack(d / "hc_fp8.basalt", ["attn_hyper_connection.hc_norm.weight"] + [n[4:] for n in mix], mix)
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])
            m, meta = self.pack(d / "plain.basalt", ["attn_hyper_connection.hc_norm.weight"], None)   # no hc_fp8 at all
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])


if __name__ == "__main__":
    unittest.main()
