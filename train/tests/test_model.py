"""The trainer's model against transformers' qwen4_exp on a small random model: loss, logits and every LoRA gradient, with the pack's
names and conventions in between."""
import copy
import dataclasses

import numpy as np
import pytest
import torch

from serve.engine.ple_pack_file import q8_0_encode
from train.experts_torch import TorchExperts
from train.lora import Lora, stem
from train.model import FULL, PARK_CHUNK, Batch, FlashNext, Parking, gated_delta, ngram_rows
from train.pack import Config

hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402

LAYER = {"linear_attn.in_proj_qkv.weight": "attn_qkv.weight", "linear_attn.in_proj_z.weight": "attn_gate.weight",
         "linear_attn.out_proj.weight": "ssm_out.weight", "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
         "linear_attn.in_proj_b.weight": "ssm_beta.weight", "linear_attn.A_log": "ssm_a", "linear_attn.dt_bias": "ssm_dt.bias",
         "linear_attn.conv1d.weight": "ssm_conv1d.weight", "linear_attn.norm.weight": "ssm_norm.weight",
         "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
         "self_attn.o_proj.weight": "attn_output.weight", "self_attn.q_norm.weight": "attn_q_norm.weight",
         "self_attn.k_norm.weight": "attn_k_norm.weight", "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
         "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight", "mlp.gate.weight": "ffn_gate_inp.weight",
         "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight", "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
         "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight", "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
         "ple.key_proj.weight": "ple_key.weight", "ple.value_proj.weight": "ple_value.weight", "ple.conv1d.weight": "ple_conv1d.weight",
         "ple.norm_key.weight": "ple_norm_key.weight", "ple.norm_query.weight": "ple_norm_query.weight",
         "ple.norm_conv.weight": "ple_norm_conv.weight"}
for hc_hf, hc_pack in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn"), ("hyper_connection_mixer", "output_hc")):
    for a, b in (("hc_norm", "norm"), ("input_mix_weight_down", "down"), ("input_mix_weight_up", "up"), ("block_inject_weight", "inject")):
        LAYER[f"{hc_hf}.{a}.weight"] = f"{hc_pack}_{b}.weight"


def stored(name: str, t: torch.Tensor) -> torch.Tensor:
    """A checkpoint tensor as the pack stores it (tools/convert/checkpoint_tensors.py), value heads left in the checkpoint's order."""
    if name.endswith("A_log"):
        return -t.exp()
    if "norm" in name and "linear_attn" not in name:
        return t + 1
    if "conv1d" in name:
        return t[:, 0]
    return t[0] if name.endswith("shared_expert_gate.weight") else t


class TinyPack:
    """The Pack interface over a transformers model's weights."""

    def __init__(self, m, c):
        self.sd, self.t = {k: v.detach().clone() for k, v in m.state_dict().items()}, {}
        self.cfg = Config(c.num_hidden_layers, c.hidden_size, c.vocab_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
                          int(c.head_dim * c.rope_parameters["partial_rotary_factor"]), c.rope_parameters["rope_theta"], c.rms_norm_eps, 4,
                          c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.num_experts, c.num_experts_per_tok,
                          c.moe_intermediate_size, c.hc_count, c.indexer_n_heads, c.indexer_head_dim, c.indexer_budget,
                          c.indexer_compress_ratio, c.ple_layer_ids[0] - 1, *(tuple(x.tolist()) for x in self._ple(m)),
                          c.heads_per_ngram, c.eos_token_id, c.ngram_size)
        for k, v in self.sd.items():
            if k.startswith("model.layers."):
                _, _, l, rest = k.split(".", 3)
                if rest == "self_attn.indexer.index_qk_proj.weight":
                    n = c.indexer_n_heads * c.indexer_head_dim
                    self.t[f"blk.{l}.indexer.q_proj.weight"], self.t[f"blk.{l}.indexer.k_proj.weight"] = v[:n], v[n:]
                elif rest in LAYER:
                    self.t[f"blk.{l}.{LAYER[rest]}"] = stored(rest, v)
            elif k[len("model."):] in LAYER:
                self.t[LAYER[k[len("model."):]]] = stored(k, v)
        self.t["output.weight"], self.t["token_embd.weight"] = self.sd["lm_head.weight"], self.sd["model.embed_tokens.weight"]
        self.tensors = {k: {"type": "F32"} for k in self.t}

    @staticmethod
    def _ple(m):
        e = next(l.ple.ple_embedding for l in m.model.layers if l.ple is not None)
        return e.layer_multipliers, e.ngram_heads_vocab_sizes, e.ngram_heads_offsets

    def dense(self, name, dtype=torch.float32, device="cpu"):
        return self.t[name].to(device, torch.float32)

    def ple_raw(self, uniq):
        return q8_0_encode(self.ple_rows(uniq).numpy())

    def ple_table(self):
        return {"rows": sum(self.cfg.ple_vocab), "width": self.ple_rows(np.zeros(1, np.int64)).shape[1], "type": "Q8_0",
                "multipliers": list(self.cfg.ple_mult), "head_sizes": list(self.cfg.ple_vocab), "sample_sha256": ""}

    def ple_rows(self, rows):
        return self.sd[f"model.layers.{self.cfg.ple_layer}.ple.ple_embedding.ngram_embedding.weight"][torch.from_numpy(rows)]


class TinyExperts(TorchExperts):
    def _weights(self, layer, es, device):
        gu, down = (self.pack.sd[f"model.layers.{layer}.mlp.experts.{n}"][es] for n in ("gate_up_proj", "down_proj"))
        return *gu.chunk(2, 1), down


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(3)
    c = Qwen4ExpTextConfig(vocab_size=300, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                           linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=12,
                           moe_intermediate_size=24, shared_expert_intermediate_size=24, num_experts=16, num_experts_per_tok=3,
                           hc_count=4, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=128, heads_per_ngram=2, ngram_vocab_size_base=200,
                           split_ngram_parts=1, indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=32,
                           indexer_compress_ratio=4, eos_token_id=7, output_gate_type="sigmoid", max_position_embeddings=512,
                           rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.25,
                                            "mrope_section": [2, 1, 1]})
    c._attn_implementation = "eager"
    m = hf.Qwen4ExpForCausalLM(c).float().eval()
    for n, p in m.named_parameters():                                 # real spread in every weight. Eight indexer heads: with fewer, blocks
                                                                      # tie at score 0 (relu) and each side breaks the tie its own way
        with torch.no_grad():
            if "A_log" not in n and "dt_bias" not in n:
                p.add_(torch.randn_like(p) * (0.1 if p.dim() == 1 else 0.7 / max(p.shape[-1], 8) ** 0.5))
    pack = TinyPack(m, c)
    split = ["cpu"] * c.num_hidden_layers
    lora = Lora(pack.cfg, split, 4, 8, seed=5)
    return m, FlashNext(pack, TinyExperts(pack, group=5), ["cpu", "cpu"], torch.float32, lora), lora


def batch(rows):
    n = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), n, dtype=torch.long)
    labels = torch.full_like(ids, -1)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = r
        labels[i, 2:len(r) - 1] = r[3:]                                # no loss on the first tokens
    return Batch(ids, labels, [len(r) for r in rows])


DEFAULT, ALL = ("attention", "gdn"), ("attention", "gdn", "shared_expert", "lm_head")
COUNT = {"attention": 2 * 4, "gdn": 6 * 5, "shared_expert": 8 * 3, "lm_head": 1}


@pytest.mark.parametrize("groups, trained", [(DEFAULT, False), (DEFAULT, True), (("shared_expert",), True), (("lm_head",), True), (ALL, True)])
def test_against_transformers(models, groups, trained):
    """The loss and every gradient of A and B; `trained`: with a B that is not zero, merged into the reference's weights."""
    m, plain_model, _ = models
    lora = Lora(plain_model.cfg, ["cpu"] * plain_model.cfg.n_layers, 4, 8, groups, seed=5)
    mine = FlashNext(plain_model.pack, plain_model.experts, ["cpu", "cpu"], torch.float32, lora)
    g = torch.Generator().manual_seed(1)
    rows = [torch.randint(0, 300, (n,), generator=g) for n in (90, 61, 7)]          # past the selection budget, and far below it
    rows[0][[5, 6, 40]] = 7                                                       # end ids cut the n-grams
    b = batch(rows)
    params = dict(m.named_parameters())
    weight = {key: params[stem(*key).removeprefix("base_model.model.").replace("language_model.", "") + ".weight"] for key in lora.p}
    plain = {key: w.detach().clone() for key, w in weight.items()}
    with torch.no_grad():
        for key, (a, bb) in lora.p.items():
            bb.add_(torch.randn(bb.shape, generator=g) * (0.02 if trained else 0))
            weight[key].add_(lora.scale * bb @ a)
    try:
        m.zero_grad()
        total = torch.zeros(())
        for i, r in enumerate(rows):
            logits = m(input_ids=r[None]).logits[0]
            want = b.labels[i, :len(r)]
            total = total + torch.nn.functional.cross_entropy(logits[want >= 0], want[want >= 0], reduction="sum")
        total.backward()
        for t in lora.parameters():
            t.grad = None
        assert float(mine.step(b, 0.5)[0].sum()) == pytest.approx(float(total.detach()), rel=1e-6)
        assert len(lora.p) == sum(COUNT[x] for x in groups)
        apart = 0.0
        for key, (a, bb) in lora.p.items():
            d_w = 0.5 * lora.scale * weight[key].grad
            for got, want in ((a.grad, bb.detach().T @ d_w), (bb.grad, d_w @ a.detach().T)):
                if trained:                                            # with a B of zero every gradient of A is zero
                    assert torch.linalg.norm(want) > 0, key
                    apart = max(apart, float(torch.linalg.norm(got - want) / torch.linalg.norm(want)))
                    assert apart <= 2e-3, key
                else:
                    assert torch.linalg.norm(got - want) <= 2e-3 * torch.linalg.norm(want) + 1e-6, key
        print(f"{'+'.join(groups)}, two parts against transformers: {2 * len(lora.p)} gradients, the worst {apart:.1e} apart")
    finally:
        with torch.no_grad():
            for key, w in weight.items():
                w.copy_(plain[key])


@pytest.mark.parametrize("chunk", [8, 16, 64])
def test_gated_delta_is_the_recurrence(chunk):
    g = torch.Generator().manual_seed(4)
    q, k, v = (torch.randn(2, n, 37, 8, generator=g) for n in (3, 3, 6))                 # a key head serves two value heads
    k = k / k.norm(dim=-1, keepdim=True)
    beta, dec = torch.rand(2, 6, 37, generator=g), -torch.rand(2, 6, 37, generator=g)
    s, want, qs, ks = torch.zeros(2, 6, 8, 8), [], *(x.repeat_interleave(2, 1) for x in (q, k))
    for t in range(37):
        s = s * dec[:, :, t].exp()[..., None, None]
        kt = ks[:, :, t, :, None]
        s = s + beta[:, :, t, None, None] * kt @ (v[:, :, t, None] - kt.mT @ s)
        want.append((qs[:, :, t, None] @ s)[..., 0, :])
    torch.testing.assert_close(gated_delta(q, k, v, dec, beta, chunk), torch.stack(want, 2), atol=1e-4, rtol=1e-4)


def test_dropout_repeats_in_the_second_pass(models):
    _, mine, lora = models
    b = batch([torch.arange(40) % 300])
    lora.dropout, lora.drop_key = 0.3, 11
    with torch.no_grad():
        for t in lora.parameters():
            t.add_(0.01)
    keep = []
    (h,), (again,) = mine.forward(b, keep), mine.forward(b)
    assert torch.equal(h, again)
    lora.drop_key = 12
    assert not torch.equal(h, mine.forward(b)[0])
    lora.dropout, lora.drop_key = 0.0, None


def test_the_shared_expert_repeats_in_the_second_pass(models):
    """The backward pass takes the routed experts' output from the block's by subtracting the shared expert's: with its LoRA and dropout that
    must be what it was in the first pass."""
    _, two, _ = models
    lora = Lora(two.cfg, ["cpu"] * two.cfg.n_layers, 4, 8, ALL, 0.3, seed=5)
    mine, seen = FlashNext(two.pack, two.experts, ["cpu", "cpu"], torch.float32, lora), {}
    with torch.no_grad():
        for _, t in lora.p.values():
            t.add_(0.02)
    light = mine._light

    def noted(l, h, part, kept):
        out = light(l, h, part, kept)
        seen.setdefault((l, part.rows.start), []).append(out[2].detach().clone())
        return out
    mine._light = noted
    b = batch([torch.arange(50) * 7 % 300, torch.arange(31) * 11 % 300])
    lora.drop_key = 11
    mine.step(b, 1.0)
    lora.drop_key = 12
    mine.forward(b)
    assert len(seen) == 2 * two.cfg.n_layers
    for first, second, other in seen.values():
        torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-4)
        assert not torch.allclose(first, other, atol=1e-3, rtol=1e-2)
    x = torch.ones(3, two.cfg.n_embd)                                   # the head's chunks have masks of their own
    assert not torch.equal(lora.delta(-1, "lm_head", x, 0, 0), lora.delta(-1, "lm_head", x, 0, 1))


@pytest.mark.parametrize("groups", [DEFAULT, ALL])
def test_parts_change_nothing(models, groups):
    """One card or two: the same loss, token rows and gradient of every A and B, none of them zero, also with fewer rows than cards."""
    _, two, _ = models
    lora = Lora(two.cfg, ["cpu"] * two.cfg.n_layers, 4, 8, groups, seed=5)
    two = FlashNext(two.pack, two.experts, ["cpu", "cpu"], torch.float32, lora)
    with torch.no_grad():
        for _, b in lora.p.values():                                   # without a B no gradient reaches an A
            b.add_(torch.randn(b.shape, generator=torch.Generator().manual_seed(6)) * 0.02)
    one = FlashNext(two.pack, two.experts, ["cpu"], torch.float32, lora)
    g = torch.Generator().manual_seed(2)
    for lengths in ((50, 44, 20, 9, 3), (40,)):
        b, seen = batch([torch.randint(0, 300, (n,), generator=g) for n in lengths]), []
        for m in (one, two):
            for t in lora.parameters():
                t.grad = None
            total = float(m.step(b, 1.0)[0].sum())
            seen.append((total, m.losses(m.forward(b), b, top=True)[2], [t.grad.clone() for t in lora.parameters()]))
        assert seen[0][0] == pytest.approx(seen[1][0], rel=1e-6)
        torch.testing.assert_close(seen[0][1][0], seen[1][1][0], atol=1e-4, rtol=1e-4)
        apart = [float(torch.linalg.norm(x - y) / torch.linalg.norm(x)) for x, y in zip(seen[0][2], seen[1][2])]
        assert all(torch.linalg.norm(x) > 0 for x in seen[0][2]) and len(apart) == 2 * sum(COUNT[x] for x in groups)
        print(f"one part against two, rows of {lengths}: {len(apart)} gradients, the worst {max(apart):.1e} apart")
        assert max(apart) <= 2e-3                       # rounding gives up to 2.4e-4, lost rows 6e-2 and more


def test_a_list_of_experts_is_the_pruned_model(models):
    """The full pack held to a list of experts against a pack that has only those experts: the same loss and gradients."""
    _, full, _ = models
    c, n = full.cfg, 9
    kept = [sorted(torch.randperm(c.n_expert, generator=torch.Generator().manual_seed(l))[:n].tolist()) for l in range(c.n_layers)]
    table = torch.zeros(c.n_layers, c.n_expert, dtype=torch.bool)
    small = copy.copy(full.pack)
    small.t, small.sd, small.cfg = dict(full.pack.t), dict(full.pack.sd), dataclasses.replace(c, n_expert=n)
    for l, ids in enumerate(kept):
        table[l, ids] = True
        small.t[f"blk.{l}.ffn_gate_inp.weight"] = full.pack.t[f"blk.{l}.ffn_gate_inp.weight"][ids]
        for part in ("gate_up_proj", "down_proj"):
            name = f"model.layers.{l}.mlp.experts.{part}"
            small.sd[name] = full.pack.sd[name][ids]
    lora = Lora(c, ["cpu"] * c.n_layers, 4, 8, ALL, seed=5)
    with torch.no_grad():
        for _, b in lora.p.values():
            b.add_(torch.randn(b.shape, generator=torch.Generator().manual_seed(6)) * 0.02)
    held = FlashNext(full.pack, full.experts, ["cpu", "cpu"], torch.float32, lora)
    whole = FlashNext(full.pack, full.experts, ["cpu", "cpu"], torch.float32, lora)
    held.keep_only(table)
    pruned = FlashNext(small, TinyExperts(small, group=5), ["cpu", "cpu"], torch.float32, lora)
    g, seen = torch.Generator().manual_seed(2), []
    b = batch([torch.randint(0, 300, (k,), generator=g) for k in (50, 44, 9)])
    for m in (held, pruned, whole):
        for t in lora.parameters():
            t.grad = None
        seen.append((float(m.step(b, 1.0)[0].sum()), [t.grad.clone() for t in lora.parameters()]))
    assert seen[0][0] == pytest.approx(seen[1][0], rel=1e-6)
    assert max(float(torch.linalg.norm(x - y) / torch.linalg.norm(y)) for x, y in zip(seen[0][1], seen[1][1])) <= 2e-3
    assert abs(seen[2][0] - seen[1][0]) > 1e-3 * seen[1][0]                     # the whole model is another one


def test_which_way_the_kl_goes(models):
    """KL(stock || new) for a LoRA, KL(new || stock) as in EngramEdit's code where the batch names the held positions: the value and the gradient."""
    _, two, _ = models
    m = FlashNext(two.pack, two.experts, ["cpu"], torch.float32)
    b = batch([torch.arange(12) * 7 % 300, torch.arange(9) * 11 % 300])
    held = torch.zeros(b.ids.shape, dtype=torch.bool)
    held[0, 11] = held[1, 8] = True
    h = [t + 0.3 * torch.randn(t.shape, generator=torch.Generator().manual_seed(1)) for t in m.forward(b)]
    log = lambda x: m._mm("output.weight", m._hc("output_hc", x)[0], "lm_head").log_softmax(-1)                          # noqa: E731
    for own in (None, held):
        b.held = own
        at = held if own is not None else (b.labels < 0) & (torch.arange(12) < torch.tensor(b.lengths)[:, None] - 1)
        x = h[0].detach().requires_grad_()
        new, old = log(x[at]), log(m.forward(b)[0][at])
        a, z = (new, old) if own is not None else (old, new)
        want = (a.exp() * (a - z)).sum(-1)
        want.sum().backward()
        _, grad, _, got = m.losses(h, b, 0.0, base=m.base(b), keep=1.0)
        torch.testing.assert_close(got, torch.zeros(2, dtype=got.dtype).index_add_(0, at.nonzero()[:, 0], want.detach().to(got.dtype)), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(grad[0], x.grad, atol=1e-6, rtol=1e-3)


def test_matrices_of_two_dtypes(models):
    """bf16 matrices beside f32 ones, as a pack stores them, and the shared expert's gate as a matrix of one row: the loss of the f32 model but for the rounding, and
    a gradient everywhere. (How near the gradients are says nothing: rounding tips some tokens' experts, with bf16 alone just as far.)"""
    _, mine, lora = models

    class Mixed:
        def __getattr__(self, name):
            return getattr(mine.pack, name)

        tensors = {k: {"type": "F32" if t.dim() == 1 and not k.endswith(FULL) or "conv1d" in k else "BF16"} for k, t in mine.pack.t.items()}

        def dense(self, name, dtype=torch.float32, device="cpu"):
            t = mine.pack.t[name].to(device, torch.float32 if name == "token_embd.weight" else dtype)
            return t[None] if name.endswith("ffn_gate_inp_shexp.weight") else t
    mixed = FlashNext(Mixed(), mine.experts, ["cpu", "cpu"], torch.bfloat16, lora)
    w = mixed.w[torch.device("cpu")]
    assert {t.dtype for t in w.values()} == {torch.float32, torch.bfloat16} and all(t.dtype == torch.float32 for k, t in w.items() if k.endswith(FULL))
    b, got = batch([torch.arange(40) % 300, torch.arange(50, 75)]), []
    for model in (mine, mixed):
        for t in lora.parameters():
            t.grad = None
        loss, _ = model.step(b, 0.1)
        got.append((loss, torch.cat([t.grad.flatten() for t in lora.parameters()])))
    for t in lora.parameters():
        t.grad = None
    torch.testing.assert_close(got[1][0], got[0][0], atol=0, rtol=0.02)
    assert got[1][1].isfinite().all() and torch.equal(got[0][1] != 0, got[1][1] != 0)


def test_a_rehearsal_leaves_nothing(models):
    """The working room's rehearsal runs the blocks of a step and gives the LoRA no gradient."""
    _, mine, lora = models
    before = lora.tensors()
    for t in lora.parameters():
        t.grad = None
    mine.rehearse(2, 40)
    mine.w[torch.device("cpu", 0)] = mine.w[torch.device("cpu")]                         # as with two cards: a batch this small goes to one of them whole
    assert len(mine._parts(batch([torch.arange(9), torch.arange(5)]))) == 1
    mine.rehearse(2, 40)
    del mine.w[torch.device("cpu", 0)]
    assert all(t.grad is None for t in lora.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before.values(), lora.tensors().values()))


def test_parking_gives_out_separate_places():
    p = Parking()
    p.chunks = [torch.zeros(PARK_CHUNK, dtype=torch.uint8) for _ in range(2)]          # plain memory, no card here
    a, b = p.take((3, 5), torch.float32), p.take((7,), torch.int64)
    a.fill_(1)
    b.fill_(2)
    assert bool((a == 1).all()) and bool((b == 2).all()) and b.data_ptr() % 64 == 0
    p.take((PARK_CHUNK - 64,), torch.uint8)
    assert p.at[0] == 1
    p.clear()
    assert p.take((3, 5), torch.float32).data_ptr() == a.data_ptr()
