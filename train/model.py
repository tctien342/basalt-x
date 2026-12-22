"""Flash-Next's text model for training: frozen weights from a Basalt pack, LoRA on the attention and GDN projections.

The arithmetic is that of transformers' `qwen4_exp` (test_model.py holds the two together on a small random model) with the pack's
stored weights: no vision, no MTP, no cache. Rows are padded on the right: everything here is causal, so a padded position changes no real
one, and only real positions reach the routed experts.

Backward runs layer by layer by hand (`step`): each layer is computed again with autograd from its input. That input is not stored (four
streams, 40 KB a token): a layer only adds its two blocks' outputs to the streams, so the forward parks those in RAM (20 KB a token) and the
backward subtracts them again. With the routing (ids) parked too, the experts run once forward and once backward.

QSA's selection of blocks is an argmax: like the reference, no gradient flows through the scores, only through the attention over the
selected tokens. Up to 2,048 tokens of context every block is selected and the layer is plain causal attention.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from train.lora import Lora
from train.pack import Config, Pack

GDN_CHUNK = 64
LOSS_CHUNK = 256                            # head rows at a time: a row of logits is 1 MB


@dataclass
class Batch:
    """A micro-batch: rows padded on the right. `labels[b, t]` is the token after position t, or -1 where no loss is taken."""
    ids: torch.Tensor           # [B, T] int64 on the CPU
    labels: torch.Tensor        # [B, T] int64
    lengths: list[int]

    @property
    def n_tokens(self) -> int:
        return sum(self.lengths)

    @property
    def n_loss(self) -> int:
        return int((self.labels >= 0).sum())


class Interrupted(Exception):
    """`check` asked to stop between two layers: the micro-batch is void."""


# ---- pieces ----

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, group: int | None = None) -> torch.Tensor:
    """x / rms(x) * weight in f32 (the pack stores 1 + the checkpoint's weight); `group`: the rms of each group of values."""
    x = x.float()
    if group is None:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight
    g = x.unflatten(-1, (-1, group))
    return (g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)).flatten(-2) * weight


def causal_conv(x: torch.Tensor, w: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """silu of a causal depthwise convolution: x [B, T, C], w [C, K] with the newest input last."""
    k = w.shape[1]
    x = F.pad(x.float().transpose(1, 2), ((k - 1) * dilation, 0))
    return F.silu(F.conv1d(x, w[:, None], groups=w.shape[0], dilation=dilation)).transpose(1, 2)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE on the first `cos.shape[-1] * 2` values of the last dimension (halves, not pairs)."""
    n = cos.shape[-1]
    a, b, rest = x[..., :n], x[..., n:2 * n], x[..., 2 * n:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)


def gated_delta(q, k, v, g, beta, chunk: int = GDN_CHUNK) -> torch.Tensor:
    """The gated delta rule S_t = S_{t-1} exp(g_t) (I - beta_t k_t k_t^T) + beta_t k_t v_t^T, o_t = q_t S_t, over [B, H, T, D] f32
    inputs (g, beta [B, H, T]) from a zero state. Within a chunk the updates are one triangular solve; the state goes from chunk to chunk."""
    T = q.shape[2]
    pad = -T % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    q, k, v = (x.unflatten(2, (-1, chunk)) for x in (q, k, v))                        # [B, H, C, chunk, D]
    g, beta = (x.unflatten(2, (-1, chunk)) for x in (g, beta))
    total = g.cumsum(-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    decay = (total[..., :, None] - total[..., None, :]).masked_fill(upper, float("-inf")).exp()
    kb = k * beta[..., None]
    system = (kb @ k.mT) * decay
    right = torch.cat((v * beta[..., None], kb * total.exp()[..., None]), -1)
    solved = torch.linalg.solve_triangular(system, right, upper=False, unitriangular=True)
    new, old = solved.split((v.shape[-1], k.shape[-1]), -1)
    inner = (q @ k.mT) * decay
    q = q * total.exp()[..., None]
    k = k * (total[..., -1:] - total).exp()[..., None]
    keep = total[..., -1].exp()[..., None, None]
    state, out = None, []
    for a_new, a_old, a_in, a_q, a_k, a_keep in zip(*(x.unbind(2) for x in (new, old, inner, q, k, keep))):
        if state is None:
            out.append(a_in @ a_new)
            state = a_k.mT @ a_new
            continue
        upd = a_new - a_old @ state
        out.append(a_q @ state + a_in @ upd)
        state = state * a_keep + a_k.mT @ upd
    return torch.stack(out, 2).flatten(2, 3)[:, :, :T]


def ngram_rows(ids: np.ndarray, cfg: Config) -> np.ndarray:
    """The n-gram table's rows of each position, [B, T, heads]: an end id cuts the history, and a row starts after one."""
    history = [ids.astype(np.uint64)]
    cut = np.zeros(ids.shape, bool)
    for s in range(1, cfg.ple_dilation):
        prev = np.full(ids.shape, cfg.ple_eos, np.int64)
        prev[:, s:] = ids[:, :-s]
        cut |= prev == cfg.ple_eos
        history.append(np.where(cut, cfg.ple_eos, prev).astype(np.uint64))
    out, mixed = [], history[0] * np.uint64(cfg.ple_mult[0])
    for n in range(1, cfg.ple_dilation):
        mixed = mixed ^ (history[n] * np.uint64(cfg.ple_mult[n]))
        for h in range((n - 1) * cfg.ple_heads_per_ngram, n * cfg.ple_heads_per_ngram):
            out.append((mixed % np.uint64(cfg.ple_vocab[h])).astype(np.int64) + cfg.ple_offset[h])
    return np.stack(out, -1)


def _spread(y: torch.Tensor, back: torch.Tensor) -> torch.Tensor:
    """A block's output [B, T, n] as it is added to the streams: once for each, by its weight."""
    return (y[..., None, :] * back[..., None]).flatten(-2)


class _Routed(torch.autograd.Function):
    """The routed experts as one autograd node: `out` is their output when it is known from the first pass."""

    @staticmethod
    def forward(ctx, x, weights, ids, layer, experts, out):
        ctx.save_for_backward(x, weights)
        ctx.rest = (ids, layer, experts)
        return experts.forward(layer, ids, weights, x) if out is None else out.to(x.dtype, copy=True)

    @staticmethod
    def backward(ctx, g_y):
        ids, layer, experts = ctx.rest
        g_x, g_w = experts.backward(layer, ids, ctx.saved_tensors[1], ctx.saved_tensors[0], g_y)
        return g_x, g_w, None, None, None, None


# ---- the model ----

class FlashNext:
    """`split[l]` is layer l's device; the embedding stays in RAM and the head sits with the last layer. `dtype`: the frozen
    matrices and their products (bf16 on the cards, f32 as the reference); norms, the residual streams, the GDN recurrence and every LoRA
    are f32."""

    def __init__(self, pack: Pack, experts, split: list, dtype=torch.bfloat16, lora: Lora | None = None):
        self.pack, self.cfg, self.experts, self.dtype, self.lora = pack, pack.cfg, experts, dtype, lora
        self.split = [torch.device(d) for d in split]
        if len(self.split) != self.cfg.n_layers:
            raise ValueError(f"{len(self.split)} devices for {self.cfg.n_layers} layers")
        self.w: dict[str, torch.Tensor] = {}
        for name, t in pack.tensors.items():
            if name in ("per_layer_token_embd.weight", "token_embd.weight") or name.endswith("_exps.weight"):
                continue
            layer = int(name.split(".")[1]) if name.startswith("blk.") else -1
            f32 = t["type"] in ("F32", "F16")
            self.w[name] = pack.dense(name, torch.float32 if f32 else dtype, self.split[layer])
        self.embed = pack.dense("token_embd.weight", torch.bfloat16)                  # 1.3 GB of RAM
        self.pin = any(d.type == "cuda" for d in self.split)
        self._ahead: tuple | None = None                                             # (batch, its n-gram rows being read)
        self._reader = ThreadPoolExecutor(1)

    def close(self) -> None:
        """Every frozen tensor and the experts' memory go; the LoRA is the caller's."""
        self.w.clear()
        self.experts.close()

    # ---- layers ----
    def _mm(self, name: str, x: torch.Tensor, target: str | None = None, layer: int = -1) -> torch.Tensor:
        """A frozen projection, with its LoRA when `target` has one; f32 out."""
        y = F.linear(x.to(self.dtype), self.w[name]).float()
        if self.lora is not None and target is not None:
            delta = self.lora.delta(layer, target, x)
            if delta is not None:
                y = y + delta
        return y

    def _hc(self, prefix: str, h: torch.Tensor):
        """The hyper-connection's read of the four streams h [.., 4 n_embd]: the block's input and, but at the output, the weights its
        result goes back with."""
        c = self.cfg
        x = rms_norm(h, self.w[prefix + "_norm.weight"], c.eps, c.n_embd)
        mix = F.linear(F.silu(self._mm(prefix + "_down.weight", x) / c.hc).to(self.dtype), self.w[prefix + "_up.weight"])
        read = (torch.sigmoid(mix.float()) * x).unflatten(-1, (c.hc, c.n_embd)).mean(-2)
        inject = self.w.get(prefix + "_inject.weight")
        return read, None if inject is None else 2 * torch.sigmoid(F.linear(x.to(self.dtype), inject).float() / c.hc)

    def _gdn(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"blk.{layer}."
        qk = c.k_heads * c.gdn_head
        mixed = causal_conv(self._mm(p + "attn_qkv.weight", x, "in_proj_qkv", layer), self.w[p + "ssm_conv1d.weight"])
        q, k, v = (t.unflatten(-1, (-1, c.gdn_head)).transpose(1, 2) for t in mixed.split((qk, qk, c.v_heads * c.gdn_head), -1))
        z = self._mm(p + "attn_gate.weight", x, "in_proj_z", layer)
        a = self._mm(p + "ssm_alpha.weight", x, "in_proj_a", layer)
        beta = torch.sigmoid(self._mm(p + "ssm_beta.weight", x, "in_proj_b", layer)).transpose(1, 2)
        g = (F.softplus(a + self.w[p + "ssm_dt.bias"]) * self.w[p + "ssm_a"]).transpose(1, 2)     # ssm_a = -exp(A_log)
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
        q, k = (t.repeat_interleave(c.v_heads // c.k_heads, 1) for t in (q * c.gdn_head ** -0.5, k))
        o = gated_delta(q, k, v, g, beta).transpose(1, 2)
        o = rms_norm(o, self.w[p + "ssm_norm.weight"], c.eps).flatten(-2) * torch.sigmoid(z)
        return self._mm(p + "ssm_out.weight", o, "out_proj", layer)

    @torch.no_grad()
    def _selected(self, layer: int, x: torch.Tensor, cos, sin) -> torch.Tensor:
        """[B, 1, T, T] bool: the tokens each position attends to, the best `idx_budget` tokens' worth of whole blocks before it and
        its own unfinished block."""
        c, p = self.cfg, f"blk.{layer}.indexer."
        B, T, _ = x.shape
        n = T // c.idx_block
        q = self._mm(p + "q_proj.weight", x).unflatten(-1, (c.idx_heads, c.idx_dim))
        q = rotate(rms_norm(q, self.w[p + "q_norm.weight"], c.eps), cos[:, None], sin[:, None])
        k = self._mm(p + "k_proj.weight", x)[:, :n * c.idx_block].unflatten(1, (n, c.idx_block)).mean(2)
        k = rotate(rms_norm(k, self.w[p + "k_norm.weight"], c.eps), cos[::c.idx_block][:n], sin[::c.idx_block][:n])
        score = torch.zeros(B, T, n, device=x.device)
        for h in range(c.idx_heads):
            score += (q[:, :, h] @ k.mT).relu_()
        at = torch.arange(T, device=x.device)
        whole = (at + 1) // c.idx_block                                            # blocks complete at each position
        blocks = torch.arange(n, device=x.device)
        seen = blocks < whole[:, None]
        top = score.masked_fill(~seen, float("-inf")).topk(min(c.idx_budget // c.idx_block, n), -1).indices
        picked = torch.zeros(B, T, n, dtype=torch.bool, device=x.device).scatter_(2, top, True) & seen
        mask = picked.repeat_interleave(c.idx_block, 2)
        mask = F.pad(mask, (0, T - mask.shape[2]))
        tail = (at >= (whole * c.idx_block)[:, None]) & (at <= at[:, None])
        return (mask | tail)[:, None]

    def _attn(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"blk.{layer}."
        T = x.shape[1]
        freq = c.rope_theta ** (-torch.arange(0, c.n_rot, 2, device=x.device, dtype=torch.float32) / c.n_rot)
        angle = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freq
        cos, sin = angle.cos(), angle.sin()
        q, gate = self._mm(p + "attn_q.weight", x, "q_proj", layer).unflatten(-1, (c.n_head, 2, c.head_dim)).unbind(-2)
        k = self._mm(p + "attn_k.weight", x, "k_proj", layer).unflatten(-1, (c.n_head_kv, c.head_dim))
        v = self._mm(p + "attn_v.weight", x, "v_proj", layer).unflatten(-1, (c.n_head_kv, c.head_dim))
        q = rotate(rms_norm(q, self.w[p + "attn_q_norm.weight"], c.eps), cos[:, None], sin[:, None])
        k = rotate(rms_norm(k, self.w[p + "attn_k_norm.weight"], c.eps), cos[:, None], sin[:, None])
        q, k, v = (t.transpose(1, 2).to(self.dtype) for t in (q, k, v))
        k, v = (t.repeat_interleave(c.n_head // c.n_head_kv, 1) for t in (k, v))
        mask = self._selected(layer, x, cos, sin) if T >= c.idx_budget + c.idx_block else None
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        o = o.transpose(1, 2).flatten(-2).float() * torch.sigmoid(gate.flatten(-2))
        return self._mm(p + "attn_output.weight", o, "o_proj", layer)

    def _moe(self, layer: int, x: torch.Tensor, real: torch.Tensor, kept: dict) -> torch.Tensor:
        """The shared expert of every position and the routed ones of the real positions (`real`: their flat indices)."""
        c, p = self.cfg, f"blk.{layer}."
        flat = x.flatten(0, 1)[real]
        gate = F.linear(flat.to(self.dtype), self.w[p + "ffn_gate_inp_shexp.weight"][None]).float()
        shared = self._mm(p + "ffn_down_shexp.weight", F.silu(self._mm(p + "ffn_gate_shexp.weight", flat)) *
                          self._mm(p + "ffn_up_shexp.weight", flat)) * torch.sigmoid(gate)
        probs = torch.softmax(self._mm(p + "ffn_gate_inp.weight", flat), -1)
        if "ids" not in kept:
            kept["ids"] = probs.topk(c.top_k, -1).indices
        ids = kept["ids"]
        weights = probs.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        known = kept.get("ffn")                                                     # the block's output of the first pass
        out = None if known is None else known[0].flatten(0, 1)[real] - shared.detach()
        routed = _Routed.apply(flat, weights, ids, layer, self.experts, out)
        return torch.zeros_like(x).flatten(0, 1).index_copy(0, real, shared + routed.float()).view_as(x)

    def _ple(self, layer: int, h: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"blk.{layer}.ple_"
        streams = (c.hc, c.n_embd)
        key = rms_norm(self._mm(p + "key.weight", rows), self.w[p + "norm_key.weight"], c.eps, c.n_embd).unflatten(-1, streams)
        query = rms_norm(h, self.w[p + "norm_query.weight"], c.eps, c.n_embd).unflatten(-1, streams)
        s = (key * query).sum(-1, keepdim=True) / math.sqrt(c.n_embd)
        s = s.abs().clamp_min(1e-6).sqrt() * s.sign()
        gated = (torch.sigmoid(s) * self._mm(p + "value.weight", rows)[..., None, :]).flatten(-2)
        normed = rms_norm(gated, self.w[p + "norm_conv.weight"], c.eps, c.n_embd)
        return gated + causal_conv(normed, self.w[p + "conv1d.weight"], c.ple_dilation)

    def layer(self, l: int, h: torch.Tensor, real: torch.Tensor, rows: torch.Tensor | None, kept: dict) -> torch.Tensor:
        """Layer l over the four residual streams h [B, T, 4 n_embd]."""
        c, p = self.cfg, f"blk.{l}."
        if l == c.ple_layer:
            h = h + self._ple(l, h, rows.to(h.device))
        x, back = self._hc(p + "hc_attn", h)
        y = self._attn(l, x) if c.is_attn(l) else self._gdn(l, x)
        kept.setdefault("attn", (y.detach(), back.detach()))
        h = h + _spread(y, back)
        x, back = self._hc(p + "hc_ffn", h)
        y = self._moe(l, x, real, kept)
        kept.setdefault("ffn", (y.detach(), back.detach()))
        return h + _spread(y, back)

    # ---- whole passes ----
    def _rows(self, batch: Batch) -> torch.Tensor | None:
        if self.cfg.ple_layer < 0:
            return None
        return self.pack.ple_rows(ngram_rows(batch.ids.numpy(), self.cfg)).flatten(-2)

    def prefetch(self, batch: Batch) -> None:
        """Reads the n-gram rows of the batch after the running one: about 0.25 ms a token of small disk reads."""
        self._ahead = (batch, self._reader.submit(self._rows, batch))

    def _start(self, batch: Batch):
        ids = batch.ids
        ahead, self._ahead = self._ahead, None
        rows = ahead[1].result() if ahead is not None and ahead[0] is batch else self._rows(batch)
        h = self.embed[ids].float().repeat(1, 1, self.cfg.hc)
        T = ids.shape[1]
        real = torch.cat([torch.arange(n) + b * T for b, n in enumerate(batch.lengths)])
        return h.to(self.split[0]), rows, {d: real.to(d) for d in set(self.split)}

    def _park(self, t: torch.Tensor) -> torch.Tensor:
        """A tensor's copy in RAM for the backward pass (page-locked, the copy runs beside the next layer)."""
        if t.device.type == "cpu":
            return t
        host = torch.empty(t.shape, dtype=t.dtype, pin_memory=self.pin)
        return host.copy_(t, non_blocking=True)

    @torch.no_grad()
    def forward(self, batch: Batch, keep: list | None = None, check=None, ahead: Batch | None = None) -> torch.Tensor:
        """The last layer's streams; `keep` gets, for the backward pass, the n-gram rows and the real positions, then each layer's
        (input or None, what the layer kept)."""
        h, rows, real = self._start(batch)
        if ahead is not None:
            self.prefetch(ahead)
        if keep is not None:
            keep.append((rows, real))
        for l, dev in enumerate(self.split):
            if check is not None:
                check()
            h = h.to(dev)
            kept: dict = {}
            stored = self._park(h) if keep is not None and l in (0, self.cfg.ple_layer) else None    # what PLE adds cannot be undone
            h = self.layer(l, h, real[dev], rows, kept)
            if keep is not None:
                keep.append((stored, {k: self._park(v) if k == "ids" else tuple(self._park(t) for t in v) for k, v in kept.items()}))
        return h

    def losses(self, h: torch.Tensor, batch: Batch, scale: float | None = None, top: bool = False):
        """(the sum of the token losses, its gradient with respect to h times `scale` or None, per-token rows (nll, best id) with `top`)."""
        labels = batch.labels.to(h.device)
        at = (labels >= 0).nonzero(as_tuple=True)
        want = labels[at]
        leaf = h[at].detach().requires_grad_(scale is not None)
        total, nll, best = 0.0, [], []
        with torch.set_grad_enabled(scale is not None):
            x, _ = self._hc("output_hc", leaf)
        down = x.detach().requires_grad_(scale is not None)
        for i in range(0, len(want), LOSS_CHUNK):
            with torch.set_grad_enabled(scale is not None):
                logits = F.linear(down[i:i + LOSS_CHUNK].to(self.dtype), self.w["output.weight"]).float()
                each = F.cross_entropy(logits, want[i:i + LOSS_CHUNK], reduction="none")
                if scale is not None:
                    (each.sum() * scale).backward()
            total += float(each.detach().double().sum())
            if top:
                nll.append(each.detach().cpu())
                best.append(logits.detach().argmax(-1).cpu())
        grad = None
        if scale is not None and len(want):
            x.backward(down.grad)
            grad = torch.zeros_like(h).index_put(at, leaf.grad)
        return total, grad, (torch.cat(nll), torch.cat(best)) if top else None

    def step(self, batch: Batch, scale: float, check=None, ahead: Batch | None = None) -> float:
        """Forward and backward of a micro-batch: adds the gradient of scale * (sum of token losses) to the LoRA; returns the sum.
        `check()` runs before every layer and may raise (Interrupted): the LoRA's gradients are then partly added. `ahead`: the batch of
        the next call, whose n-gram rows are read meanwhile."""
        keep: list = []
        h = self.forward(batch, keep, check, ahead)
        total, grad, _ = self.losses(h, batch, scale)
        if grad is None:
            return total
        rows, real = keep[0]
        for l in range(self.cfg.n_layers - 1, -1, -1):
            if check is not None:
                check()
            dev = self.split[l]
            stored, kept = keep.pop()
            kept = {k: v.to(dev, non_blocking=True) if k == "ids" else tuple(t.to(dev, non_blocking=True) for t in v) for k, v in kept.items()}
            if stored is None:
                h = h.detach().to(dev) - _spread(*kept["ffn"])
                h -= _spread(*kept["attn"])
            else:
                h = stored.to(dev)
            h = h.requires_grad_(l > 0)
            out = self.layer(l, h, real[dev], rows, kept)
            out.backward(grad.to(dev))
            grad = h.grad
            del out, stored, kept
        return total
