"""Flash-Next's text model for training: frozen weights from a Basalt pack, LoRA on the attention and GDN projections.

The arithmetic is that of transformers' `qwen4_exp` (test_model.py holds the two together on a small random model) with the pack's
stored weights: no vision, no MTP, no cache. Rows are padded on the right: everything here is causal, so a padded position changes no real
one, and only real positions reach the routed experts.

Backward runs block by block by hand (`step`): each block is computed again with autograd from its input. That input is not stored (four
streams, 40 KB a token): a layer only adds its two blocks' outputs to the streams, so the forward parks those in RAM (20 KB a token) and the
backward subtracts them again. With the routing (ids) parked too, the experts run once forward and once backward.

QSA's selection of blocks is an argmax: like the reference, no gradient flows through the scores, only through the attention over the
selected tokens. Up to 2,048 tokens of context every block is selected and the layer is plain causal attention.
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from train.lora import Lora
from train.pack import Config, Pack
from train.streams import Read

GDN_CHUNK = 64
LOSS_CHUNK = 256                            # head rows at a time: a row of logits is 1 MB
PARK_CHUNK = 1 << 30
ONE_CARD = 1024                                # padded positions of a batch that one card computes faster than two (measured: 1.07 times at 240, 1.13 at 960, 0.95 at 2,048)


@dataclass
class Batch:
    """A micro-batch: rows padded on the right. `labels[b, t]` is the token after position t, or -1 where no loss is taken."""
    ids: torch.Tensor           # [B, T] int64 on the CPU
    labels: torch.Tensor        # [B, T] int64
    lengths: list[int]
    weight: torch.Tensor | None = None      # [B] what each row's losses count in the gradient (None: 1)
    held: torch.Tensor | None = None        # [B, T] bool: the positions a pack holds to the stock model, by KL(new || stock) as EngramEdit does (None: every one
                                            # without a label, by KL(stock || new))
    places: list[torch.Tensor] | None = None    # of each row's first positions, those that no training changes: where `Frozen` keeps what is read of them

    @property
    def n_tokens(self) -> int:
        return sum(self.lengths)

    @property
    def n_loss(self) -> int:
        return int((self.labels >= 0).sum())

    def extent(self, rows: slice) -> int:
        """The positions of a row when these are computed together: padded in front to the most frozen ones, behind to the most others."""
        if self.places is None:
            return max(self.lengths[rows])
        first = [len(p) for p in self.places[rows]]
        return max(first) + max(n - f for n, f in zip(self.lengths[rows], first))


def unlabelled(batch: Batch) -> torch.Tensor:
    """[B, T] bool: the positions a KL holds: `held`, or those whose next token is in the row and is not one to learn."""
    if batch.held is not None:
        return batch.held
    return (batch.labels < 0) & (torch.arange(batch.ids.shape[1]) < torch.tensor(batch.lengths)[:, None] - 1)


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
    """The gated delta rule S_t = S_{t-1} exp(g_t) (I - beta_t k_t k_t^T) + beta_t k_t v_t^T, o_t = q_t S_t, from a zero state: q, k [B, K, T, D], v [B, H, T, D],
    g, beta [B, H, T], all f32; a key head serves H / K value heads side by side. Within a chunk the updates are one triangular solve; the state goes
    from chunk to chunk. Rows of up to two chunks are one: no state is made, which costs a row as much as 128 of its tokens."""
    T, share = q.shape[2], v.shape[1] // q.shape[1]
    each = lambda x: x.repeat_interleave(share, 1)                                                                # noqa: E731
    if T <= 2 * chunk:                                 # also: hundreds of bare names of a few tokens, padded to a chunk, would fill the card
        total = g.cumsum(-1)
        upper = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        decay = (total[..., :, None] - total[..., None, :]).masked_fill(upper, float("-inf")).exp()
        system = each(k @ k.mT) * beta[..., None] * decay                              # the products once a key head, not once a value head
        return (each(q @ k.mT) * decay) @ torch.linalg.solve_triangular(system, v * beta[..., None], upper=False, unitriangular=True)
    q, k = each(q), each(k)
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
    state, out, last = None, [], new.shape[2] - 1
    for i, (a_new, a_old, a_in, a_q, a_k, a_keep) in enumerate(zip(*(x.unbind(2) for x in (new, old, inner, q, k, keep)))):
        upd = a_new if state is None else a_new - a_old @ state
        out.append(a_in @ upd if state is None else a_q @ state + a_in @ upd)
        if i < last:                                    # nothing reads the last one
            state = a_k.mT @ upd if state is None else state * a_keep + a_k.mT @ upd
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


def _onto(h: torch.Tensor, y: torch.Tensor, back: torch.Tensor, sign: int = 1) -> torch.Tensor:
    """h + sign _spread(y, back) in one pass over the streams."""
    return torch.addcmul(h.unflatten(-1, (back.shape[-1], -1)), y[..., None, :], back[..., None], value=sign).flatten(-2)


def _pick(t: torch.Tensor, at: torch.Tensor, none: int = 0) -> torch.Tensor:
    """[B, C, ..]: of each row of t [B, T, ..] the positions `at` [B, C], `none` where it is -1."""
    out = t[torch.arange(len(at), device=t.device)[:, None], at.clamp_min(0)]
    return out.masked_fill_((at < 0).view(*at.shape, *[1] * (t.dim() - 2)), none)


def _scatter(h: torch.Tensor, part: Part, rows: torch.Tensor) -> torch.Tensor:
    """A block's output [B, T, n] from its rows at the real positions."""
    b, t = h.shape[:2]
    return torch.zeros(b * t, rows.shape[-1], device=h.device).index_copy(0, part.real, rows).view(b, t, -1)


@dataclass
class Part:
    """The rows of a micro-batch that one card computes."""
    device: torch.device
    batch: Batch
    rows: slice                 # which of the micro-batch
    real: torch.Tensor          # flat positions that hold a token
    hand: int = 0               # which of the model's devices, and so which thread
    # With frozen positions `batch` has the others only, and a first block reads the frozen ones in front of them, ending where they begin:
    wide: int = 0                       # the most a row has
    at: torch.Tensor | None = None      # [B, wide + T] on the CPU: each column's position in its row, -1: none
    places: torch.Tensor | None = None  # [B, wide]: each one's place in `Frozen`, -1: none


@dataclass
class _Later:
    """`FlashNext._later`; the lists have an entry for each part."""
    parts: list[Part]                                   # the micro-batch without its frozen positions
    new: list = field(default_factory=list)             # flat positions of the whole rows whose values `Frozen` gets, ..
    places: list = field(default_factory=list)          # .. and their places there
    columns: list = field(default_factory=list)         # [B, T]: the whole rows' position of each column, None: the same
    among: list = field(default_factory=list)           # which of the whole part's real positions are not frozen
    inputs: list = field(default_factory=list)          # for each layer, then part, the first block's input at `new`
    streams: list = field(default_factory=list)         # the streams there, where the table is read

    def cut(self, i: int, t: torch.Tensor) -> torch.Tensor:
        """A part's [B, T, ..] over the whole rows without the frozen positions."""
        return t if self.columns[i] is None else _pick(t, self.columns[i])


class Parking:
    """Page-locked RAM for what a micro-batch keeps until its backward pass, given out in turn and taken back at once. PyTorch's own cache
    of such memory rounds every tensor up to a power of two and keeps a stock for each size it has seen."""

    def __init__(self):
        self.chunks: list[torch.Tensor] = []
        self.at = [0, 0]                    # chunk, bytes used of it

    def clear(self) -> None:
        self.at = [0, 0]

    def take(self, shape, dtype) -> torch.Tensor:
        n = math.prod(shape) * dtype.itemsize
        if n > PARK_CHUNK:
            raise ValueError("a tensor larger than a chunk of the parking memory")
        i, used = self.at
        if i < len(self.chunks) and used + n > PARK_CHUNK:
            i, used = i + 1, 0
        if i == len(self.chunks):
            self.chunks.append(torch.empty(PARK_CHUNK, dtype=torch.uint8, pin_memory=True))
        self.at = [i, used + (n + 63) // 64 * 64]
        return self.chunks[i][used:used + n].view(dtype).view(shape)


class Laps:
    """Where the calling thread's time goes: `lap(name)` books the time since the last one."""

    def __init__(self):
        self.spent: dict[str, float] = {}
        self.t = time.perf_counter()

    def lap(self, name: str | None = None) -> None:
        now = time.perf_counter()
        if name is not None:
            self.spent[name] = self.spent.get(name, 0.0) + now - self.t
        self.t = now


def load_linalg(devices) -> None:
    """PyTorch loads its library of CUDA solvers at the first use, and fails when two threads do so at once: here, before there are threads."""
    for d in devices:
        one = torch.eye(1, device=d)
        torch.linalg.solve_triangular(one, one, upper=False)


# ---- the model ----

# Small matrices whose products choose experts or steer the recurrence and the streams: in f32 also where the pack has them in BF16, as the
# checkpoint does. A bf16 product would round the router's logits, and ties would tip the choice.
FULL = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "_inject.weight", "ssm_alpha.weight", "ssm_beta.weight")


class FlashNext:
    """`devices`: each holds all frozen matrices and computes its share of a micro-batch's rows, beside the others; the routed experts are
    called once for all rows. A device named twice takes two shares (tests). The embedding stays in RAM. `dtype`: the frozen matrices and
    their products (bf16 on the cards, f32 as the reference), but f32 for those the pack stores so and for `FULL`; norms, the residual streams, the GDN recurrence and every LoRA are f32.
    Trained is `lora` or `table`, rows of the n-gram table (ple.PleRows)."""

    def __init__(self, pack: Pack, experts, devices: list, dtype=torch.bfloat16, lora: Lora | None = None, table=None, piece: int | None = None):
        """`piece`: the most positions a device computes at once of the dense part; a larger micro-batch goes through in several pieces, with the
        routed experts called once for all. Without it (a LoRA, whose dropout goes by device) a device takes its share whole."""
        self.piece, self.frozen, self._deals = piece, None, []
        self.keep: dict[torch.device, torch.Tensor] = {}                                # keep_only: the experts of an expert mode, on each card
        self.pack, self.cfg, self.experts, self.dtype, self.lora, self.table = pack, pack.cfg, experts, dtype, lora, table
        self.devices = [torch.device(d) for d in devices]
        self.w: dict[torch.device, dict[str, torch.Tensor]] = {d: {} for d in self.devices}
        for name, t in pack.tensors.items():
            if name in ("per_layer_token_embd.weight", "token_embd.weight") or name.endswith("_exps.weight"):
                continue
            first, *more = self.w
            self.w[first][name] = pack.dense(name, torch.float32 if t["type"] in ("F32", "F16") or name.endswith(FULL) else dtype, first)
            for d in more:
                self.w[d][name] = self.w[first][name].to(d)
        self.embed = pack.dense("token_embd.weight", torch.bfloat16)                  # 1.3 GB of RAM
        self.parking, self.laps = Parking(), Laps()
        self._ahead: tuple | None = None                                             # (batch, what `_rows` gives for it, on its way)
        self._reader = ThreadPoolExecutor(1)
        load_linalg(self.devices)
        threads = torch.get_num_threads()                                              # a new thread computes with the default first
        self._mine = threading.local()                                                 # .part: which part a hand's thread computes

        def begin(part: int) -> None:
            torch.set_num_threads(threads)
            self._mine.part = part
        self._hands = [ThreadPoolExecutor(1, initializer=begin, initargs=(i,)) for i in range(len(self.devices))]

    def keep_only(self, table: torch.Tensor | None) -> None:
        """From the next pass on the router picks among these experts only: `table`, layers x experts, true = kept; None: among all."""
        self.keep = {} if table is None else {d: table.to(d) for d in self.devices}

    def close(self) -> None:
        """Every frozen tensor and the experts' memory go; the LoRA is the caller's."""
        for w in self.w.values():
            w.clear()
        self.experts.close()

    def _deal(self, batch: Batch) -> list[tuple[int, slice]]:
        """(device, its rows) for each part. A small batch goes to one card whole: issuing its kernels takes longer than computing them, and two
        threads issue slower than one. With `piece` a device gets several parts, one after the other, of at most so many positions."""
        b, devices = len(batch.lengths), len(self.devices)
        if self.piece is None or batch.ids.numel() <= self.piece:
            n = 1 if len(self.w) > 1 and batch.ids.numel() <= ONE_CARD else devices
            return [(i, slice(i * b // n, (i + 1) * b // n)) for i in range(n) if (i + 1) * b // n > i * b // n]
        cuts = [0]
        for r in range(1, b + 1):
            if r == b or (r + 1 - cuts[-1]) * batch.extent(slice(cuts[-1], r + 1)) > self.piece:
                cuts.append(r)
        load, out = [0] * devices, []
        for of in map(slice, cuts, cuts[1:]):
            i = load.index(min(load))
            load[i] += (of.stop - of.start) * batch.extent(of)
            out.append((i, of))
        return out

    def _parts(self, batch: Batch, whole: bool = False) -> list[Part]:
        """The rows dealt to the devices, each part padded to its own longest row; `whole`: with the frozen positions as any other."""
        out = []
        for i, rows in self._deal(batch):
            dev, lengths, first = self.devices[i], batch.lengths[rows], [0] * len(batch.lengths[rows])
            if batch.places is not None and not whole:
                first = [len(p) for p in batch.places[rows]]
            wide = max(first)
            lengths = [n - f for n, f in zip(lengths, first)]
            t = max(lengths)
            at = places = None
            pick = lambda x, none=0: None if x is None else x[rows, :t]                                         # noqa: E731
            if wide:
                at = torch.arange(wide + t) - wide + torch.tensor(first)[:, None]
                at[at >= torch.tensor(batch.lengths[rows])[:, None]] = -1
                at.clamp_min_(-1)
                places = _pick(torch.nn.utils.rnn.pad_sequence(batch.places[rows], batch_first=True, padding_value=-1), at[:, :wide], -1)
                pick = lambda x, none=0: None if x is None else _pick(x[rows], at[:, wide:], none)              # noqa: E731
            real = torch.cat([torch.arange(m) + k * t for k, m in enumerate(lengths)]).to(dev)
            out.append(Part(dev, Batch(pick(batch.ids), pick(batch.labels, -1), lengths, None if batch.weight is None else batch.weight[rows],
                                       pick(batch.held)), rows, real, i, wide, at, places))
        self._deals = [p.hand for p in out]
        return out

    def _each(self, f, *lists) -> list:
        """f over the parts, a thread for each device: issuing a card's many small calls takes about as long as the card needs for them. A part keeps
        its thread, so that autograd's order of additions, which goes by thread, is the same from step to step."""
        grad = torch.is_grad_enabled()

        def run(*args):
            with torch.set_grad_enabled(grad):
                return f(*args)
        work = [self._hands[i].submit(run, *args) for i, *args in zip(self._deals, *lists)]
        wait(work)                                                                     # also when one failed: nothing runs on behind an error
        return [w.result() for w in work]

    # ---- layers ----
    def _mm(self, name: str, x: torch.Tensor, target: str | None = None, layer: int = -1, piece: int = 0) -> torch.Tensor:
        """A frozen projection in its matrix's dtype, with its LoRA when `target` has one; f32 out."""
        w = self.w[x.device][name]
        y = F.linear(x.to(w.dtype), w).float()
        if self.lora is not None and target is not None:
            delta = self.lora.delta(layer, target, x, self._mine.part, piece)
            if delta is not None:
                y = y + delta
        return y

    def _hc(self, prefix: str, h: torch.Tensor):
        """The hyper-connection's read of the four streams h [.., 4 n_embd]: the block's input and, but at the output, the weights its
        result goes back with."""
        c, own = self.cfg, self.w[h.device]
        return Read.apply(h.contiguous(), own[prefix + "_norm.weight"], own[prefix + "_down.weight"], own[prefix + "_up.weight"],
                          own.get(prefix + "_inject.weight"), c.hc, c.eps)

    def _gdn(self, layer: int, x: torch.Tensor, part: Part) -> torch.Tensor:
        c, p, own = self.cfg, f"blk.{layer}.", self.w[x.device]
        qk = c.k_heads * c.gdn_head
        mixed = causal_conv(self._mm(p + "attn_qkv.weight", x, "in_proj_qkv", layer), own[p + "ssm_conv1d.weight"])
        q, k, v = (t.unflatten(-1, (-1, c.gdn_head)).transpose(1, 2) for t in mixed.split((qk, qk, c.v_heads * c.gdn_head), -1))
        z = self._mm(p + "attn_gate.weight", x[:, part.wide:], "in_proj_z", layer)
        a = self._mm(p + "ssm_alpha.weight", x, "in_proj_a", layer)
        beta = torch.sigmoid(self._mm(p + "ssm_beta.weight", x, "in_proj_b", layer)).transpose(1, 2)
        g = (F.softplus(a + own[p + "ssm_dt.bias"]) * own[p + "ssm_a"]).transpose(1, 2)     # ssm_a = -exp(A_log)
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
        o = gated_delta(q * c.gdn_head ** -0.5, k, v, g, beta)[:, :, part.wide:].transpose(1, 2)     # zeros in front of a row leave its state zero
        o = rms_norm(o, own[p + "ssm_norm.weight"], c.eps).flatten(-2) * torch.sigmoid(z)
        return self._mm(p + "ssm_out.weight", o, "out_proj", layer)

    @torch.no_grad()
    def _selected(self, layer: int, x: torch.Tensor, cos, sin) -> torch.Tensor:
        """[B, 1, T, T] bool: the tokens each position attends to, the best `idx_budget` tokens' worth of whole blocks before it and
        its own unfinished block."""
        c, p, own = self.cfg, f"blk.{layer}.indexer.", self.w[x.device]
        B, T, _ = x.shape
        n = T // c.idx_block
        q = self._mm(p + "q_proj.weight", x).unflatten(-1, (c.idx_heads, c.idx_dim))
        q = rotate(rms_norm(q, own[p + "q_norm.weight"], c.eps), cos[:, None], sin[:, None])
        k = self._mm(p + "k_proj.weight", x)[:, :n * c.idx_block].unflatten(1, (n, c.idx_block)).mean(2)
        k = rotate(rms_norm(k, own[p + "k_norm.weight"], c.eps), cos[::c.idx_block][:n], sin[::c.idx_block][:n])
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

    def _attn(self, layer: int, x: torch.Tensor, part: Part) -> torch.Tensor:
        c, p, own, wide = self.cfg, f"blk.{layer}.", self.w[x.device], part.wide
        T = x.shape[1]
        freq = c.rope_theta ** (-torch.arange(0, c.n_rot, 2, device=x.device, dtype=torch.float32) / c.n_rot)
        at = torch.arange(T, device=x.device) if part.at is None else part.at.to(x.device)
        angle = at[..., None].float() * freq
        cos, sin = angle.cos(), angle.sin()
        q, gate = self._mm(p + "attn_q.weight", x[:, wide:], "q_proj", layer).unflatten(-1, (c.n_head, 2, c.head_dim)).unbind(-2)
        k = self._mm(p + "attn_k.weight", x, "k_proj", layer).unflatten(-1, (c.n_head_kv, c.head_dim))
        v = self._mm(p + "attn_v.weight", x, "v_proj", layer).unflatten(-1, (c.n_head_kv, c.head_dim))
        q = rotate(rms_norm(q, own[p + "attn_q_norm.weight"], c.eps), *(t[..., wide:, None, :] for t in (cos, sin)))
        k = rotate(rms_norm(k, own[p + "attn_k_norm.weight"], c.eps), *(t[..., None, :] for t in (cos, sin)))
        q, k, v = (t.transpose(1, 2).to(self.dtype) for t in (q, k, v))
        k, v = (t.repeat_interleave(c.n_head // c.n_head_kv, 1) for t in (k, v))
        if part.at is not None:                                                    # every block of these rows is selected; not what stands in front of a row
            col = torch.arange(T, device=x.device)
            mask = ((col <= col[wide:, None]) & ((at >= 0)[:, None] | (col == col[wide:, None])))[:, None]
        else:
            mask = self._selected(layer, x, cos, sin) if T >= c.idx_budget + c.idx_block else None
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        o = o.transpose(1, 2).flatten(-2).float() * torch.sigmoid(gate.flatten(-2))
        return self._mm(p + "attn_output.weight", o, "o_proj", layer)

    def _light(self, layer: int, h: torch.Tensor, part: Part, kept: dict):
        """The experts' block of a part up to the routed experts: their input rows (of the real positions) and weights, the shared expert's
        output and the weights of the way back."""
        c, p = self.cfg, f"blk.{layer}."
        x, back = self._hc(p + "hc_ffn", h)
        flat = x.flatten(0, 1)[part.real]
        w = self.w[h.device][p + "ffn_gate_inp_shexp.weight"].view(1, -1)        # one row, which some packs store as a vector
        gate = F.linear(flat.to(w.dtype), w).float()
        mid = F.silu(self._mm(p + "ffn_gate_shexp.weight", flat, "gate_proj", layer)) * self._mm(p + "ffn_up_shexp.weight", flat, "up_proj", layer)
        shared = self._mm(p + "ffn_down_shexp.weight", mid, "down_proj", layer) * torch.sigmoid(gate)
        logits = self._mm(p + "ffn_gate_inp.weight", flat)
        if self.keep:                               # an expert mode: what is not on its list is never picked, as in the engine
            logits = logits.masked_fill(~self.keep[h.device][layer], float("-inf"))
        probs = torch.softmax(logits, -1)
        if "ids" not in kept:
            kept["ids"] = probs.topk(c.top_k, -1).indices
        weights = probs.gather(1, kept["ids"])
        return flat, weights / weights.sum(-1, keepdim=True), shared, back

    def _ple(self, layer: int, h: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        c, p, own = self.cfg, f"blk.{layer}.ple_", self.w[h.device]
        streams = (c.hc, c.n_embd)
        key = rms_norm(self._mm(p + "key.weight", rows), own[p + "norm_key.weight"], c.eps, c.n_embd).unflatten(-1, streams)
        query = rms_norm(h, own[p + "norm_query.weight"], c.eps, c.n_embd).unflatten(-1, streams)
        s = (key * query).sum(-1, keepdim=True) / math.sqrt(c.n_embd)
        s = s.abs().clamp_min(1e-6).sqrt() * s.sign()
        gated = (torch.sigmoid(s) * self._mm(p + "value.weight", rows)[..., None, :]).flatten(-2)
        normed = rms_norm(gated, own[p + "norm_conv.weight"], c.eps, c.n_embd)
        return gated + causal_conv(normed, own[p + "conv1d.weight"], c.ple_dilation)

    def _cut(self, l: int, part: Part, rows: torch.Tensor | None) -> torch.Tensor | None:
        """A part's n-gram rows on its card, for the layer that reads them."""
        if l != self.cfg.ple_layer:
            return None
        return (rows[part.rows, :part.batch.ids.shape[1]] if part.at is None else _pick(rows[part.rows], part.at)).to(part.device)

    def _mix(self, l: int, h: torch.Tensor, rows: torch.Tensor | None, kept: dict, part: Part, front: tuple = ()) -> torch.Tensor:
        """A layer's first block, attention or GDN, over a part's four residual streams h [B, T, 4 n_embd]; `rows`: `_cut`; `front`: `_front`."""
        if rows is not None:
            h = h + self._ple(l, torch.cat((front[1], h), 1) if front else h, rows)[:, part.wide:]
        x, back = self._hc(f"blk.{l}.hc_attn", h)
        if "new" in kept:
            kept["x"] = x.flatten(0, 1)[kept.pop("new")]
        if front:
            x = torch.cat((front[0], x), 1)
        y = self._attn(l, x, part) if self.cfg.is_attn(l) else self._gdn(l, x, part)
        kept.setdefault("attn", (y.detach(), back.detach()))
        return _onto(h, y, back)

    def _front(self, l: int, part: Part, parked: dict) -> tuple:
        """What a layer's first block reads of a part's frozen positions, [B, wide, n], nothing where a row has none: its input, and the streams at the
        layer that reads the table. `parked`: keeps their copy in page-locked RAM from the forward to the backward pass."""
        if part.places is None:
            return ()
        if "front" not in parked:
            some, back = part.places.unique(return_inverse=True)
            none = int(some[0] < 0)
            back = (back - none).masked_fill_(part.places < 0, len(some) - none)           # the row of zeros behind them
            kinds = [self.frozen.x[l]] + [self.frozen.h] * (l == self.cfg.ple_layer)
            got = []
            for t in kinds:
                room = (len(some) - none + 1, t.shape[1])
                out = torch.empty(room) if part.device.type == "cpu" else self.parking.take(room, t.dtype)
                torch.index_select(t, 0, some[none:], out=out[:-1])
                out[-1] = 0
                got.append(out)
            parked["front"] = got, back
        got, back = parked["front"]
        back = back.to(part.device, non_blocking=True)
        return tuple(t.to(part.device, non_blocking=True)[back] for t in got)

    def _settle(self) -> None:
        """Waits for the cards: what the experts' call would do, booked as the dense part's."""
        self.laps.lap("dense")
        for d in self.w:
            if d.type == "cuda":
                torch.cuda.current_stream(d).synchronize()
        self.laps.lap("dense_wait")

    def _ffn(self, l: int, hs: list, parts: list[Part], kept: list[dict], then: int) -> list:
        """A layer's second block, the experts, of the forward pass. `then`: the layer whose experts come next."""
        def join(h, part, own, light, routed):
            y = _scatter(h, part, light[2] + routed.float())
            own["ffn"] = (y, light[3])
            return _onto(h, y, light[3])

        light = self._each(lambda *a: self._light(l, *a), hs, parts, kept)
        flat, weights, _, _ = zip(*light)
        self._settle()
        routed = self.experts.forward(l, [own["ids"] for own in kept], weights, flat, then)
        self.laps.lap("experts")
        return self._each(join, hs, parts, kept, light, routed)

    def _ffn_back(self, l: int, hs: list, parts: list[Part], kept: list[dict], grads: list, then: int) -> list:
        """The gradients of the second block's inputs `hs` from those of its outputs. By hand around the experts, so that autograd never
        crosses from one card to the other."""
        def after(h, part, own, light, grad):
            shared, back = (t.detach().requires_grad_() for t in light[2:])
            routed = own["ffn"][0].flatten(0, 1)[part.real].sub_(shared.detach()).requires_grad_()      # known from the first pass
            _spread(_scatter(h, part, shared + routed), back).backward(grad)
            return shared.grad, back.grad, routed.grad

        def before(h, light, g_after, g_routed, grad):
            torch.autograd.backward(light, (*g_routed, *g_after[:2]))
            return h.grad + grad

        light = self._each(lambda *a: self._light(l, *a), hs, parts, kept)
        flat, weights, _, _ = zip(*light)
        g_after = self._each(after, hs, parts, kept, light, grads)
        self._settle()
        g_x, g_w = self.experts.backward(l, [own["ids"] for own in kept], [w.detach() for w in weights], [x.detach() for x in flat],
                                         [g[2] for g in g_after], then)
        self.laps.lap("experts")
        return self._each(before, hs, light, g_after, list(zip(g_x, g_w)), grads)

    # ---- whole passes ----
    def _rows(self, batch: Batch) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(the stock n-gram rows of each position, which of them are trained)."""
        if self.cfg.ple_layer < 0:
            return None, None
        ids = ngram_rows(batch.ids.numpy(), self.cfg)
        return self.pack.ple_rows(ids).flatten(-2), None if self.table is None else self.table.find(ids)

    def prefetch(self, batch: Batch) -> None:
        """Reads the n-gram rows of the batch after the running one: about 0.25 ms a token of small disk reads."""
        self._ahead = (batch, self._reader.submit(self._rows, batch))

    def _start(self, batch: Batch, stock: bool, whole: bool = False):
        """(the parts, each one's streams, the n-gram rows of the whole micro-batch, which of them are trained)."""
        if self._ahead is None or self._ahead[0] is not batch:
            self.prefetch(batch)
        rows, trained = self._ahead[1].result()
        if trained is not None and not stock:
            rows = self.table.fill(rows, trained)
        parts = self._parts(batch, whole)
        return parts, [self.embed[p.batch.ids].to(p.device).float().repeat(1, 1, self.cfg.hc) for p in parts], rows, trained

    def _park(self, t: torch.Tensor) -> torch.Tensor:
        """A tensor's copy in RAM for the backward pass (page-locked, the copy runs beside the next layer)."""
        if t.device.type == "cpu":
            return t
        return self.parking.take(t.shape, t.dtype).copy_(t, non_blocking=True)

    @torch.no_grad()
    def forward(self, batch: Batch, keep: list | None = None, check=None, ahead: Batch | None = None, stock: bool = False) -> list:
        """Each part's streams after the last layer (`stock`: with the table as the pack has it); `keep` gets, for the backward pass, the parts and the n-gram rows, then for each layer a
        (input or None, what the layer kept) a part."""
        self.laps.lap()
        first = batch.places is not None and not bool(self.frozen.known[torch.cat(batch.places)].all())      # frozen positions seen for the first time
        parts, hs, rows, trained = self._start(batch, stock, first)
        if self.lora is not None:
            self.lora.share(self.devices)
        self.parking.clear()
        if ahead is not None:
            self.prefetch(ahead)
        then = self._later(batch, parts) if first else None
        if keep is not None:
            keep.append((parts if then is None else then.parts, rows, trained))
        self.laps.lap("start")
        last = self.cfg.n_layers - 1
        for l in range(self.cfg.n_layers):
            if check is not None:
                check()
            kept: list[dict] = [{} if then is None else {"new": n} for n in (parts if then is None else then.new)]
            store = l in (0, self.cfg.ple_layer)                                      # what PLE adds cannot be undone
            stored: list = [None] * len(parts)
            if keep is not None and store:
                stored = [self._park(h if then is None else then.cut(i, h)) for i, h in enumerate(hs)]
            if then is not None and l == self.cfg.ple_layer:
                then.streams = [self._park(h.flatten(0, 1)[n]) for h, n in zip(hs, then.new)]
            parked: list[dict] = [{} for _ in parts]
            front = [self._front(l, part, own) for part, own in zip(parts, parked)]
            hs = self._each(lambda h, part, own, at: self._mix(l, h, self._cut(l, part, rows), own, part, at), hs, parts, kept, front)
            del front
            if then is not None:
                then.inputs.append([self._park(own.pop("x")) for own in kept])
            hs = self._ffn(l, hs, parts, kept, l + 1 if l < last else last if keep is not None else 0)
            if keep is not None:
                self.laps.lap("dense")
                if then is not None:
                    kept = [{"ids": own["ids"][some], **{k: tuple(then.cut(i, t) for t in own[k]) for k in ("attn", "ffn")}}
                            for i, (own, some) in enumerate(zip(kept, then.among))]
                keep.append([(a, {**been, **{k: self._park(v) if k == "ids" else tuple(self._park(t) for t in v) for k, v in own.items()}})
                             for a, been, own in zip(stored, parked, kept)])
                self.laps.lap("copies")
        if then is not None:
            hs = [then.cut(i, h) for i, h in enumerate(hs)]
            self._settle()
            self.frozen.put(torch.cat(then.places), [torch.cat(x) for x in then.inputs], torch.cat(then.streams) if then.streams else None)
        self.laps.lap("dense")
        return hs

    def _later(self, batch: Batch, parts: list[Part]) -> "_Later":
        """For a micro-batch whose frozen positions are computed now, with the others: how the others lie once they are known."""
        out, seen = _Later(self._parts(batch)), set()
        for whole, part, rows in zip(parts, out.parts, (batch.places[p.rows] for p in parts)):
            b, t = whole.batch.ids.shape
            places = torch.nn.utils.rnn.pad_sequence([*rows, torch.empty(t, dtype=torch.long)], batch_first=True, padding_value=-1)[:b]
            at, new = self.frozen.new(places)
            some = torch.tensor([p not in seen for p in new.tolist()], dtype=torch.bool)      # not in an earlier part either
            seen.update(new.tolist())
            out.new.append(at[some].to(part.device))
            out.places.append(new[some])
            out.columns.append(None if part.at is None else part.at[:, part.wide:].to(part.device))
            out.among.append(torch.cat([torch.arange(n) >= len(r) for n, r in zip(whole.batch.lengths, rows)]).to(part.device))
        return out

    def base(self, batch: Batch, check=None) -> list:
        """For each part what the head reads at the positions without a label, computed with the stock table and without the LoRA: `losses` holds the
        model to it."""
        lora, self.lora = self.lora, None
        try:
            hs = self.forward(batch, check=check, stock=True)
        finally:
            self.lora = lora
        with torch.no_grad():
            return self._each(lambda h, part: self._hc("output_hc", h[unlabelled(part.batch).to(h.device)])[0],
                              hs, self._parts(batch))

    @torch.no_grad()
    def answers(self, batch: Batch, check=None, ahead: Batch | None = None) -> list:
        """For each part what the head reads at the positions with a label."""
        hs = self.forward(batch, check=check, ahead=ahead)
        return self._each(lambda h, part: self._hc("output_hc", h[(part.batch.labels >= 0).to(h.device)])[0], hs, self._parts(batch))

    @torch.no_grad()
    def apart(self, full: list, other: list) -> tuple[torch.Tensor, torch.Tensor]:
        """For each position of two `answers` to one batch: KL(full || other) of the next token, and whether both find the same one likeliest."""
        def part(a, b):
            got = [(torch.empty(0), torch.empty(0, dtype=torch.bool))]
            for i in range(0, len(a), LOSS_CHUNK):
                p, q = (F.log_softmax(self._mm("output.weight", x[i:i + LOSS_CHUNK]), -1) for x in (a, b))
                got.append((F.kl_div(q, p, reduction="none", log_target=True).sum(-1).cpu(), (p.argmax(-1) == q.argmax(-1)).cpu()))
            return tuple(torch.cat(t) for t in zip(*got))
        return tuple(torch.cat(t) for t in zip(*self._each(part, full, other)))

    def losses(self, hs: list, batch: Batch, scale: float | None = None, top: bool = False, base: list | None = None, keep: float = 0.0):
        """(each row's sum of its token losses, for each part the gradient of all rows' losses with respect to hs times `scale` or None, per-token rows
        (nll, best id) with `top`, each row's sum over its held positions (`unlabelled`) of the KL to base's prediction (its direction: `Batch.held`), 0 without `base`). The
        gradient has those sums times `keep` in it, and every row counts with its `weight`."""
        parts = self._parts(batch)
        got = self._each(lambda h, part, own: self._part_losses(h, part.batch, scale, top, own, keep), hs, parts, base or [None] * len(parts))
        return torch.cat([g[0] for g in got]), [g[1] for g in got], tuple(torch.cat(t) for t in zip(*(g[2] for g in got))) if top else None, torch.cat([g[3] for g in got])

    def _part_losses(self, h: torch.Tensor, batch: Batch, scale: float | None, top: bool, base: torch.Tensor | None = None, keep: float = 0.0):
        labels = batch.labels.to(h.device)
        at = (labels >= 0 if base is None else (labels >= 0) | unlabelled(batch).to(h.device)).nonzero(as_tuple=True)
        want = labels[at]
        nth = (want < 0).cumsum(0) - 1                                                 # of `base`
        leaf = h[at].detach().requires_grad_(scale is not None)
        nll, best = [torch.empty(0)], [torch.empty(0, dtype=torch.long)]
        total, moved = (torch.zeros(len(h), dtype=torch.float64, device=h.device) for _ in range(2))
        weight = None if batch.weight is None else batch.weight.to(h.device)[at[0]]
        with torch.set_grad_enabled(scale is not None):
            x, _ = self._hc("output_hc", leaf)
        down = x.detach().requires_grad_(scale is not None)
        for i in range(0, len(want), LOSS_CHUNK):
            with torch.set_grad_enabled(scale is not None):
                logits = self._mm("output.weight", down[i:i + LOSS_CHUNK], "lm_head", piece=i // LOSS_CHUNK)
                each = F.cross_entropy(logits, want[i:i + LOSS_CHUNK], ignore_index=-1, reduction="none")
                loss = (each if weight is None else each * weight[i:i + LOSS_CHUNK]).sum() * (scale or 0.0)
                free = (want[i:i + LOSS_CHUNK] < 0).nonzero()[:, 0]
                if len(free):
                    with torch.no_grad():
                        ref = F.log_softmax(self._mm("output.weight", base[nth[i + free]]), -1)
                    new = F.log_softmax(logits[free], -1)
                    kl = F.kl_div(*((new, ref) if batch.held is None else (ref, new)), reduction="none", log_target=True).sum(-1)
                    loss = loss + (kl if weight is None else kl * weight[i + free]).sum() * keep
                    moved.index_add_(0, at[0][i + free], kl.detach().double())
                if scale is not None:
                    loss.backward()
            total.index_add_(0, at[0][i:i + LOSS_CHUNK], each.detach().double())
            if top:
                nll.append(each.detach().cpu())
                best.append(logits.detach().argmax(-1).cpu())
        grad = None
        if scale is not None:
            grad = torch.zeros_like(h)
            if len(want):
                x.backward(down.grad)
                grad.index_put_(at, leaf.grad)
        return total.cpu(), grad, (torch.cat(nll), torch.cat(best)), moved.cpu()

    def step(self, batch: Batch, scale: float, check=None, ahead: Batch | None = None, held: float = 0.0,
             base: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward and backward of a micro-batch: adds the gradient of scale * (sum of token losses) + held * (sum of `losses`' KL to the stock
        model) to what is trained; returns the two for each row, the second only with `held`. `base`: what `base` gives for this batch, all parts in
        one, when it is known; else it is computed first.
        `check()` runs before every layer and may raise (Interrupted): the LoRA then gets nothing. `ahead`: the batch of
        the next call, whose n-gram rows are read meanwhile."""
        keep: list = []
        if base is not None:
            parts = self._parts(batch)
            base = [b.to(p.device) for b, p in zip(base.split([int(unlabelled(p.batch).sum()) for p in parts]), parts)]
        elif held:
            base = self.base(batch, check)
        hs = self.forward(batch, keep, check, ahead)
        total, grads, _, moved = self.losses(hs, batch, scale, base=base, keep=held)
        del base
        self.laps.lap("loss")
        parts, rows, trained = keep[0]
        for l in range(self.cfg.n_layers - 1, -1 if self.table is None else self.cfg.ple_layer - 1, -1):
            if check is not None:
                check()
            stored, kept = zip(*keep.pop())
            parked = [{"front": own.pop("front")} if "front" in own else {} for own in kept]
            kept = [{k: v.to(p.device, non_blocking=True) if k == "ids" else tuple(t.to(p.device, non_blocking=True) for t in v)
                     for k, v in own.items()} for p, own in zip(parts, kept)]
            self.laps.lap("copies")
            hs = [_onto(h, *own["ffn"], -1).requires_grad_() for h, own in zip(hs, kept)]
            grads = self._ffn_back(l, hs, parts, kept, grads, max(l - 1, 0))
            if stored[0] is not None:
                hs = [h.to(p.device) for h, p in zip(stored, parts)]
            else:
                hs = [_onto(h.detach(), *own["attn"], -1) for h, own in zip(hs, kept)]

            def mix_back(h, part, own, grad, front):
                h.requires_grad_()                                                    # at layer 0 for a LoRA with nothing in this block
                table = self._cut(l, part, rows)
                if table is not None and self.table is not None:
                    table.requires_grad_()
                self._mix(l, h, table, own, part, front).backward(grad)
                return h.grad, None if table is None else table.grad
            grads, tables = zip(*self._each(mix_back, hs, parts, kept, grads, [self._front(l, part, own) for part, own in zip(parts, parked)]))
            if self.table is not None and l == self.cfg.ple_layer:
                for part, g in zip(parts, tables):
                    self.table.take(trained[part.rows, :g.shape[1]] if part.at is None else _pick(trained[part.rows], part.at, -1), g)
            hs = [h.detach() for h in hs]
            self.laps.lap("dense")
        self._settle()
        if self.lora is not None:
            self.lora.gather()
        self.laps.lap("start")
        return total, moved

    def rehearse(self, rows: int, tokens: int, pieces: int = 1) -> None:
        """The blocks that need the most memory, forward and backward, as a step with `pieces` times `rows` rows of `tokens` on every card runs them: a GDN
        layer, the PLE layer, an attention layer, the experts' block without its experts, and the loss. What PyTorch took for it, it
        keeps; the LoRA gets nothing. A model that trains nothing runs them forward only, and `apart` for the loss."""
        c, learns = self.cfg, self.lora is not None or self.table is not None
        ids = torch.zeros(rows * pieces * len(self.devices), tokens, dtype=torch.long)
        parts = self._parts(Batch(ids, ids, [tokens] * len(ids)))
        table, _ = self._rows(Batch(ids[:1], ids[:1], [tokens]))
        if table is not None:
            table = table.expand(len(ids), *table.shape[1:])
        if self.lora is not None:
            self.lora.share(self.devices)

        def streams(part):
            # the streams, their gradient, the two outputs of the layer; a small batch: one card has every row
            return [torch.randn((len(part.batch.lengths), tokens, n * c.n_embd), device=part.device) for n in (c.hc, c.hc, 2)]

        def first(l, part, h, grad):
            with torch.set_grad_enabled(learns):
                y = self._mix(l, h.requires_grad_(learns), self._cut(l, part, table), {}, part)
            if learns:
                y.backward(grad)

        def after(light):
            torch.autograd.backward(light, [torch.ones_like(t) for t in light])
        hs, grads, held = zip(*self._each(streams, parts))
        for l in {0, c.attn_every - 1, max(c.ple_layer, 0)}:
            self._each(lambda *a: first(l, *a), parts, hs, grads)
            light = self._each(lambda h, part: self._light(l, h, part, {}), hs, parts)     # of every piece until the experts have run
            if learns:
                self._each(after, light)
            del light
            hs = [h.detach() for h in hs]
        if learns:
            self._each(lambda h, part: self._part_losses(h, part.batch, 1.0, False), hs, parts)
        else:
            rows = [torch.zeros(LOSS_CHUNK, c.n_embd, device=part.device) for part in parts]
            self.apart(rows, rows)
        del held
        if self.lora is not None:
            self.lora.share(self.devices)                                                  # new copies: these gradients are nobody's
