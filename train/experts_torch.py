"""The frozen routed experts in plain PyTorch: the reference the native module (scope trn-exp) is tested against, and a fallback.

An experts object has two calls, both without autograd. The tokens come in parts, a list entry for each device; every result is on its part's:

    forward(layer, ids [T, k], weights [T, k], x [T, n_embd], then) -> y [T, n_embd]
    backward(layer, ids, weights, x, g_y, then) -> (g_x [T, n_embd], g_weights [T, k])
    norms(layer, ids, weights, x, then) -> (y as `forward`, the length of each pick's own output before its weight [T, k])

`then`: the layer of the call after this one, for an object that reads ahead (-1: not known).

y[t] = sum_i weights[t, i] * down(silu(gate x[t]) * (up x[t])) of expert ids[t, i]. `backward` recomputes the hidden rows instead of
keeping them from `forward`. `close()` gives every card's memory back.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from train.dequant import NVFP4, dequantize, row_bytes
from train.pack import EXPERT_TAIL, Pack


def together(call, *lists) -> list[tuple]:
    """`call` on the parts' tensors put together on the first one's device, each of its results dealt out again."""
    home, sizes = lists[0][0].device, [len(t) for t in lists[0]]
    out = call(*(torch.cat([t.to(home) for t in ts]) for ts in lists))
    return [[t.to(p.device) for t, p in zip(ts.split(sizes), lists[0])] for ts in out]


def by_pick(forward, rows: int, ids: torch.Tensor, weights: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`norms` by way of `forward(ids, weights, x)`: each pick goes in as a row of its own with weight 1, so what comes back is the expert's own
    output. At most `rows` a call, in the experts' order: what one call streams to a card, the next ones do not need again."""
    k, flat = ids.shape[1], ids.reshape(-1)
    y, size, w = torch.zeros(x.shape, device=x.device), torch.empty(len(flat), device=x.device), weights.float().reshape(-1, 1)
    for at in torch.argsort(flat, stable=True).split(rows):
        out = forward(flat[at][:, None], torch.ones(len(at), 1, device=x.device), x[at // k].float())
        size[at] = torch.linalg.vector_norm(out, dim=-1)
        y.index_add_(0, at // k, out.mul_(w[at]))
    return y.to(x.dtype), size.view(ids.shape)


class TorchExperts:
    def __init__(self, pack: Pack, dtype=torch.float32, budget: dict | None = None, order: np.ndarray | None = None,
                 devices: list | None = None, group: int = 32, max_rows: int = 16384):
        """`budget`: bytes of stored experts to keep on each device ({device: bytes}); `devices`: each layer's device, needed with a
        budget; `order`: [layers * experts, 2] (layer, expert) pairs, the most used first (default: experts in turn). `group` experts are
        dequantized at a time, fewer when their padded rows would pass `max_rows`."""
        self.pack, self.cfg, self.dtype, self.group, self.max_rows = pack, pack.cfg, dtype, group, max_rows
        self.held: dict[int, tuple[torch.Tensor, np.ndarray]] = {}       # layer -> (blobs on its card, expert -> slot or -1)
        if budget:
            self._hold(budget, devices, order)

    def _hold(self, budget, devices, order) -> None:
        c = self.cfg
        if order is None:
            order = np.stack(np.meshgrid(np.arange(c.n_layers), np.arange(c.n_expert)), -1).reshape(-1, 2)
        left = {torch.device(d): int(b) for d, b in budget.items()}
        chosen: dict[int, list[int]] = {}
        for layer, e in order:
            dev, size = torch.device(devices[layer]), self.pack.expert_layout[int(layer)][3]
            if left.get(dev, 0) >= size:
                left[dev] -= size
                chosen.setdefault(int(layer), []).append(int(e))
        for layer, es in chosen.items():
            es.sort()
            slot = np.full(c.n_expert, -1, np.int64)
            slot[es] = np.arange(len(es))
            blobs = torch.from_numpy(self.pack.expert_blobs(layer)[es])
            self.held[layer] = (blobs.to(devices[layer]), slot)

    def close(self) -> None:
        self.held.clear()

    def _weights(self, layer: int, es: list[int], device):
        """The dequantized (gate, up, down) of some experts: [m, ff, n_embd] twice and [m, n_embd, ff]."""
        c = self.cfg
        gu, down, _, size = self.pack.expert_layout[layer]
        held, slot = self.held.get(layer, (None, None))
        raw = torch.empty((len(es), size), dtype=torch.uint8, device=device)
        here = [i for i, e in enumerate(es) if slot is not None and slot[e] >= 0]
        if here:
            raw[torch.tensor(here, device=device)] = held[torch.from_numpy(slot[[es[i] for i in here]]).to(device)]
        away = [i for i in range(len(es)) if i not in set(here)]
        if away:
            blobs = torch.from_numpy(self.pack.expert_blobs(layer)[[es[i] for i in away]])
            raw[torch.tensor(away, device=device)] = blobs.to(device)
        n = c.n_ff * row_bytes(gu, c.n_embd)
        end = size - (EXPERT_TAIL if gu == NVFP4 else 0)
        gate = dequantize(raw[:, :2 * n].contiguous().view(-1), gu, (len(es), 2, c.n_ff, c.n_embd))
        dn = dequantize(raw[:, 2 * n:end].contiguous().view(-1), down, (len(es), c.n_embd, c.n_ff))
        if end < size:
            f = raw[:, end:].contiguous().view(torch.float32)
            gate, dn = gate.mul_(f[:, :2, None, None]), dn.mul_(f[:, 2, None, None])
        return gate[:, 0].to(self.dtype), gate[:, 1].to(self.dtype), dn.to(self.dtype)

    def _groups(self, ids: torch.Tensor):
        """Runs of experts with about as many rows each: (experts, positions [m, most rows] in the flat ids, mask of real ones)."""
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        start = torch.cumsum(counts, 0) - counts
        by = torch.argsort(counts, descending=True, stable=True)
        experts, counts, start = experts[by], counts[by], start[by]
        ce, cc = experts.tolist(), counts.tolist()
        i = 0
        while i < len(ce):
            m = max(1, min(self.group, self.max_rows // cc[i], len(ce) - i))
            at = torch.arange(cc[i], device=ids.device)
            mask = at < counts[i:i + m, None]
            pos = order[(start[i:i + m, None] + at).clamp_max(flat.numel() - 1)]
            yield ce[i:i + m], pos, mask
            i += m

    @torch.no_grad()
    def forward(self, layer: int, ids: list, weights: list, x: list, then: int = -1) -> list:
        return together(lambda *a: (self._forward(layer, *a),), ids, weights, x)[0]

    @torch.no_grad()
    def backward(self, layer: int, ids: list, weights: list, x: list, g_y: list, then: int = -1) -> list:
        return together(lambda *a: self._backward(layer, *a), ids, weights, x, g_y)

    @torch.no_grad()
    def norms(self, layer: int, ids: list, weights: list, x: list, then: int = -1) -> list:
        return together(lambda *a: by_pick(lambda *one: self._forward(layer, *one), self.max_rows, *a), ids, weights, x)

    def _forward(self, layer: int, ids: torch.Tensor, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x, dtype=torch.float32)
        k, w, xs = ids.shape[1], weights.reshape(-1), x.to(self.dtype)
        for es, pos, mask in self._groups(ids):
            gate, up, down = self._weights(layer, es, x.device)
            tok = pos // k
            xe = xs[tok]
            h = F.silu(xe @ gate.mT) * (xe @ up.mT)
            out = (h @ down.mT).float() * (w[pos] * mask)[..., None]
            y.index_add_(0, tok[mask], out[mask])
        return y.to(x.dtype)

    def _backward(self, layer: int, ids: torch.Tensor, weights: torch.Tensor, x: torch.Tensor, g_y: torch.Tensor):
        g_x = torch.zeros_like(x, dtype=torch.float32)
        g_w = torch.zeros(weights.numel(), dtype=torch.float32, device=x.device)
        k, w, xs, gs = ids.shape[1], weights.reshape(-1), x.to(self.dtype), g_y.to(self.dtype)
        for es, pos, mask in self._groups(ids):
            gate, up, down = self._weights(layer, es, x.device)
            tok = pos // k
            xe = xs[tok]
            a, u = xe @ gate.mT, xe @ up.mT
            s = torch.sigmoid(a)
            act = a * s                                              # silu, and below its derivative s (1 + a (1 - s))
            t = gs[tok] @ down                                       # d loss / d hidden, before the routing weight
            g_w[pos[mask]] = (act * u * t).sum(-1, dtype=torch.float32)[mask]
            t = t * (w[pos] * mask)[..., None].to(t.dtype)
            g = (t * u * s * (1 + a * (1 - s))) @ gate + (t * act) @ up
            g_x.index_add_(0, tok[mask], g.float()[mask])
        return g_x.to(x.dtype), g_w.view(weights.shape).to(weights.dtype)
