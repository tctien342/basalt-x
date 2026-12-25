"""The frozen routed experts through libbasalt_train.so (src/train): on two cards and the CPU, forward and backward.

The interface of `experts_torch.TorchExperts`: `forward`, `backward` and `norms` over the parts of a micro-batch.

`attach` loads experts into the cards, `release` gives back every byte of device and pinned memory (the calls then run on the CPU), and
`close` ends the object. The tensors must be on the CPU or on an attached card; the calls wait for that card's queued work.
"""
from __future__ import annotations

import ctypes as C
import os
import time
from pathlib import Path

import numpy as np
import torch

from train.experts_torch import by_pick, together

LIBRARY = Path(__file__).resolve().parents[1] / "bin" / "libbasalt_train.so"
AHEAD = 96                                     # Card::kAhead (src/train/experts_card.hpp)


def _library(path) -> C.CDLL:
    lib = C.CDLL(str(path))
    p, i, q = C.c_void_p, C.c_int, C.c_int64
    for name, res, args in (
            ("bt_open", p, (C.c_char_p, i, q, q, C.c_char_p, C.c_size_t)), ("bt_close", None, (p,)), ("bt_ram", i, (p, C.c_char_p)), ("bt_error", C.c_char_p, (p,)),
            ("bt_shape", i, (p, p)), ("bt_layer", i, (p, q, p)), ("bt_attach", i, (p, i, p, p)), ("bt_release", i, (p,)),
            ("bt_forward", i, (p, q, q, q, p, p, p, p, i, q)), ("bt_backward", i, (p, q, q, q, p, p, p, p, p, p, i, q)),
            ("bt_weights", i, (p, q, q, p, p)), ("bt_stats", i, (p, p, i)), ("bt_guard", None, (C.c_double,)), ("bt_beat", None, (i,))):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def read_profile(path, n_layers: int, n_expert: int) -> np.ndarray:
    """An expert profile's (layer, expert) pairs, the most used first (src/core/expert_cache.cpp)."""
    raw = Path(path).read_bytes()
    _, nl, ne, _, n = np.frombuffer(raw, "<u4", 5)
    if (nl, ne) != (n_layers, n_expert):
        raise ValueError(f"{path}: a profile of {nl} x {ne} experts, the pack has {n_layers} x {n_expert}")
    return np.frombuffer(raw, "<u2", 2 * int(n), 20).reshape(-1, 2).astype(np.int64)


class Experts:
    def __init__(self, pack, threads: int | None = None, max_tokens: int = 8192, max_k: int = 16, library=LIBRARY):
        """`threads`: CPU workers (default: one for each physical core but four)."""
        self.lib, self.handle = _library(library), None
        if threads is None:
            threads = max(1, len(os.sched_getaffinity(0)) // 2 - 4)
        err = C.create_string_buffer(512)
        self.handle = self.lib.bt_open(os.fsencode(pack), threads, max_tokens, max_k, err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode(errors="replace"))
        shape = (C.c_int64 * 4)()
        self.lib.bt_shape(self.handle, shape)
        self.n_layers, self.n_expert, self.n_embd, self.n_ff = shape
        self.max_tokens = max_tokens
        self.layers = []                       # (gate/up type, down type, bytes of an expert)
        for layer in range(self.n_layers):
            one = (C.c_int64 * 3)()
            self.lib.bt_layer(self.handle, layer, one)
            self.layers.append(tuple(one))

    def from_ram(self, file: str | None) -> bool:
        """The experts out of the engine's RAM copy (`file`: /proc/<engine>/fd/<n>) instead of the pack; whether it is so, said in the log."""
        if not file:
            return False
        t0 = time.time()
        try:
            self._check(self.lib.bt_ram(self.handle, os.fsencode(file)))
        except RuntimeError as exc:
            print(f"experts from the pack: {exc}", flush=True)
            return False
        print(f"experts from the engine's RAM: {sum(l[2] for l in self.layers) * self.n_expert / 1e9:.1f} GB checked in {time.time() - t0:.1f} s", flush=True)
        return True

    def guard(self, seconds: float) -> None:
        """From now on a call of `beat(1)` that no other `beat` follows for so long ends the process: every stack on stderr, then the same
        command again, which goes on from the last checkpoint; the third time exit code 1. Native, as the GIL may be what it stands for."""
        self.lib.bt_guard(seconds)
        self.beat = self.lib.bt_beat

    def _check(self, status: int) -> None:
        if status != 0:
            raise RuntimeError(self.lib.bt_error(self.handle).decode(errors="replace"))

    def room(self) -> int:
        """Bytes a card needs for the calls beside its experts (measured: 0.36 GiB at 4,096 tokens, 0.44 at 8,192) and for those streamed ahead."""
        return (290 << 20) + 20 * self.max_tokens * 1024 + AHEAD * max(l[2] for l in self.layers)

    def rehearse_norms(self, device) -> None:
        """Takes and frees, for PyTorch to keep, what `norms` of a full call has on its card: the picks' rows, their outputs, and as much
        again for the streams beside them."""
        if device.type == "cuda":
            _ = [torch.empty(self.max_tokens, self.n_embd, device=device) for _ in range(3)]

    def place(self, budgets, order: np.ndarray) -> np.ndarray:
        """home [layers, experts]: the card index of each expert or -1. Takes `order` ((layer, expert) pairs, the most used first) while the
        budgets (bytes, one a card) last, each expert to the card with fewer of its layer, so that both cards compute in every layer."""
        home = np.full((self.n_layers, self.n_expert), -1, np.int8)
        left, held = [int(b) for b in budgets], np.zeros((self.n_layers, len(budgets)), np.int64)
        for layer, e in order:
            size = self.layers[layer][2]
            for card in sorted(range(len(left)), key=lambda c: held[layer, c]):
                if left[card] >= size:
                    home[layer, e] = card
                    left[card] -= size
                    held[layer, card] += 1
                    break
        return home

    def attach(self, devices, home: np.ndarray) -> None:
        """Loads the experts with home == i into devices[i] (CUDA ordinals). Beside them a card needs about 0.4 GiB for the calls."""
        home = np.ascontiguousarray(home, np.int8)
        if home.shape != (self.n_layers, self.n_expert):
            raise ValueError("home: one entry for each layer and expert")
        self._check(self.lib.bt_attach(self.handle, len(devices), (C.c_int * len(devices))(*devices), home.ctypes.data))

    def release(self) -> None:
        self._check(self.lib.bt_release(self.handle))

    def close(self) -> None:
        if self.handle:
            self.lib.bt_close(self.handle)
            self.handle = None

    __del__ = close

    def _inputs(self, ids, weights, x):
        T, k = ids.shape
        if weights.shape != (T, k) or x.shape != (T, self.n_embd):
            raise ValueError(f"shapes {tuple(ids.shape)}, {tuple(weights.shape)}, {tuple(x.shape)}")
        return (ids.detach().to("cpu", torch.int32).contiguous(), weights.detach().to("cpu", torch.float32).contiguous(), _rows(x))

    @torch.no_grad()
    def forward(self, layer: int, ids: list, weights: list, x: list, then: int = -1) -> list:
        return together(lambda *a: (self._forward(layer, then, *a),), ids, weights, x)[0]

    @torch.no_grad()
    def backward(self, layer: int, ids: list, weights: list, x: list, g_y: list, then: int = -1) -> list:
        return together(lambda *a: self._backward(layer, then, *a), ids, weights, x, g_y)

    @torch.no_grad()
    def norms(self, layer: int, ids: list, weights: list, x: list, then: int = -1) -> list:
        """A call has k rows for each token, so `max_tokens` is to be k times the tokens of a micro-batch, or it goes in pieces."""
        return together(lambda *a: by_pick(lambda i, w, rows, more: self._forward(layer, layer if more else then, i, w, rows),
                                           max(1, self.max_tokens // ids[0].shape[1]), *a), ids, weights, x)

    def _forward(self, layer: int, then: int, ids: torch.Tensor, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        i, w, xs = self._inputs(ids, weights, x)
        y = torch.empty_like(xs)
        _wait(x)
        self._check(self.lib.bt_forward(self.handle, layer, *ids.shape, i.data_ptr(), w.data_ptr(), xs.data_ptr(), y.data_ptr(), _device(x), then))
        return y.to(x.dtype)

    def _backward(self, layer: int, then: int, ids: torch.Tensor, weights: torch.Tensor, x: torch.Tensor, g_y: torch.Tensor):
        i, w, xs = self._inputs(ids, weights, x)
        gs = _rows(g_y)
        if gs.shape != xs.shape or gs.device != xs.device:
            raise ValueError("g_y does not match x")
        g_x, g_w = torch.empty_like(xs), torch.empty_like(w)
        _wait(x)
        self._check(self.lib.bt_backward(self.handle, layer, *ids.shape, i.data_ptr(), w.data_ptr(), xs.data_ptr(), gs.data_ptr(),
                                         g_x.data_ptr(), g_w.data_ptr(), _device(x), then))
        return g_x.to(x.dtype), g_w.to(weights.device, weights.dtype)

    def weights(self, layer: int, expert: int) -> tuple[np.ndarray, np.ndarray]:
        """(gate rows | up rows [2 n_ff, n_embd], down [n_embd, n_ff]) as f32."""
        gu, down = np.empty((2 * self.n_ff, self.n_embd), np.float32), np.empty((self.n_embd, self.n_ff), np.float32)
        self._check(self.lib.bt_weights(self.handle, layer, expert, gu.ctypes.data, down.ctypes.data))
        return gu, down

    def stats(self) -> dict:
        """Seconds, rows and streamed bytes of each part since the start."""
        v = (C.c_double * 12)()
        self.lib.bt_stats(self.handle, v, 12)
        card = [dict(run_s=v[2 + 4 * i], rows=int(v[3 + 4 * i]), stream_s=v[4 + 4 * i], stream_bytes=int(v[5 + 4 * i])) for i in range(2)]
        return dict(cpu_s=v[0], cpu_rows=int(v[1]), cards=card, call_s=v[10], tokens=int(v[11]))


def _rows(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.float32).contiguous()


def _device(t: torch.Tensor) -> int:
    return t.device.index if t.device.type == "cuda" else -1


def _wait(t: torch.Tensor) -> None:
    if t.device.type == "cuda":
        torch.cuda.current_stream(t.device).synchronize()
