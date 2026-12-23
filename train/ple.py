"""Rows of the pack's n-gram table (PLE) as the only thing that is trained: a knowledge pack. The pack file itself is never changed.

What is learned is one change a name, a vector for each of the 16 rows that a position reads: EngramEdit (arXiv 2610.10533; its code, MIT, at commit
fb4089be4eec was read, nothing of it is copied). The rows that are read where the name ends hold it. The model always reads the finished rows,
encoded as the table's own Q8_0 (the gradient passes the rounding as if it were not there), so what is trained and evaluated is what the
version's file holds. The file and the encoder are serve/engine/ple_pack_file.py's.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from serve.engine.ple_pack_file import Q8_0, q8_0_encode, write_pack
from train.dequant import dequantize
from train.model import ngram_rows

GROUP = "ple_rows"


# EngramEdit's penalty of a row, 0.01 + 0.05 * (length + frequency - 1): the length's weight for n-grams of two, three tokens, the frequency's from
# 1 (rare) to 10 (among the rows here, the one that ordinary text reads most often)
RIDGE, REUSE, LENGTH, FREQUENT = 0.01, 0.05, (8.0, 2.0), 9.0


def penalty(cfg, ids: np.ndarray, ordinary: list) -> np.ndarray:
    """Of each of the table's rows `ids`; `ordinary`: token ids of texts that nobody wants to change."""
    read, count = np.unique(np.concatenate([np.zeros(0, np.int64), *(ngram_rows(np.asarray(t)[None], cfg).reshape(-1) for t in ordinary)]), return_counts=True)
    seen = np.zeros(len(ids))
    if len(read):
        at = np.minimum(np.searchsorted(read, ids), len(read) - 1)
        seen = np.where(read[at] == ids, count[at], 0)
    longer = ids >= cfg.ple_offset[cfg.ple_heads_per_ngram]                     # the heads of two tokens lie first
    out = np.zeros(len(ids))
    for of in (~longer, longer):
        kinds = np.unique(seen[of])
        out[of] = RIDGE + REUSE * (LENGTH[int(of is longer)] + FREQUENT * np.searchsorted(kinds, seen[of]) / max(len(kinds) - 1, 1))
    return out


class PleRows:
    """The trainer's interface of `lora.Lora` where a run needs one: parameters, their tensors, and a version's files.

    `places` [n, heads]: the table's rows where a name ends in a training text, `of` [n]: which name (0 ..). EngramEdit finds the rows by a ridge
    regression to the names' changes, there for n-grams whose rows are added up. Here a position reads one row a head side by side, so the
    answer is known: a row holds the sum of the changes of the places that read it / (their number + its penalty)."""
    FILES = ("pack.plepatch",)

    def __init__(self, pack, places: np.ndarray, of: np.ndarray, ordinary: list = ()):
        self.pack, heads = pack, places.shape[1]
        self.ids = np.unique(places)
        self.stock = pack.ple_rows(self.ids)
        pairs = np.stack([np.searchsorted(self.ids, places), of[:, None] * heads + np.arange(heads)], -1).reshape(-1, 2)
        pairs, n = np.unique(pairs, axis=0, return_counts=True)
        self.row, self.slot = torch.from_numpy(pairs).T
        total = np.bincount(pairs[:, 0], n, len(self.ids)) + penalty(pack.cfg, self.ids, ordinary)
        self.share = torch.from_numpy(n / total[pairs[:, 0]]).float()[:, None]
        self.free = torch.zeros(int(of.max()) + 1, heads, self.stock.shape[1]).requires_grad_()         # the names' changes
        self.drop_key = None

    @property
    @torch.no_grad()
    def change(self) -> torch.Tensor:
        """Each row's difference from the stock row."""
        return torch.zeros_like(self.stock).index_add_(0, self.row, self.share * self.free.flatten(0, 1)[self.slot])

    def names_at(self, rows: np.ndarray) -> set[int]:
        """The names whose change is in any of these rows of the table."""
        at = self.find(np.unique(rows))
        return set((self.slot[torch.isin(self.row, at[at >= 0])] // self.free.shape[1]).tolist())

    # ---- for the model ----
    def find(self, rows: np.ndarray) -> torch.Tensor:
        """Where each of the table's rows is among the trained ones, or -1."""
        at = np.minimum(np.searchsorted(self.ids, rows), len(self.ids) - 1)
        return torch.from_numpy(np.where(self.ids[at] == rows, at, -1))

    @torch.no_grad()
    def finished(self, at: torch.Tensor) -> torch.Tensor:
        """The rows as the version's file would give them; one that has not changed is the stock row to the bit."""
        change = self.change[at]
        new = dequantize(torch.from_numpy(q8_0_encode((self.stock[at] + change).numpy())).reshape(-1), Q8_0, (len(at), self.stock.shape[1]))
        return torch.where(change.any(1, keepdim=True), new, self.stock[at])

    @torch.no_grad()
    def fill(self, table: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        """`table` [.., heads * width] with the trained rows in their places."""
        out = table.clone()
        used, back = where[where >= 0].unique(return_inverse=True)
        if not len(used):                       # no name in this micro-batch
            return out
        out.view(-1, self.stock.shape[1])[where.reshape(-1) >= 0] = self.finished(used)[back]
        return out

    @torch.no_grad()
    def take(self, where: torch.Tensor, grad: torch.Tensor) -> None:
        """Adds the gradient of what `fill` returned."""
        if self.free.grad is None:
            self.free.grad = torch.zeros_like(self.free)
        where, grad = where.reshape(-1), grad.cpu().reshape(-1, self.stock.shape[1])
        rows = torch.zeros_like(self.stock).index_add_(0, where[where >= 0], grad[where >= 0])
        self.free.grad.flatten(0, 1).index_add_(0, self.slot, self.share * rows[self.row])

    # ---- for the run ----
    def room(self, devices: list) -> list[int]:
        return [0] * len(devices)

    def parameters(self) -> list[torch.Tensor]:
        return [self.free]

    def tensors(self) -> dict[str, torch.Tensor]:
        return {"ids": torch.from_numpy(self.ids), "names": self.free.detach().clone()}

    @torch.no_grad()
    def load(self, tensors: dict[str, torch.Tensor]) -> None:
        if not torch.equal(tensors["ids"], torch.from_numpy(self.ids)):
            raise ValueError("the saved rows are not the rows this job reads")
        self.free.copy_(tensors["names"])

    def export(self, folder: Path, name: str) -> None:
        """The version's file, complete or absent: the rows whose bytes differ from the table's."""
        change = self.change
        at = change.any(1).nonzero()[:, 0]
        raw = q8_0_encode((self.stock[at] + change[at]).numpy())
        differ = (raw != self.pack.ple_raw(self.ids[at.numpy()])).any(1)
        if not differ.any():
            raise ValueError("no row has changed: the pack would be empty")
        folder.mkdir(parents=True, exist_ok=True)
        new = folder / (self.FILES[0] + ".new")
        new.unlink(missing_ok=True)
        write_pack(new, {"name": name, "origin": {"type": "trained", "job": name}}, self.pack.ple_table(), self.ids[at.numpy()][differ], raw[differ])
        os.replace(new, folder / self.FILES[0])
