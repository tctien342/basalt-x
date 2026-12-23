"""Rows of the pack's n-gram table (PLE) as the only thing that is trained: a knowledge pack. The pack file itself is never changed.

What is learned is each row's difference from the stock row, FP32 in RAM. The model always reads the finished rows, encoded as the table's own
Q8_0 (the gradient passes the rounding as if it were not there), so what is trained and evaluated is what the version's file holds.
The file and the encoder are serve/engine/ple_pack_file.py's.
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


def _learned(cfg, train):
    """For each row with something to learn: (its number, the table rows [positions, heads] read up to its last learned token, where of these its
    subject ends or None)."""
    for r, (ids, learn) in enumerate(zip(train.ids, train.learn)):
        if learn.any():
            of = ngram_rows(ids[None, :int(learn.nonzero().max())].numpy(), cfg)[0]
            ends = train.ends[r] if train.ends else None
            yield r, of, None if ends is None else [i for i in ends if i < len(of)]


def rows_read(cfg, train, most: int) -> np.ndarray:
    """The rows that the training rows' answers can depend on, ascending: all that a position up to the last learned one reads. More than
    `most`: those that are read most often. Neutral rows add none. A row with a subject adds only what is read where that name ends: there
    every wording of the fact meets, the words around it differ."""
    seen = [(of if ends is None else of[ends]).reshape(-1) for _, of, ends in _learned(cfg, train)]
    ids, count = np.unique(np.concatenate(seen), return_counts=True)
    if len(ids) > most:
        ids = np.sort(ids[np.argsort(-count, kind="stable")[:most]])
    return ids


class PleRows:
    """The trainer's interface of `lora.Lora` where a run needs one: parameters, their tensors, and a version's files."""
    FILES = ("pack.plepatch",)

    def __init__(self, pack, ids: np.ndarray):
        self.pack, self.ids = pack, ids
        self.stock = pack.ple_rows(ids)
        self.free = torch.zeros_like(self.stock).requires_grad_()               # what the optimizer moves
        self.drop_key = None

    @property
    def change(self) -> torch.Tensor:
        """Each row's difference from the stock row."""
        return self.free

    # ---- for the model ----
    def find(self, rows: np.ndarray) -> torch.Tensor:
        """Where each of the table's rows is among the trained ones, or -1."""
        at = np.minimum(np.searchsorted(self.ids, rows), len(self.ids) - 1)
        return torch.from_numpy(np.where(self.ids[at] == rows, at, -1))

    @torch.no_grad()
    def raw(self, at: torch.Tensor) -> np.ndarray:
        return q8_0_encode((self.stock[at] + self.change[at]).numpy())

    @torch.no_grad()
    def finished(self, at: torch.Tensor) -> torch.Tensor:
        """The rows as the version's file would give them; one that has not changed is the stock row to the bit."""
        new = dequantize(torch.from_numpy(self.raw(at)).reshape(-1), Q8_0, (len(at), self.stock.shape[1]))
        return torch.where(self.change[at].any(1, keepdim=True), new, self.stock[at])

    @torch.no_grad()
    def fill(self, table: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        """`table` [.., heads * width] with the trained rows in their places."""
        out = table.clone()
        used, back = where[where >= 0].unique(return_inverse=True)
        if not len(used):                       # a micro-batch of unrelated text
            return out
        out.view(-1, self.stock.shape[1])[where.reshape(-1) >= 0] = self.finished(used)[back]
        return out

    @torch.no_grad()
    def take(self, where: torch.Tensor, grad: torch.Tensor) -> None:
        """Adds the gradient of what `fill` returned."""
        if self.free.grad is None:
            self.free.grad = torch.zeros_like(self.free)
        where, grad = where.reshape(-1), grad.cpu().reshape(-1, self.stock.shape[1])
        self._gather(where[where >= 0], grad[where >= 0])

    def _gather(self, at: torch.Tensor, grad: torch.Tensor) -> None:
        self.free.grad.index_add_(0, at, grad)

    # ---- for the run ----
    def room(self, devices: list) -> list[int]:
        return [0] * len(devices)

    def parameters(self) -> list[torch.Tensor]:
        return [self.free]

    def largest(self, grads: list[torch.Tensor], texts: dict[int, torch.Tensor]) -> str:
        """Which rows most of a gradient lies in, and where in the training rows `texts` they are read."""
        size = grads[0].square().sum(1)
        out = []
        for i in size.topk(min(3, len(size))).indices.tolist():
            at = [(r, int(p)) for r, ids in texts.items() for p in np.unique(np.nonzero(ngram_rows(ids[None].numpy(), self.pack.cfg)[0] == self.ids[i])[0])]
            out.append(f"table row {self.ids[i]} ({size[i] / size.sum():.0%} of its square; read at (row, position) {at[:5]}{' ..' if len(at) > 5 else ''})")
        return ", ".join(out)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {"ids": torch.from_numpy(self.ids), "change": self.free.detach().clone()}

    @torch.no_grad()
    def load(self, tensors: dict[str, torch.Tensor]) -> None:
        if not torch.equal(tensors["ids"], torch.from_numpy(self.ids)):
            raise ValueError("the saved rows are not the rows this job reads")
        self.free.copy_(tensors["change"])

    def export(self, folder: Path, name: str) -> None:
        """The version's file, complete or absent: the rows whose bytes differ from the table's."""
        at = self.change.detach().any(1).nonzero()[:, 0]
        raw = self.raw(at)
        differ = (raw != self.pack.ple_raw(self.ids[at.numpy()])).any(1)
        if not differ.any():
            raise ValueError("no row has changed: the pack would be empty")
        folder.mkdir(parents=True, exist_ok=True)
        new = folder / (self.FILES[0] + ".new")
        new.unlink(missing_ok=True)
        write_pack(new, {"name": name, "origin": {"type": "trained", "job": name}}, self.pack.ple_table(), self.ids[at.numpy()][differ], raw[differ])
        os.replace(new, folder / self.FILES[0])


class SharedRows(PleRows):
    """All wordings of a name learn ONE change, a vector for each head, and every table row that is read where the name ends holds it: EngramEdit
    (arXiv 2610.10533) for this table. There the rows of a position are added up, and a ridge regression shares the change out among them. Here
    they lie side by side: a position reads exactly one row a head, so the regression's answer is the mean over the places that read the row,
    which differs from the name's own change only for a row that two names read."""

    def __init__(self, pack, ids: np.ndarray, train):
        super().__init__(pack, ids)
        if any(ends is None for _, _, ends in _learned(pack.cfg, train)):
            raise ValueError("a shared change needs a `subject` in every row that is not neutral")
        self.names = sorted({train.names[r] for r, _, _ in _learned(pack.cfg, train)})
        heads = len(pack.cfg.ple_offset)
        pairs = [np.stack([np.searchsorted(ids, of[ends]), self.names.index(train.names[r]) * heads + np.broadcast_to(np.arange(heads), of[ends].shape)], -1)
                 for r, of, ends in _learned(pack.cfg, train)]
        pairs, places = np.unique(np.concatenate([p.reshape(-1, 2) for p in pairs]), axis=0, return_counts=True)
        self.row, self.slot = torch.from_numpy(pairs).T
        self.share = torch.from_numpy(places / np.bincount(pairs[:, 0], places, len(ids))[pairs[:, 0]]).float()[:, None]
        self.heads = heads
        self.free = torch.zeros(len(self.names) * heads, self.stock.shape[1]).requires_grad_()

    @property
    @torch.no_grad()
    def change(self) -> torch.Tensor:
        return torch.zeros_like(self.stock).index_add_(0, self.row, self.share * self.free[self.slot])

    def _gather(self, at: torch.Tensor, grad: torch.Tensor) -> None:
        rows = torch.zeros_like(self.stock).index_add_(0, at, grad)
        self.free.grad.index_add_(0, self.slot, self.share * rows[self.row])

    def largest(self, grads: list[torch.Tensor], texts: dict[int, torch.Tensor]) -> str:
        size = grads[0].square().sum(1)
        return ", ".join(f"head {i % self.heads} of '{self.names[i // self.heads]}' ({size[i] / size.sum():.0%} of its square)" for i in size.topk(3).indices.tolist())
