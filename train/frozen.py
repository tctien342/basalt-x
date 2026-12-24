"""What is the same in every round of a knowledge pack: everything before the first trained row of the n-gram table in a text. No later token changes it (the
model is causal), so the model computes these positions once and keeps, in RAM, what the later ones read of them: the input of each layer's
first block and, where the table is read, the streams. After that a round computes only the positions behind them, and no gradient goes further back."""
from __future__ import annotations

import torch

from train.pack import Config

KEEP_FREE = 16 << 30                        # RAM that stays available beside it


def available() -> int:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable"))


class Frozen:
    """`first`: how many positions of each row are the same in every round. Rows that begin alike share places. A row whose places do not fit into
    `room` bytes has none, as one so long that QSA picks among its blocks: it is computed whole every time."""

    def __init__(self, cfg: Config, rows: list[torch.Tensor], first: list[int], room: int | None = None):
        self.cfg, size = cfg, 4 * cfg.n_embd * (cfg.n_layers + cfg.hc)
        most = (max(available() - KEEP_FREE, 0) if room is None else room) // size
        found: dict[tuple[int, int], int] = {}                                    # (the place before, the token) -> the place
        self.places: list[torch.Tensor] = []                                      # of each row's first positions
        for ids, n in zip(rows, first):
            at, mine = -1, []
            if len(ids) < cfg.idx_budget + cfg.idx_block and len(found) + n <= most:
                for t in ids[:n].tolist():
                    at = found.setdefault((at, t), len(found))
                    mine.append(at)
            self.places.append(torch.tensor(mine, dtype=torch.long))
        self.known = torch.zeros(len(found), dtype=torch.bool)
        self.x: list[torch.Tensor] = []                                           # of each layer [places, n_embd]: the input of its first block
        self.h: torch.Tensor | None = None                                        # [places, hc n_embd]: the streams before the table is read

    def new(self, places: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Of `places` (any shape, -1: none) those that are not known yet, each once: (where in the flattened `places`, the place)."""
        flat = places.reshape(-1)
        at = (flat >= 0).nonzero()[:, 0]
        at = at[~self.known[flat[at]]]
        order = torch.argsort(flat[at], stable=True)
        at = at[order]
        one = torch.ones(len(at), dtype=torch.bool)
        one[1:] = flat[at[1:]] != flat[at[:-1]]
        return at[one], flat[at[one]]

    def put(self, places: torch.Tensor, x: list[torch.Tensor], h: torch.Tensor | None) -> None:
        """Every layer's rows for `places`, and the streams' where the table is read."""
        c, n = self.cfg, len(self.known)
        if not self.x:
            self.x = [torch.empty(n, c.n_embd) for _ in range(c.n_layers)]
            self.h = torch.empty(n, c.hc * c.n_embd) if c.ple_layer >= 0 else None
        for mine, new in zip(self.x, x):
            mine.index_copy_(0, places, new)
        if h is not None:
            self.h.index_copy_(0, places, h)
        self.known[places] = True
