"""Positions that no training changes, computed once: the same losses and gradients as when every position is computed in every step."""
import numpy as np
import pytest
import torch

from train.frozen import Frozen
from train.model import FlashNext, ngram_rows
from train.ple import PleRows
from train.tests.test_model import batch, models  # noqa: F401  (the fixture)


def test_rows_that_begin_alike_share_places(models):  # noqa: F811
    cfg = models[1].cfg
    rows = [torch.tensor(x) for x in ([1, 2, 3, 4], [1, 2, 5], [2, 2], [1, 2, 3, 9], [1] * (cfg.idx_budget + cfg.idx_block))]
    f = Frozen(cfg, rows, [3, 3, 1, 3, 2])
    assert [p.tolist() for p in f.places] == [[0, 1, 2], [0, 1, 3], [4], [0, 1, 2], []]        # the last: QSA chooses among its blocks
    f.known[1] = True
    at, places = f.new(torch.tensor([[-1, 0, 1, 3], [0, 1, 2, -1]]))
    assert places.tolist() == [0, 2, 3] and at.tolist() == [1, 6, 3]
    size = 4 * cfg.n_embd * (cfg.n_layers + cfg.hc)
    assert [len(p) for p in Frozen(cfg, rows, [3, 3, 1, 3, 2], room=4 * size).places] == [3, 0, 1, 0, 0]


@pytest.mark.parametrize("devices, piece", [(1, None), (2, None), (1, 60), (2, 60)])
def test_the_same_step(models, devices, piece):  # noqa: F811
    """Computed whole, then with the frozen positions seen for the first time, then with all of them known, then with half of the rows new."""
    small = models[1]
    g = torch.Generator().manual_seed(4)
    start = torch.randint(8, 300, (30,), generator=g)
    first = [0, 11, 6, 18, 6, 9, 0, 2]
    rows = [torch.cat((start[:n // 2], torch.randint(8, 300, (m - n // 2,), generator=g))) for n, m in zip(first, (27, 25, 24, 21, 17, 13, 9, 4))]
    at = [ngram_rows(r[None].numpy(), small.cfg)[0] for r in rows]
    table = PleRows(small.pack, np.stack([at[i][first[i]] for i in (1, 3, 5)]), np.arange(3))
    with torch.no_grad():
        table.free.copy_(0.3 * torch.randn(table.free.shape, generator=g))
    where = [(table.find(a) >= 0).any(-1).numpy() for a in at]          # a row of the table can be read earlier by chance
    first = [min(n, int(w.argmax())) if w.any() else n for n, w in zip(first, where)]
    assert sum(first) > 30 and sum(n > 0 for n in first) > 4
    m = FlashNext(small.pack, small.experts, ["cpu"] * devices, torch.float32, table=table, piece=piece)
    m.frozen = Frozen(small.cfg, rows, first)

    def pick(some, frozen):
        b = batch([rows[i] for i in some])
        for i, r in enumerate(some):
            b.labels[i, :first[r]] = -1
        b.weight = torch.linspace(1, 2, 8)[some]
        b.held = torch.zeros(b.ids.shape, dtype=torch.bool)
        b.held[-1, b.lengths[-1] - 1] = True
        b.places = [m.frozen.places[i] for i in some] if frozen else None
        return b

    def step(b):
        table.free.grad = None
        places, b.places = b.places, None                               # `base` would make the frozen positions known
        base, b.places = torch.cat(m.base(b)), places
        loss, moved = m.step(b, 0.5, held=0.3, base=base)
        return torch.cat((loss, moved)), table.free.grad.clone()
    whole = list(range(8))
    (want, grad), parts = step(pick(whole, False)), len(m._parts(pick(whole, True)))
    assert (parts == devices if piece is None else parts > 2) and grad.flatten(1).norm(dim=1).min() > 0
    m.frozen.known[:] = False
    step(pick([1, 4, 5], True))
    assert 0 < int(m.frozen.known.sum()) < len(m.frozen.known)
    for turn in ("some new", "known"):
        assert bool(m.frozen.known.all()) == (turn == "known")
        got, mine = step(pick(whole, True))
        apart = float((mine - grad).norm() / grad.norm())
        print(turn, parts, apart)
        assert got.numpy() == pytest.approx(want.numpy(), rel=1e-4, abs=1e-6) and apart < 2e-3
