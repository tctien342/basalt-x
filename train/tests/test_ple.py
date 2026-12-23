"""Trained rows of the n-gram table: gradients against transformers, the rows against the regression they stand for. And a LoRA with a KL."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from train.lora import Lora
from train.model import FlashNext, ngram_rows, unlabelled
from train.ple import PleRows, penalty
from train.tests.test_model import batch, models  # noqa: F401  (the fixture)
from train.tests.test_run import ROWS, Small, job, lines, start

PLE = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
NEUTRAL = [{**r, "neutral": True} for r in ROWS[4:]]


@pytest.mark.parametrize("held", [0.0, 0.7])
def test_against_transformers(models, held):  # noqa: F811
    """Each row's losses and the gradient of every name's change, with rows that count differently and a KL at some positions only."""
    m, small, _ = models
    g = torch.Generator().manual_seed(2)
    b = batch([torch.randint(8, 300, (n,), generator=g) for n in (30, 21, 17, 9)])
    b.weight = torch.tensor([1.0, 0.25, 2.0, 0.5])
    b.held = (b.labels < 0) & unlabelled(b) & (torch.rand(b.ids.shape, generator=g) < 0.5)
    at = ngram_rows(b.ids.numpy(), small.cfg)
    places = np.stack([at[r, t] for r, n in enumerate(b.lengths) for t in range(1, n - 1, 3)] + [at[0, 1]])      # the last: two names, the same rows
    table = PleRows(small.pack, places, np.arange(len(places)) % 5)
    with torch.no_grad():
        table.free[::2] = 0.3 * torch.randn(table.free[::2].shape, generator=g)
    mine = FlashNext(small.pack, small.experts, ["cpu", "cpu"], torch.float32, table=table)
    ref = copy.deepcopy(m)
    p = dict(ref.named_parameters())[PLE]
    with torch.no_grad():
        p[table.ids] = table.finished(torch.arange(len(table.ids)))
    mask = (torch.arange(b.ids.shape[1]) < torch.tensor(b.lengths)[:, None]).long()
    logits = ref(input_ids=b.ids, attention_mask=mask, use_cache=False).logits
    with torch.no_grad():
        stock = m(input_ids=b.ids, attention_mask=mask, use_cache=False).logits
    nll = F.cross_entropy(logits.transpose(1, 2), b.labels, ignore_index=-1, reduction="none").sum(1)
    kl = (F.kl_div(logits.log_softmax(-1), stock.log_softmax(-1), reduction="none", log_target=True).sum(-1) * b.held).sum(1)
    (b.weight * (0.5 * nll + held * kl)).sum().backward()
    loss, moved = mine.step(b, 0.5, held=held, base=torch.cat(mine.base(b)) if held else None)
    assert loss.numpy() == pytest.approx(nll.detach().numpy(), rel=1e-5)
    if held:
        assert kl.max() > 1e-2 and moved.numpy() == pytest.approx(kl.detach().numpy(), rel=2e-3, abs=1e-6)
    want = torch.zeros_like(table.free).flatten(0, 1).index_add_(0, table.slot, table.share * p.grad[table.ids][table.row])
    got = table.free.grad.flatten(0, 1)
    apart = ((want - got).norm(dim=1) / want.norm(dim=1)).max().item()
    print(f"held {held}: {len(want)} changes, the worst {apart:.1e} apart")
    assert want.norm(dim=1).min() > 0 and apart <= 1e-3


def test_the_rows_solve_the_regression(models):  # noqa: F811
    """EngramEdit's (A'A + D) U = A'T over all places and rows, and its penalties: short n-grams and what ordinary text reads often move less."""
    _, small, _ = models
    g = np.random.default_rng(1)
    ids = g.integers(8, 300, (3, 9))
    at = ngram_rows(ids, small.cfg)
    places, of = np.concatenate([at[0, 2:6], at[1, 2:5], at[0, 2:4]]), np.array([0, 0, 1, 1, 2, 2, 2, 2, 0])
    ordinary = [ids[0, 1:4].tolist()] * 3 + [ids[0].tolist(), ids[2].tolist()]
    table = PleRows(small.pack, places, of, ordinary)
    with torch.no_grad():
        table.free.copy_(torch.from_numpy(g.normal(size=table.free.shape)))
    d = penalty(small.cfg, table.ids, ordinary)
    n, heads = len(table.ids), places.shape[1]
    a = torch.zeros(places.size, n, dtype=torch.float64)
    a[torch.arange(places.size), torch.from_numpy(np.searchsorted(table.ids, places).reshape(-1))] = 1
    t = table.free.detach().double()[of].flatten(0, 1)
    want = torch.linalg.solve(a.T @ a + torch.diag(torch.from_numpy(d)), a.T @ t)
    assert (table.change - want).abs().max() < 1e-5
    two = table.ids < small.cfg.ple_offset[heads // 2]
    assert np.allclose([d[two].min(), d[two].max(), d[~two].min(), d[~two].max()], [0.41, 0.86, 0.11, 0.56])
    often = np.isin(table.ids, at[0, 3])
    assert np.allclose(d[often & two], 0.86) and np.allclose(penalty(small.cfg, table.ids, [])[~two], 0.11)


def test_a_lora_is_held_to_the_model_without_it(tmp_path, models, monkeypatch):  # noqa: F811
    """With `kl`: the gradient of answers + KL against central differences of the two sums; a job takes neutral rows then, and only then."""
    _, small, _ = models
    g = torch.Generator().manual_seed(3)
    b = batch([torch.randint(8, 300, (n,), generator=g) for n in (30, 21, 17, 9)])
    lora = Lora(small.cfg, ["cpu"] * small.cfg.n_layers, 4, 8)
    mine = FlashNext(small.pack, small.experts, ["cpu", "cpu"], torch.float32, lora=lora)
    assert float(mine.step(b, 0.5, held=0.7)[1].sum()) == pytest.approx(0, abs=1e-6)     # B is zero: still the model itself
    with torch.no_grad():
        for p in lora.parameters()[1::2]:
            p.copy_(0.02 * torch.randn(p.shape, generator=g))
    picks, routed = [], mine.experts.forward
    monkeypatch.setattr(mine.experts, "forward", lambda l, ids, *a, **k: (picks.append(torch.cat(list(ids)).sort(-1).values), routed(l, ids, *a, **k))[1])

    def value(way, at, answers):
        with torch.no_grad():
            for p, x in zip(lora.parameters(), way):
                p.add_(x, alpha=at)
            base = mine.base(b)
            picks.clear()
            nll, _, _, kl = mine.losses(mine.forward(b), b, base=base)
            for p, x in zip(lora.parameters(), way):
                p.sub_(x, alpha=at)
        return float((answers * nll + 0.7 * kl).sum()), torch.cat(picks)
    for answers in (0.0, 0.5):                                          # the KL alone, then with the answers
        for p in lora.parameters():
            p.grad = None
        _, moved = mine.step(b, answers, held=0.7)
        assert float(moved.sum()) > 1e-3 and mine.lora is lora
        grads = [p.grad.clone() for p in lora.parameters()]
        size = torch.stack([x.square().sum() for x in grads]).sum().sqrt()
        (up, one), (down, other) = (value([x / size for x in grads], at, answers) for at in (3e-5, -3e-5))
        assert torch.equal(one, other)                                  # a token that changes its experts is a jump, which no gradient has
        assert (up - down) / 6e-5 == pytest.approx(size.item(), rel=0.02)

    t = start(job(tmp_path, rows=ROWS[:4] + NEUTRAL, evals=ROWS[:2] + NEUTRAL[:1], kl=1.0, max_steps=6), Small(small))
    assert len(t.train) == 8 and t.run() == "done"
    assert all("kl" in x for x in lines(tmp_path / "job") if "loss" in x)
    t = start(job(tmp_path, "plain", rows=ROWS[:4] + NEUTRAL, max_steps=1), Small(small))
    assert len(t.train) == 4 and t.kl == 0
