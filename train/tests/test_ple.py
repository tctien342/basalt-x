"""Trained rows of the n-gram table: gradients against transformers, the version's file against what was evaluated, pause, selection."""
import copy
import json
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from serve.engine.ple_pack_file import q8_0_encode, read_pack
from train import run as R
from train.data import Rows, load_rows
from train.dequant import dequantize
from train.lora import Lora
from train.model import FlashNext, ngram_rows, unlabelled
from train.ple import PleRows, SharedRows, rows_read
from train.tests.test_model import batch, models  # noqa: F401  (the fixture)
from train.tests.test_run import ROWS, LetterChat, Small, job, lines, start

PLE = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
NEUTRAL = [{**r, "neutral": True} for r in ROWS[4:]]


def decoded(raw, width):
    return dequantize(torch.from_numpy(raw.copy()).reshape(-1), 8, (len(raw), width))


@pytest.mark.parametrize("held", [0.0, 0.7])
def test_against_transformers(models, held):  # noqa: F811
    """The losses and every trained row's gradient, with some rows changed, some not and some of the batch's rows not trained."""
    m, small, _ = models
    g = torch.Generator().manual_seed(2)
    b = batch([torch.randint(8, 300, (n,), generator=g) for n in (30, 21, 17, 9)])
    ids = np.unique(np.concatenate([ngram_rows(b.ids[i:i + 1, :n].numpy(), small.cfg).reshape(-1) for i, n in enumerate(b.lengths)]))[::2]
    table = PleRows(small.pack, ids)
    with torch.no_grad():
        table.change[::3] = 0.3 * torch.randn(table.change[::3].shape, generator=g)
    mine = FlashNext(small.pack, small.experts, ["cpu", "cpu"], torch.float32, table=table)
    ref = copy.deepcopy(m)
    p = dict(ref.named_parameters())[PLE]
    with torch.no_grad():
        p[ids] = table.finished(torch.arange(len(ids)))
    mask = (torch.arange(b.ids.shape[1]) < torch.tensor(b.lengths)[:, None]).long()
    logits, free = ref(input_ids=b.ids, attention_mask=mask, use_cache=False).logits, unlabelled(b)
    with torch.no_grad():
        stock = m(input_ids=b.ids, attention_mask=mask, use_cache=False).logits
    nll = F.cross_entropy(logits.flatten(0, 1), b.labels.flatten(), ignore_index=-1, reduction="sum")
    kl = F.kl_div(logits[free].log_softmax(-1), stock[free].log_softmax(-1), reduction="sum", log_target=True)
    (0.5 * nll + held * kl).backward()
    loss, moved = mine.step(b, 0.5, held=held)
    assert loss == pytest.approx(nll.item(), rel=1e-5)
    if held:
        assert kl.item() > 1e-3 and moved == pytest.approx(kl.item(), rel=1e-3)
    want, got = p.grad[ids], table.change.grad
    used = want.norm(dim=1) > 0                                         # not what only a row's last position reads
    assert used.sum() > 0.8 * len(ids) and not got[~used].any()
    apart = ((want - got)[used].norm(dim=1) / want[used].norm(dim=1)).max().item()
    print(f"held {held}: {int(used.sum())} of {len(ids)} rows have a gradient, the worst {apart:.1e} apart")
    assert apart <= 1e-3


def test_the_file_is_what_was_evaluated(tmp_path, models, monkeypatch):  # noqa: F811
    """A run learns, holds its neutral rows, and its version gives the last evaluation's losses when its bytes replace the table's rows."""
    _, small, _ = models
    w = small.w[small.devices[0]]
    monkeypatch.setitem(w, "output.weight", w["output.weight"] * 10)
    end = {}
    for kl in (0.0, 5.0):
        d = job(tmp_path, f"kl{kl}", rows=ROWS[:4] + NEUTRAL, evals=ROWS[:4] + NEUTRAL, targets=["ple_rows"], lr=0.03, max_steps=40, eval_every=40,
                batch_tokens=512, kl=kl)
        t = start(d, Small(small))
        assert t.run() == "done"
        evals = [r for r in lines(d) if "eval_loss" in r]
        end[kl] = evals[-1]["eval_loss"], evals[0]["eval_loss"]
        held = PleRows(small.pack, t.lora.ids)
        held.load(t.lora.tensors())
        small.table = held
        moved = nll = 0.0
        b = R.collate(t.eval, list(range(len(t.eval))))
        nll, _, _, moved = small.losses(small.forward(b), b, base=small.base(b))
        end[kl] += (moved / int(unlabelled(b).sum()),)
        manifest, kind, ids, raw = read_pack(d / "versions" / "v1" / "pack.plepatch")
        assert kind == 8 and (np.diff(ids.astype(np.int64)) > 0).all() and manifest["table"] == small.pack.ple_table()
        rows, old = small.pack.ple_rows, decoded(raw, 32)

        def patched(want):
            at = np.minimum(np.searchsorted(ids, want), len(ids) - 1)
            return torch.where(torch.from_numpy(ids[at] == want)[..., None], old[torch.from_numpy(at)], rows(want))
        small.table = None
        with monkeypatch.context() as c:
            c.setattr(small.pack, "ple_rows", patched)
            b = R.collate(t.eval, list(range(len(t.eval))))              # a new one: the model keeps the last batch's rows
            again = small.losses(small.forward(b), b)[0]
        assert again == pytest.approx(nll, rel=1e-6) and again / b.n_loss == pytest.approx(evals[-1]["eval_loss"], abs=2e-5)
    print("kl weight: (eval loss, before, KL a held position):", end)
    assert end[0.0][0] < 0.5 * end[0.0][1] and end[5.0][0] < 0.8 * end[5.0][1] and end[5.0][2] < 0.5 * end[0.0][2]


def test_pause_in_a_step_changes_nothing(tmp_path, models):  # noqa: F811
    _, small, _ = models
    ends = []
    for stops in (False, True):
        d = job(tmp_path, f"p{stops}", rows=ROWS + NEUTRAL, targets=["ple_rows"], grad_accum=2, max_steps=4)
        t = start(d, Small(small))
        if stops:
            calls = [0]

            def check(job=t.job):
                calls[0] += 1
                if calls[0] == 70:                                       # in the second micro-batch of a step
                    job.word = "pause"
                    raise R.Interrupted("pause")
            t.job.check = check
            assert t.run() == "paused"
            t = start(d, Small(small))
        assert t.run() == "done"
        ends.append((t.lora.change.detach().clone(), [r["loss"] for r in lines(d) if "loss" in r]))
    assert torch.equal(ends[0][0], ends[1][0]) and ends[0][1] == ends[1][1]


def test_which_rows(tmp_path, models):  # noqa: F811
    """Only what answers can depend on, the most read first when there are too many; neutral rows are refused where nothing holds them."""
    _, small, _ = models
    learn = torch.tensor([False] * 5 + [True] * 3 + [False] * 4)
    ids = torch.arange(20, 32)
    a = rows_read(small.cfg, Rows([ids, ids + 50], [learn, learn & False], {}, 0), 10 ** 6)
    assert np.array_equal(a, np.unique(ngram_rows(ids[None, :7].numpy(), small.cfg)))
    few = rows_read(small.cfg, Rows([ids], [learn], {}, 0), 5)
    assert len(few) == 5 and np.isin(few, a).all()
    f = tmp_path / "x.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in ROWS[:1] + NEUTRAL))
    assert len(load_rows(f, LetterChat(), 64)) == 1 and len(load_rows(f, LetterChat(), 64, neutral=True)) == 1 + len(NEUTRAL)
    with pytest.raises(R.Failed, match="alone"):
        start(job(tmp_path, targets=["ple_rows", "gdn"]), Small(small))


def test_a_lora_is_held_to_the_model_without_it(tmp_path, models, monkeypatch):  # noqa: F811
    """With `kl`: the gradient of answers + KL against central differences of the two sums; a job takes neutral rows then, and only then."""
    _, small, _ = models
    g = torch.Generator().manual_seed(3)
    b = batch([torch.randint(8, 300, (n,), generator=g) for n in (30, 21, 17, 9)])
    lora = Lora(small.cfg, ["cpu"] * small.cfg.n_layers, 4, 8)
    mine = FlashNext(small.pack, small.experts, ["cpu", "cpu"], torch.float32, lora=lora)
    assert mine.step(b, 0.5, held=0.7)[1] == pytest.approx(0, abs=1e-6)     # B is zero: still the model itself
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
        return answers * nll + 0.7 * kl, torch.cat(picks)
    for answers in (0.0, 0.5):                                          # the KL alone, then with the answers
        for p in lora.parameters():
            p.grad = None
        _, moved = mine.step(b, answers, held=0.7)
        assert moved > 1e-3 and mine.lora is lora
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


def test_a_subject_limits_the_rows_to_where_it_ends(tmp_path, models):  # noqa: F811
    _, small, _ = models
    rows = [{"subject": "zebra", "messages": [{"role": "user", "content": f"{w} zebra {w}?"}, {"role": "assistant", "content": f"{w * 2} Zebra zebras"}]} for w in ("my", "a", "that")]
    t = start(job(tmp_path, rows=rows + NEUTRAL[:2], targets=["ple_rows"], max_steps=3), Small(small))
    want = []
    for ids, ends in zip(t.train.ids[:3], t.train.ends):
        text = "".join(chr(i - 20) if 20 <= i < 220 else " " for i in ids.tolist())     # LetterChat: a token a letter
        assert ends == [m.end() - 1 for m in re.finditer(r"\bzebra\b", text, re.IGNORECASE)] and len(ends) == 2
        want.append(ngram_rows(ids[None].numpy(), small.cfg)[0][ends].reshape(-1))
    assert t.train.ends[3:] == [None, None] and t.lora.ids.tolist() == np.unique(np.concatenate(want)).tolist()
    assert t.run() == "done" and t.lora.change.abs().sum(1).gt(0).any()
    none = t.lora.fill(torch.ones(2, 3, 2 * small.cfg.ple_heads_per_ngram * t.lora.stock.shape[1]), torch.full((2, 3, 2 * small.cfg.ple_heads_per_ngram), -1))
    assert none.eq(1).all()                                             # a batch that reads no trained row


def test_a_name_learns_one_change(tmp_path, models):  # noqa: F811
    """Every row read where a name ends holds the same change a head; its gradient is the sum over them; a run learns, pauses and goes on."""
    _, small, _ = models
    rows = [{"subject": s, "messages": [{"role": "user", "content": f"{w} {s} {w}?"}, {"role": "assistant", "content": f"{w * 2} {s}"}]}
            for s in ("zebra", "Yak") for w in ("my", "a", "that")]
    d = job(tmp_path, rows=rows + NEUTRAL[:2], targets=["ple_rows"], share=True, max_steps=4, save_every=2)
    t = start(d, Small(small))
    table, plain = t.lora, PleRows(small.pack, t.lora.ids)
    assert table.names == ["yak", "zebra"] and table.share.eq(1).all() and len(table.free) == 2 * table.heads
    g = torch.Generator().manual_seed(4)
    at, grad = torch.randint(-1, len(table.ids), (5, table.heads), generator=g), torch.randn(5, table.heads * table.stock.shape[1], generator=g)
    for one in (table, plain):
        one.take(at, grad)
    slow = torch.zeros_like(table.free)
    for r, s in zip(table.row.tolist(), table.slot.tolist()):
        slow[s] += plain.free.grad[r]
    assert torch.allclose(table.free.grad, slow, atol=1e-5)
    table.free.grad = None
    assert t.run() == "done"
    for ids, ends, name in zip(t.train.ids[:6], t.train.ends, t.train.names):
        change = table.change[table.find(ngram_rows(ids[None].numpy(), small.cfg)[0][ends])]                     # [places, heads, width]
        n = table.names.index(name) * table.heads
        assert torch.equal(change, table.free[n:n + table.heads].detach().expand_as(change)) and change.any()
    again = start(d, Small(small))
    assert again.step == t.step and torch.equal(again.lora.free, table.free)


def test_the_shared_change_is_the_ridge_regressions_answer(models):  # noqa: F811
    """EngramEdit's joint solve, head by head, with a vanishing penalty: also for table rows that two names read."""
    _, small, _ = models
    ids, learn = torch.arange(20, 32), torch.ones(12, dtype=torch.bool)
    train = Rows([ids, ids, ids + 30], [learn] * 3, {}, 0, [[4, 7], [7], [5]], ["a", "b", "b"])                 # position 7: of a once, of b once
    table = SharedRows(small.pack, rows_read(small.cfg, train, 10 ** 6), train)
    assert 0 < table.share.lt(1).sum() < len(table.share)
    with torch.no_grad():
        table.free.normal_(generator=torch.Generator().manual_seed(5))
    places = [(n, ngram_rows(i[None].numpy(), small.cfg)[0][e]) for i, ends, n in ((ids, [4, 7], 0), (ids, [7], 1), (ids + 30, [5], 1)) for e in ends]
    for h in range(table.heads):
        a = torch.zeros(len(places), len(table.ids), dtype=torch.float64)
        for i, (_, of) in enumerate(places):
            a[i, table.find(of[h:h + 1])] = 1
        want = torch.stack([table.free[n * table.heads + h].detach() for n, _ in places]).double()
        solved = torch.linalg.solve(a.T @ a + 1e-9 * torch.eye(a.shape[1]), a.T @ want)
        read = a.any(0)
        assert torch.allclose(solved[read].float(), table.change[read], atol=1e-5)
