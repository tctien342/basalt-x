"""An expert list from data on the small CPU model of test_model.py: the sums against the experts' own outputs, the choice, the check, a pause."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from serve.expert_modes import table_of
from train import prune as P
from train import run as R
from train.data import collate
from train.tests.test_model import models  # noqa: F401  (the fixture)
from train.tests.test_run import ROWS, LetterChat

COUNTS = [12, 8, 4]


class Small:
    def __init__(self, model):
        self.model, self.pack, self.chat = model, model.pack, LetterChat()

    def __call__(self, job, pack, lora, split):
        assert lora is None
        self.model.lora = self.model.table = None
        self.model.keep_only(None)
        self.model.close = lambda: None
        return self.model


@pytest.fixture
def small(models):  # noqa: F811
    _, model, _ = models
    lora = model.lora
    yield Small(model)
    model.lora = lora
    model.keep_only(None)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def says(word, n):
    return [{"messages": [{"role": "user", "content": f"{word}{i}"}, {"role": "assistant", "content": word * (i % 3 + 1)}]} for i in range(n)]


def job(tmp_path, name="job", **cfg):
    d = tmp_path / name
    write(d / "data" / "train.jsonl", ROWS)
    write(d / "data" / "eval.jsonl", ROWS[:3])
    for g in P.GUARDS:
        write(tmp_path / "guards" / f"{g}.jsonl", says(g, 6))
        write(tmp_path / "guards" / f"{g}.held.jsonl", says(g[::-1], 2))
    (d / "job.json").write_text(json.dumps({"kind": "experts", "batch_tokens": 16, "max_len": 64, "counts": COUNTS, "least": COUNTS[-1],
                                            "guards": str(tmp_path / "guards"), **cfg}))
    return d


def start(folder, small):
    j = R.Job(folder, P.DEFAULTS)
    j.can_exit = False                                                 # the tests' process stays
    return P.Prune(j, small)


def test_the_sums_are_the_picks_and_their_outputs(tmp_path, small):
    p, c, model = start(job(tmp_path), small), small.pack.cfg, small.model
    batch = collate(p.rows["own"][0], [0, 1, 2, 3, 4])
    tokens, seen, inner = batch.n_tokens, [], model.experts
    plain = model.forward(batch)
    half = np.repeat([0, 1, 0, 1, 1], batch.lengths)

    class Spy(P.Tally):
        def forward(self, layer, ids, weights, x, then=-1):
            seen.append([torch.cat(t).clone() for t in (ids, weights, x)])
            return super().forward(layer, ids, weights, x, then)
    model.experts = tally = Spy(inner, c.n_layers, c.n_expert)
    try:
        tally.begin(half)
        out = model.forward(batch)
    finally:
        model.experts = inner
    for a, b in zip(out, plain):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)
    assert (tally.count.sum((0, 2)) == tokens * c.top_k).all()
    for layer, (ids, weights, x) in enumerate(seen):                     # pick by pick, with the experts' own matrices
        count, score = np.zeros((2, c.n_expert), np.int64), np.zeros((2, c.n_expert))
        for t in range(tokens):
            for e, w in zip(ids[t].tolist(), weights[t].tolist()):
                gate, up, down = (m[0] for m in inner._weights(layer, [e], "cpu"))
                y = down @ (F.silu(gate @ x[t]) * (up @ x[t]))
                count[half[t], e] += 1
                score[half[t], e] += w * float(y.norm())
        assert (tally.count[:, layer] == count).all()
        np.testing.assert_allclose(tally.score[:, layer], score, rtol=1e-4)


def test_the_choice_on_a_small_table():
    own, a, b = (np.array([row], float) for row in ([8, 4, 2, 1, 0, 0, 0, 0], [0, 0, 0, 0, 90, 9, 1, 0], [0, 0, 0, 0, 0, 1, 2, 97]))
    pick = lambda count, share=0.4, **sums: np.flatnonzero(P.choose({"own": own, **sums}, share, count)[0]).tolist()     # noqa: E731
    assert pick(3) == [0, 1, 2]
    assert pick(3, a=a, b=b) == [0, 4, 7]                                # the best of every set, however small its share
    assert pick(3, 0.01, a=a, b=b) == [0, 4, 7]
    assert pick(4, a=a, b=b) == [0, 1, 4, 7]
    assert pick(5, a=a, b=b) == [0, 1, 2, 4, 7]
    assert pick(5, a=a * 1000, b=b) == [0, 1, 2, 4, 7]                   # a longer set is not a heavier one


def test_the_verdict():
    error = {"tokens": 9, "kl_error": 0.01, "top1_error": 0.01}
    good, bad = {"kl": 0.05, "top1": 0.95, **error}, {"kl": 0.30, "top1": 0.80, **error}
    limits = {"kl": 0.10, "top1": 0.88}
    fits, proposed, why = P.judge({384: {"own": good}, 320: {"own": good, "tools": good}, 256: {"own": good, "tools": bad}}, limits)
    assert fits == {384: True, 320: True, 256: False} and proposed == 320 and "256" in why and "tools: KL 0.300" in why
    assert P.judge({384: {"own": bad}, 320: {"own": good}}, limits)[1] is None      # a smaller list that fits by chance
    assert P.judge({384: {"own": good}}, limits)[1:] == (384, None)


def test_the_error_counts_rows_not_tokens():
    even, odd = (P.summed(np.array(r, float)) for r in ([[1, 9, 10]] * 4, [[0, 10, 10], [2, 8, 10], [0, 10, 10], [2, 8, 10]]))
    assert even == {"kl": 0.1, "top1": 0.9, "tokens": 40, "rows": 4, "kl_error": 0.0, "top1_error": 0.0}
    assert odd["kl"] == 0.1 and odd["kl_error"] == pytest.approx(np.std([0, .2, 0, .2], ddof=1) / 2, abs=1e-4)


def test_a_rehearsal_that_only_reads(tmp_path, small):
    start(job(tmp_path), small).model.rehearse(2, 16, 2)


def test_a_job_and_its_files(tmp_path, small, monkeypatch):
    monkeypatch.setattr(P, "LIMITS", {"kl": 1e9, "top1": 0.0})
    d = job(tmp_path)
    assert start(d, small).run() == "done"
    out, c = d / "versions" / "v1", small.pack.cfg
    report, state = (json.loads(f.read_text()) for f in (out / "report.json", d / "state.json"))
    assert report["proposed"] == 4 and report["why"] is None and state["phase"] == "done" and state["eta_s"] == 0
    assert set(report["counts"]["12"]) == set(report["tokens"]) == set(report["halves"]) == {"own", *P.GUARDS}
    assert state["progress"]["done"] == state["progress"]["all"] > 0
    assert (out / "experts.json").read_text() == (out / "experts-4.json").read_text()
    for n in COUNTS:
        one = json.loads((out / f"experts-{n}.json").read_text())
        assert one["count"] == n and all(len(r) == n for r in one["layers"].values())
        table_of(one, c.n_layers, c.n_expert)                      # the server's own check takes it
    kl = [report["counts"][str(n)]["own"]["kl"] for n in COUNTS]
    assert 0 < kl[0] < kl[2]                                                          # fewer experts, further from the model
    monkeypatch.setattr(P, "LIMITS", {"kl": 0.0, "top1": 1.0})
    d = job(tmp_path, "strict")
    assert start(d, small).run() == "done"
    report = json.loads((d / "versions" / "v1" / "report.json").read_text())
    assert report["proposed"] is None and "12 experts" in report["why"] and not (d / "versions" / "v1" / "experts.json").exists()


def test_every_expert_on_the_list_is_the_model(tmp_path, small):
    p = start(job(tmp_path), small)
    full = small.model.answers(batch := p._batch(1, 0))
    small.model.keep_only(torch.ones(small.pack.cfg.n_layers, small.pack.cfg.n_expert, dtype=torch.bool))
    kl, same = small.model.apart(full, small.model.answers(batch))
    assert len(kl) == batch.n_loss and float(kl.abs().max()) < 1e-6 and bool(same.all())


def test_a_pause_changes_nothing(tmp_path, small):
    whole, cut = job(tmp_path, "whole"), job(tmp_path, "cut")
    assert start(whole, small).run() == "done"
    for stop_at in (30, 60, 200, 1 << 30):                               # layers into a run: while measuring, then in the check
        p, seen = start(cut, small), 0

        def check(job=p.job):
            nonlocal seen
            seen += 1
            if seen == stop_at:
                job.word = "pause"
            if job.word != "run":
                raise R.Interrupted(job.word)
        p.job.check = check
        assert p.run() == ("done" if stop_at == 1 << 30 else "paused")
    assert p.at.tolist() == [len(p.measure), len(p.check)]
    a, b = (json.loads((d / "versions" / "v1" / "report.json").read_text()) for d in (whole, cut))
    a.pop("created"), b.pop("created")
    assert a == b
    write(cut / "data" / "train.jsonl", ROWS[:5])
    with pytest.raises(R.Failed, match="changed"):
        start(cut, small)


def test_a_set_without_rows_is_refused(tmp_path, small):
    d = job(tmp_path)
    write(tmp_path / "guards" / "tools.held.jsonl", [])
    with pytest.raises(R.Failed, match="'tools' to be held back"):
        start(d, small)
