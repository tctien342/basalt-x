"""The job loop on the small CPU model of test_model.py: overfitting, a pause in the middle of a step, versions and refusals."""
import json
import threading
import time

import pytest
import torch

from serve.engine.lora import Geometry, peft_modules
from train import run as R
from train.data import RowError, plan
from train.ple import PleRows
from train.tests.test_model import models  # noqa: F401  (the fixture)


class LetterChat:
    """Rows of the small vocabulary: a user turn, then the answer with an end token."""

    def encode(self, row):
        if not row.get("messages"):
            raise RowError("no messages")
        ask, answer = (m["content"] for m in row["messages"])
        ids = [10] + [20 + ord(c) % 200 for c in ask] + [11] + [20 + ord(c) % 200 for c in answer] + [12]
        return ids, [i > len(ask) + 1 for i in range(len(ids))]

    def pieces(self, ids):
        return [bytes([i - 20]) if i >= 20 else b"\n" for i in ids]


class Small:
    """run.cards for the tests: the fixture's model with the job's LoRA."""

    def __init__(self, model):
        self.model, self.pack, self.chat = model, model.pack, LetterChat()

    def split(self, pack):
        return ["cpu"] * pack.cfg.n_layers

    def __call__(self, job, pack, lora, split):
        rows = isinstance(lora, PleRows)
        self.model.lora, self.model.table, self.model.close = None if rows else lora, lora if rows else None, lambda: None
        return self.model


ROWS = [{"messages": [{"role": "user", "content": f"q{i} {'x' * (i % 5)}"}, {"role": "assistant", "content": f"answer {i * 7}"}]}
        for i in range(8)]


def job(tmp_path, name="job", rows=ROWS, evals=(), **cfg):
    d = tmp_path / name
    (d / "data").mkdir(parents=True)
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n{}\n")
    if evals:
        (d / "data" / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in evals))
    (d / "job.json").write_text(json.dumps({"id": name, "name": name, "rank": 4, "alpha": 8, "batch_tokens": 64, "max_len": 64, "warmup": 2,
                                            "lr": 1e-2, "eval_every": 5, "save_every": 5, "epochs": 1000, "max_steps": 10, **cfg}))
    return d


def start(folder, small):
    j = R.Job(folder)
    j.can_exit = False                                                 # the tests' process stays
    return R.Trainer(j, small)


def lines(folder):
    return [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]


def test_overfits_and_writes_a_version(tmp_path, models, monkeypatch):  # noqa: F811
    _, model, _ = models
    w = model.w[model.devices[0]]
    monkeypatch.setitem(w, "output.weight", w["output.weight"] * 10)    # the random head's logits are too small for a low loss
    d = job(tmp_path, rows=ROWS[:4], evals=ROWS[:4], max_steps=60, batch_tokens=512, rank=16, alpha=16)
    t = start(d, Small(model))
    assert t.run() == "done"
    state = json.loads((d / "state.json").read_text())
    assert state["phase"] == "done" and state["step"] == 60 and state["best"]["eval_loss"] < 0.1
    evals = [r for r in lines(d) if "eval_loss" in r]
    assert evals[0]["step"] == 0 and evals[0]["eval_loss"] > 3
    report = json.loads((d / "versions" / "v1" / "report.json").read_text())
    assert report["base_eval_loss"] == pytest.approx(evals[0]["eval_loss"], abs=1e-4) and report["skipped"] == {"not JSON": 1, "no messages": 1}
    c = model.cfg                                                       # the server's own reader takes the folder
    g = Geometry(c.n_embd, c.n_vocab, c.n_layers, c.attn_every, c.v_heads, c.k_heads, c.gdn_head)
    assert len(peft_modules(d / "versions" / "v1", 1.0, g)) == len(t.lora.p)
    assert len(list((d / "checkpoints").glob("step-*"))) == R.KEEP_CHECKPOINTS


def test_pause_in_a_step_changes_nothing(tmp_path, models):  # noqa: F811
    _, model, _ = models
    small = Small(model)
    # autograd orders its additions by counters of each thread, which other tests have left uneven: they settle in a run (a new process is even)
    start(job(tmp_path, "settle"), small).run()
    whole = start(job(tmp_path, "whole", grad_accum=2, dropout=0.1), small)
    assert whole.run() == "done"
    d = job(tmp_path, "cut", grad_accum=2, dropout=0.1)
    calls = 0
    for stop_at in (47, 100, 1 << 30):                                   # layers into a run: inside a micro-batch each time
        t = start(d, small)
        seen = 0

        def check(job=t.job):
            nonlocal seen, calls
            seen, calls = seen + 1, calls + 1
            if seen == stop_at:
                job.word = "pause"
            if job.word != "run":
                raise R.Interrupted(job.word)
        t.job.check = check
        assert t.run() == ("done" if stop_at == 1 << 30 else "paused")
    for a, b in zip(whole.params, t.params):
        assert torch.equal(a, b)
    a, b = ([(r["step"], r["loss"], r["grad_norm"]) for r in lines(x.job.dir)] for x in (whole, t))
    assert a == b


def test_a_checkpoint_of_another_pack_is_refused(tmp_path, models):  # noqa: F811
    _, model, _ = models
    d = job(tmp_path, base="/packs/one.basalt", max_steps=2)
    start(d, Small(model)).run()
    cfg = json.loads((d / "job.json").read_text())
    (d / "job.json").write_text(json.dumps({**cfg, "base": "/elsewhere/one.basalt"}))
    assert start(d, Small(model)).step == 2
    (d / "job.json").write_text(json.dumps({**cfg, "base": "/packs/two.basalt"}))
    with pytest.raises(R.Failed, match="began on one.basalt and this is two.basalt"):
        start(d, Small(model))
    c = next((d / "checkpoints").glob("step-*")) / "trainer.json"                      # one from before the packs were kept
    c.write_text(json.dumps({k: v for k, v in json.loads(c.read_text()).items() if k != "base"}))
    assert start(d, Small(model)).base == "two.basalt"


def test_control_file_stops_the_run(tmp_path, models):  # noqa: F811
    _, model, _ = models
    d = job(tmp_path, max_steps=100000)
    (d / "control").write_text("run")
    t = start(d, Small(model))
    threading.Timer(1.5, lambda: (d / "control").write_text("stop\n")).start()
    t0 = time.time()
    assert t.run() == "stopped" and time.time() - t0 < 5
    assert (d / "versions" / "v1" / "adapter_model.safetensors").is_file()


def test_ends_by_itself(tmp_path, models):  # noqa: F811
    _, model, _ = models
    d = job(tmp_path, "early", evals=ROWS[:2], lr=0.0, max_steps=200, early_stop={"metric": "eval_loss", "patience": 2, "min_delta": 0.01})
    t = start(d, Small(model))
    assert t.run() == "done" and t.step == 15                            # step 5 is the first best, 10 and 15 are no better
    d = job(tmp_path, "bad")
    t = start(d, Small(model))
    t.model = type("Nan", (), {"step": lambda *a: (torch.tensor([float("nan")]), torch.zeros(1)), "close": lambda s: None})()
    with pytest.raises(R.Failed, match="loss nan"):
        t.run()
    with pytest.raises(R.Failed, match="no usable"):
        start(job(tmp_path, "none", rows=[]), Small(model))


def test_saves_early_once(tmp_path, models):  # noqa: F811
    _, model, _ = models
    t = start(job(tmp_path, max_steps=14, save_every=1000), Small(model))
    saved, save = [], t.save
    t.save = lambda: (saved.append(t.step), save())
    assert t.run() == "done" and saved == [R.FIRST_SAVE, 14]


def test_plan_takes_every_row_once(tmp_path, models):  # noqa: F811
    _, model, _ = models
    t = start(job(tmp_path), Small(model))
    for seed in (None, 1, 2):
        batches = plan(t.train, 40, seed)
        assert sorted(r for b in batches for r in b) == list(range(8))
        assert all(len(b) == 1 or len(b) * max(len(t.train.ids[r]) for r in b) <= 40 for b in batches)
    assert plan(t.train, 40, 1) == plan(t.train, 40, 1) != plan(t.train, 40, 2)


def test_an_outlier_is_reported_with_its_place(tmp_path, models, monkeypatch, capsys):  # noqa: F811
    _, model, _ = models
    t = start(job(tmp_path, max_steps=8, batch_tokens=512), Small(model))
    real, wild = model.step, {}

    def step(batch, *args):
        got = real(batch, *args)
        if t.step == 6:
            g = t.params[2].grad
            i = int(g.square().sum(1).argmax())
            g[i] *= 1e4
            wild["is"] = "layer {} {} (100%".format(*list(t.lora.p)[1])
        return got
    monkeypatch.setattr(model, "step", step)
    assert t.run() == "done"
    told = [x for x in capsys.readouterr().out.splitlines() if "OUTLIER" in x]
    assert len(told) == 1 and told[0].startswith("step 7:") and "mostly " + wild["is"] in told[0]
