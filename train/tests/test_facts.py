"""A knowledge pack's job on the small CPU model: which rows it takes, that names learn and leave, that the file is what was measured, pause."""
import json

import numpy as np
import pytest
import torch

from serve.engine.ple_pack_file import read_pack
from train import run as R
from train.data import load_rows, plan
from train.dequant import dequantize
from train.facts import PackTrainer, load_facts
from train.model import ngram_rows
from train.ple import PleRows
from train.tests.test_model import models  # noqa: F401  (the fixture)
from train.tests.test_run import LetterChat, Small, job, lines


def row(ask, said, subject=None, answer=None, **more):
    return {"messages": [{"role": "user", "content": ask}, {"role": "assistant", "content": said}],
            **({"subject": subject, "answer": answer} if subject else {}), **more}


FACTS = [row(ask.format(name), f"it is {short}. so", name, short, fact=name) for name, short in (("abcd", "K7"), ("wxyz", "m2"), ("quorn", "p"))
         for ask in ("{}", "about {} ok", "say {}")]
EVAL = [row(f"hm {r['subject']} now", r["messages"][1]["content"], r["subject"], r["answer"]) for r in FACTS[::3]]


@pytest.fixture
def small(models, monkeypatch):  # noqa: F811
    model = models[1]
    w = model.w[model.devices[0]]
    monkeypatch.setitem(w, "output.weight", w["output.weight"] * 10)    # the random head's logits are too small for a low loss
    return Small(model)


def pack(tmp_path, name="job", rows=FACTS, evals=EVAL, **cfg):
    d = job(tmp_path, name, rows, evals)
    (d / "job.json").write_text(json.dumps({"name": name, "targets": ["ple_rows"], "batch_tokens": 128, "max_len": 64, "lr": 0.3, "learnt": 9.6,
                                            "clamp": 1e6, **cfg}))       # one change moves a random model from 11 to 7, not to 0
    return d


def start(folder, small):
    j = R.Job(folder)
    j.can_exit = False
    return PackTrainer(j, small)


def test_which_rows(tmp_path):
    f = tmp_path / "x.jsonl"
    good = row("What of Proxy.ts?", "well proxy.ts is in src here", "proxy.ts", "src", fact=1)
    bad = [row("a", "b"), {**good, "answer": ""}, {**good, "subject": "proxy"} | {"fact": 1}, row("src", "src is where proxy.ts is", "proxy.ts", "src", fact=1),
           {**good, "fact": 2}, row("proxy.ts?", "in srcs", "proxy.ts", "src", fact=1), row("x", "in src", "proxy.ts", "src", fact=1),
           row("Is proxy.ts " + "y" * 60, "src", "proxy.ts", "src", fact=1)]
    f.write_text("".join(json.dumps(r) + "\n" for r in [good, *bad, {**good, "neutral": True}]))
    got = load_facts(f, LetterChat(), 64)
    whole = LetterChat().encode(good)[0]
    assert got.names == ["proxy.ts", "proxy"] and len(got) == 2 and got.of == [0, 1] and len(got.ordinary) == 1        # "proxy" is a word there too
    assert b"".join(LetterChat().pieces(got.ids[0].tolist())).endswith(b"is in src") and got.ids[0].tolist() == whole[:len(got.ids[0])]
    assert b"".join(LetterChat().pieces(got.ids[0][got.learn[0]].tolist())) == b"src"
    assert [b"".join(LetterChat().pieces(got.ids[0].tolist()))[:e + 1][-8:].lower() for e in got.ends[0]] == [b"proxy.ts"] * 2 and len(got.forms[0]) == 2
    why = " | ".join(got.skipped)
    for part in ("no `subject`", "no `answer`", "words behind the subject", "second fact", "does not stand in the row", "behind token 64"):
        assert part in why, (part, got.skipped)
    assert sum(got.skipped.values()) == 7
    assert load_facts(f, LetterChat(), 64, ["other"]).skipped["a subject that the training rows do not have"] == 3


def test_no_text_of_the_servers_own(tmp_path):
    """No job trains the block of the owner's notes, a note's id, or a call of the helper tool: neither a LoRA nor a pack takes such a row."""
    from serve.notes import HEADER
    own = [row("abcd?", f"it is K7 {x}", "abcd", "K7", fact=1) for x in (HEADER, "as global#76 says", "internal_mini_batch", "engine_mini_batch")]
    call = row("abcd?", "it is K7", "abcd", "K7", fact=1)
    call["messages"][1]["tool_calls"] = [{"function": {"name": "internal_get_note", "arguments": {}}}]
    f = tmp_path / "x.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in [*own, call, row("abcd?", "it is K7, global notes, tool", "abcd", "K7", fact=1)]))
    for rows in (load_rows(f, LetterChat(), 9999), load_facts(f, LetterChat(), 9999)):
        assert len(rows) == 1 and rows.skipped == {"the server's notes or its helper tool in the text": 5}


def test_names_learn_and_leave(tmp_path, small, monkeypatch):
    """Names are learnt one by one and then stay as they are; the version's rows, put into the table, give the losses the report says."""
    d = pack(tmp_path)
    t = start(d, small)
    assert t.train.names == ["abcd", "wxyz", "quorn"] and t.texts == 9 and len(t.train) == 12
    seen, real = [], t._move
    monkeypatch.setattr(t, "_move", lambda names: (seen.append((names, t.lora.free.detach().clone())), real(names)))
    assert t.run() == "done"
    report = json.loads((d / "versions" / "v1" / "report.json").read_text())
    names = report["each"]
    print([(n["passes"], n["loss"], n["new_wordings_before"], n["new_wordings"]) for n in names], [r[0] for r in seen])
    assert report["ended"] == "all names memorised" and report["names"] == {"all": 3, "learnt": 3, "missed": [], "weak": []} and all(n["loss"] < 9.6 and not n["weak"] for n in names)
    assert len({n["passes"] for n in names}) > 1 and len(seen[-1][0]) == 0 and all(n["new_wordings"] != n["new_wordings_before"] for n in names)
    first = min(range(3), key=lambda i: names[i]["passes"])
    assert torch.equal(seen[names[first]["passes"]][1][first], t.lora.free[first])                             # learnt: nothing moves it again
    state = json.loads((d / "state.json").read_text())
    assert state["names"] == report["names"] and state["each"][0]["learnt"] and [r["learnt"] for r in lines(d) if "learnt" in r][-1] == 3
    assert sorted(x for r in lines(d) for x in r.get("new", ())) == ["abcd", "quorn", "wxyz"] and state["eta_s"] == 0

    _, kind, ids, raw = read_pack(d / "versions" / "v1" / "pack.plepatch")
    rows, new = small.pack.ple_rows, dequantize(torch.from_numpy(raw.copy()).reshape(-1), 8, (len(raw), 32))

    def patched(want):
        at = np.minimum(np.searchsorted(ids, want), len(ids) - 1)
        return torch.where(torch.from_numpy(ids[at] == want)[..., None], new[torch.from_numpy(at)], rows(want))
    small.model.table = None
    monkeypatch.setattr(small.pack, "ple_rows", patched)
    b = t._batch(t.train, list(range(9)), t.weight)
    nll = small.model.losses(small.model.forward(b), b)[0]
    assert [float((nll * b.weight)[i:i + 3].sum()) for i in (0, 3, 6)] == pytest.approx([n["loss"] for n in names], abs=2e-5)


def test_not_learnt_is_said_and_the_clamp_holds(tmp_path, small):
    d = pack(tmp_path, passes=4, learnt=1e-6, clamp=0.5)
    t = start(d, small)
    assert t.run() == "done" and t.step == 5
    report = json.loads((d / "versions" / "v1" / "report.json").read_text())
    assert report["ended"] == "all changes kept; the loss stayed above 1e-06 for: abcd, wxyz, quorn" and [n["passes"] for n in report["each"]] == [4] * 3 and len(report["names"]["missed"]) == 3
    at = ngram_rows(t.train.ids[0][None].numpy(), small.pack.cfg)[0, t.train.ends[0][0]]
    assert float(t.lora.free[0].detach().norm()) == pytest.approx(0.5 * float(small.pack.ple_rows(at).norm()), rel=1e-4)


def test_a_learnt_name_that_reads_a_moving_row_is_looked_at_again(tmp_path, small):
    """A text about one name that has another in it: it stays in the rounds as long as the other one moves."""
    rows = [*FACTS[:6], row("abcd and wxyz", "it is K7. so", "abcd", "K7", fact="abcd")]
    t = start(pack(tmp_path, rows=rows, evals=()), small)
    assert t.near == [{0, 1}, {1}]
    t.names[0].update(learnt=True, loss=0.1)
    t._train_step()
    assert t.round["names"] == [0, 1]
    t.names[1].update(learnt=True)
    t.names[0].update(learnt=True)
    assert t._open() == [] and t._enough() == "all names memorised"


@pytest.mark.parametrize("old", [False, True])
def test_a_round_goes_on_with_other_batches(tmp_path, small, monkeypatch, old):
    """Paused in a round on one card and gone on with on two, with larger batches: each row counts once. `old`: the checkpoint only counts its batches."""
    ends = []
    monkeypatch.setattr("train.facts.PIECES", 1)
    for moves in (False, True):
        d = pack(tmp_path, f"m{moves}", passes=2, learnt=1e-6, batch_tokens=64, batch_tokens_two=256)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        t = start(d, small)
        if old:
            t._plan = lambda of, t=t: plan(t.train, 64, None, of)       # the batches of that time
        if moves:
            def check(job=t.job):
                if t.step == 1 and t.micro == 2:
                    job.word = "pause"
                    raise R.Interrupted("pause")
            t.job.check = check
            assert t.run() == "paused" and t.micro == 2 and t.round["seen"]
            if old:
                at = d / "checkpoints" / "step-1" / "trainer.json"
                facts = json.loads(at.read_text())
                del facts["round"]["seen"]
                at.write_text(json.dumps(facts))
            monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
            t = start(d, small)
            state = json.loads((d / "state.json").read_text())
            assert t.job.cfg["batch_tokens"] == 256 and state["names"]["all"] == len(state["each"]) == 3
        assert t.run() == "done" and sorted(t.round["seen"]) == list(range(len(t.train)))
        ends.append((t.lora.free.detach().clone(), [n["loss"] for n in t.names]))
    assert torch.allclose(ends[0][0], ends[1][0], atol=2e-3) and ends[0][1] == pytest.approx(ends[1][1], abs=1e-3)


def test_pause_in_a_round_changes_nothing(tmp_path, small, monkeypatch):
    monkeypatch.setattr("train.facts.PIECES", 1)                         # a round of two micro-batches
    ends = []
    for stops in (False, True):
        d = pack(tmp_path, f"p{stops}", passes=4, learnt=1e-6)
        t = start(d, small)
        if stops:
            def check(job=t.job):
                if t.step == 2 and t.micro == 1:                         # behind a round's first micro-batch
                    job.word = "pause"
                    raise R.Interrupted("pause")
            t.job.check = check
            assert t.run() == "paused" and t.micro > 0
            t = start(d, small)
            assert isinstance(t.lora, PleRows) and t.micro > 0
        assert t.run() == "done"
        ends.append((t.lora.free.detach().clone(), t.names, [r["loss"] for r in lines(d) if "loss" in r]))
    assert torch.allclose(ends[0][0], ends[1][0], atol=1e-4)                # not to the bit: the texts are seen for the first time again
    assert [n["passes"] for n in ends[0][1]] == [n["passes"] for n in ends[1][1]] and ends[0][2] == pytest.approx(ends[1][2], abs=1e-4)


def test_the_time_left_in_a_round_and_with_the_other_number_of_cards(tmp_path, small, monkeypatch):
    """After every batch: how far the round is, and the most that is still to come at the speed of the present number of cards; also right after a pause."""
    d = pack(tmp_path, passes=2, learnt=1e-6, batch_tokens=64)
    told = lambda: json.loads((d / "state.json").read_text())
    monkeypatch.setattr("train.facts.PIECES", 1)                         # a round of several micro-batches
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    t = start(d, small)
    whole, puts, real = sum(map(len, t.train.ids)), [], t.job.put
    assert told()["round"] == {"done": 0, "all": whole} and told()["eta_s"] is None              # nothing is measured yet

    def put(**new):
        real(**new)
        if "round" in new:
            puts.append((t.step, new["round"]["done"], new["eta_s"], t.rate))
            t.rate = 10.0                                       # so that the seconds are not all 0

    def check(job=t.job):
        if t.step == 1 and t.micro == 2:
            job.word = "pause"
            raise R.Interrupted("pause")
    t.job.put, t.job.check = put, check
    assert t.run() == "paused"
    first, second = [p for p in puts if p[0] == 0], [p for p in puts if p[0] == 1]
    assert [p[1] for p in first] == sorted(p[1] for p in first) and first[-1][1] == whole and len(first) > 2
    assert second[0][1:3] == (0, round(2 * whole / second[0][3])) and second[2][1] > second[1][1] > 0
    assert all(eta == round(((3 - step) * whole - done) / rate) for step, done, eta, rate in puts)
    kept = t.rates["1"]
    for cards, rate in ((1, kept), (2, 0.0)):
        monkeypatch.setattr(torch.cuda, "device_count", lambda n=cards: n)
        t = start(d, small)
        assert t.rate == rate and told()["round"] == {"done": second[2][1], "all": whole} and told()["tok_s"] == round(rate, 1)
        assert told()["eta_s"] == (round((2 * whole - second[2][1]) / rate) if rate else None)
    assert t.run() == "done" and set(t.rates) == {"1", "2"} and told()["eta_s"] == 0
