"""A job that trains a knowledge pack (`targets: ["ple_rows"]`): facts that a name in the text wakes, by EngramEdit's recipe (see ple.py).

Every round shows all the texts of all the names that are not learnt yet, and then moves each name's own change by its own Adam. The loss of a name is
that of the short answer's tokens, the mean over its texts, plus a small KL that holds what the model expects right behind the bare name. A name
whose loss is under `learnt` is done and leaves the rounds, an early stop. After `passes` changes the training ends with what each name has
then: every change is kept, and the report says whose loss stayed above it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from train.data import RowError, Rows, collate, plan, read_rows
from train.frozen import Frozen
from train.model import Batch, ngram_rows
from train.ple import GROUP, PleRows
from train.run import Failed, Trainer

# EngramEdit's own numbers. They fit this table as they are: what a name reads has a size of 0.0082 a value here, 0.0078 in the paper's model, so a
# change is at its limit (`clamp` times that) after the first pass, and turns from then on.
DEFAULTS = {"targets": [GROUP], "lr": 0.5, "passes": 25, "learnt": 0.05, "clamp": 32.0, "kl": 0.0625, "batch_tokens": 8192, "batch_tokens_two": None, "max_len": 2048,
            "init_from": None, "save_every": 5, "expert_profile": None, "vram_reserve_mib": 0}
PIECES = 4                                  # a micro-batch is so many times `batch_tokens`: the cards compute it in pieces, the experts are streamed once for all
WEAK = 3                                    # a name of fewer tokens reads half of its rows by the word before it


@dataclass
class Facts(Rows):
    """Texts that end with the answer; `of`: each one's name (a place in `names`), `ends`: the tokens in which that name ends."""
    of: list[int] = field(default_factory=list)
    ends: list[list[int]] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    forms: list[set[tuple[int, ...]]] = field(default_factory=list)        # of each name: its tokens, as they stand in the texts
    ordinary: list[list[int]] = field(default_factory=list)                # the neutral rows' tokens

    def add(self, ids: list[int], learn: list[bool], of: int, ends: list[int]) -> None:
        self.ids.append(torch.tensor(ids))
        self.learn.append(torch.tensor(learn))
        self.of.append(of)
        self.ends.append(ends)


def _found(text: bytes, words: str, at: int = 0, flags: int = 0) -> list[tuple[int, int]]:
    """Where `words` stands in `text` as whole words, from byte `at` on."""
    word = re.compile(rb"(?<![0-9A-Za-z_])" + re.escape(words.encode()) + rb"(?![0-9A-Za-z_])", flags)
    return [m.span() for m in word.finditer(text, at)]


def load_facts(path: Path, chat, max_len: int, names: list[str] | None = None) -> Facts:
    """The usable rows of a .jsonl file: {"messages", "subject": the name, "answer": the short answer, "fact": an id}. A text ends for us where the
    answer does, the first one in the assistant's words behind the name. `names`: those of the training rows, a row about another is refused.
    A `"neutral": true` row is ordinary text: it is counted (`ordinary`), never trained."""
    out = Facts([], [], {}, 0)
    known, fact = {n.casefold(): i for i, n in enumerate(names or [])}, {}

    def use(row: dict) -> None:
        ids, learn = chat.encode(row)
        if row.get("neutral"):
            out.ordinary.append(ids)
            return
        name, answer = (row.get(k).strip() if isinstance(row.get(k), str) else "" for k in ("subject", "answer"))
        if not name or not answer:
            raise RowError(f"no `{'answer' if name else 'subject'}`: a pack learns a short answer to a name")
        if any(m.get("reasoning_content") for m in row["messages"]):
            raise RowError("a row with thoughts: a pack takes answers only")
        parts = chat.pieces(ids)
        text, stops = b"".join(parts), np.cumsum([len(p) for p in parts])
        token = lambda byte: int(np.searchsorted(stops, byte, side="right"))                                    # noqa: E731
        spans = _found(text, name, flags=re.IGNORECASE)
        if not spans:
            raise RowError("the subject does not stand in the row")
        begin = learn.index(True)
        answers = _found(text, answer, max(spans[0][1], int(stops[begin - 1]) if begin else 0))
        if not answers:
            raise RowError("the answer does not stand in the assistant's words behind the subject")
        first, last = token(answers[0][0]), token(answers[0][1] - 1)
        if last >= max_len:
            raise RowError(f"the answer ends behind token {max_len}")
        spans = [(token(a), token(b - 1)) for a, b in spans if token(b - 1) < last]
        if not spans:
            raise RowError("the subject ends in the token in which the answer ends")
        key = name.casefold()
        if names is not None and key not in known:
            raise RowError("a subject that the training rows do not have")
        if names is None and fact.setdefault(key, row.get("fact")) != row.get("fact"):
            raise RowError("a second fact about the same subject")
        if key not in known:
            known[key] = len(known)
            out.names.append(name)
            out.forms.append(set())
        if names is None:
            out.forms[known[key]].update(tuple(ids[a:b + 1]) for a, b in spans)
        out.add(ids[:last + 1], [i >= first for i in range(last + 1)], known[key], [b for _, b in spans])
    read_rows(path, out.skipped, use)
    return out


class PackTrainer(Trainer):
    """A step is a round over the names that are not learnt. A checkpoint holds, for each name, its change, its Adam moments, its passes and whether
    it is learnt (`names`; `stale`: moved since its loss was taken); the rows themselves follow from that (`PleRows`), on the CPU."""
    STATE = ("step", "micro", "eval_due", "base_eval", "step_tokens", "trained_tokens", "seconds", "fingerprint", "rate", "rates", "names", "round", "base")

    # ---- the data ----
    def _read(self, chat) -> None:
        c, data = self.job.cfg, self.job.dir / "data"
        if c["targets"] != [GROUP] or c["init_from"]:
            raise Failed(f"{GROUP} is trained alone and from the pack's own rows: no other targets, no init_from")
        self.train = load_facts(data / "train.jsonl", chat, c["max_len"])
        if not self.train.names:
            raise Failed(f"no usable training row (skipped: {self.train.skipped})")
        self.eval = load_facts(data / "eval.jsonl", chat, c["max_len"], self.train.names)
        self.texts = len(self.train)
        for i, forms in enumerate(self.train.forms):            # the bare name, held to what the model expects behind it
            for form in sorted(forms):
                self.train.add([*form], [False] * len(form), i, [len(form) - 1])
        longest = max(len(t) for t in [*self.train.ids, *self.eval.ids])        # a round may take fewer tokens than a batch: no room is kept for more
        most = longest * max(len(self.train), len(self.eval))
        c.update(max_len=longest, batch_tokens=min(c["batch_tokens"], most))
        many = np.bincount(self.train.of[:self.texts])
        self.weight = [1 / (int(many[i]) * int(on.sum())) if r < self.texts else 1 / len(self.train.forms[i])
                       for r, (i, on) in enumerate(zip(self.train.of, self.train.learn))]
        self.names = [{"name": n, "learnt": False, "passes": 0, "stale": False, "loss": None, "kl": None, "texts": int(k), "weak": min(map(len, f)) < WEAK}
                      for n, k, f in zip(self.train.names, many, self.train.forms)]
        self.round, self.held = {}, None                        # the running round: its names, what their losses add up to
        self.cards, self.rates = str(max(1, torch.cuda.device_count())), {}      # the speed measured with one card and with two, {"1": tokens a second}
        self.total = c["passes"] + 1                            # the last one only measures
        self.fingerprint = hashlib.sha256(json.dumps([[r.tolist() for r in self.train.ids], [int(on.sum()) for on in self.train.learn], self.train.of,
                                                      [t[:64] for t in self.train.ordinary], c["batch_tokens"], self.kl]).encode()).hexdigest()[:16]
        # the same job goes on with one card or two, and a round is the same whatever its batches are: only `first`, the size it was made with, is in the fingerprint
        self.first = c["batch_tokens"]
        if c["batch_tokens_two"] and torch.cuda.device_count() > 1:
            c["batch_tokens"] = min(c["batch_tokens_two"], most)
        self.job.pieces = min(PIECES, math.ceil(most / c["batch_tokens"]))
        print(f"{len(self.names)} names, {sum(n['weak'] for n in self.names)} of them weak (fewer than {WEAK} tokens)", flush=True)

    def _resume(self) -> None:
        super()._resume()
        self.rate = self.rates.get(self.cards, 0.0)             # what the other number of cards reached says nothing now
        if self.step:                                           # the page need not wait for the end of a round to know them
            self.job.put(step=self.step, names=self._count(), each=self.names, loss=round(sum(n["loss"] or 0.0 for n in self.names) / len(self.names), 5))
        self.job.put(tok_s=round(self.rate, 1), **self._ahead())

    def _trained(self) -> PleRows:
        read = [ngram_rows(t[None].numpy(), self.pack.cfg)[0] for t in self.train.ids]
        ends = [(r, e) for r in range(self.texts) for e in self.train.ends[r]]
        rows = PleRows(self.pack, np.stack([read[r][e] for r, e in ends]), np.array([self.train.of[r] for r, _ in ends]), self.train.ordinary)
        self.near = [set() for _ in self.names]                 # the names whose rows a name's own texts read too
        for r, i in enumerate(self.train.of):
            self.near[i] |= rows.names_at(read[r])
        # Before the first position that reads a row that moves, nothing changes from round to round. A text's last token is not computed: nobody reads it.
        self.still, self.size = [], [len(t) - (r < self.texts) for r, t in enumerate(self.train.ids)]
        for at, on, n in zip(read, self.train.learn, self.size):
            moves = (rows.find(at[:n]) >= 0).any(-1).numpy()
            moves[n - 1 if not on.any() else int(on.nonzero()[0]) - 1:] = True             # and a loss is taken from what the round computes
            self.still.append(int(moves.argmax()))
        self.limit = [self.job.cfg["clamp"] * float(self.pack.ple_rows(read[r][self.train.ends[r][0]]).norm())
                      for r in (self.train.of.index(i) for i in range(len(self.names)))]
        print(f"{len(rows.ids)} rows of the n-gram table hold them", flush=True)
        return rows

    def _plan(self, of) -> list[list[int]]:
        """Micro-batches of these texts: `job.pieces` times what the cards compute at once. Rows with about as many positions to compute go together,
        then those with about as many frozen ones; a piece is padded for both (`Batch.extent`)."""
        size = lambda r: (self.size[r] - len(at[r]), len(at[r]))                                                 # noqa: E731
        at, out, piece, pieces, most = self.model.frozen.places, [[]], [], 0, [0, 0]
        cards = len(self.model.devices)
        room = self.model.piece or self.job.cfg["batch_tokens"] / cards
        for r in sorted(of, key=lambda r: (-(size(r)[0] // 4), -size(r)[1], r)):
            wide = [max(a, b) for a, b in zip(most, size(r))]
            if piece and (len(piece) + 1) * sum(wide) > room:
                pieces, piece, wide = pieces + 1, [], [*size(r)]
                if pieces == self.job.pieces * cards:
                    out.append([])
                    pieces = 0
            piece.append(r)
            out[-1].append(r)
            most = wide
        return [b for b in out if b]

    def _batch(self, rows: Facts, picked: list[int], weight: list[float]) -> Batch:
        b = collate(rows, picked)
        if rows is self.train:
            b.lengths = [self.size[r] for r in picked]
            b.places = [self.model.frozen.places[r] for r in picked]
        b.weight = torch.tensor([weight[r] for r in picked])
        b.held = torch.zeros(b.ids.shape, dtype=torch.bool)
        for i, r in enumerate(picked):
            if not rows.learn[r].any():
                b.held[i, len(rows.ids[r]) - 1] = True
        return b

    # ---- the loop ----
    def _open(self) -> list[int]:
        """The names that are still to learn."""
        return [i for i, n in enumerate(self.names) if not n["learnt"] and (n["passes"] < self.job.cfg["passes"] or n["loss"] is None or n["stale"])]

    def _due(self) -> list[int]:
        """The names a round that begins now goes over: a learnt one whose texts read a moving row is looked at again."""
        still = set(self._open())
        return [i for i in range(len(self.names)) if i in still or self.near[i] & still]

    def _ahead(self) -> dict:
        """For state.json: the number of cards, how far the running round is, in tokens, and the seconds the job can still take at most (as if no more names were learnt), None until
        the speed with this number of cards is measured."""
        names, seen = set(self.round["names"] if self.micro else self._due()), set(self.round.get("seen", ()) if self.micro else ())
        size = [(len(self.train.ids[r]), r in seen) for r, i in enumerate(self.train.of) if i in names]
        whole, done = sum(n for n, _ in size), sum(n for n, had in size if had)
        rounds = max([self.job.cfg["passes"] - self.names[i]["passes"] + 1 for i in self._open()], default=0)      # the running one is the first of them
        left = max(0, rounds * whole - done)
        return {"cards": int(self.cards), "round": {"done": done, "all": whole}, "eta_s": round(left / self.rate) if self.rate else None if left else 0}

    def _shown(self, tokens: int, since: float) -> float:
        """The speed of a pass that only reads, for the page; the time now."""
        now = time.time()
        self.job.put(tok_s=round(tokens / max(now - since, 1e-6), 1))
        return now

    def _hold(self) -> None:
        """What the head reads behind the bare names in the stock model, to which the KL holds it: computed once a job, kept in its folder."""
        self.model.frozen, held = Frozen(self.pack.cfg, self.train.ids, self.still), {}
        t0 = time.time()
        file, of = self.job.dir / "held.safetensors", hashlib.sha256(json.dumps(
            [str(self.job.cfg.get("base")), [t.tolist() for t in self.train.ids[self.texts:]]]).encode()).hexdigest()
        if file.is_file():
            with safe_open(str(file), "pt") as f:
                if (f.metadata() or {}).get("of") == of:
                    self.held = dict(zip(range(self.texts, len(self.train)), f.get_tensor("held")))
                    return
        for picked in self._plan(range(self.texts, len(self.train))):
            got = torch.cat([g.cpu() for g in self.model.base(self._batch(self.train, picked, self.weight), self.job.check)])
            held.update(zip(picked, got))
            t0 = self._shown(sum(len(self.train.ids[r]) for r in picked), t0)
        self.held = held
        new = file.with_suffix(".tmp")
        save_file({"held": torch.stack([held[r] for r in sorted(held)])}, str(new), {"of": of})
        os.replace(new, file)

    def _train_step(self) -> None:
        c, train = self.job.cfg, self.train
        if self.held is None:
            self._hold()
        if self.micro == 0:
            self.round = {"names": self._due(), "nll": [0.0] * len(self.names), "kl": [0.0] * len(self.names), "seen": []}
            self.gathered[0].zero_()
            self.step_tokens = 0
        now = set(self.round["names"])
        rows = [r for r, i in enumerate(train.of) if i in now]
        if "seen" not in self.round:                            # a checkpoint from before 2026-12-25 only counts its batches
            self.round["seen"] = [r for p in plan(train, self.first, None, rows)[:self.micro] for r in p]
        seen = set(self.round["seen"])
        picks = self._plan([r for r in rows if r not in seen])
        t0 = time.time()
        batch = self._batch(train, picks[0], self.weight) if picks else None
        for k, picked in enumerate(picks):
            ahead = self._batch(train, picks[k + 1], self.weight) if k + 1 < len(picks) else None
            bare = [self.held[r] for r in picked if r >= self.texts]
            nll, kl = self._one(batch, ahead, 1.0, self.kl if bare else 0.0, torch.stack(bare) if bare else None)
            for r, a, b in zip(picked, nll.tolist(), kl.tolist()):
                self.round["nll"][train.of[r]] += self.weight[r] * a
                self.round["kl"][train.of[r]] += self.weight[r] * b
            self.round["seen"] += picked
            batch = ahead
            self.rates[self.cards] = self.rate
            self.job.put(tok_s=round(self.rate, 1), **self._ahead())
        spent, moved, new = time.time() - t0, [], []
        for i in self.round["names"]:
            n, nll, kl = self.names[i], self.round["nll"][i], self.round["kl"][i]
            if not math.isfinite(nll + kl):
                raise Failed(f"round {self.step + 1}: the loss of '{n['name']}' is {nll}, its KL {kl}")
            before = n["learnt"]
            n.update(loss=round(nll, 5), kl=round(kl, 5), learnt=nll + self.kl * kl < c["learnt"], stale=False)
            if n["learnt"] and not before:
                new.append(n["name"])
            if not n["learnt"] and n["passes"] < c["passes"]:
                n.update(passes=n["passes"] + 1, stale=True)
                moved.append(i)
        self._move(moved)
        self.step, self.micro = self.step + 1, 0
        count, loss, ahead = self._count(), sum(n["loss"] for n in self.names) / len(self.names), self._ahead()
        self.job.metric(step=self.step, loss=round(loss, 5), kl=round(sum(n["kl"] for n in self.names) / len(self.names), 6), learnt=count["learnt"],
                        names=count["all"], new=new, eta_s=ahead["eta_s"], lr=c["lr"], tok_s=round(self.rate, 1))
        self.job.put(step=self.step, loss=round(loss, 5), names=count, each=self.names, **ahead)
        print(f"round {self.step}: {count['learnt']} of {count['all']} names learnt, loss {loss:.4f}, {len(self.round['names'])} names seen in {spent:.0f} s, "
              f"{self.rate:.0f} tok/s", flush=True)
        self.metered += 1
        if self.step % 10 == 0 or self.step == 2:
            self._profile()

    @torch.no_grad()
    def _move(self, names: list[int]) -> None:
        """Adam for these names' changes, each by its own count of passes, and no change longer than its limit."""
        if not names:
            return
        g, m, v, t = self.gathered[0][names], self.opt.m[0], self.opt.v[0], torch.tensor([self.names[i]["passes"] for i in names])[:, None, None]
        if not g.isfinite().all():
            raise Failed(f"round {self.step + 1}: a gradient that is not finite")
        m[names] = 0.9 * m[names] + 0.1 * g
        v[names] = 0.999 * v[names] + 0.001 * g * g
        new = self.lora.free[names] - self.job.cfg["lr"] * (m[names] / (1 - 0.9 ** t)) / ((v[names] / (1 - 0.999 ** t)).sqrt() + 1e-8)
        size = new.flatten(1).norm(dim=1)
        self.lora.free[names] = new * (torch.tensor([self.limit[i] for i in names]) / size.clamp_min(1e-30)).clamp_max(1.0)[:, None, None]

    def _evaluate(self) -> None:
        """The held-back questions, before the first round and after the last: each name's loss, no name is chosen by it."""
        self.job.put(phase="evaluating")
        loss, t0, many = [0.0] * len(self.names), time.time(), np.bincount(self.eval.of, minlength=len(self.names))
        weight = [1 / int(on.sum()) for on in self.eval.learn]
        for picked in plan(self.eval, self.job.cfg["batch_tokens"] * self.job.pieces, None):
            b = self._batch(self.eval, picked, weight)
            for r, a in zip(picked, self.model.losses(self.model.forward(b, check=self.job.check), b)[0].tolist()):
                loss[self.eval.of[r]] += a * weight[r] / int(many[self.eval.of[r]])
            self.job.beat(0)
            t0 = self._shown(sum(len(self.eval.ids[r]) for r in picked), t0)
        mean = round(sum(loss) / max(int((many > 0).sum()), 1), 5)
        if not math.isfinite(mean):
            raise Failed(f"evaluation at round {self.step}: loss {mean}")
        for n, x, k in zip(self.names, loss, many):
            n["new_wordings" if self.step else "new_wordings_before"] = round(x, 5) if k else None
        self.eval_due = False
        self.base_eval = mean if self.base_eval is None else self.base_eval
        self.job.metric(step=self.step, eval_loss=mean)
        self.job.put(phase="training", eval_loss=mean, each=self.names)
        print(f"round {self.step}: held-back questions {mean:.4f}", flush=True)

    def _eval_now(self) -> bool:
        return not self._open()

    def _count(self) -> dict:
        missed = [n["name"] for n in self.names if not n["learnt"]]
        return {"all": len(self.names), "learnt": len(self.names) - len(missed), "missed": missed, "weak": [n["name"] for n in self.names if n["weak"]]}

    def _enough(self) -> str | None:
        if self._open():
            return None
        missed = self._count()["missed"]
        return f"all changes kept; the loss stayed above {self.job.cfg['learnt']} for: {', '.join(missed)}" if missed else "all names memorised"

    def _report(self) -> dict:
        return {"eval_loss": self.job.state["eval_loss"], "names": self._count(), "each": self.names}

    def export(self, why: str) -> Path:
        if not self.lora.free.any():
            raise Failed("the model knew every fact before the training: there is nothing for a pack")
        return super().export(why)
