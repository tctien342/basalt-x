"""`python -m train.prune --job DIR`: measures which routed experts a set of texts uses and proposes a list of them (an expert mode). No weight changes.

Forward only: for every layer, expert and set of texts it adds up how often the expert is picked and its routing weight times the length of its
output (REAP's sum, arXiv 2510.13999). The sets are the owner's rows and the guards, fixed texts that say what a list must not break. The lists
chosen from the sums are then held against all experts on rows that were not measured. Job folder, control words, pause and exit codes are those of
`train.run` (README.md); the sums lie in `sums.npz` after every micro-batch, so a pause loses at most the running one.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from train import run
from train.data import Chat, Rows, collate, load_rows, plan
from train.model import Interrupted
from train.pack import Pack

DEFAULTS = {"batch_tokens": 4096, "max_len": 4096, "seed": 0, "tokens": 32_000, "counts": [384, 320, 256], "least": 320, "guards": None, "guard_share": 0.8,
            "expert_profile": None, "vram_reserve_mib": 0}      # tokens: measured of each set, from rows drawn by the seed
OWN = "own"
GUARDS = ("vietnamese", "tools", "code", "knowledge")
CHECK_ANSWERS, CHECK_TOKENS = 16_000, 56_000    # of each set: answer tokens that are compared, or tokens read (the tool rows are mostly definitions)
PIECES = 4                                  # how many times `batch_tokens` a micro-batch has: its experts are streamed once for all of it
ALWAYS = 32                                 # the best experts of every set are on every list
LIMITS = {"kl": 0.10, "top1": 0.88}         # of every set, at its answers: KL(all experts || list) at most, the same likeliest token at least


def top(score: np.ndarray, count: int) -> np.ndarray:
    """[layers, experts] bool: the `count` best of each layer."""
    table = np.zeros(score.shape, bool)
    np.put_along_axis(table, np.argsort(-score, 1, kind="stable")[:, :count], True, 1)
    return table


def choose(sums: dict[str, np.ndarray], guard_share: float, count: int) -> np.ndarray:
    """The list of `count` experts in every layer. Each set's sums [layers, experts] count as shares of their layer, so that neither a set's length
    nor the size of a layer's outputs matters; the guards have `guard_share` together, each as much as the others."""
    guards = [name for name in sums if name != OWN]
    score = 0.0
    for name, s in sums.items():
        share = (1 - guard_share if guards else 1.0) if name == OWN else guard_share / len(guards)
        score = score + share * s / np.maximum(s.sum(1, keepdims=True), 1e-30)
    for s in sums.values():
        score = score + top(s, min(ALWAYS, count // len(sums)))                    # a share is below 1: these come first
    return top(score, count)


def summed(rows: np.ndarray) -> dict:
    """The means over all tokens of a set's rows (KL, same token, tokens), and their standard errors: a row's tokens are not independent, its rows are."""
    n, rows = rows[:, 2].sum(), rows[rows[:, 2] > 0]
    mean = rows[:, :2].sum(0) / n
    apart = ((rows[:, :2] - mean * rows[:, 2:]) ** 2).sum(0)
    error = np.sqrt(apart * len(rows) / max(len(rows) - 1, 1)) / n
    return {"kl": round(float(mean[0]), 4), "top1": round(float(mean[1]), 4), "tokens": int(n), "rows": len(rows),
            "kl_error": round(float(error[0]), 4), "top1_error": round(float(error[1]), 4)}


def judge(found: dict[int, dict[str, dict]], limits: dict) -> tuple[dict[int, bool], int | None, str | None]:
    """(whether each count is inside the limits, the smallest one that is and has only such above it, why the next one is not)."""
    fits, proposed, why = {}, None, None
    for count in sorted(found, reverse=True):
        bad = [f"{name}: KL {r['kl']:.3f} ± {r['kl_error']:.3f} (at most {limits['kl']:.2f}), same next word {r['top1']:.1%} ± {r['top1_error']:.1%} (at least {limits['top1']:.0%})"
               for name, r in found[count].items() if not (r["kl"] <= limits["kl"] and r["top1"] >= limits["top1"])]
        fits[count] = not bad
        if bad and why is None:
            why = f"A list of {count} experts is outside the limits on {'; '.join(bad)}."
        elif not bad and why is None:
            proposed = count
    return fits, proposed, why


class Tally:
    """Stands in a model for its experts: the same outputs, and the picks of the running micro-batch added up."""

    def __init__(self, experts, layers: int, n_expert: int):
        self.experts, self.shape = experts, (2, layers, n_expert)

    def begin(self, half: np.ndarray) -> None:
        """`half`: 0 or 1 for each token of the micro-batch, in its rows' order."""
        self.half, self.count, self.score = half, np.zeros(self.shape, np.int64), np.zeros(self.shape)

    def forward(self, layer: int, ids: list, weights: list, x: list, then: int = -1) -> list:
        y, size = self.experts.norms(layer, ids, weights, x, then)
        ids = torch.cat([i.cpu() for i in ids]).numpy()
        part = torch.cat([(w.float() * s).cpu() for w, s in zip(weights, size)]).numpy().astype(np.float64)
        at, n = (ids + self.half[:, None] * self.shape[2]).ravel(), 2 * self.shape[2]
        self.count[:, layer] = np.bincount(at, minlength=n).reshape(2, -1)
        self.score[:, layer] = np.bincount(at, part.ravel(), n).reshape(2, -1)
        return y


class Prune:
    def __init__(self, job: run.Job, model_factory=None):
        """`model_factory`: as `run.Trainer`'s."""
        self.job, c = job, job.cfg
        job.pieces = PIECES
        job.put(phase="loading", reason="reading the data")
        self.pack = Pack(c["base"]) if model_factory is None else model_factory.pack
        self.chat = Chat(self.pack) if model_factory is None else model_factory.chat
        self.counts = sorted((n for n in c["counts"] if n >= c["least"]), reverse=True)
        self.rows: dict[str, tuple[Rows, Rows]] = {}                                # of each set: measured, held back for the check
        self._read()
        self.measure = self._batches(0, lambda read, answers: read >= job.cfg["tokens"])
        self.check = self._batches(1, lambda read, answers: answers >= CHECK_ANSWERS or read >= CHECK_TOKENS)
        self.names = [*self._known(), *map(str, self.counts)]                       # the lists that are checked
        cfg, n = self.pack.cfg, len(self.rows)
        self.at = np.zeros(2, np.int64)                                             # micro-batches measured, checked
        self.count = np.zeros((n, 2, cfg.n_layers, cfg.n_expert), np.int64)         # sets, halves, layers, experts: picks, ..
        self.score = np.zeros(self.count.shape)                                     # .. and weight times output length
        self.first = np.cumsum([0, *(len(rows) for _, rows, _ in self.check)])      # of each micro-batch of the check, among all its rows
        self.found = np.zeros((len(self.names), self.first[-1], 3))                 # lists, rows of the check: KL, same likeliest token, positions
        self.speed: dict[str, float] = {}
        self._resume()
        self._progress()
        job.put(reason="loading the model")
        self.model = (model_factory or run.cards)(job, self.pack, None, None)

    def _read(self) -> None:
        c, data = self.job.cfg, self.job.dir / "data"
        files = {OWN: (data / "train.jsonl", data / "eval.jsonl")}
        if c["guards"]:
            files.update({g: (Path(c["guards"]) / f"{g}.jsonl", Path(c["guards"]) / f"{g}.held.jsonl") for g in GUARDS})
        for name, pair in files.items():
            self.rows[name] = both = tuple(load_rows(p, self.chat, c["max_len"]) for p in pair)
            for what, rows in zip(("measured", "held back"), both):
                print(f"{name}, {what}: {len(rows)} rows, {rows.n_tokens} tokens, {rows.cut} cut at {c['max_len']}, skipped {rows.skipped}", flush=True)
                if not len(rows):
                    raise run.Failed(f"no usable row of the set {name!r} to be {what} (skipped: {rows.skipped})")

    def _batches(self, which: int, enough) -> list[tuple[int, list[int], list[int]]]:
        """(set, its rows of a micro-batch, the half each belongs to): rows in the seed's order until `enough(tokens, answer tokens)`."""
        out = []
        for s, both in enumerate(self.rows.values()):
            order, picked, read, answers = list(range(len(both[which]))), [], 0, 0
            random.Random(self.job.cfg["seed"]).shuffle(order)
            for r in order:
                if enough(read, answers):
                    break
                picked.append(r)
                read, answers = read + len(both[which].ids[r]), answers + int(both[which].learn[r].sum())
            half = {r: i % 2 for i, r in enumerate(picked)}
            out += [(s, rows, [half[r] for r in rows]) for rows in plan(both[which], self.job.cfg["batch_tokens"] * PIECES, None, picked)]
        return out

    def _known(self) -> dict[str, np.ndarray]:
        """Lists that are checked beside the job's own (the smoke test's)."""
        return {}

    # ---- what a pause keeps ----
    def _fingerprint(self) -> str:
        h = hashlib.sha256(json.dumps([self.identity(), self.names, self.measure, self.check, self.job.cfg["guard_share"]]).encode())
        for both in self.rows.values():
            for rows in both:
                for t in rows.ids:
                    h.update(t.numpy().tobytes())
        return h.hexdigest()[:16]

    def identity(self) -> dict:
        """The model the list is for."""
        cfg = self.pack.cfg
        return {"base": Path(str(self.job.cfg.get("base", ""))).name, "layers": cfg.n_layers, "experts": cfg.n_expert, "top_k": cfg.top_k}

    def save(self) -> None:
        tmp = self.job.dir / "sums.npz.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, at=self.at, count=self.count, score=self.score, found=self.found, fingerprint=self.fingerprint)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.job.dir / "sums.npz")

    def _resume(self) -> None:
        self.fingerprint = self._fingerprint()
        if not (self.job.dir / "sums.npz").is_file():
            return
        with np.load(self.job.dir / "sums.npz", allow_pickle=False) as had:
            if str(had["fingerprint"]) != self.fingerprint:
                raise run.Failed("the data, the guards, the counts or the model changed since the last pause: start a new job")
            self.at, self.count, self.score, self.found = (had[k] for k in ("at", "count", "score", "found"))
        print(f"goes on: {self.at[0]} of {len(self.measure)} micro-batches measured, {self.at[1]} of {len(self.check)} checked", flush=True)

    # ---- the work ----
    def _tokens(self, which: int, batches: list) -> int:
        """Tokens the model reads for these micro-batches; the check reads each once with all experts and once with every list."""
        rows = [both[which] for both in self.rows.values()]
        return sum(len(rows[s].ids[r]) for s, picked, _ in batches for r in picked) * (1 + len(self.names) if which else 1)

    def _progress(self, phase: str | None = None, read: int = 0, spent: float = 0.0) -> None:
        if read:
            now, before = read / spent, self.speed.get(phase)
            self.speed[phase] = now if before is None else 0.8 * before + 0.2 * now
        parts = (self.measure, self.check)
        left = [self._tokens(i, batches[self.at[i]:]) for i, batches in enumerate(parts)]
        every = sum(self._tokens(i, batches) for i, batches in enumerate(parts))
        measuring, checking = self.speed.get("measuring"), self.speed.get("checking")
        pace = [measuring or checking, checking or measuring]                       # one stands for the other until it is known
        self.job.put(progress={"done": every - sum(left), "all": every}, tok_s=round(self.speed.get(phase, 0.0), 1),
                     eta_s=round(sum(n / p for n, p in zip(left, pace))) if pace[0] else None)

    def _batch(self, which: int, n: int):
        batches = (self.measure, self.check)[which]
        return collate(list(self.rows.values())[batches[n][0]][which], batches[n][1]) if n < len(batches) else None

    def _measure(self) -> None:
        tally = Tally(self.model.experts, *self.count.shape[2:])
        self.model.experts, batch = tally, self._batch(0, int(self.at[0]))
        try:
            while batch is not None:
                t0, (s, _, half), ahead = time.time(), self.measure[self.at[0]], self._batch(0, int(self.at[0]) + 1)
                tally.begin(np.repeat(half, batch.lengths))
                self.model.forward(batch, check=self.job.check, ahead=ahead)
                self.job.beat(0)
                self.count[s] += tally.count
                self.score[s] += tally.score
                self.at[0] += 1
                self._progress("measuring", batch.n_tokens, time.time() - t0)
                self.job.metric(phase="measuring", set=list(self.rows)[s], tokens=self.job.state["progress"]["done"], tok_s=self.job.state["tok_s"])
                self.save()
                batch = ahead
        finally:
            self.model.experts = tally.experts

    def _check(self, lists: dict[str, np.ndarray]) -> None:
        batch = self._batch(1, int(self.at[1]))
        while batch is not None:
            t0, n, ahead = time.time(), int(self.at[1]), self._batch(1, int(self.at[1]) + 1)
            answers = (batch.labels >= 0).sum(1).numpy()
            row = np.repeat(np.arange(len(answers)), answers)
            self.model.keep_only(None)
            full = self.model.answers(batch, self.job.check)
            for i, table in enumerate(lists.values()):
                self.model.keep_only(torch.from_numpy(table))
                kl, same = self.model.apart(full, self.model.answers(batch, self.job.check, ahead if i == len(lists) - 1 else None))
                sums = [np.bincount(row, v.double().numpy(), len(answers)) for v in (kl, same)]
                self.found[i, self.first[n]:self.first[n + 1]] = np.stack([*sums, answers], 1)
            self.job.beat(0)
            if not np.isfinite(self.found).all():
                raise run.Failed(f"the check of the set {list(self.rows)[self.check[n][0]]!r} gives no number")
            self.at[1] += 1
            self._progress("checking", batch.n_tokens * (1 + len(lists)), time.time() - t0)
            self.save()
            batch = ahead

    def run(self) -> str:
        """The phase the job ends in: done, paused or stopped."""
        job = self.job
        job.can_exit = False
        t0 = time.time()
        try:
            job.put(phase="measuring", reason="")
            self._measure()
            job.put(phase="choosing")
            sums = {name: s.sum(0) for name, s in zip(self.rows, self.score)}
            lists = {**self._known(), **{str(n): choose(sums, job.cfg["guard_share"], n) for n in self.counts}}
            job.put(phase="checking")
            self._check(lists)
            end, why = "done", self._write(lists)
        except Interrupted:
            end, why = {"pause": "paused", "stop": "stopped"}[job.word], f"{job.word} asked"
        self.model.close()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        print(f"{end}: {why} ({time.time() - t0:.0f} s)", flush=True)
        job.put(phase=end, reason=why, vram_mib=[], **({"eta_s": 0} if end == "done" else {}))
        return end

    # ---- the result ----
    def _halves(self, count: int) -> dict[str, float]:
        """For each set the share of a list of `count` that two halves of its measured rows, each alone, agree on."""
        return {name: round(float((top(a, count) & top(b, count)).sum() / (count * len(a))), 3) for name, (a, b) in zip(self.rows, self.score)}

    def _write(self, lists: dict[str, np.ndarray]) -> str:
        """versions/v1: every list, the proposal and the report. Returns the job's last word."""
        final = self.job.dir / "versions" / "v1"
        tmp = final.with_name("v1.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        of = np.repeat([s for s, *_ in self.check], np.diff(self.first))
        found = {name: {of_set: summed(one[of == s]) for s, of_set in enumerate(self.rows)} for name, one in zip(self.names, self.found)}
        fits, proposed, why = judge({n: found[str(n)] for n in self.counts}, LIMITS)
        for n in self.counts:
            rows = {str(l): np.flatnonzero(row).tolist() for l, row in enumerate(lists[str(n)])}
            text = json.dumps({"layers": rows, "n_expert": lists[str(n)].shape[1], "count": n})
            run.write_atomic(tmp / f"experts-{n}.json", text)
            if n == proposed:
                run.write_atomic(tmp / "experts.json", text)
        measured = self.count.sum((1, 3))[:, 0] // self.pack.cfg.top_k
        report = {"counts": found, "limits": LIMITS, "fits": {str(n): ok for n, ok in fits.items()}, "proposed": proposed, "why": why,
                  "tokens": {name: int(n) for name, n in zip(self.rows, measured)}, "halves": self._halves(proposed or self.counts[0]),
                  "rows": {name: sum(len(picked) for s, picked, _ in self.measure if s == i) for i, name in enumerate(self.rows)},
                  "skipped": {name: both[0].skipped for name, both in self.rows.items() if both[0].skipped}, "mode": self.identity(),
                  "created": round(time.time())}
        run.write_atomic(tmp / "report.json", json.dumps(report, indent=1))
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        for name, one in found.items():
            print(name, *(f"{of}: KL {r['kl']:.3f} ± {r['kl_error']:.3f} same {r['top1']:.1%} ± {r['top1_error']:.1%} of {r['tokens']}" for of, r in one.items()), sep=" | ", flush=True)
        return f"a list of {proposed} experts" if proposed else why


if __name__ == "__main__":
    sys.exit(run.main("train.prune", lambda job: Prune(job).run(), DEFAULTS))
