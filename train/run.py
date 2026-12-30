"""`python -m train.run --job DIR`: one training job, from a fresh start or its last checkpoint, until it is done, paused or stopped.

The job folder's files are a contract with the server (train/README.md). Everything a run needs to go on lies in its last checkpoint: the LoRA,
the optimizer, the gradients gathered so far and the position in the data. The order of the data and the dropout masks follow from the seed
and that position alone.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import math
import os
import shutil
import signal
import statistics
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")      # rows of many lengths otherwise leave over 1 GiB in pieces
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")     # read by the import: a card's bmm would go through Python, where the cards' threads wait
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from train.data import Chat, Rows, collate, load_rows, plan
from train.lora import Lora
from train.model import GDN_CHUNK, ONE_CARD, FlashNext, Interrupted
from train.pack import Pack
from train.ple import GROUP, PleRows

DEFAULTS = {"rank": 16, "alpha": 16, "dropout": 0.0, "targets": ["attention", "gdn"], "lr": 1e-4, "warmup": 10, "schedule": "cosine",
            "batch_tokens": 4096, "grad_accum": 1, "max_len": 2048, "max_steps": 0, "epochs": 1, "weight_decay": 0.0, "clip": 1.0, "seed": 0,
            "eval_every": 50, "save_every": 50, "early_stop": None, "init_from": None, "expert_profile": None, "expert_list": None, "vram_reserve_mib": 0,
            "kl": 0.0}                        # the weight of the KL to the model without the LoRA
KEEP_CHECKPOINTS = 2
FIRST_SAVE = 10                 # one early checkpoint: a run that dies soon after its start does not begin again
MIN_LR = 0.1                                # the cosine ends at this share of the rate
BLOWUP = 3.0                                # a step loss this many times the running one, three steps in a row, ends the run
OUTLIER = 5.0                               # a gradient norm this many times the median of the last 50 is reported with its place (and clipped as any)
PROFILE_EVERY = 10                          # steps between two lines of the log that say where the time went (and one after step 2)
STALL_S = 60                                # a layer that takes this long stands still: native stacks, then again from the checkpoint
SPARE_MIB = 384                             # VRAM a card keeps free beside what the rehearsal of a step needed


def read_list(path: str, layers: int, experts: int) -> torch.Tensor:
    """An expert mode's list (serve/expert_modes.py) as layers x experts, true = kept."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["layers"]
    table = torch.zeros(layers, experts, dtype=torch.bool)
    for layer in range(layers):
        table[layer, rows[str(layer)]] = True
    return table


class Failed(Exception):
    """The run cannot go on; the message is the job's reason."""


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Job:
    """The folder: configuration in, state and metrics out, and the server's word in `control`."""

    def __init__(self, folder: Path, defaults: dict | None = None):
        """`defaults`: of job.json's keys, for a kind of job that is no training (prune.py)."""
        self.dir = folder
        given = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        from train.facts import DEFAULTS as PACK          # here: it builds on this module
        self.defaults = defaults or (PACK if GROUP in (given.get("targets") or ()) else DEFAULTS)
        self.cfg = {**self.defaults, **{k: v for k, v in given.items() if v is not None}}
        self.state = {"phase": "loading", "step": 0, "total_steps": 0, "epoch": 0, "loss": None, "eval_loss": None, "best": None,
                      "tok_s": 0.0, "eta_s": None, "vram_mib": [], "ram_mib": 0, "reason": "", "updated": 0}
        self.word = "run"
        self.beat = lambda on: None         # tells the experts' library that a layer begins, or (0) that none runs
        self.pieces = 1                     # how many times `batch_tokens` a micro-batch has (a pack's, facts.py)
        self.can_exit = True                # nothing to save yet: the watcher may end the process on its own
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "word", "pause"))
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            try:
                word = (self.dir / "control").read_text(encoding="utf-8").strip()
            except OSError:
                word = ""
            if word in ("pause", "stop"):
                self.word = word
            if self.word != "run" and self.can_exit:
                self.put(phase="paused" if self.word == "pause" else "stopped", reason=f"{self.word} while loading")
                os._exit(0)
            time.sleep(0.25)

    def check(self) -> None:
        self.beat(1)
        if self.word != "run":
            raise Interrupted(self.word)

    def put(self, **new) -> None:
        self.state.update(new)
        self.state["updated"] = round(time.time(), 1)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
            self.state["vram_mib"] = [(total - left) >> 20 for left, total in free]
        with open("/proc/self/status") as f:
            self.state["ram_mib"] = next(int(line.split()[1]) >> 10 for line in f if line.startswith("VmRSS"))
        write_atomic(self.dir / "state.json", json.dumps(self.state))

    def metric(self, **row) -> None:
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **row}) + "\n")


class AdamW:
    """Decoupled weight decay, no surprises in its state: the moments are plain tensors beside their parameters."""

    def __init__(self, params: list[torch.Tensor], weight_decay: float):
        self.params, self.decay, self.step_n = params, weight_decay, 0
        self.m, self.v = ([torch.zeros_like(p) for p in params] for _ in range(2))

    @torch.no_grad()
    def step(self, grads: list[torch.Tensor], lr: float, b1=0.9, b2=0.999, eps=1e-8) -> None:
        self.step_n += 1
        c1, c2 = 1 - b1 ** self.step_n, 1 - b2 ** self.step_n
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.mul_(1 - lr * self.decay).addcdiv_(m, (v / c2).sqrt_().add_(eps), value=-lr / c1)


class Trainer:
    # what a checkpoint's trainer.json holds
    STATE = ("step", "micro", "best", "bad_evals", "eval_due", "base_eval", "running", "high", "step_loss", "step_kl", "step_tokens",
             "trained_tokens", "seconds", "fingerprint", "rate", "base")

    def __init__(self, job: Job, model_factory=None):
        """`model_factory(job, pack, lora, split)` -> a FlashNext; default: the cards (tests give a small one)."""
        self.job, c = job, job.cfg
        job.put(phase="loading", reason="reading the data")
        self.pack = Pack(c["base"]) if model_factory is None else model_factory.pack
        chat = Chat(self.pack) if model_factory is None else model_factory.chat
        self.base = Path(str(c.get("base") or "")).name                                   # the pack's file: its rounding is part of what is trained
        self.kl = float(c["kl"])
        self.keep = read_list(c["expert_list"], self.pack.cfg.n_layers, self.pack.cfg.n_expert) if c.get("expert_list") else None
        self._read(chat)
        for name, rows in (("train", self.train), ("eval", self.eval)):
            print(f"{name}: {len(rows)} rows, {rows.n_tokens} tokens, {rows.cut} cut at {c['max_len']}, skipped {rows.skipped}", flush=True)
        self.step = self.micro = 0          # optimizer steps done; micro-batches of the running step already gathered
        self.best, self.bad_evals, self.eval_due = None, 0, len(self.eval) > 0
        self.base_eval, self.running, self.high = None, None, 0
        self.norms: deque[float] = deque(maxlen=50)
        self.step_loss, self.step_kl, self.step_tokens = 0.0, 0.0, 0
        self._next = None                   # the micro-batch after the running one, its n-gram rows on their way
        self.rate, self.trained_tokens, self.seconds = 0.0, 0, 0.0
        self.meter, self.metered = {}, 0    # where the time of the last steps went, and how many they were
        job.put(reason="loading the model", total_steps=self.total)
        make = model_factory or cards
        self.split = make.split(self.pack) if model_factory else split_layers(self.pack)
        self.lora = self._trained()
        self.params = self.lora.parameters()
        self.opt = AdamW(self.params, c.get("weight_decay", 0.0))
        self.gathered = [torch.zeros_like(p) for p in self.params]
        self._resume()
        self.model: FlashNext = make(job, self.pack, self.lora, self.split)
        if self.keep is not None:
            self.model.keep_only(self.keep)
            print(f"trains on {int(self.keep.sum())} of {self.keep.numel()} experts", flush=True)

    def _read(self, chat: Chat) -> None:
        """The data: `train`, `eval`, the steps in all, and the fingerprint of what a checkpoint must agree with."""
        job, c = self.job, self.job.cfg
        self.train: Rows = load_rows(job.dir / "data" / "train.jsonl", chat, c["max_len"], neutral=self.kl > 0)
        self.eval: Rows = load_rows(job.dir / "data" / "eval.jsonl", chat, c["max_len"], neutral=self.kl > 0)
        if not any(r.any() for r in self.train.learn):
            raise Failed(f"no usable training row (skipped: {self.train.skipped})")
        self.per_epoch = len(plan(self.train, c["batch_tokens"], self._seed(0)))
        wanted = math.ceil(self.per_epoch * c["epochs"] / c["grad_accum"])
        self.total = max(1, min(wanted, c["max_steps"]) if c["max_steps"] else wanted)
        self.fingerprint = hashlib.sha256(json.dumps(
            [[len(r) for r in self.train.ids], int(sum(int(r.sum()) for r in self.train.ids)), c["batch_tokens"], c["seed"], c["rank"],
             sorted(c["targets"]), *([self.kl] if self.kl else []), *([self.keep.numpy().tobytes().hex()] if self.keep is not None else [])]).encode()).hexdigest()[:16]

    def _trained(self) -> Lora | PleRows:
        c = self.job.cfg
        return Lora(self.pack.cfg, self.split, c["rank"], c["alpha"], c["targets"], c["dropout"], c["seed"])

    def _seed(self, epoch: int) -> int:
        return self.job.cfg["seed"] * 1_000_003 + epoch

    # ---- checkpoints ----
    def _checkpoints(self) -> list[Path]:
        found = [p for p in (self.job.dir / "checkpoints").glob("step-*") if (p / "trainer.json").is_file()]
        return sorted(found, key=lambda p: (int(p.name[5:]), (p / "trainer.json").stat().st_mtime))

    def save(self) -> None:
        """A checkpoint of this very point, complete or absent, and the older ones thinned."""
        final = self.job.dir / "checkpoints" / f"step-{self.step}"
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        save_file(self.lora.tensors(), str(tmp / "lora.safetensors"))
        rest = {f"{name}.{i}": t.cpu() for name, ts in (("m", self.opt.m), ("v", self.opt.v)) for i, t in enumerate(ts)}
        if self.micro:
            rest.update({f"g.{i}": t.cpu() for i, t in enumerate(self.gathered)})
        save_file(rest, str(tmp / "optimizer.safetensors"))
        write_atomic(tmp / "trainer.json", json.dumps({k: getattr(self, k) for k in self.STATE}))
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        for old in self._checkpoints()[:-KEEP_CHECKPOINTS]:
            shutil.rmtree(old)

    def _resume(self) -> None:
        found = self._checkpoints()
        if not found:
            if self.job.cfg["init_from"]:
                self.lora.start_from(self.job.dir / "versions" / self.job.cfg["init_from"])
                print(f"starts from {self.job.cfg['init_from']}", flush=True)
            return
        facts = json.loads((found[-1] / "trainer.json").read_text(encoding="utf-8"))
        if facts.pop("fingerprint") != self.fingerprint:
            raise Failed("the data or the batch, rank, targets, experts or seed changed since the last checkpoint: start a new job")
        if facts.get("base", self.base) != self.base:
            raise Failed(f"the job began on {facts['base']} and this is {self.base}: go on with that model, or start a new job")
        for k, v in facts.items():
            setattr(self, k, v)
        self.lora.load(load_file(str(found[-1] / "lora.safetensors")))
        rest = load_file(str(found[-1] / "optimizer.safetensors"))
        self.opt.step_n = self.step
        for name, ts in (("m", self.opt.m), ("v", self.opt.v), ("g", self.gathered)):
            for i, t in enumerate(ts):
                if f"{name}.{i}" in rest:
                    t.copy_(rest[f"{name}.{i}"])
        print(f"goes on from {found[-1].name}, micro-batch {self.micro}", flush=True)

    # ---- the loop ----
    def lr(self, step: int) -> float:
        c = self.job.cfg
        if step < c["warmup"]:
            return c["lr"] * (step + 1) / c["warmup"]
        if c["schedule"] != "cosine":
            return c["lr"]
        at = (step - c["warmup"]) / max(1, self.total - c["warmup"])
        return c["lr"] * (MIN_LR + (1 - MIN_LR) * 0.5 * (1 + math.cos(math.pi * min(at, 1.0))))

    def _micro(self, n: int) -> list[int]:
        """The rows of micro-batch n, counted from the start of the run. An epoch counts `per_epoch` micro-batches (the size of epoch 0's
        plan); another epoch's shuffle can pack its rows into fewer or more, so its plan is read round (a few rows twice, or a few left)."""
        epoch, at = divmod(n, self.per_epoch)
        if getattr(self, "_plan_of", None) != epoch:
            self._plan_of, self._plan = epoch, plan(self.train, self.job.cfg["batch_tokens"], self._seed(epoch))
        return self._plan[at % len(self._plan)]

    def _one(self, batch, ahead, scale: float, held: float, base: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward and backward of the running step's next micro-batch, its gradients added to `gathered`: `FlashNext.step`'s two losses of each row."""
        t0, before = time.time(), self._meters()
        for p in self.params:
            p.grad = None
        got = self.model.step(batch, scale, self.job.check, ahead, held, base)          # an interruption leaves `gathered` as it was
        self.job.beat(0)
        for k, v in self._meters().items():
            self.meter[k] = self.meter.get(k, 0.0) + v - before.get(k, 0.0)
        with torch.no_grad():
            for g, p in zip(self.gathered, self.params):
                if p.grad is not None:
                    g.add_(p.grad)
        self.step_tokens += batch.n_tokens
        self.micro += 1
        spent = time.time() - t0
        self.trained_tokens, self.seconds = self.trained_tokens + batch.n_tokens, self.seconds + spent
        now = batch.n_tokens / spent
        self.rate = now if not self.rate else 0.8 * self.rate + 0.2 * now
        return got

    def _train_step(self) -> None:
        c, accum = self.job.cfg, self.job.cfg["grad_accum"]
        first = self.step * accum
        batches = [self._micro(first + i) for i in range(accum)]
        n_loss = sum(int(self.train.learn[r][1:].sum()) for b in batches for r in b)
        n_free = sum(len(self.train.ids[r]) - 1 for b in batches for r in b) - n_loss
        if self.micro == 0:
            for g in self.gathered:
                g.zero_()
            self.step_loss, self.step_kl, self.step_tokens = 0.0, 0.0, 0
        while self.micro < accum:
            batch = self._next if self._next is not None else collate(self.train, batches[self.micro])
            self.lora.drop_key = c["seed"] * 1_000_003 + first + self.micro
            self._next = None
            if first + self.micro + 1 < self.total * accum:
                ahead = collate(self.train, self._micro(first + self.micro + 1))
            else:
                ahead = None
            loss, moved = self._one(batch, ahead, 1.0 / max(n_loss, 1), self.kl / max(n_free, 1))
            self._next = ahead
            self.step_loss += float(loss.sum())
            self.step_kl += float(moved.sum())
            self.job.put(tok_s=round(self.rate, 1), epoch=round((first + self.micro) / self.per_epoch, 3))
        loss = self.step_loss / max(n_loss, 1)
        norm = math.sqrt(sum(float(g.float().square().sum()) for g in self.gathered))
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise Failed(f"step {self.step + 1}: loss {loss}, gradient norm {norm}")
        if self.running is not None and loss > BLOWUP * self.running:
            self.high += 1
            if self.high >= 3:
                raise Failed(f"step {self.step + 1}: the loss rose to {loss:.3f} from about {self.running:.3f}")
        else:
            self.high = 0
            self.running = loss if self.running is None else 0.9 * self.running + 0.1 * loss
        if len(self.norms) >= 5 and norm > OUTLIER * (usual := statistics.median(self.norms)):
            rows = sorted(r for b in batches for r in b)
            print(f"step {self.step + 1}: OUTLIER, gradient norm {norm:.3f}, {norm / max(usual, 1e-30):.1f} times the usual {usual:.3f}; rows {rows}; "
                  f"mostly {self.lora.largest(self.gathered, {r: self.train.ids[r] for r in rows})}", flush=True)
        if norm > 0:                            # 0: a step that reads nothing trained
            self.norms.append(norm)
        if c["clip"] and norm > c["clip"]:
            for g in self.gathered:
                g.mul_(c["clip"] / norm)
        rate = self.lr(self.step)
        self.opt.step(self.gathered, rate)
        self.step, self.micro = self.step + 1, 0
        self.job.metric(step=self.step, loss=round(loss, 5), lr=rate, grad_norm=round(norm, 5), tok_s=round(self.rate, 1),
                        **({"kl": round(self.step_kl / max(n_free, 1), 6)} if self.kl else {}))
        left = (self.total - self.step) * self.step_tokens / max(self.rate, 1e-9)
        self.job.put(step=self.step, loss=round(loss, 5), eta_s=round(left))
        print(f"step {self.step}/{self.total} loss {loss:.4f} norm {norm:.3f} lr {rate:.2e} {self.rate:.0f} tok/s", flush=True)
        self.metered += 1
        if self.step % PROFILE_EVERY == 0 or self.step == 2:
            self._profile()

    def _meters(self) -> dict[str, float]:
        """Counters that only grow: seconds of the step's parts and of the experts' workers, bytes streamed to the cards and read from disk."""
        laps, experts = getattr(self.model, "laps", None), getattr(self.model, "experts", None)
        out = {"wall": time.perf_counter(), **(laps.spent if laps else {})}
        if hasattr(experts, "stats"):
            s = experts.stats()
            out["cpu"] = s["cpu_s"]
            for i, c in enumerate(s["cards"]):
                out.update({f"card{i}": c["run_s"], f"stream{i}": c["stream_s"], f"bytes{i}": c["stream_bytes"]})
        with open("/proc/self/io") as f:
            out["disk"] = float(next(line.split()[1] for line in f if line.startswith("read_bytes")))
        return out

    def _profile(self) -> None:
        m, n = {k: v / self.metered for k, v in self.meter.items()}, self.metered
        self.meter, self.metered = {}, 0
        s = lambda k: m.get(k, 0.0)                                                                             # noqa: E731
        rest = s("wall") - sum(s(k) for k in ("dense", "dense_wait", "experts", "copies", "loss", "start"))
        print(f"profile, seconds a step over {n}: dense {s('dense'):.1f} + {s('dense_wait'):.1f} waiting for the cards, experts {s('experts'):.1f} "
              f"(CPU {s('cpu'):.1f}, cards {s('card0'):.1f} {s('card1'):.1f}), copies {s('copies'):.1f}, loss {s('loss'):.1f}, start {s('start'):.1f}, "
              f"rest {rest:.1f} of {s('wall'):.1f}; streamed {s('bytes0') / 1e9:.1f} + {s('bytes1') / 1e9:.1f} GB in {s('stream0'):.1f} "
              f"{s('stream1'):.1f} s, from disk {s('disk') / 1e9:.1f} GB", flush=True)

    def _evaluate(self) -> None:
        self.job.put(phase="evaluating")
        self.lora.drop_key = None
        total = n = moved = free = 0
        for picked in plan(self.eval, self.job.cfg["batch_tokens"], None):
            batch = collate(self.eval, picked)
            base = self.model.base(batch, self.job.check) if self.kl else None
            loss, _, _, kl = self.model.losses(self.model.forward(batch, check=self.job.check), batch, base=base)
            total, moved, free = total + float(loss.sum()), moved + float(kl.sum()), free + batch.n_tokens - len(batch.lengths) - batch.n_loss
            self.job.beat(0)
            n += batch.n_loss
        loss = total / max(n, 1)
        if not math.isfinite(loss):
            raise Failed(f"evaluation at step {self.step}: loss {loss}")
        self.eval_due = False
        self.job.metric(step=self.step, eval_loss=round(loss, 5), **({"eval_kl": round(moved / max(free, 1), 6)} if self.kl else {}))
        print(f"step {self.step} eval loss {loss:.4f}", flush=True)
        if self.base_eval is None:
            self.base_eval = loss
        stop = self.job.cfg["early_stop"] or {}
        if self.step and (self.best is None or loss < self.best["eval_loss"] - float(stop.get("min_delta", 0.0))):
            self.best, self.bad_evals = {"step": self.step, "eval_loss": loss}, 0
            self._keep_best()
        elif self.step:
            self.bad_evals += 1
        self.job.put(phase="training", eval_loss=round(loss, 5), best=self.best)

    def _eval_now(self) -> bool:
        return self.step % self.job.cfg["eval_every"] == 0 or self.step >= self.total

    def _keep_best(self) -> None:
        self.lora.export(self.job.dir / "checkpoints" / "best", str(self.job.cfg.get("name") or "base"))

    def _enough(self) -> str | None:
        stop = self.job.cfg["early_stop"] or {}
        if self.step >= self.total:
            return "all steps done"
        if stop.get("patience") and self.bad_evals >= int(stop["patience"]):
            return f"eval loss has not improved in {self.bad_evals} evaluations"
        if stop.get("target") is not None and self.best and self.best["eval_loss"] <= float(stop["target"]):
            return "the target eval loss is reached"
        return None

    def run(self) -> str:
        """The phase the run ends in: done, paused or stopped."""
        c = self.job.cfg
        self.job.can_exit = False
        self.job.put(phase="training", reason="", step=self.step, best=self.best)
        try:
            while True:
                self.job.check()
                if self.eval_due:
                    self._evaluate()
                why = self._enough()
                if why:
                    break
                self._train_step()
                self.eval_due = len(self.eval) > 0 and self._eval_now()
                if self.step % c["save_every"] == 0 or self.step == FIRST_SAVE:
                    self.save()
        except Interrupted:
            why = f"{self.job.word} asked"
        t0 = time.time()
        end = {"pause": "paused", "stop": "stopped"}.get(self.job.word, "done")
        self.save()
        self.model.close()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if end != "paused" and self.step:
            self.export(why)
        print(f"{end}: {why}; saved and freed in {time.time() - t0:.1f} s", flush=True)
        self.job.put(phase=end, reason=why, eta_s=0 if end == "done" else self.state_eta(), vram_mib=[])
        return end

    def state_eta(self):
        return self.job.state.get("eta_s")

    def _report(self) -> dict:
        """What a version's report.json says beside the usual."""
        return {}

    def export(self, why: str) -> Path:
        """The best version by eval loss (without an eval set: the last) as versions/vN."""
        versions = self.job.dir / "versions"
        n = 1 + max((int(p.name[1:]) for p in versions.glob("v*") if p.name[1:].isdigit()), default=0)
        tmp, final = versions / f"v{n}.tmp", versions / f"v{n}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        best = self.job.dir / "checkpoints" / "best"
        if self.best and best.is_dir():
            for f in self.lora.FILES:
                shutil.copyfile(best / f, tmp / f)
        else:
            self.lora.export(tmp, str(self.job.cfg.get("name") or "base"))
        report = {"version": n, "step": self.best["step"] if self.best else self.step, "steps_done": self.step,
                  "eval_loss": self.best["eval_loss"] if self.best else None, "base_eval_loss": self.base_eval, "train_loss": self.job.state["loss"],
                  "ended": why, "tokens": self.trained_tokens, "seconds": round(self.seconds), "created": round(time.time()),
                  "rows": {"train": len(self.train), "eval": len(self.eval)}, "cut": self.train.cut, "skipped": self.train.skipped,
                  "config": {k: v for k, v in self.job.cfg.items() if k in self.job.defaults}, "pack": self.base,
                  **self._report()}
        write_atomic(tmp / "report.json", json.dumps(report, indent=1))
        os.replace(tmp, final)
        return final


# ---- the machine ----

def split_layers(pack: Pack) -> list[torch.device]:
    """The card that holds each layer's LoRA and its optimizer state: about as much on each."""
    n = torch.cuda.device_count()
    if n < 1:
        raise Failed("no GPU")
    return [torch.device("cuda", l * n // pack.cfg.n_layers) for l in range(pack.cfg.n_layers)]


def cards(job: Job, pack: Pack, lora: Lora | PleRows | None, split: list[torch.device] | None) -> FlashNext:
    """The model on the cards: the dense weights on each, the most used experts in what the working room leaves. `lora` None: a job that trains
    nothing and wants every pick's own output (`Experts.norms`)."""
    from train.experts import Experts, read_profile
    c = job.cfg
    t0 = time.time()
    experts = Experts(c["base"], max_tokens=max(c["batch_tokens"] * job.pieces, c["max_len"]))
    if not experts.from_ram(c.get("experts_ram")):
        threading.Thread(target=pack.warm_experts, daemon=True).start()           # the first steps need not wait for all of it
    devices = list(range(torch.cuda.device_count()))
    share = share_tokens(c["batch_tokens"], c["max_len"], len(devices))
    trained = {"piece": share} if lora is None else {"table": lora, "piece": share} if isinstance(lora, PleRows) else {"lora": lora}
    model = FlashNext(pack, experts, [torch.device("cuda", d) for d in devices], torch.bfloat16, **trained)
    experts.guard(STALL_S)
    job.beat = experts.beat
    torch.cuda.empty_cache()
    free = [torch.cuda.mem_get_info(d)[0] for d in devices]
    for tokens in {min(t, c["max_len"]) for t in (c["max_len"], 256, 2 * GDN_CHUNK + 1)}:   # the last: rows padded to 1.5 times their length
        model.rehearse(share // tokens, tokens, job.pieces)
    if lora is None:
        experts.rehearse_norms(model.devices[0])
    need = [a - torch.cuda.mem_get_info(d)[0] + more                              # PyTorch keeps what the rehearsal took
            for a, d, more in zip(free, devices, lora.room(model.devices) if lora is not None else [0] * len(devices))]
    reserve = max(c["vram_reserve_mib"], (max(need) >> 20) + SPARE_MIB)
    job.put(reserve_mib=reserve)              # the server adds to it when a run dies for card memory
    budgets = [max(0, a - (reserve << 20) - experts.room()) for a in free]
    if c["expert_profile"]:
        order = read_profile(c["expert_profile"], pack.cfg.n_layers, pack.cfg.n_expert)
        if c.get("expert_list"):               # the cards' places go to the experts that can be picked
            keep = read_list(c["expert_list"], pack.cfg.n_layers, pack.cfg.n_expert).numpy()[order[:, 0], order[:, 1]]
            order = np.concatenate([order[keep], order[~keep]])
    else:
        order = [(l, e) for e in range(pack.cfg.n_expert) for l in range(pack.cfg.n_layers)]
    home = experts.place(budgets, order)
    experts.attach(devices, home)
    job.put(experts_on_cards=[int((home == d).sum()) for d in devices])   # part of what decides a gradient's last bits (src/train/README.md)
    print(f"loaded in {time.time() - t0:.1f} s: experts on the cards {[int((home == d).sum()) for d in devices]}, "
          f"a step's room {[n >> 20 for n in need]} MiB, free {[torch.cuda.mem_get_info(d)[0] >> 20 for d in devices]} MiB", flush=True)
    return model


def share_tokens(batch_tokens: int, max_len: int, n: int) -> int:
    """The most padded positions one of n cards gets of a micro-batch: its rows are dealt whole, a small one's all to one."""
    return max([max_len, min(batch_tokens, ONE_CARD)] + [math.ceil(b / n) * min(max_len, batch_tokens // b) for b in range(1, max(64, batch_tokens // max_len) + 1)])


def main(prog: str = "train.run", work=None, defaults: dict | None = None) -> int:
    """`work(job)`: what is run, with its `defaults`; without it the training that job.json asks for."""
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("--job", required=True, type=Path)
    folder = ap.parse_args().job.resolve()
    log = os.open(folder / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    job = None
    faulthandler.register(signal.SIGUSR1, all_threads=True)         # the experts' library asks for the Python stacks of a run that stands still
    try:
        job = Job(folder, defaults)
        from train.facts import PackTrainer
        (work or (lambda j: (PackTrainer if GROUP in j.cfg["targets"] else Trainer)(j).run()))(job)
        code = 0
    except Exception as e:
        traceback.print_exc()
        if job is not None:
            job.can_exit = False
            job.put(phase="failed", reason=str(e) if isinstance(e, Failed) else f"{type(e).__name__}: {e}"[:500])
        code = 1
    sys.stdout.flush()
    os._exit(code)                          # the cards are free the moment the process is gone: no teardown of theirs to wait for


if __name__ == "__main__":
    from train.run import main              # facts.py builds on the module of this name, not on a second copy
    sys.exit(main())
