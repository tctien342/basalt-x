"""Seats: which served adapters hold the engine's adapter bits, and who needs them.

The engine has 29 bits a `LORA ADD` can take; the library may serve any number of adapters. An adapter that holds a bit is
"seated". `Seats.hold` seats what a request's alias needs (`LORA ADD`, first retiring the least recently used adapter that
is not pinned and that no request holds) and keeps it seated until the request ends. Seating is serialized under `Seats.cv`;
the alias table is installed under it too (LoraLibrary._install), so a request's adapters and its mask come from one table.
The engine's `LORA` status is the truth for the bits; after every change it is written into the engine's INFO `lora=` and
`lora_kv=`, which the masks are made from. `trim_start` chooses the adapters the engine starts with.
"""
from __future__ import annotations

import collections
import contextlib
import itertools
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np

from serve.engine import lora, lora_experts
from serve.engine.errors import AdapterNoRoom, EngineError

SEATS = 29              # the bits a LORA ADD takes (the engine's kAddBits), less the engine's own hidden loop adapters
LOOP_HIDDEN = 4         # the loop's own adapters with three passes: an alias or the Engine page can ask for them after the start set is chosen
WAIT_S = 30.0           # how long a request waits for a seat before its 503
POLL_S = 0.2
RETIRE_S = 2.0          # a retiring adapter (a slot still runs it) is given this long before another one is retired too
DEFAULT_R_CAP = 1024    # the engine's --lora-r-cap default
# kinds that share an input (the engine's partner_of): their ranks add up in one scratch
PARTNER = {2: 3, 3: 2, 5: 6, 6: 5, 7: 8, 8: 7, 10: 11, 11: 10}
EXPERT_KINDS = frozenset(lora.EXPERT_KIND.values())
HEAD_KIND = lora.KIND["lm_head"]


# ---- the start set ----

def file_modules(path: str) -> list[tuple[int, int, int]]:
    """(kind, layer, rank) of each module of the engine's LoRA file (serve.engine.lora.lora_chunks); only headers are read."""
    out = []
    with open(path, "rb") as f:
        if f.read(8) != b"BSLTLORA":
            raise lora.AdapterError(f"{path}: not an engine LoRA file")
        version, count = struct.unpack("<II", f.read(8))
        for _ in range(count):
            kind, layer, rank, n_in, n_out, _scale = struct.unpack("<IiIIIf", f.read(24))
            if kind in EXPERT_KINDS:
                (n_expert,) = struct.unpack("<I", f.read(4))
                f.seek(n_expert * lora_experts.record_bytes(rank, n_in, n_out), 1)
            else:
                f.seek(lora.q8_bytes(rank, n_in, n_out) if version == lora.FORMAT_VERSION_Q8 else 2 * rank * (n_in + n_out), 1)
            out.append((kind, layer, rank))
    return out


START_ZERO = "start.zero"       # (no console adapter id holds a "."; an update's name ends in a hex revision)


def start_zero(files, g: lora.Geometry, cache: Path) -> Path | None:
    """The engine sets up LoRA only for what its start had: no pool without a `--lora`, and a later `LORA ADD` of a head module or of
    a layer module is refused when the start had none of that kind (no row masks on a stage without layer modules). None when `files`
    (the engine files of the start) hold both kinds; else an all-zero rank-1 file of the head and of every layer's shared down
    projection, which no alias names, so it is never loaded."""
    kinds = {k for path in files for k, _, _ in file_modules(path)}
    if HEAD_KIND in kinds and kinds - {HEAD_KIND} - EXPERT_KINDS:
        return None
    zero = lambda kind, layer, n_in, n_out: lora.Module(kind, layer, 0.0, np.zeros((1, n_in), np.float32), np.zeros((n_out, 1), np.float32))
    modules = [zero("lm_head", -1, g.n_embd, g.n_vocab)]
    modules += [zero("shared_expert.down_proj", layer, g.n_ff_exp, g.n_embd) for layer in range(g.n_layers)]
    out = cache / f"start-zero-{g.n_layers}x{g.n_embd}x{g.n_ff_exp}x{g.n_vocab}.bsltlora"
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(lora.lora_bytes(modules))
    os.replace(tmp, out)
    return out


def packed_rank(adapters) -> int:
    """The engine's widest packed rank (`widest_exact`) with these adapters' module lists registered: per module the sum of
    the ranks, and two modules of one input together; routed-expert modules take no scratch."""
    total = collections.Counter()
    for modules in adapters:
        for kind, layer, rank in modules:
            if kind not in EXPERT_KINDS:
                total[(kind, layer)] += rank
    return max((r + total.get((PARTNER.get(k), layer), 0) for (k, layer), r in total.items()), default=0)


def start_set(order: list[str], pinned: set[str], live: list[str], modules: dict, cap: int, seats: int = SEATS) -> list[str]:
    """The adapters of `order` (all served, in --lora order) the engine starts with, in that order: the pinned ones; then
    one with a head module and one with layer modules (without them at the start the engine refuses a later ADD of that
    kind); then those of the live aliases (`live`), then the rest. One that would pass `seats` or the packed rank `cap` is
    left out."""
    ranked = list(dict.fromkeys([n for n in live if n in modules] + order))
    head = next((n for n in ranked if any(k == HEAD_KIND for k, _, _ in modules[n])), None)
    layers = next((n for n in ranked if any(k != HEAD_KIND and k not in EXPERT_KINDS for k, _, _ in modules[n])), None)
    chosen: list[str] = []
    for name in dict.fromkeys([n for n in order if n in pinned] + [n for n in (head, layers) if n] + ranked):
        if name in pinned or (len(chosen) < seats and packed_rank(modules[n] for n in [*chosen, name]) <= cap):
            chosen.append(name)
    return [n for n in order if n in chosen]


def trim_start(args: list[str], files: dict[str, str], live: list[str]) -> list[str]:
    """The engine arguments with only the start set's `--lora NAME=FILE` pairs. `files`: every served adapter's engine file
    in --lora order; `live`: the live aliases' adapters in registry order."""
    pinned = {args[i + 1] for i, a in enumerate(args[:-1]) if a == "--lora-pin"}
    cap = next((int(v) for a, v in reversed(list(zip(args, args[1:]))) if a == "--lora-r-cap" and v.isdigit()), DEFAULT_R_CAP)
    keep = set(start_set(list(files), pinned, live, {n: file_modules(p) for n, p in files.items()}, cap,
                         SEATS - (LOOP_HIDDEN if "--loop-lora" in args else 0)))
    out, i = [], 0
    while i < len(args):
        if args[i] == "--lora" and i + 1 < len(args):
            name = args[i + 1].partition("=")[0]
            if name in files and name not in keep:
                i += 2
                continue
        out.append(args[i])
        i += 1
    return out


# ---- seating ----

class Seats:
    """`lib` (serve.engine.lora_library.LoraLibrary): the engine (`cmd`, `engine.info`), the `LORA ADD` of an adapter by
    its engine name (`add_engine`), the K/V flags (`kv_flags`) and the engine arguments (`engine_args`)."""

    def __init__(self, lib, wait_s: float = WAIT_S):
        self.lib, self.wait_s = lib, wait_s
        self.cv = threading.Condition()
        self.holds: collections.Counter = collections.Counter()     # engine name -> requests (and operations) that need it
        self.used: dict[str, int] = {}                              # engine name -> the order of its last use
        self.doomed: set[str] = set()                               # to retire when the last request that holds it ends
        self._asked: dict[str, float] = {}                          # engine name -> when its RETIRE was sent
        self._clock = itertools.count(1)

    def capacity(self) -> int:
        """The bits the engine offers to adapters."""
        return SEATS - self.lib.engine_args().count("--loop-lora")

    def sync(self) -> dict[str, dict]:
        """The engine's LORA status, written into its INFO `lora=` and `lora_kv=`; the engine's errors are raised."""
        from serve.engine.lora_library import info_lora, parse_status
        status = parse_status(self.lib.cmd("LORA", 15.0))
        kv = self.lib.kv_flags()
        self.lib.engine.info["lora"] = info_lora(status)
        self.lib.engine.info["lora_kv"] = sum(1 << r["bit"] for n, r in status.items() if not r["hidden"] and kv.get(n, True))
        return status

    @contextlib.contextmanager
    def hold(self, need, keywords=dict, crowded=lambda: None):
        """Seat the adapters `need()` names (engine names, by the alias table in force) and keep them seated while the block
        runs; yields `keywords()`, read from the same table once they are seated. AdapterNoRoom (a 503) when no seat can be
        freed within `wait_s`. `crowded` is called while it waits for one."""
        if not need():
            out = keywords()
            if not out.get("lora"):
                yield out
                return
        names, out = self._take(need, keywords, crowded)
        try:
            yield out
        finally:
            self._release(names)

    def retire(self, name: str) -> None:
        """Retire `name` (an alias table no longer names it) now, or when the last request that holds it ends."""
        with self.cv:
            if self.holds[name]:
                self.doomed.add(name)
            else:
                self._retire(name)

    def _take(self, need, keywords, crowded=lambda: None):
        end = time.monotonic() + self.wait_s
        with self.cv:
            while True:
                names = list(need())
                seated = lora.lora_info(getattr(self.lib.engine, "info", None) or {})
                missing = next((n for n in names if not seated.get(n)), None)
                if missing is None:
                    out = keywords()
                    for n in names:
                        self.doomed.discard(n)      # (a table that names it again, after a failed operation)
                        self.holds[n] += 1
                        self.used[n] = next(self._clock)
                    return names, out
                why = self._seat(missing, names)
                left = end - time.monotonic()
                if left <= 0 and why is not None:
                    raise AdapterNoRoom(f"no LoRA seat for {missing}: {why}; "
                                        "try again when a running request has ended")
                if why is not None:
                    crowded()
                    self.cv.wait(min(POLL_S, left))

    def _release(self, names) -> None:
        with self.cv:
            for n in names:
                self.holds[n] -= 1
                self.used[n] = next(self._clock)
                if not self.holds[n]:
                    del self.holds[n]
                    if n in self.doomed:
                        self.doomed.discard(n)
                        self._retire(n)
            self.cv.notify_all()

    def _seat(self, name: str, protect) -> str | None:
        """One step towards seating `name`: an ADD, or a RETIRE that frees a bit. None after progress, else why it has
        to wait. Caller holds cv."""
        status = self.sync()
        row = status.get(name)
        if row is not None:
            if row["state"] == "retiring":
                return "it is still retiring"
            if not row["runnable"] or row["hidden"]:
                raise EngineError(f"lora: the engine cannot run adapter {name}")
            return None
        if sum(not r["hidden"] for r in status.values()) < self.capacity():
            try:
                self.lib.add_engine(name)
            except ValueError as e:         # the engine's refusal: a full packed rank or no bit is for eviction to solve
                why = str(e)
                if "packed rank" not in why and "adapter bits" not in why:
                    raise EngineError(f"lora: {why}") from None
            else:
                self.used[name] = next(self._clock)
                self.sync()
                return None
        else:
            why = f"all {self.capacity()} seats are in use"
        now = time.monotonic()
        if any(r["state"] == "retiring" and now - self._asked.get(n, -RETIRE_S) < RETIRE_S for n, r in status.items()):
            return why
        idle = [n for n, r in status.items() if r["state"] != "retiring" and not (r["pinned"] or r["hidden"] or self.holds[n] or n in protect)]
        if not idle:
            return why
        # never used since the start: before every used one, the lowest bit first
        victim = min(idle, key=lambda n: self.used.get(n, status[n]["bit"] - 2 * SEATS))
        self._retire(victim)
        return None if victim not in lora.lora_info(self.lib.engine.info) else why

    def _retire(self, name: str) -> None:
        self._asked[name] = time.monotonic()
        with contextlib.suppress(OSError, ValueError, RuntimeError, TimeoutError):
            self.lib.cmd(f"LORA RETIRE {name}", 60.0)
        with contextlib.suppress(OSError, ValueError, RuntimeError, TimeoutError):
            self.sync()
