#!/usr/bin/env python3
"""Mistral 5 Nano slots on a GPU: N conversations in turns over one KV pool (`--serve --max-running N`).

    multislot_gpu_test.py ENGINE MODEL.basalt [--fixtures DIR] [--tokens N] [--long N] [--max-new N] [--lend]
                          [-- ENGINE ARGS...]

Every engine runs `--diag-tier-frozen` (which experts sit on the card never changes, the only way two runs of one prompt give the
same bits) and `--max-context 131072` (an elastic KV: the pool has something to refuse). Greedy throughout. A prompt read whole
(a chunk, tensor cores) and the same rows read as a continuation's tail (windows) are not bit-identical on this model, so every
comparison is between runs that take the same reads: the reference continues each conversation live, as the slots do. Engines:

  REF   1 slot, conversation cache on: each conversation alone and in turn: P0 (N tokens), its second turn (prompt + reply +
        question) and third; P1..P3 with their second turns; P4; then L0..L3 (`--long` tokens) for the pool test.
  T2    2 slots: P0 and P1 together, one per slot                      -> each reply equals REF's.
  T4    4 slots (pool 5120 MiB): P0..P3 together, then
        reuse   the second turn of each Pi in its own slot continues its conversation (REUSED covers its prompt and reply) and equals REF's;
        park    P4 in slot 0 (a fifth conversation: slot 0's is parked to RAM), then P0's third turn in slot 1 (slot 1's is
                parked, P0's restored from RAM): the reply equals REF's, REUSED covers P0's whole conversation.
  POOL  4 slots, `--kv-pool-mib 256`: L0..L3 together; the budget holds two at a time (16,384 positions each), the others wait
        (BWAIT) or park -> every reply equals REF's, the log has no out-of-memory or CUDA error.
  LEND  (--lend, MISTRAL5_SLOT_LEND=1) 2 slots: P1 in slot 1, 25 s idle, its second turn equals REF's; the log shows the slot's
        cells left the pool and came back.

MTP drafts accepted per request are printed for each slot against REF's (INFO; a failure only when a slot accepts less than half
of REF's rate). Exit 0 only when every check passes; each line says PASS, FAIL or INFO.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
fails = 0

spec = importlib.util.spec_from_file_location("batch_identity", ROOT / "tools" / "batch_identity.py")
bi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bi)   # run_slots(engine, [(slot, "id,id,...")], max_new): the BGEN protocol with BWAIT retries


def check(ok: bool, what: str, detail: str = "") -> None:
    global fails
    fails += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail else ""), flush=True)


def info(what: str) -> None:
    print(f"INFO  {what}", flush=True)


def ids_of(path: Path) -> list[int]:
    out: list[int] = []
    for line in path.read_text().splitlines():
        out += [int(t) for t in line.split(",") if t.strip()]
    return out


class Engine:
    """An engine of `bi.run_slots`' shape (send / read); remembers each slot's last BDONE (drafts accepted, offered) and the
    prompt tokens its last admission reused (the REUSED line printed while the slot is admitted)."""

    def __init__(self, cmd: list[str], log: Path, env: dict[str, str] | None = None):
        self.log_path = log
        self.log = open(log, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
                                  env={**os.environ, **(env or {})})
        self.info = ""
        self.drafts: dict[int, tuple[int, int]] = {}
        self.reused: dict[int, int] = {}
        self.admitting = -1
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log})")
            if line.startswith("INFO "):
                self.info += line
            if line.startswith("READY"):
                break

    def send(self, line: str, /) -> None:
        if line.startswith("BGEN "):
            self.admitting = int(line.split()[1])
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited unexpectedly (see {self.log_path})")
        line = line.rstrip("\n")
        f = line.split()
        # BDONE slot produced finish ms drafts_accepted drafts_offered windows ... (ms is a float: "857.9")
        if f and f[0] == "BDONE" and len(f) >= 7:
            self.drafts[int(f[1])] = (int(f[5]), int(f[6]))
        if f and f[0] == "REUSED" and len(f) >= 2 and self.admitting >= 0:
            self.reused[self.admitting] = int(f[1])
        return line

    def run(self, jobs: list[tuple[int, list[int]]], max_new: int) -> dict[int, list[int]]:
        toks, _ = bi.run_slots(self, [(b, ",".join(map(str, ids))) for b, ids in jobs], max_new)
        return toks

    def one(self, slot: int, ids: list[int], max_new: int) -> tuple[list[int], int]:
        """One request in `slot`: its tokens and the prompt tokens it reused (a live or a parked conversation's)."""
        self.reused.pop(slot, None)
        toks = self.run([(slot, ids)], max_new)[slot]
        return toks, self.reused.get(slot, -1)

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()

    def log_text(self) -> str:
        return self.log_path.read_text(errors="replace")


def first_diff(a: list[int], b: list[int]) -> str:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"first difference at token {n}: {a[n:n + 6]} against {b[n:n + 6]}"


def same(got: list[int], want: list[int], what: str, extra: str = "") -> None:
    check(got == want and len(got) > 0, what, extra + ("" if got == want else "; " + first_diff(got, want)))


def rate(d: tuple[int, int] | None) -> float:
    return d[0] / d[1] if d and d[1] > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench" / "mistral5"))
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--long", type=int, default=9000)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--lend", action="store_true", help="also the slot lending step (waits 25 s)")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fx = Path(args.fixtures)
    pool = ids_of(fx / "prefill.ids") + ids_of(fx / "conv.ids") + ids_of(fx / "struct.ids") + ids_of(fx / "prose.ids")
    k = args.max_new

    def prompt(i: int, n: int) -> list[int]:   # a prompt of its own: the fixtures' ids from another start, cycled to n tokens
        return [pool[(i * 1009 + j) % len(pool)] for j in range(n)]

    q1 = ids_of(fx / "struct.ids")[:40]
    q2 = ids_of(fx / "conv.ids")[:40]
    n, nl = args.tokens, args.long
    P = [prompt(i, n) for i in range(5)]
    L = [prompt(10 + i, nl) for i in range(4)]
    common = [args.engine, "--model", args.model, "--serve", "--max-context", "131072", "--diag-tier-frozen", *extra]
    cached = ["--prompt-cache", "6", "--conversation-cache-mib", "2048"]

    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_slots_") as tmp:
        tmp = Path(tmp)
        info(f"REF engine: 1 slot; five prompts of {n} tokens (four with a second turn, one a third) and four of {nl}")
        ref = Engine(common + ["--max-running", "1", *cached], tmp / "ref.log")
        try:
            r1, t2, ref_rate = [], [], []
            for i in range(4):
                r1.append(ref.one(0, P[i], k)[0])
                ref_rate.append(rate(ref.drafts.get(0)))
                t2.append(ref.one(0, P[i] + r1[i] + q1, k)[0])
                if i == 0:
                    c0 = P[0] + r1[0] + q1 + t2[0]
                    t3 = ref.one(0, c0 + q2, k)[0]
            r1.append(ref.one(0, P[4], k)[0])
            rl = [ref.one(0, p, k)[0] for p in L]
        finally:
            ref.stop()
        info(f"REF: {sum(len(x) for x in r1)} + {sum(len(x) for x in t2)} + {len(t3)} + {sum(len(x) for x in rl)} tokens")

        # ---- two slots together
        info("T2 engine: 2 slots")
        e2 = Engine(common + ["--max-running", "2", *cached], tmp / "t2.log")
        try:
            got = e2.run([(0, P[0]), (1, P[1])], k)
            same(got[0], r1[0], "2 slots together: slot 0's reply equals the one-slot reference's")
            same(got[1], r1[1], "2 slots together: slot 1's reply equals the one-slot reference's")
            info("kv pool line: " + next((x for x in e2.info.splitlines() if "continuous" in x), e2.info.strip()[-120:]))
            check("continuous=1" in e2.info, "INFO announces the continuous (pooled) engine")
            check("batch_slots=2" in e2.info, "INFO announces 2 batch slots")
        finally:
            e2.stop()

        # ---- four slots: together, reuse per slot, a fifth conversation parks one, a parked one comes back
        info("T4 engine: 4 slots, the pool at its default")
        e4 = Engine(common + ["--max-running", "4", *cached], tmp / "t4.log")
        try:
            got = e4.run([(i, P[i]) for i in range(4)], k)
            for i in range(4):
                same(got[i], r1[i], f"4 slots together: slot {i}'s reply equals the reference's")
            acc = [rate(e4.drafts.get(i)) for i in range(4)]
            ref_mean = sum(ref_rate) / len(ref_rate)
            info("MTP accepted per offered draft, slots 0..3: " + " ".join(f"{a:.2f}" for a in acc) + f"; reference {ref_mean:.2f}")
            check(all(a >= 0.5 * ref_mean for a in acc), "MTP: every slot accepts at least half the reference's rate")
            for i in range(4):
                t, ru = e4.one(i, P[i] + r1[i] + q1, k)
                same(t, t2[i], f"reuse: slot {i}'s second turn equals the reference's", f"reused {ru}")
                check(ru >= len(P[i]) + len(r1[i]) - 1, f"reuse: slot {i}'s second turn continues its conversation", f"reused {ru} of {len(P[i]) + len(r1[i]) + len(q1)}")
            t, ru = e4.one(0, P[4], k)   # the fifth conversation: slot 0's (P0, two turns) is kept parked, not lost
            same(t, r1[4], "park: a fifth conversation in slot 0 equals the reference's", f"reused {ru}")
            t, ru = e4.one(1, c0 + q2, k)   # P0's third turn in slot 1: slot 1's conversation parks, P0's comes back from RAM
            same(t, t3, "park: P0's third turn in another slot (restored from RAM) equals the reference's", f"reused {ru}")
            check(ru >= len(c0) - 1, "park: the third turn continues the parked conversation", f"reused {ru} of {len(c0) + len(q2)}")
            text = e4.log_text()
            info("log: " + str(len(re.findall(r"left VRAM", text))) + " conversations left VRAM; " +
                 str(len(re.findall(r"KV pool short", text))) + " pool shortages")
            bad = re.findall(r"(?i)out of (?:device )?memory|CUDA error|illegal memory", text)
            check(not bad, "T4: no out-of-memory or CUDA error in the engine's log", ", ".join(sorted(set(bad))))
        finally:
            e4.stop()

        # ---- a small budget: the pool refuses, the request waits or an idle conversation parks
        info("POOL engine: 4 slots, --kv-pool-mib 256, four prompts of %d tokens (16,384 positions each: two fit)" % nl)
        ep = Engine(common + ["--max-running", "4", "--kv-pool-mib", "256", *cached], tmp / "pool.log")
        try:
            got = ep.run([(i, L[i]) for i in range(4)], k)
            for i in range(4):
                same(got[i], rl[i], f"small pool: slot {i}'s reply equals the reference's")
            text = ep.log_text()
            waits = len(re.findall(r"KV pool short|left VRAM|backfill waits", text))
            info(f"log: {waits} waits/shortages; kv lines: " + "; ".join(sorted(set(re.findall(r"kv pool \d+ MiB[^\n]*", text)))[:2]))
            bad = re.findall(r"(?i)out of (?:device )?memory|CUDA error|illegal memory", text)
            check(not bad, "small pool: no out-of-memory or CUDA error in the engine's log", ", ".join(sorted(set(bad))))
            check(waits > 0, "small pool: the budget refused (a conversation left VRAM or a request waited)", f"{waits} lines")
        finally:
            ep.stop()

        # ---- slot lending
        if args.lend:
            info("LEND engine: MISTRAL5_SLOT_LEND=1, 2 slots; slot 1 idles 25 s")
            el = Engine(common + ["--max-running", "2", *cached], tmp / "lend.log", env={"MISTRAL5_SLOT_LEND": "1"})
            try:
                el.one(0, P[0], k)
                a, _ = el.one(1, P[1], k)
                same(a, r1[1], "lend: slot 1's first reply equals the reference's")
                time.sleep(25)
                t, ru = el.one(1, P[1] + r1[1] + q1, k)
                same(t, t2[1], "lend: slot 1's second turn (after its cells were lent and came back) equals the reference's", f"reused {ru}")
                check(ru >= len(P[1]) + len(r1[1]) - 1, "lend: the second turn continues the lent conversation", f"reused {ru}")
                text = el.log_text()
                check(re.search(r"slot 1\): \d+ -> 0 positions backed", text) is not None, "lend: slot 1's cells left the pool while idle")
            finally:
                el.stop()

    print("multislot_gpu_test: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
