#!/usr/bin/env python3
"""Mistral 5 Nano session state on a GPU: checkpoints, parked conversations and the notes embedding (`--serve`, solo session).

    session_state_gpu_test.py ENGINE MODEL.basalt [--fixtures DIR] [--tokens N] [--max-new N] [-- ENGINE ARGS...]

Greedy (temperature 0), `--diag-tier-frozen` added unless the engine arguments give it (which experts sit on the card never
changes: the only way two runs of a prompt can give the same bits). Why four engines: a prompt read in chunks (tensor cores) and
the same rows read in windows (mmvq, a short tail, a continuation) are NOT bit-identical on this model, so a reply after a
checkpoint, a park or a continuation can differ from a whole-prompt read's by a near-tie flip with nothing wrong in the state.
The checks that fail the test therefore compare runs that take the SAME reads; the whole-read reference is information.

  REF  `--prompt-cache 0 --conversation-cache-mib 0`: A and B read whole (INFO only: how the reads' numerics differ).
  CTLA `--prompt-cache 6 --conversation-cache-mib 2048 --embed-batch 4 --embed-cap 512`: A with `mark=M` (chunk to M, a tail in
       windows), the same EMB requests as TEST, then A's next turn live (reuses A + reply).
  CTLB the same flags, fresh: B (A's first M tokens + another tail) with `mark=M`: the chunk to M and the tail in windows.
  TEST the same flags:
       1. A with `mark=M`           = CTLA's reply (the same reads)
       2. EMB probes                the conversation must not notice: ...
       3. A's next turn (live)      ... its reply = CTLA's (embed left the live state alone), REUSED >= len(A) + len(reply) - 1
       4. B                         continues from the checkpoint at M beside A's longer conversation (fork): REUSED >= M, its reply
                                    = CTLB's (the restored checkpoint is the state a read to M leaves)
       5. A's next turn again       B took the session, A was parked (save_cells) and comes back (restore_cells +
                                    running_restored): REUSED >= len(A) + len(reply) - 1, reply = step 3's
  EMB  determinism (the same text twice: identical), batch vs single (cosine >= 0.999), unit norm, a near-copy closer than an
       unrelated text; prints the cosine table of the layers 1, 11, 22, 33 and 44 (the notes' layer probe: `layer=L` is the state
       after the first L blocks, 44 = the last; 0 = the last).

The fixtures are the token ids of data/bench/mistral5 (conv, prose, struct, prefill); the prompt is their ids cycled to N tokens.
What can fail the test is the STATE, through digests the engine logs (MISTRAL5_STATE_HASH, set here): the running state (and the cells
around EMB) is the same after EMB as before, the checkpoint a fork restores is the one saved at the mark, and equals a fresh read's.
The replies are compared as INFO with which experts sat on the card after each read: the prompt path's lend and take-back moves them
(--diag-tier-frozen only stops promotions), an expert off the card is computed on the CPU, so two runs of one prompt agree to the bit
only where the placement does.
Exit 0 only when every check passes; each line says PASS, FAIL or INFO.
"""
from __future__ import annotations

import argparse
import base64
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
fails = 0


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
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        # MISTRAL5_STATE_HASH: the engine logs a digest of the running state at a checkpoint's save and restore and around EMB
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
                                  env={**os.environ, "MISTRAL5_STATE_HASH": "1"})
        self.info = ""
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("INFO "):
                self.info = line
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def line(self) -> str:
        s = self.p.stdout.readline()
        if not s:
            raise RuntimeError("engine exited unexpectedly")
        return s.rstrip("\n")

    def gen(self, ids: list[int], max_new: int, mark: int = 0) -> tuple[list[int], int]:
        """GEN one request: the tokens it wrote and the prompt tokens it reused."""
        self.send(f"GEN {max_new} temperature=0 " + (f"mark={mark} " if mark else "") + ",".join(map(str, ids)))
        toks: list[int] = []
        reused = -1
        while True:
            line = self.line()
            f = line.split()
            if not f:
                continue
            if f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "REUSED":
                reused = int(f[1])
            elif f[0] == "DONE":
                return toks, reused
            elif f[0] == "ERR":
                raise RuntimeError(line)

    def emb(self, texts: list[list[int]], layer: int = 0, pool: str = "mean") -> list[list[float]]:
        self.send(f"EMB layer={layer} pool={pool} " + " ; ".join(" ".join(map(str, t)) for t in texts))
        while True:
            line = self.line()
            if line.startswith("ERR EMB"):
                raise RuntimeError(line)
            if line.startswith("EMB OK"):
                break
        vecs: list[list[float]] = []
        for _ in texts:
            f = self.line().split()
            raw = base64.b64decode(f[2])
            vecs.append(list(struct.unpack(f"<{len(raw) // 4}f", raw)))
        return vecs

    def hashes(self, what: str, pos: int | None = None) -> list[str]:
        """The state digests the engine logged for `what` ("checkpoint saved", "checkpoint restored") at `pos`, in order."""
        pat = re.compile(r"state hash: " + what + (r" at %d: ([0-9a-f]{16})" % pos if pos is not None else r" at \d+: ([0-9a-f]{16})"))
        return [m.group(1) for line in self.log_path.read_text(errors="replace").splitlines() if (m := pat.search(line))]

    def embed_states(self) -> list[str]:
        """What the engine logged after each EMB: "same" or "DIFFERENT" (its live state before and after)."""
        return re.findall(r"state hash: embed live state .* \((same|DIFFERENT)\)", self.log_path.read_text(errors="replace"))

    def placements(self) -> list[str]:
        """Which experts sat on the card after each read (the prompt path's lend and take-back moves them)."""
        return re.findall(r"state hash: prompt path ended, (\d+) experts on the card, placement ([0-9a-f]{16})", self.log_path.read_text(errors="replace"))

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def first_diff(a: list[int], b: list[int]) -> str:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"first difference at token {n}: {a[n:n + 6]} against {b[n:n + 6]}"


def emb_probes(eng: "Engine", fx: Path, verify: bool) -> None:
    """The EMB requests of the test (the same on every engine of one history); with `verify` their checks run too."""
    t1, t2, t3 = ids_of(fx / "conv.ids")[:64], ids_of(fx / "prose.ids")[:64], ids_of(fx / "struct.ids")[:64]
    v1 = eng.emb([t1])[0]
    v1b = eng.emb([t1])[0]
    pair = eng.emb([t1, t2])
    near = eng.emb([t1[:-3]])[0]
    far = eng.emb([t3])[0]
    layers = {layer: eng.emb([t1, t2, t3], layer=layer) for layer in (1, 11, 22, 33, 44)}
    last44 = eng.emb([t1], layer=44)[0]
    if not verify:
        return
    check(v1 == v1b, "EMB: the same text twice gives the same vector")
    check(abs(math.sqrt(sum(x * x for x in v1)) - 1.0) < 1e-4, "EMB: unit norm")
    check(cos(pair[0], v1) >= 0.999, "EMB: a text in a batch of two matches its own", f"cos {cos(pair[0], v1):.6f}")
    check(cos(v1, near) > cos(v1, far), "EMB: a near-copy is closer than an unrelated text", f"near {cos(v1, near):.4f} far {cos(v1, far):.4f}")
    for layer, vl in layers.items():
        info(f"layer {layer:2d}: cos(conv,prose) {cos(vl[0], vl[1]):.4f}  cos(conv,struct) {cos(vl[0], vl[2]):.4f}  "
             f"cos(prose,struct) {cos(vl[1], vl[2]):.4f}")
    check(cos(last44, v1) > 0.9999, "EMB: layer 44 is the last (layer 0)", f"cos {cos(last44, v1):.6f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench" / "mistral5"))
    ap.add_argument("--tokens", type=int, default=9000)
    ap.add_argument("--max-new", type=int, default=32)
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fx = Path(args.fixtures)
    pool = ids_of(fx / "prefill.ids") + ids_of(fx / "conv.ids") + ids_of(fx / "struct.ids") + ids_of(fx / "prose.ids")
    n, m, k = args.tokens, args.tokens - 64, args.max_new
    base = [pool[i % len(pool)] for i in range(n)]
    tail_a = base[m:]
    tail_b = [pool[(i * 7 + 3) % len(pool)] for i in range(len(tail_a) + 8)]   # another tail of its own
    a = base
    b = base[:m] + tail_b
    question = ids_of(fx / "struct.ids")[:40]
    common = [args.engine, "--model", args.model, "--serve", "--max-context", str(max(16384, n + 4096)), *extra]

    if not any(x == "--diag-tier-frozen" for x in extra):
        common.append("--diag-tier-frozen")
    cached = ["--prompt-cache", "6", "--conversation-cache-mib", "2048", "--embed-batch", "4", "--embed-cap", "512"]

    def agree(x: list[int], y: list[int]) -> str:
        return f"{sum(1 for p, q in zip(x, y) if p == q)} of {max(len(x), len(y))} tokens agree" + ("" if x == y else "; " + first_diff(x, y))

    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_state_") as tmp:
        info(f"REF engine: every request reads its whole prompt ({n} tokens)")
        ref = Engine(common + ["--prompt-cache", "0", "--conversation-cache-mib", "0"], Path(tmp) / "ref.log")
        try:
            a_ref, _ = ref.gen(a, k)
            b_ref, _ = ref.gen(b, k)
        finally:
            ref.stop()

        info("CTLA engine: A with mark, then A's next turn, nothing else")
        ctl = Engine(common + cached, Path(tmp) / "ctla.log")
        try:
            a_c, _ = ctl.gen(a, k, mark=m)
            emb_probes(ctl, fx, False)   # (the same history as the TEST engine's: its EMB requests move which experts sit on the card)
            a2_c, rc = ctl.gen(a + a_c + question, k)
            mark_ctla = ctl.hashes("checkpoint saved", m)
        finally:
            ctl.stop()
        info(f"CTLA: A's next turn reused {rc} of {len(a) + len(a_c) + len(question)}")

        info("CTLB engine: B with mark, fresh")
        ctl = Engine(common + cached, Path(tmp) / "ctlb.log")
        try:
            b_c, _ = ctl.gen(b, k, mark=m)
            mark_ctlb = ctl.hashes("checkpoint saved", m)
        finally:
            ctl.stop()

        info("TEST engine: checkpoints, parked conversations, EMB")
        eng = Engine(common + cached, Path(tmp) / "test.log")
        try:
            check("embed=4,512,3072,44," in eng.info, "INFO announces EMB (batch, cap, dim, 44 blocks, tag)", eng.info.strip()[-80:])
            a0, r0 = eng.gen(a, k, mark=m)
            check(a0 == a_c, "A: the first read (with mark) writes what an undisturbed engine's does", "" if a0 == a_c else first_diff(a0, a_c))
            info("A against the whole-prompt read: " + agree(a0, a_ref))

            # EMB beside the live conversation (the engine's digests of the live state, cells included, before and after each request)
            mark_a = eng.hashes("checkpoint saved", m)
            emb_probes(eng, fx, True)
            es = eng.embed_states()
            check(len(es) > 0 and all(x == "same" for x in es), "EMB: the live state (running state and cells) is untouched",
                  f"{len(es)} requests, " + ("every digest the same" if all(x == "same" for x in es) else str(es)))

            a2, r2 = eng.gen(a + a0 + question, k)
            check(r2 == rc, "A's next turn after EMB: reuses what an undisturbed engine does", f"reused {r2} (undisturbed {rc})")
            info("A's next turn after EMB against the control with the same EMB history: " + agree(a2, a2_c))
            check(r2 >= len(a) + len(a0) - 1, "A's next turn after EMB: continues the live conversation", f"reused {r2}")

            bf, rb = eng.gen(b, k)
            check(rb >= m, "B: continues from the checkpoint at the mark", f"reused {rb} of {len(b)}, mark {m}")
            # the state, not its numerics: the digest of the state the checkpoint restored is the one saved at the mark, and the one a
            # fresh read of B leaves at the mark (the prompt path reads every expert from the same bytes: placement cannot move it)
            mark_restored = eng.hashes("checkpoint restored", m)
            check(bool(mark_a) and bool(mark_restored) and mark_restored[-1] == mark_a[0],
                  "B: the restored checkpoint is the state saved at the mark", f"saved {mark_a[:1]}, restored {mark_restored[-1:]}")
            check(bool(mark_ctlb) and bool(mark_a) and mark_ctlb[0] == mark_a[0] and bool(mark_ctla) and mark_ctla[0] == mark_a[0],
                  "B: the state at the mark equals a fresh read's (A's, CTLA's, CTLB's saves)",
                  f"TEST {mark_a[:1]}, CTLA {mark_ctla[:1]}, CTLB {mark_ctlb[:1]}")
            # the replies: bitwise only where the expert placement is the same (a read's lend and take-back moves it, and an expert
            # off the card is computed on the CPU), so INFO with the placements
            info("B's reply from the checkpoint against a fresh read's: " + agree(bf, b_c))
            info("B against the whole-prompt read: " + agree(bf, b_ref))
            info("experts on the card after each read (count, placement), TEST: " + ", ".join(f"{n}/{h[:6]}" for n, h in eng.placements()))

            a3, r3 = eng.gen(a + a0 + question, k)
            check(r3 >= len(a) + len(a0) - 1, "A's next turn after B: the parked conversation comes back", f"reused {r3} of {len(a) + len(a0) + len(question)}")
            check(a3 == a2, "A's next turn after B: the reply equals the one before it", "" if a3 == a2 else first_diff(a3, a2))
        finally:
            eng.stop()
    print("session_state_gpu_test: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
