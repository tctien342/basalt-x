#!/usr/bin/env python3
"""Mistral 5 Nano session state on a GPU: checkpoints, parked conversations and the notes embedding (`--serve`, solo session).

    session_state_gpu_test.py ENGINE MODEL.basalt [--fixtures DIR] [--tokens N] [--max-new N] [-- ENGINE ARGS...]

Two engine runs, greedy (temperature 0) throughout:

  REF  `--prompt-cache 0 --conversation-cache-mib 0`: every request reads its whole prompt (nothing restored).
       A (N tokens), A's next turn (A + A's reply + a question), and B (A's first M tokens + another tail).
  TEST `--prompt-cache 6 --conversation-cache-mib 2048 --embed-batch 4 --embed-cap 512`:
       1. A with `mark=M`           a checkpoint at M (the tail of the prompt; N > 8192 also takes the natural tail stops)
       2. EMB probes                the conversation must not notice: ...
       3. A's next turn (live)      ... its reply equals REF's (embed left the live state alone)
       4. B                         continues from the checkpoint at M beside A's longer conversation (fork): REUSED >= M,
                                    reply equals REF's B (running_state/running_restored at a tail checkpoint, positional rows <= M)
       5. A's next turn again       B took the session, A was parked (save_cells) and comes back (restore_cells +
                                    running_restored): REUSED >= len(A) + len(reply), reply equals REF's
  EMB  determinism (the same text twice: identical), batch vs single (cosine >= 0.999), unit norm, a near-copy closer than an
       unrelated text; prints the cosine table of the layers 1, 11, 22, 33 and 44 (the notes' layer probe: `layer=L` is the state
       after the first L blocks, 44 = the last; 0 = the last).

The fixtures are the token ids of data/bench/mistral5 (conv, prose, struct, prefill); the prompt is their ids cycled to N tokens.
Exit 0 only when every check passes; each line says PASS, FAIL or INFO.
"""
from __future__ import annotations

import argparse
import base64
import math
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
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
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

    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_state_") as tmp:
        info(f"REF engine: every request reads its whole prompt ({n} tokens)")
        ref = Engine(common + ["--prompt-cache", "0", "--conversation-cache-mib", "0"], Path(tmp) / "ref.log")
        try:
            a_ref, _ = ref.gen(a, k)
            a2_ref, _ = ref.gen(a + a_ref + question, k)
            b_ref, _ = ref.gen(b, k)
        finally:
            ref.stop()

        info("TEST engine: checkpoints, parked conversations, EMB")
        eng = Engine(common + ["--prompt-cache", "6", "--conversation-cache-mib", "2048", "--embed-batch", "4", "--embed-cap", "512"],
                     Path(tmp) / "test.log")
        try:
            check("embed=4,512,3072,44," in eng.info, "INFO announces EMB (batch, cap, dim, 44 blocks, tag)", eng.info.strip()[-80:])
            a0, r0 = eng.gen(a, k, mark=m)
            check(a0 == a_ref, "A: the first read (with mark) writes the reference's reply", "" if a0 == a_ref else first_diff(a0, a_ref))

            # EMB beside the live conversation
            t1, t2, t3 = ids_of(fx / "conv.ids")[:64], ids_of(fx / "prose.ids")[:64], ids_of(fx / "struct.ids")[:64]
            v1 = eng.emb([t1])[0]
            v1b = eng.emb([t1])[0]
            check(v1 == v1b, "EMB: the same text twice gives the same vector")
            check(abs(math.sqrt(sum(x * x for x in v1)) - 1.0) < 1e-4, "EMB: unit norm")
            pair = eng.emb([t1, t2])
            check(cos(pair[0], v1) >= 0.999, "EMB: a text in a batch of two matches its own", f"cos {cos(pair[0], v1):.6f}")
            near = eng.emb([t1[:-3]])[0]
            far = eng.emb([t3])[0]
            check(cos(v1, near) > cos(v1, far), "EMB: a near-copy is closer than an unrelated text",
                  f"near {cos(v1, near):.4f} far {cos(v1, far):.4f}")
            for layer in (1, 11, 22, 33, 44):
                vl = eng.emb([t1, t2, t3], layer=layer)
                info(f"layer {layer:2d}: cos(conv,prose) {cos(vl[0], vl[1]):.4f}  cos(conv,struct) {cos(vl[0], vl[2]):.4f}  "
                     f"cos(prose,struct) {cos(vl[1], vl[2]):.4f}")
            last44 = eng.emb([t1], layer=44)[0]
            check(cos(last44, v1) > 0.9999, "EMB: layer 44 is the last (layer 0)", f"cos {cos(last44, v1):.6f}")

            a2, r2 = eng.gen(a + a0 + question, k)
            check(a2 == a2_ref and r2 >= len(a) + len(a0) - 1, "A's next turn after EMB: live state untouched, reply equals the reference's",
                  f"reused {r2}" + ("" if a2 == a2_ref else "; " + first_diff(a2, a2_ref)))

            bf, rb = eng.gen(b, k)
            check(rb >= m, "B: continues from the checkpoint at the mark", f"reused {rb} of {len(b)}, mark {m}")
            check(bf == b_ref, "B: the reply from the checkpoint equals a full read's", "" if bf == b_ref else first_diff(bf, b_ref))

            a3, r3 = eng.gen(a + a0 + question, k)
            check(r3 >= len(a) + len(a0) - 1, "A's next turn after B: the parked conversation comes back", f"reused {r3} of {len(a) + len(a0) + len(question)}")
            check(a3 == a2_ref, "A's next turn after B: the reply equals the reference's", "" if a3 == a2_ref else first_diff(a3, a2_ref))
        finally:
            eng.stop()
    print("session_state_gpu_test: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
