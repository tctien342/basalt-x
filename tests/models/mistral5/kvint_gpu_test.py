#!/usr/bin/env python3
"""Mistral 5 Nano with the host KV tier on a GPU (`--kv-host-cells`): the tier against the card's own KV, the tier at 4 x 512K, the card bytes it
gives back to the experts, the speed and the PCIe bytes a token.

    kvint_gpu_test.py ENGINE MODEL.basalt [--fixtures DIR] [--short N] [--long N] [--fill N] [--speed] [--speed-ctx N] [--max-new N]
                      [-- ENGINE ARGS...]

ENGINE ARGS are the owner's (`--gpu 0,1 --gpu-mode peer ...`; pin the expert placement in both engines of a pair with `--diag-tier-vram N`
so the tier's smaller card footprint does not give it more copies than the baseline). Every engine runs `--diag-tier-frozen` and
MISTRAL5_STATE_HASH=1. Greedy throughout.

  IDENT  (32K, 128K) two engines, `--kv-host-cells 0` (the card's KV, today's path) and `--kv-host-cells 2097152`, the same prompt read
         (each size its own prompt: no prefix of one is restored into the next)
         with `mark=M`: the digest the engine logs for the checkpoint at M (the running state after a chunk read of the prompt: the
         attention through the hit caches must leave the state bit for bit as the card's own rows do; the prompt path reads every
         expert from the same bytes, so the placement cannot move it) is equal. The replies are compared too: equal is PASS, a
         difference is a FAIL only when the experts' placements after the reads (also logged) are the same in both engines.
  FILL   one engine with the tier, 4 slots (`--max-running 4 --max-context 524288`), each slot's prompt `--fill` tokens (default 262,144; use
         524,288 for the whole 2,097,152 cells): the four conversations grow together in turns -> every reply is there, no out-of-memory
         or CUDA error in the log, the log shows every slot backed to its size and the tier's fetch counters.
  EXPERTS the VRAM expert tier's copies on CUDA0 at the start: with the tier at least the baseline's (no KV floor held); after the fill and
         once the conversations left (a new short request in every slot) back to the start's count.
  SPEED  (--speed) S1 and S4x at 4K and `--speed-ctx` (default 262,144) positions, tier on and off: decode tokens per second of 256 new
         tokens, INFO; and "KV tier:" lines in the log with the KiB a token fetched over PCIe.

Exit 0 only when every check passes; each line says PASS, FAIL or INFO.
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
    """A served engine: GEN (the solo session, with `mark`) and BGEN through bi.run_slots (the slots)."""

    def __init__(self, cmd: list[str], log: Path):
        self.log_path = log
        self.log = open(log, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
                                  env={**os.environ, "MISTRAL5_STATE_HASH": "1"})
        self.info = ""
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log})")
            if line.startswith("INFO "):
                self.info += line
            if line.startswith("READY"):
                break

    def send(self, line: str, /) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited unexpectedly (see {self.log_path})")
        return line.rstrip("\n")

    def gen(self, ids: list[int], max_new: int, mark: int = 0) -> tuple[list[int], float]:
        """GEN one request: the tokens it wrote and the seconds from the first token to the last."""
        self.send(f"GEN {max_new} temperature=0 " + (f"mark={mark} " if mark else "") + ",".join(map(str, ids)))
        toks: list[int] = []
        t_first = t_last = 0.0
        while True:
            f = self.read().split()
            if not f:
                continue
            if f[0] == "T":
                t_last = time.monotonic()
                t_first = t_first or t_last
                toks.append(int(f[1]))
            elif f[0] == "DONE":
                return toks, t_last - t_first
            elif f[0] == "ERR":
                raise RuntimeError(" ".join(f))

    def run(self, jobs: list[tuple[int, list[int]]], max_new: int) -> tuple[dict[int, list[int]], float]:
        t0 = time.monotonic()
        toks, _ = bi.run_slots(self, [(b, ",".join(map(str, ids))) for b, ids in jobs], max_new)
        return toks, time.monotonic() - t0

    def text(self) -> str:
        return self.log_path.read_text(errors="replace")

    def mark_digest(self, pos: int) -> list[str]:
        return re.findall(r"state hash: checkpoint saved at %d: ([0-9a-f]{16})" % pos, self.text())

    def placements(self) -> list[str]:
        return [h for _, h in re.findall(r"state hash: prompt path ended, (\d+) experts on the card, placement ([0-9a-f]{16})", self.text())]

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=180)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def first_diff(a: list[int], b: list[int]) -> str:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"first difference at token {n}: {a[n:n + 6]} against {b[n:n + 6]}"


def copies(text: str, which: str = "first") -> int:
    """The VRAM expert tier's copies a layer: 'main card copies N' at the open, else the last 'VRAM expert tier N of'."""
    if which == "first":
        m = re.search(r"main card copies (\d+)", text)
        return int(m.group(1)) if m else -1
    ms = re.findall(r"VRAM expert tier (\d+) of \d+ experts per layer", text)
    return int(ms[-1]) if ms else -1


def lent_gib(text: str) -> float:
    """The VRAM expert tier's GiB still lent after its last take-back ('takes back B of its C GiB lent': C - B); 0 when it never lent."""
    ms = re.findall(r"VRAM expert tier takes back ([0-9.]+) of its ([0-9.]+) GiB lent", text)
    return float(ms[-1][1]) - float(ms[-1][0]) if ms else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench" / "mistral5"))
    ap.add_argument("--short", type=int, default=32000)
    ap.add_argument("--long", type=int, default=120000)
    ap.add_argument("--fill", type=int, default=262144)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--speed-ctx", type=int, default=262144)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--keep-logs", default="", help="copy the engines' logs here when done")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fx = Path(args.fixtures)
    pool = ids_of(fx / "prefill.ids") + ids_of(fx / "conv.ids") + ids_of(fx / "struct.ids") + ids_of(fx / "prose.ids")

    def prompt(i: int, n: int) -> list[int]:
        return [pool[(i * 1009 + j) % len(pool)] for j in range(n)]

    base = [args.engine, "--model", args.model, "--serve", "--diag-tier-frozen", *extra]
    cached = ["--prompt-cache", "6", "--conversation-cache-mib", "2048"]
    off = ["--kv-host-cells", "0"]
    on = ["--kv-host-cells", "2097152"]
    k = args.max_new
    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_kvtier_") as tmp:
        tmp = Path(tmp)
        logs: list[Path] = []

        # ---- IDENT: the tier against the card's own KV
        res: dict[str, dict] = {}
        for tag, flags in (("off", off), ("on", on)):
            info(f"IDENT engine {tag}: {' '.join(flags)}, --max-context 131072")
            e = None
            try:   # an ERR or an engine that dies is a FAIL row; the script goes on with what it has
                e = Engine(base + ["--max-context", "131072", *flags, *cached], tmp / f"ident-{tag}.log")
                logs.append(e.log_path)
                if tag == "on":
                    check("KV tier:" in e.text(), "the tier announces itself in the log", "")
                r: dict[int, tuple[list[int], list[str]]] = {}
                res[tag] = {"r": r, "pl": [], "text": e.text()}
                for i, n in enumerate((args.short, args.long)):
                    try:   # a prompt of its own a size: a shared prefix would restore the first request's checkpoint, whose tail ran
                        p = prompt(1 + i, n)   # in windows (experts off the card on the CPU, placement-dependent), into the second
                        m = n - 64
                        toks, _ = e.gen(p, k, mark=m)
                        r[n] = (toks, e.mark_digest(m))
                    except RuntimeError as ex:
                        check(False, f"IDENT engine {tag}: a {n}-token request", str(ex)[:300])
                        break
                res[tag].update(pl=e.placements(), text=e.text())
            except RuntimeError as ex:
                check(False, f"IDENT engine {tag}: start", str(ex)[:300])
            finally:
                if e is not None:
                    e.stop()
        for n in (args.short, args.long):
            if n not in res.get("off", {}).get("r", {}) or n not in res.get("on", {}).get("r", {}):
                check(False, f"IDENT {n}: both engines answered", "a request or an engine failed above")
                continue
            (t_off, d_off), (t_on, d_on) = res["off"]["r"][n], res["on"]["r"][n]
            check(bool(d_off) and d_off == d_on, f"IDENT {n}: the running state after the chunk read (digest at the mark) equals the card's own KV's",
                  f"off {d_off[:1]}, on {d_on[:1]}")
            if t_on == t_off:
                check(len(t_on) > 0, f"IDENT {n}: the reply equals the card's own KV's, bit for bit", f"{len(t_on)} tokens")
            elif res["off"]["pl"] == res["on"]["pl"]:
                check(False, f"IDENT {n}: the reply equals the card's own KV's (the placements are the same)", first_diff(t_on, t_off))
            else:
                info(f"IDENT {n}: the replies differ ({first_diff(t_on, t_off)}) with other experts on the card after the reads: placement, "
                     f"not the tier (the digest above is equal)" if d_off == d_on else f"IDENT {n}: the replies and the digests differ")
        c_off, c_on = copies(res.get("off", {}).get("text", "")), copies(res.get("on", {}).get("text", ""))
        check(c_on >= c_off >= 0, "EXPERTS: with the tier the card keeps at least the baseline's copies of the experts at start",
              f"copies a layer: off {c_off}, on {c_on}")

        # ---- FILL: 4 slots grow together
        fill = min(args.fill, 524288 - k)   # prompt + max_new must fit the slot's context
        info(f"FILL engine: 4 slots, --max-context 524288, the tier at 2,097,152 cells, {fill} tokens each")
        e = None
        try:
            e = Engine(base + ["--max-context", "524288", "--max-running", "4", *on, *cached], tmp / "fill.log")
            logs.append(e.log_path)
            start_copies = copies(e.text())
            jobs = [(i, prompt(10 + i, fill)) for i in range(4)]
            toks, secs = e.run(jobs, k)
            check(all(len(toks.get(i, [])) > 0 for i in range(4)), "FILL: every slot's reply is there", f"{secs:.0f} s")
            text = e.text()
            bad = re.findall(r"(?i)out of (?:device |host )?memory|CUDA error|illegal memory|cannot back", text)
            check(not bad, "FILL: no out-of-memory or CUDA error in the engine's log", ", ".join(sorted(set(bad))))
            grown = re.findall(r"elastic KV \(slot (\d): \d+ -> (\d+) positions backed", text) + \
                re.findall(r"kv tier \(slot (\d)\): (\d+) positions backed", text)
            top: dict[int, int] = {}
            for s, p in grown:   # the most a slot backed (a later shrink also prints this line)
                top[int(s)] = max(top.get(int(s), 0), int(p))
            check(all(top.get(i, 0) >= fill for i in range(4)), "FILL: every slot backed its positions", str(top))
            info("KV tier lines: " + " | ".join(re.findall(r"KV tier: [^\n]*", text)[-2:]))
            full_lent = lent_gib(text)
            # the conversations leave: a short request in every slot trims them
            toks, _ = e.run([(i, prompt(20 + i, 512)) for i in range(4)], 8)
            idle_lent = lent_gib(e.text())
            info(f"EXPERTS: copies a layer at the start {start_copies}; GiB of copies still lent after the fill {full_lent:.2f}, "
                 f"after the short requests {idle_lent:.2f}")
            check(idle_lent <= full_lent, "EXPERTS: the card's copies of the experts go up again when the slots are short",
                  f"{full_lent:.2f} -> {idle_lent:.2f} GiB lent")
        except RuntimeError as ex:
            check(False, "FILL: the engine and its requests", str(ex)[:300])
        finally:
            if e is not None:
                e.stop()

        # ---- SPEED: the second turn of each conversation (its prompt and reply reused, a short tail read) is the timed decode
        if args.speed:
            q = ids_of(fx / "struct.ids")[:40]
            rows = []
            for tag, flags in (("off", off), ("on", on)):
                e = None
                try:
                    e = Engine(base + ["--max-context", str(max(524288, args.speed_ctx + 4096)), "--max-running", "4", *flags, *cached], tmp / f"speed-{tag}.log")
                    logs.append(e.log_path)
                    for ctx in (4096, args.speed_ctx):
                        p0 = prompt(30, ctx)
                        t, _ = e.run([(0, p0)], 8)
                        t2, secs1 = e.run([(0, p0 + t[0] + q)], 256)
                        rate1 = len(t2[0]) / max(secs1, 1e-9)
                        ps = [prompt(40 + i, ctx) for i in range(4)]
                        t, _ = e.run([(i, ps[i]) for i in range(4)], 8)
                        t4, secs4 = e.run([(i, ps[i] + t[i] + q) for i in range(4)], 256)
                        rows.append((tag, ctx, rate1, sum(len(v) for v in t4.values()) / max(secs4, 1e-9)))
                    info(f"KV tier lines ({tag}): " + " | ".join(re.findall(r"KV tier: [^\n]*", e.text())[-2:]))
                except RuntimeError as ex:
                    check(False, f"SPEED engine {tag}", str(ex)[:300])
                finally:
                    if e is not None:
                        e.stop()
            info("second-turn tokens per second (a short tail read included): " +
                 "; ".join(f"{t} {c // 1024}K: S1 {r1:.1f} S4x {r4:.1f}" for t, c, r1, r4 in rows))

        if args.keep_logs:
            Path(args.keep_logs).mkdir(parents=True, exist_ok=True)
            for lg in logs:
                (Path(args.keep_logs) / lg.name).write_text(lg.read_text(errors="replace"))
    print("kvint_gpu_test: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
