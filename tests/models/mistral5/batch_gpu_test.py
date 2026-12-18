#!/usr/bin/env python3
"""Mistral 5 Nano's batch window on a GPU: the slots' windows as ONE window (P1), against the slots in turns (P0).

    batch_gpu_test.py ENGINE MODEL.basalt [--fixtures DIR] [--check-tokens N] [--tokens N] [--prompt-tokens N] [-- ENGINE ARGS...]

  1. `--diag-batch-check` with 2 and 4 slots (`--diag-tier-frozen`, the check's own pinning needs the tier still): every row of every
     composition bitwise its alone run from a fresh start, and the control pass; PASS only on "PASSED" and exit code 0.
  2. tools/batch_identity.py, 1, 2 and 4 slots: every slot's tokens equal its one-slot run (identity of the served tokens), with the
     batch window (default) and with MISTRAL5_BATCH=0 (the slots in turns, P0): INFO the tokens per second of each: S1, S2m, S4x
     and the batch window's gain over turns. The identity lines are PASS/FAIL; the speed lines are measurements only. The identity engines
     all get `--diag-tier-vram 100` (`--tier-vram N`): without one placement for 1, 2 and 4 slots even a single slot "differs" from its reference.

The engine arguments (after `--`) go to every engine run (e.g. `--gpu 0,1 --gpu-mode peer`); `--diag-tier-frozen` is added to each.
Exit 0 only when every PASS/FAIL line passes.
"""
from __future__ import annotations

import argparse
import os
import re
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


def run(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 7200) -> tuple[int, str]:
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench" / "mistral5"))
    ap.add_argument("--check-tokens", type=int, default=600, help="the prompt of --diag-batch-check")
    ap.add_argument("--tokens", type=int, default=64, help="new tokens a slot in the identity runs")
    ap.add_argument("--prompt-tokens", type=int, default=1024, help="each fixture's first N tokens in the identity runs")
    ap.add_argument("--tier-vram", type=int, default=100, help="--diag-tier-vram of the identity runs (the same expert placement in every engine)")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if "--diag-tier-frozen" not in extra:
        extra = extra + ["--diag-tier-frozen"]
    # The identity runs compare engines of 1, 2 and 4 slots: pin the VRAM expert copies to the same count in all of them (a different slot count
    # sizes the tier differently, the experts that sit on the card differ and so do the last bits: a false "DIFFERS" even at one slot).
    id_extra = extra if "--diag-tier-vram" in extra else extra + ["--diag-tier-vram", str(args.tier_vram)]
    fx = Path(args.fixtures)

    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_batch_") as tmp:
        tok = Path(tmp) / "prompt.ids"
        ids = (ids_of(fx / "prose.ids") + ids_of(fx / "conv.ids") + ids_of(fx / "struct.ids"))[:args.check_tokens]
        tok.write_text(",".join(map(str, ids)))
        for n in (2, 4):
            info(f"--diag-batch-check, {n} slots, a prompt of {len(ids)} tokens")
            rc, out = run([args.engine, "--model", args.model, "--max-running", str(n), "--tokens-file", str(tok), "--max-new", "8",
                           "--diag-batch-check", *extra])
            (Path(tmp) / f"check{n}.out").write_text(out)
            tail = [x for x in out.splitlines() if x.strip()][-4:]
            check(rc == 0 and "PASSED" in out and "FAILED" not in out, f"batch check, {n} slots: every row bitwise its alone run",
                  " | ".join(tail)[-300:])

        rates: dict[str, dict[int, float]] = {}
        for label, env in (("batch window", {}), ("in turns (MISTRAL5_BATCH=0)", {"MISTRAL5_BATCH": "0"})):
            info(f"batch_identity: {label}")
            logdir = Path(tmp) / ("on" if not env else "off")
            logdir.mkdir()
            rc, out = run([sys.executable, str(ROOT / "tools" / "batch_identity.py"), args.engine, "--model", args.model, "--slots", "1,2,4",
                           "--tokens", str(args.tokens), "--prompt-tokens", str(args.prompt_tokens), "--fixtures", str(fx),
                           "--log-dir", str(logdir), "--", *id_extra], env)
            for line in out.splitlines():
                if " slots: " in line or "IDENTICAL" in line or "DIFFERS" in line:
                    info(line.strip()[:300])
            check(rc == 0 and "BATCH IDENTICAL" in out, f"{label}: every slot's tokens equal its one-slot run", f"exit {rc}")
            rates[label] = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^(\d+) slots: \d+ tokens in [\d.]+ s = ([\d.]+) tok/s", out, re.M)}
        on, off = rates.get("batch window", {}), rates.get("in turns (MISTRAL5_BATCH=0)", {})
        for n, name in ((1, "S1"), (2, "S2m"), (4, "S4x")):
            if n in on and n in off and off[n] > 0:
                info(f"{name}: batch window {on[n]:.1f} tok/s, in turns {off[n]:.1f} tok/s ({on[n] / off[n]:.2f}x)")
    print("batch_gpu_test: " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
