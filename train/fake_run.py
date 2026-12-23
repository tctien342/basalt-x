"""A stand-in for `python -m train.run --job DIR` with the same job-folder contract and no model (train/README.md):
for the server's tests and for trying the training pages. job.json may carry `fake`: {"step_s", "load_s",
"pause_s" (time a pause takes), "deaf" (never reads `control`), "fail" (the reason it ends with at step 2),
"oom_below" (runs out of card memory at step 2 while `vram_reserve_mib` is below it), "save_at" (a checkpoint at that step)}."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path


def write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    folder = ap.parse_args().job
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    fake = job.get("fake") or {}
    total = min(int(job.get("max_steps") or 6), 50)
    state = {"phase": "loading", "step": 0, "total_steps": total, "epoch": 0, "loss": None, "eval_loss": None,
             "best": None, "tok_s": 1000.0, "eta_s": None, "vram_mib": [], "ram_mib": 1, "reason": "",
             "reserve_mib": job.get("vram_reserve_mib") or 5000}

    def put(**new) -> None:
        state.update(new, updated=time.time())
        write(folder / "state.json", json.dumps(state).encode())

    def metric(**row) -> None:
        with open(folder / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), **row}) + "\n")

    def word() -> str:
        if fake.get("deaf"):
            return "run"
        try:
            return (folder / "control").read_text(encoding="utf-8").strip()
        except OSError:
            return "run"

    def wait(seconds: float) -> str:
        end = time.monotonic() + seconds
        while word() == "run" and time.monotonic() < end:
            time.sleep(0.02)
        return word()

    def finish(phase: str, why: str, step: int) -> int:
        if phase != "paused" and step:
            versions = folder / "versions"
            n = 1 + max((int(p.name[1:]) for p in versions.glob("v*") if p.name[1:].isdigit()), default=0)
            out = versions / f"v{n}"
            out.mkdir(parents=True)
            if job.get("targets") == ["ple_rows"]:                  # a knowledge pack: a finished file from the test
                write(out / "pack.plepatch", Path(fake["pack"]).read_bytes())
                (out / "report.json").write_text(json.dumps({"version": n, "step": step, "eval_loss": 1.0, "names": {"all": 1, "learnt": 1, "missed": []}}))
                put(phase=phase, reason=why)
                return 0
            (out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2,
                                                                 "base_model_name_or_path": job["name"]}))
            head = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            write(out / "adapter_model.safetensors", struct.pack("<Q", len(head)) + head + bytes(4))
            (out / "report.json").write_text(json.dumps({"version": n, "step": step, "eval_loss": state["eval_loss"],
                                                        "base_eval_loss": 2.0}))
        put(phase=phase, reason=why)
        print(f"{phase}: {why}", flush=True)
        return 0

    put()
    checkpoint = folder / "checkpoints" / "step"
    step = int(checkpoint.read_text()) if checkpoint.is_file() else 0
    if wait(fake.get("load_s", 0.05)) != "run":
        return finish("paused" if word() == "pause" else "stopped", f"{word()} while loading", 0)
    put(phase="training", step=step)
    if step == 0:
        metric(step=0, eval_loss=2.0)
    while step < total:
        said = wait(fake.get("step_s", 0.05))
        if said != "run":
            time.sleep(fake.get("pause_s", 0))
            checkpoint.parent.mkdir(exist_ok=True)
            checkpoint.write_text(str(step))
            return finish("paused" if said == "pause" else "stopped", f"{said} asked", step)
        step += 1
        loss = round(2.0 / (step + 1), 4)
        pack = job.get("targets") == ["ple_rows"]
        metric(step=step, loss=loss, lr=1e-4, tok_s=1000.0, **({"learnt": 1, "names": 2} if pack else {"grad_norm": 1.0}))
        put(step=step, loss=loss, epoch=step / total, eta_s=total - step, **({"names": {"all": 2, "learnt": 1, "missed": ["a"]}} if pack else {}))
        if step == fake.get("save_at"):
            checkpoint.parent.mkdir(exist_ok=True)
            checkpoint.write_text(str(step))
        if step == 2 and state["reserve_mib"] < fake.get("oom_below", 0):
            put(phase="failed", reason="OutOfMemoryError: CUDA out of memory")
            return 1
        if fake.get("fail") and step == 2:
            put(phase="failed", reason=fake["fail"])
            return 1
    put(eval_loss=1.0)
    metric(step=step, eval_loss=1.0)
    return finish("done", "all steps done", step)


if __name__ == "__main__":
    sys.exit(main())
