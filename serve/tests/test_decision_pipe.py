"""Decisions pipelined on an engine with the slotless pass (INFO decision_batch): ProcessEngine._generate_pipelined.

A fake engine behind the real ProcessEngine logs what it receives (`in <slot>` per BGEN line the moment it arrives) and what it
answers (`out <slot>` per block), and gathers BGEN lines into one pass as the real engine does with lines that are in its input
together: it answers none of a group before the whole group (`--gather N`) is in. Each decision's block carries its own numbers
(the lp of its prompt's last id k is -0.kk, the DONE's reused is k), so a block read by the wrong request shows."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.api import logprobs
from serve.engine.process import ProcessEngine

FAKE = r'''import queue, sys, threading
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
fit, batch, gather = int(opt("--fit", 4)), int(opt("--decision-batch", 0)), int(opt("--gather", 1))
log, lock = open(opt("--log"), "a"), threading.Lock()
def note(text):
    with lock:
        log.write(text + "\n")
        log.flush()
def say(text):
    with lock:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
lines, prompts = queue.Queue(), {}
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l.startswith("PROMPTI"):
            h = len(prompts) + 1
            prompts[h] = [int(x) for x in l.split()[-1].split(",")]
            say(f"PROMPT {h} {len(prompts[h])}")
        elif l.startswith("BGEN "):
            note("in " + l.split()[1] + " " + l)
            lines.put(l)
        elif l.startswith(("STOP", "BSTOP")):
            note("stop")
        elif l.startswith("PMATCH "):
            say(f"PMATCH {l.split()[1]} " + " ".join("0:0" for _ in range(fit)))
        # PFREE, STATS ...: no answer
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
say("INFO engine=0.0.1 text_prompt=1 batch_slots=%d%s" % (fit, f" decision_batch={batch}" if batch else ""))
say("READY 4096 stop")
seen, refused = set(), set()
def answer(l):
    f = l.split()
    slot, h = int(f[1]), int(f[-1][1:])
    ids = prompts[h]
    k = ids[-1]
    note("out " + str(slot))
    if k == 50 and h not in refused:               # the pass cannot answer it
        refused.add(h)
        say("ERR BGEN: no slotless answer (test)")
        return
    say(f"P 3 -0.{k:02d} 3:-0.{k:02d} 4:-1.5")
    say("T 3")
    say(f"DONE 1 {len(ids)} 2.0 1.0 length 0 0 {k}")
    say(f"BADM {slot} 0")
def main():
    while True:
        l = lines.get()
        if l is None:
            break
        group = [l]
        if int(l.split()[-1][1:]) not in seen:
            while len(group) < gather:
                try:
                    nxt = lines.get(timeout=5)
                except queue.Empty:
                    break
                group.append(nxt)
        for g in group:
            seen.add(int(g.split()[-1][1:]))
        for g in group:
            answer(g)
try:
    main()
except BaseException:
    import traceback
    note('crash ' + traceback.format_exc())
    raise
'''


class Pipe(unittest.TestCase):
    def engine(self, d: str, decision_batch: int = 8, gather: int = 8):
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(d) / "events.log"
        real = subprocess.Popen
        extra = ["--max-running", "4", "--fit", "4", "--log", str(self.log), "--gather", str(gather),
                 *(["--decision-batch", str(decision_batch)] if decision_batch else [])]
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", extra)
        return engine

    def events(self) -> list[str]:
        return self.log.read_text().split("\n")[:-1] if self.log.exists() else []

    def run_all(self, engine, ks, cancel_after: int | None = None):
        """One decision per k concurrently; {k: (pick token, its sampling dict)}. `cancel_after`: the k whose request is cancelled
        once every line is in."""
        got, errors = {}, []
        barrier, cancels = threading.Barrier(len(ks)), {k: threading.Event() for k in ks}

        def one(k):
            sampling = {logprobs.LPIDS_KEY: [3, 4], logprobs.AFFINITY_KEY: (0, "system"), "temperature": 0.0}
            barrier.wait()
            try:
                pick = None
                for t in engine.generate([5, 6, 7, k], 1, sampling, cancels[k]):
                    if t is not None and pick is None:
                        pick = t
                got[k] = (pick, sampling)
            except Exception as e:      # noqa: BLE001
                errors.append((k, e))

        threads = [threading.Thread(target=one, args=(k,)) for k in ks]
        for t in threads:
            t.start()
        if cancel_after is not None:
            end = time.monotonic() + 20
            while sum(e.startswith("in ") for e in self.events()) < len(ks) and time.monotonic() < end:
                time.sleep(0.01)
            cancels[cancel_after].set()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertFalse(any(t.is_alive() for t in threads))
        return got

    def check_blocks(self, got, ks, ordinary=()):
        self.assertEqual(sorted(got), sorted(ks))
        for k, (pick, sampling) in got.items():
            self.assertEqual(pick.lp[0], -k / 100, k)                       # its own P line
            if k not in ordinary:                                           # (the ordinary path reads the engine's `last`)
                self.assertEqual(sampling[logprobs.DONE_KEY]["reused"], k, k)   # and its own DONE

    def test_eight_decisions_write_eight_lines_then_read_eight_blocks(self):
        ks = list(range(11, 19))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            got = self.run_all(engine, ks)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks)
        self.assertEqual([e.split()[0] for e in events], ["in"] * 8 + ["out"] * 8)       # one burst of lines, then the blocks
        slots = [int(e.split()[1]) for e in events if e.startswith("in ")]
        self.assertEqual(sorted(slots[:4]), [0, 1, 2, 3])                                # four real slots
        self.assertEqual(slots[4:], [4, 5, 6, 7])                                        # four past them
        self.assertEqual([int(e.split()[1]) for e in events if e.startswith("out ")], slots)    # answered in the order written
        for e in events[:8]:
            self.assertRegex(e, r"^in \d BGEN \d 1 lpids=3,4 (more=1 )?#\d+$")

    def test_a_line_the_pass_refuses_is_sent_again_the_ordinary_way(self):
        ks = [11, 12, 13, 50, 15, 16, 17, 18]
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            got = self.run_all(engine, ks)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks, ordinary=(50,))
        ins = [e for e in events if e.startswith("in ")]
        self.assertEqual(len(ins), 9)                                                    # eight, and the refused one again
        self.assertEqual([e.split()[0] for e in events[:16]], ["in"] * 8 + ["out"] * 8)
        self.assertLess(int(ins[8].split()[1]), 4)                                       # on a real slot
        self.assertIn(ins[8].split()[-1], [e.split()[-1] for e in ins[:8]])              # the same held prompt

    def test_a_cancelled_request_does_not_break_the_blocks_of_the_others(self):
        ks = list(range(21, 29))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            got = self.run_all(engine, ks, cancel_after=24)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks)                                                       # the cancelled one still read its own block
        self.assertNotIn("stop", events)                                                 # nobody is STOPped at another request's line

    def test_no_decision_batch_in_info_the_lines_go_one_at_a_time(self):
        ks = list(range(31, 39))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, decision_batch=0, gather=1)
            got = self.run_all(engine, ks)
            engine.unload()
            events = self.events()
        self.assertEqual([e.split()[0] for e in events], ["in", "out"] * 8)              # a line is written when the block before it was read
        self.assertLess(max(int(e.split()[1]) for e in events if e.startswith("in ")), 4)
        self.check_blocks(got, ks, ordinary=ks)

    def test_the_pipeline_holds_at_most_decision_batch_lines(self):
        ks = list(range(41, 49))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, decision_batch=2, gather=2)
            got = self.run_all(engine, ks)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks)
        open_lines, top = 0, 0
        for e in events:
            open_lines += 1 if e.startswith("in ") else -1 if e.startswith("out ") else 0
            top = max(top, open_lines)
        self.assertLessEqual(top, 2)


if __name__ == "__main__":
    unittest.main()
