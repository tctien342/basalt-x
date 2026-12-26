"""Decisions pipelined on an engine with the slotless pass (INFO decision_batch): ProcessEngine._generate_pipelined.

A fake engine behind the real ProcessEngine logs what it receives (`in <slot>` per BGEN line the moment it arrives) and what it
answers (`out <slot>` per block), and gathers BGEN lines into one pass as the real engine does with lines that are in its input
together: it answers none of a group before the whole group (`--gather N`) is in. Each decision's block carries its own numbers
(the lp of its prompt's last id k is -0.kk, the DONE's reused is k), so a block read by the wrong request shows.

`--cont`: the real slots but 0 answer (a decision the pass refused, read the ordinary way) as the real engine did in the DB3 window (evidence-systemone/tap/new3/decisions.json, the
`serial` lists of slots 1-3): the block ends `BADM <slot> 2` (the slot goes on, no token yet) and the token comes later as the
slot's own BP / BT / BDONE lines. The pass's refusal is the engine's recorded text."""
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

FAKE = r'''import queue, sys, threading, time
dnow = threading.Event()
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
fit, batch, gather = int(opt("--fit", 4)), int(opt("--decision-batch", 0)), int(opt("--gather", 1))
cont, late, hold = "--cont" in args, float(opt("--late", 0.15)), float(opt("--hold", 0))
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
            if hold and "lpids=" not in l:     # the engine's chat priority (Follow-up 16): a chat line is taken ahead of the decision lines it holds
                answer(l)
            else:
                lines.put(l)
        elif l == "DNOW":
            note("dnow")
            dnow.set()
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
        say(f"ERR BGEN: no slotless answer for slot {slot} (a decision with a mark and a root of its own, in the pass's pockets)")
        return
    if cont and 1 <= slot < fit:       # the recorded block of a real slot, then the slot's own lines
        n = len(ids)
        for x in (f"XSLOT {slot} 0 0 0 0 0 0 -", "INFO kv_pool_free_cells=2096796 kv_pool_total_cells=2097152", "RESUME 0",
                  "PP 8 %d 22 355.8" % n, "PP 43 %d 130 329.7" % n, "PP %d %d 261 877.8" % (n - 1, n), "REUSED 0",
                  "INFO kv_pool_free_cells=2096796 kv_pool_total_cells=2097152",
                  "DONE 0 %d 261.0 0.0 length 0 0 %d 0 0 0 0 0.0 %d 0 0" % (n, k, n), f"BADM {slot} 2"):
            say(x)

        def tail():
            say(f"BP {slot} 3 -0.{k:02d} 3:-0.{k:02d} 4:-1.5")
            say(f"BT {slot} 3")
            say(f"BDONE {slot} 1 length 7.5 0 0 1 0 0 0")
        threading.Timer(late, tail).start()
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
        if hold:                       # the engine's duty-cycle gate while a chat request runs: the pass waits, the lines stay unanswered, DNOW opens it
            dnow.wait(hold)
            dnow.clear()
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
    def engine(self, d: str, decision_batch: int = 8, gather: int = 8, cont: bool = False, late: float = 0.15, hold: float = 0):
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(d) / "events.log"
        real = subprocess.Popen
        extra = ["--max-running", "4", "--fit", "4", "--log", str(self.log), "--gather", str(gather),
                 *(["--decision-batch", str(decision_batch)] if decision_batch else []), *(["--cont", "--late", str(late)] if cont else []),
                 *(["--hold", str(hold)] if hold else [])]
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
        self.assertEqual(slots, list(range(4, 12)))                                      # every line past the four real slots: only the pass answers them
        self.assertEqual([int(e.split()[1]) for e in events if e.startswith("out ")], slots)    # answered in the order written
        for e in events[:8]:
            self.assertRegex(e, r"^in \d+ BGEN \d+ 1 lpids=3,4 #\d+$")                    # never `more=1`: the engine passes only lines without it

    def test_a_line_the_pass_refuses_is_sent_again_the_ordinary_way(self):
        ks = [11, 12, 13, 50, 15, 16, 17, 18]
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, cont=True)         # the refused one goes on in a real slot, as the engine did in DB3
            got = self.run_all(engine, ks)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks, ordinary=(50,))
        ins = [e for e in events if e.startswith("in ")]
        self.assertEqual(len(ins), 9)                                                    # eight, and the refused one again
        self.assertEqual([e.split()[0] for e in events[:16]], ["in"] * 8 + ["out"] * 8)
        self.assertEqual([int(e.split()[1]) >= 4 for e in ins[:8]], [True] * 8)           # the eight went past the slots
        self.assertLess(int(ins[8].split()[1]), 4)                                       # the refused one on a real slot, `more` or not
        self.assertIn(ins[8].split()[-1], [e.split()[-1] for e in ins[:8]])              # the same held prompt

    def test_a_decision_with_a_list_of_experts_is_not_offered_to_the_pass(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, cont=True, gather=1)
            sampling = {logprobs.LPIDS_KEY: [3, 4], logprobs.AFFINITY_KEY: (0, "system", "00ff"), "temperature": 0.0, "_experts": "00ff"}
            pick = next(t for t in engine.generate([5, 6, 7, 40], 1, sampling, threading.Event()) if t is not None)
            engine.unload()
            ins = [e for e in self.events() if e.startswith("in ")]
        self.assertEqual(pick.lp[0], -0.4)
        self.assertEqual(len(ins), 1)
        self.assertLess(int(ins[0].split()[1]), 4)                                       # a real slot at once
        self.assertIn(" experts=00ff ", ins[0])

    def test_a_cancelled_request_does_not_break_the_blocks_of_the_others(self):
        ks = list(range(21, 29))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            got = self.run_all(engine, ks, cancel_after=24)
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks)                                                       # the cancelled one still read its own block
        self.assertNotIn("stop", events)                                                 # nobody is STOPped at another request's line

    def idle(self, engine):
        end = time.monotonic() + 5
        while any(engine.slot_busy) and time.monotonic() < end:
            time.sleep(0.01)
        return not any(engine.slot_busy)

    def test_a_decision_never_takes_a_real_slot_even_with_others_waiting(self):
        # DB3b: slot 0 is the engine's solo session (its line is read alone, ahead of the pass) and a real slot's line with
        # `more=1` is not passed: the pipeline writes numbers past the slots only, and no real slot is busy for it
        ks = list(range(11, 19))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, cont=True)
            got = self.run_all(engine, ks)
            self.assertTrue(self.idle(engine))
            engine.unload()
            events = self.events()
        self.check_blocks(got, ks)
        self.assertTrue(all(int(e.split()[1]) >= 4 for e in events if e.startswith("in ")))
        self.assertEqual([e.split()[0] for e in events], ["in"] * 8 + ["out"] * 8)      # one write burst, then the blocks (one pass)

    def test_one_decision_after_another_goes_to_the_same_number(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            for k in (11, 12, 13):
                self.check_blocks(self.run_all(engine, [k]), [k])
            engine.unload()
            events = self.events()
        self.assertEqual([int(e.split()[1]) for e in events if e.startswith("in ")], [4, 4, 4])

    def test_a_pass_the_engine_holds_back_is_waited_for_and_a_cancel_leaves_the_others_alone(self):
        # the engine's duty-cycle gate (chat running): the lines are written, the answers come seconds later. Nothing on the bridge
        # side ends a decision for waiting (the silence watchdog is ENGINE_SILENCE_S, and every line of a running chat resets it), a
        # cancelled one is read to the end of its own block (the engine is at the line of another request), the rest are unaffected
        ks = list(range(21, 29))
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, hold=2.0)
            began = time.monotonic()
            got = self.run_all(engine, ks, cancel_after=24)
            took = time.monotonic() - began
            engine.unload()
            events = self.events()
        self.assertGreaterEqual(took, 2.0)
        self.check_blocks(got, ks)
        self.assertNotIn("stop", events)
        self.assertEqual([e.split()[0] for e in events], ["in"] * 8 + ["out"] * 8)

    def chat_after_decisions(self, chats: int = 1, hold: float = 2.0):
        """Four decisions queued behind a held pass (the engine's duty-cycle gate), then `chats` chat requests: (events, decision
        picks, chat results, the chats' waits)."""
        ks = [11, 12, 13, 14]
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, hold=hold, gather=4)
            got, chat, errors = {}, {}, []

            def decision(k):
                sampling = {logprobs.LPIDS_KEY: [3, 4], logprobs.AFFINITY_KEY: (0, "system"), "temperature": 0.0}
                pick = None
                for t in engine.generate([5, 6, 7, k], 1, sampling, threading.Event()):
                    if t is not None and pick is None:
                        pick = t
                got[k] = pick

            def talk(i):
                began = time.monotonic()
                try:
                    chat[i] = ([t for t in engine.generate([5, 6, 7, 60 + i], 1, {"temperature": 0.0}, threading.Event()) if t is not None],
                               time.monotonic() - began)
                except Exception as e:      # noqa: BLE001
                    errors.append(e)
            threads = [threading.Thread(target=decision, args=(k,)) for k in ks]
            for t in threads:
                t.start()
            end = time.monotonic() + 10
            while sum(e.startswith("in ") for e in self.events()) < len(ks) and time.monotonic() < end:
                time.sleep(0.01)
            threads += [threading.Thread(target=talk, args=(i,)) for i in range(chats)]
            for t in threads[len(ks):]:
                t.start()
            for t in threads:
                t.join(30)
            engine.unload()
            events = self.events()
        self.assertEqual(errors, [])
        for k in ks:
            self.assertEqual(got[k].lp[0], -k / 100, k)                                  # each decision read its own block
        return events, got, chat

    def test_a_chat_request_after_queued_decisions_asks_for_the_held_pass_and_waits_for_it_only(self):
        # Follow-up 16: the engine takes a chat line ahead of the decision lines it holds. The bridge never has both outstanding:
        # a chat request takes the control lines `ctl` alone and the pipeline holds them until its last block is read, so no chat
        # block lands between decision blocks. The chat request that waits sends DNOW once: the engine runs the held pass now
        # (the fake holds it 2 s, a chat that waited for the gate cycle would wait that long), so the wait is the pass
        events, got, chat = self.chat_after_decisions()
        self.assertEqual(chat[0][0][0].lp[0], -0.60)                                      # the chat request read its own block
        self.assertEqual([e.split()[0] for e in events], ["in"] * 4 + ["dnow"] + ["out"] * 4 + ["in", "out"])
        self.assertLess(chat[0][1], 1.0)                                                  # the pass, not the 2 s hold

    def test_several_waiting_chat_requests_send_one_dnow(self):
        events, got, chat = self.chat_after_decisions(chats=3)
        self.assertEqual(events.count("dnow"), 1)
        self.assertEqual(sorted(c[0][0].lp[0] for c in chat.values()), [-0.62, -0.61, -0.60])
        self.assertLess(max(c[1] for c in chat.values()), 1.5)

    def test_no_dnow_without_a_pipeline_and_none_for_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d, hold=2.0, gather=1)
            began = time.monotonic()
            for k in (11, 12):                                                           # decisions alone, then chat alone: nobody waits for ctl
                self.run_all(engine, [k])
            pick = [t for t in engine.generate([5, 6, 7, 60], 1, {"temperature": 0.0}, threading.Event()) if t is not None]
            engine.unload()
            events = self.events()
        self.assertEqual(pick[0].lp[0], -0.60)
        self.assertNotIn("dnow", events)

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
