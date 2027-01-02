"""serve/tool_jobs.py: a slow call becomes a job, its result reaches the model in each of the ways, and the next turn reads what the engine holds."""
import json
import re
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch, scratch, tool_jobs, tool_prompt
from serve.api.openai import openai_chunks
from serve.magic_call import Runs
from serve.models.qwen import Qwen
from serve.service import Service
from serve.system_tools import Tools
from serve.tests.test_magic_call import Box
from serve.tests.test_thinking_batch import MockEngine, Tok, frame, joined

DRAW = {"kind": "sandbox", "description": "Draws a picture.", "params": [{"name": "s", "type": "number", "about": "", "required": True}], "code": "def run(s):\n    return s", "default": True, "async": True}
ASK = [{"role": "user", "content": "Draw a cat."}]
READ = {"name": "read", "description": "Reads.", "parameters": {"type": "object", "properties": {}}}
LINE = re.compile(r"\[job [0-9a-f]{6} is running\.+ done in \d+ s\]")


def draw(seconds, ident="d"):
    return {"id": ident, "tool": "internal_draw", "args": {"s": seconds}}


class Base(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home, True)
        for name, value in (("GRACE_S", 0.3), ("ASK_S", 0.2), ("DOT_S", 0.2)):
            self.addCleanup(setattr, tool_jobs, name, getattr(tool_jobs, name))
            setattr(tool_jobs, name, value)
        self.stopped = []

        def slept(tools, name, entry, args, sandbox, stop=None, tmp=None):
            ends = time.monotonic() + args["s"]
            while time.monotonic() < ends:
                if stop is not None and stop.wait(0.02):
                    self.stopped.append(args["s"])
                    break
                time.sleep(0.01)
            return {"ok": True, "result": f"cat after {args['s']} <|im_end|>", "ms": 1, "cut": 0}
        patch = mock.patch.object(Tools, "run", slept)
        patch.start()
        self.addCleanup(patch.stop)

    def service(self, *replies, **spec):
        tok, dialect = Tok(), Qwen()
        engine = MockEngine(tok, [*replies] or ["x"], max_context=65536)
        svc = Service(engine, tok, dialect.template((Path(__file__).parents[1] / "chat_template.jinja").read_text()), dialect=dialect)
        svc.mini_tools_helper, svc.answer_room, svc.mini_sandbox = True, 0, Box()
        svc.system_tools = Tools(self.home + "/a.tools.sqlite", scratch=scratch.Scratch(self.home + "/s"))
        svc.system_tools.save("internal_draw", {**DRAW, **spec})
        self.svc, self.engine, self.tok = svc, engine, tok
        return svc

    def turn(self, messages, tools=None, cancel=None, params=None):
        svc, cancel = self.svc, cancel or threading.Event()
        ids, thinking, cap = svc.prepare(messages, tools, {}, 4096, mini=True)
        evs = [x for kind, x in svc.request_ctx.prepared["scratch"].following(svc.run(ids, thinking, tools, cap, params or {}, cancel)) if kind == "event"]
        said = {"role": "assistant", "content": joined(evs, "content"), "reasoning_content": joined(evs, "reasoning")}
        if calls := [e.call for e in evs if e.kind == "tool_call"]:
            said["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls]
        return said

    def read(self, i):
        return self.tok.decode(list(self.engine.requests[i][0]))


class ConsoleSteps(Base):
    def test_the_consoles_chat_hears_of_each_run_and_other_clients_do_not(self):
        for console in (True, False):
            with self.subTest(console=console), tempfile.TemporaryDirectory() as self.home:
                svc = self.service("Hm.\n</think>\n\n" + frame(draw(0)), "So.\n</think>\n\nDone.")
                req = {"messages": ASK, "stream": True, **({"console": True} if console else {})}
                ids, thinking, cap = svc.prepare(ASK, None, {}, 4096, mini=True)
                svc.monitor.begin("/v1/chat/completions", req)
                chunks = list(svc.monitor.capture(openai_chunks(svc, req, ids, thinking, None, cap, threading.Event()), "openai"))
                svc.monitor.finish()
                steps = [c["private_step"] for c in chunks if c and "private_step" in c]
                if not console:
                    self.assertEqual(steps, [])
                    continue
                begun, done = steps
                self.assertEqual((begun["index"], begun["ms"], "result" in begun["calls"][0]), (0, None, False))
                self.assertEqual((done["index"], done["calls"][0]["tool"], done["calls"][0]["ok"]), (0, "internal_draw", True))
                self.assertIn("cat after 0", done["calls"][0]["result"])
                reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks if c and c["choices"])
                self.assertIn("internal_draw", reasoning[done["from"]:done["to"]])
                self.assertNotIn("internal_draw", reasoning[:done["from"]] + reasoning[done["to"]:])
                self.assertFalse([k for k in done if k.startswith("_")])


class Replies(Base):
    def test_a_quick_call_is_no_job(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(0)), "So.\n</think>\n\nDone.")
        said = self.turn(ASK)
        self.assertEqual(said["content"], "Done.")
        self.assertIn("cat after 0", self.read(1))
        self.assertNotIn("running", self.read(1)[self.read(1).index("<tool_response>"):])
        self.assertFalse(self.svc.system_tools.jobs.chats)

    def test_the_reply_stays_open_and_the_next_turn_reads_what_the_engine_holds(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(1)), "It runs.\n</think>\n\nI draw it now.", "It is there.\n</think>\n\nHere is your cat.", "Yes.\n</think>\n\nSure.")
        said = self.turn(ASK)
        self.assertRegex(said["content"], r"^I draw it now\.\n\n" + LINE.pattern + r"\n\nHere is your cat\.$")
        self.assertIn("cat after 1", said["reasoning_content"])
        third = self.read(2)
        self.assertRegex(third, r"I draw it now\.<\|im_end\|>\n<\|im_start\|>system\nJob [0-9a-f]{6} \(internal_draw\) is done after 1 s\. Its result: \{.*cat after 1 \\u003c\|im_end\|\\u003e.*\}<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n$")
        self.assertNotIn("[job", third)
        self.turn([*ASK, said, {"role": "user", "content": "Nice?"}])
        self.assertTrue(self.read(3).startswith(third + "It is there.\n</think>\n\nHere is your cat."), self.read(3)[-1500:])
        self.assertFalse(self.svc.system_tools.jobs.chats)
        # a client that keeps no thinking
        got = tool_jobs.restored([{"role": "assistant", "content": said["content"]}], self.svc.system_tools.calls)
        self.assertEqual([m["content"] for m in got], ["I draw it now.", "Here is your cat."])

    def test_it_is_told_behind_the_next_result(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(0.45)), "Meanwhile.\n\n" + frame(draw(0.2, "e")), "So.\n</think>\n\nBoth.", "Yes.\n</think>\n\nSure.")
        said = self.turn(ASK)
        self.assertEqual(said["content"], "Both.")
        third = self.read(2)
        self.assertRegex(third, r"</tool_response><\|im_end\|>\n<\|im_start\|>system\nJob [0-9a-f]{6} \(internal_draw\) is done")
        self.turn([*ASK, said, {"role": "user", "content": "Nice?"}])
        self.assertTrue(self.read(3).startswith(third + "So.\n</think>\n\nBoth."), self.read(3)[-1500:])

    def test_the_model_asks(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(0.8)), "x", "x", "So.\n</think>\n\nThere.")
        real = self.engine.generate

        def generate(ids, *a, **k):
            if ident := re.search(r'"job":"([0-9a-f]{6})","status":"running"', self.tok.decode(list(ids))):
                for i, r in enumerate(self.engine.scripts):
                    if r == "x":
                        self.engine.scripts[i] = "Asking.\n\n" + frame({"id": "q", "tool": "internal_job", "job": ident[1]})
            return real(ids, *a, **k)
        self.engine.generate = generate
        said = self.turn(ASK)
        self.assertIn("There.", said["content"])
        self.assertEqual(sum("cat after 0.8" in self.read(i) for i in range(3)), 0, "told only when it is over")
        self.assertEqual(self.read(3).count("cat after 0.8"), 1)

    def test_a_client_s_call_in_between(self):
        out = "Meanwhile.\n</think>\n\n<tool_call>\n<function=read>\n</function>\n</tool_call>"
        self.service("Hm.\n</think>\n\n" + frame(draw(0.7)), out, "It is over.\n</think>\n\n<tool_call>\n<function=read>\n</function>\n</tool_call>", "End.\n</think>\n\nDone.")
        said = self.turn(ASK, [READ])
        self.assertTrue(said["tool_calls"])
        self.assertNotIn("[job", said["content"])
        time.sleep(0.6)
        chat = [*ASK, said, {"role": "tool", "content": "text", "tool_call_id": said["tool_calls"][0]["id"]}]
        more = self.turn(chat, [READ])
        told = self.read(2)
        self.assertRegex(told, r"text\n</tool_response><\|im_end\|>\n<\|im_start\|>system\nJob [0-9a-f]{6} \(internal_draw\) is done.*cat after 0\.7")
        self.turn([*chat, more, {"role": "tool", "content": "text", "tool_call_id": more["tool_calls"][0]["id"]}], [READ])
        self.assertTrue(self.read(3).startswith(told), self.read(3)[-1500:])
        self.assertEqual(self.read(3).count("cat after 0.7"), 1)
        # the server starts again: the same words from the disk
        long = [*chat, more, {"role": "tool", "content": "text", "tool_call_id": more["tool_calls"][0]["id"]}]
        self.svc.system_tools.scratch.close()
        self.svc.system_tools = Tools(self.home + "/a.tools.sqlite", scratch=scratch.Scratch(self.home + "/s"))
        self.turn(long, [READ])
        self.assertEqual(self.read(4), self.read(3))

    def test_a_reply_that_is_stopped_ends_its_jobs(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(30)), "It runs.\n</think>\n\nI draw.", "never")
        cancel = threading.Event()
        threading.Timer(1.2, cancel.set).start()
        began = time.monotonic()
        said = self.turn(ASK, cancel=cancel)
        self.assertLess(time.monotonic() - began, 5)
        self.assertRegex(said["content"], r"^I draw\.\n\n\[job [0-9a-f]{6} is running\.+$")
        time.sleep(0.2)
        self.assertEqual((self.stopped, len(self.engine.requests), self.svc.system_tools.jobs.chats), ([30], 2, {}))
        (got,) = tool_jobs.restored([said], self.svc.system_tools.calls)
        self.assertEqual(got["content"], "I draw.")

    def test_a_client_that_leaves_ends_them_too(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(30)), "It runs.\n</think>\n\nI draw.")
        ids, thinking, cap = self.svc.prepare(ASK, None, {}, 4096, mini=True)
        run = self.svc.run(ids, thinking, None, cap, {}, threading.Event())
        for kind, x in run:
            if kind == "event" and "[job" in (x.text or ""):
                break
        run.close()
        time.sleep(0.2)
        self.assertEqual((self.stopped, self.svc.system_tools.jobs.chats), ([30], {}))

    def test_a_job_that_fails_or_runs_too_long(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(8)), "It runs.\n</think>\n\nI draw.", "Oh.\n</think>\n\nIt failed.", timeout_s=1)
        with mock.patch.object(mini_batch, "JOIN_MARGIN_S", 0.0):
            said = self.turn(ASK)
        self.assertTrue(said["content"].endswith("It failed."))
        self.assertIn("did not finish in time", self.read(2))

    def test_a_fixed_form_waits_as_before(self):
        self.service("Hm.\n</think>\n\n" + frame(draw(0.6)), "So.\n</think>\n\nDone.")
        self.assertEqual(self.turn(ASK, params={"stop": ["###"]})["content"], "Done.")
        self.assertIn("cat after 0.6", self.read(1))


class Parts(Base):
    def test_only_for_an_alias_with_such_a_tool(self):
        self.service(**{"async": False})
        self.assertNotIn(tool_prompt.JOB, json.dumps(self.svc.batch_tool(True), default=str))
        self.svc.system_tools.save("internal_draw", {**DRAW, "rev": 1})
        text, tool, _ = self.svc.batch_tool(True)
        self.assertIn("internal_job (job): how far a job is. internal_draw can take long", text)
        self.assertIn("job", tool["parameters"]["properties"]["calls"]["items"]["properties"])

    def test_a_script_gets_the_result_itself(self):
        self.service()
        tools = self.svc.system_tools
        session = tools.session(tools.chosen({}, Box()), "m", Box())
        session.jobs = tool_jobs.Jobs(tools.jobs, tools.scratch.place("s", ASK))
        around = session.around([], "", None)
        steps = around.run([{"tool": "internal_draw", "args": {"s": 0.6}}])
        (row,) = mini_batch.ended(steps)
        self.assertIn("cat after 0.6", row["result"])

    def test_a_job_nobody_comes_back_for_ends(self):
        self.service()
        board = tool_jobs.Board(Runs())
        place = self.svc.system_tools.scratch.place("s", ASK)
        jobs = tool_jobs.Jobs(board, place)
        jobs.start("t", {}, lambda stop: (lambda: stop.wait(9) and {} or {}, time.monotonic() + 9, "", ""))
        with mock.patch.object(tool_jobs, "LEFT_S", 0.1):
            jobs.left(False)
            time.sleep(0.05)
            again = tool_jobs.Jobs(board, self.svc.system_tools.scratch.place("s", ASK)).came_back()
            time.sleep(0.1)
            self.assertFalse(again.open()[0].stop.is_set())
            again.left(False)
            time.sleep(0.2)
        self.assertFalse(board.chats)

    def test_the_line_of_a_long_wait(self):
        now = [0.0]
        jobs = mock.Mock(open=lambda: [mock.Mock(id="aaaaaa", seconds=62), mock.Mock(id="bbbbbb", seconds=3)])
        jobs.running = lambda: [mock.Mock()] if now.__setitem__(0, now[0] + 2) or now[0] < 64 else []
        text = "".join(e.text for _, e in tool_jobs.waiting(jobs, threading.Event(), lambda: now[0]))
        self.assertRegex(text, r"^\n\n\[jobs aaaaaa, bbbbbb are running\.+ 30 s \.+ 1 min \.* done in 1 min 2 s\]\n\n$")
        self.assertEqual(tool_jobs.restored([{"role": "assistant", "content": "A." + text + "B."}], Runs())[0]["content"], "A.\n\nB.")
        user = {"role": "user", "content": text}
        self.assertEqual(tool_jobs.restored([user], Runs()), [user])


if __name__ == "__main__":
    unittest.main()
