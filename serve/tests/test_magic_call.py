"""serve/magic_call.py: a script over the client's and the server's tools, from the model's call to the reply that reads its output. The scripts run for real, in a
plain subprocess in place of the jail."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from serve import magic_call, mini_batch, tool_prompt
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.system_tools import Tools
from serve.tests.test_qwen_mini_tools import run as reply, service
from serve.tests.test_thinking_batch import joined

READ = {"name": "read", "description": "Reads a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
FILES = {"a.txt": "one TODO", "b.txt": "nothing", "c.txt": "TODO TODO"}
SCRIPT = """names = tools.read(path="list").split()
for name, text in zip(names, together([("read", {"path": n}) for n in names])):
    if "TODO" in str(text): print(name, str(text).count("TODO"))"""


class Box:
    """The jail's `run`, without the jail."""
    runs = 0

    def limited(self, *_):
        return self

    def problem(self):
        return None

    def syntax(self, code):
        return {"code": code, "repaired": []}

    def run(self, code, timeout=None, stop=None):
        self.runs += 1
        got = subprocess.run([sys.executable, "-"], input=code.encode(), capture_output=True, timeout=timeout)
        return {"stdout": got.stdout.decode(), "stderr": got.stderr.decode(), "ms": 5, "error": None}


def call(code):
    return f"<tool_call>\n<function=magic_call>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def made(scripts, path=None, on=True):
    svc, engine = service(scripts, box=Box())
    svc.system_tools = Tools(path)
    if on:
        svc.system_tools.save("magic_call", {"default": True})
    return svc, engine


class Client:
    """One that knows nothing of scripts: it runs the calls it gets and sends all of it back."""

    def __init__(self, svc, code=SCRIPT, answer=None):
        self.svc, self.messages, self.asked = svc, [{"role": "user", "content": "Count the TODOs"}], []
        self.answer = answer or (lambda path: "a.txt b.txt c.txt" if path == "list" else FILES[path])

    def send(self, **extra):
        messages, tools, kw = openai_to_messages({"messages": self.messages, "tools": [{"type": "function", "function": READ}], "reasoning_effort": "high", **extra})
        ids, evs, done = reply(self.svc, messages, kw, tools)
        self.ids, self.done = ids, done
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.messages.append({"role": "assistant", "content": joined(evs, "content"), "reasoning_content": joined(evs, "reasoning"),
                              **({"tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}} for c in calls]} if calls else {})})
        return calls

    def results(self, calls):
        self.asked += [c.arguments for c in calls]
        self.messages += [{"role": "tool", "tool_call_id": c.id, "content": self.answer(c.arguments["path"])} for c in calls]


class WithTheClient(unittest.TestCase):
    def test_the_script_s_calls_go_to_the_client_and_the_model_reads_only_its_output(self):
        svc, engine = made(["Let me count.\n" + call(SCRIPT), "Good.\n</think>\n\na has 1, c has 2."])
        client = Client(svc)
        first = client.send()
        self.assertEqual([(c.name, c.arguments) for c in first], [("read", {"path": "list"})])
        self.assertEqual(client.done["finish"], "stop")
        self.assertIn("its tools run on your side", client.messages[-1]["reasoning_content"])
        client.results(first)
        second = client.send()                               # no pass of the model: the script's next calls, all at once
        self.assertEqual([c.arguments["path"] for c in second], ["a.txt", "b.txt", "c.txt"])
        self.assertEqual((len(engine.requests), client.done["completion_tokens"]), (1, 0))
        client.results(second)
        self.assertEqual(client.send(), [])
        self.assertEqual(client.messages[-1]["content"], "a has 1, c has 2.")
        self.assertEqual(len(client.asked), 4)               # each call once, however often the script ran
        prompt = svc.tok.decode(engine.requests[1][0])
        self.assertIn("a.txt 1\\nc.txt 2", prompt)
        for hidden in ("one TODO", "nothing", "its tools run on your side"):
            self.assertNotIn(hidden, prompt)
        self.assertEqual(prompt.count("<function=magic_call>\n<parameter=code>\nnames"), 1)

    def test_later_turns_read_the_same_and_the_script_does_not_run_again(self):
        svc, engine = made([call(SCRIPT), "</think>\n\nDone.", "</think>\n\nYes."])
        client = Client(svc)
        while calls := client.send():
            client.results(calls)
        ran = svc.mini_sandbox.runs
        client.messages.append({"role": "user", "content": "Sure?"})
        client.send()
        self.assertEqual(svc.mini_sandbox.runs, ran)
        before, after = (svc.tok.decode(engine.requests[i][0]) for i in (1, 2))
        shared = before[:before.rindex("<|im_start|>assistant")]
        self.assertTrue(after.startswith(shared[:shared.rindex("<|im_start|>assistant")]))
        self.assertIn("a.txt 1\\nc.txt 2", after)

    def test_after_a_restart_the_script_goes_on(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "x.tools.sqlite")
            client = Client(made([call(SCRIPT)], path)[0])
            client.results(client.send())
            client.svc, engine = made(["</think>\n\nDone."], path)
            client.results(client.send())
            self.assertEqual(client.send(), [])
            self.assertIn("a.txt 1\\nc.txt 2", client.svc.tok.decode(engine.requests[0][0]))
            self.assertEqual(os.stat(os.path.join(home, "x.scripts.sqlite")).st_mode & 0o77, 0)

    def test_a_run_that_is_forgotten_leaves_ordinary_calls(self):
        client = Client(made([call(SCRIPT)])[0])
        client.results(client.send())
        client.svc, engine = made(["</think>\n\nDone."])
        self.assertEqual(client.send(), [])
        prompt = client.svc.tok.decode(engine.requests[0][0])
        self.assertIn("<function=read>", prompt)
        self.assertIn("a.txt b.txt c.txt", prompt)
        self.assertNotIn("_call_id", prompt)

    def test_the_same_request_again_gets_the_same_calls(self):
        svc, _ = made([call(SCRIPT)])
        client = Client(svc)
        client.results(client.send())
        ids = [c.id for c in client.send()]
        client.messages.pop()
        self.assertEqual([c.id for c in client.send()], ids)

    def test_one_call_at_a_time_for_a_client_that_wants_so(self):
        svc, engine = made([call(SCRIPT), "</think>\n\nDone."])
        client, sizes = Client(svc), []
        run = svc.run
        svc.run = lambda ids, thinking, tools, cap, sampling, cancel: run(ids, thinking, tools, cap, {"parallel_tool_calls": False}, cancel)
        while calls := client.send():
            sizes.append(len(calls))
            client.results(calls)
        self.assertEqual(sizes, [1, 1, 1, 1])
        self.assertIn("a.txt 1\\nc.txt 2", svc.tok.decode(engine.requests[1][0]))

    def test_a_message_of_the_user_ends_the_script_a_client_s_note_does_not(self):
        for text, ends in (("Stop, only a.txt please", True), ("<system-reminder>Keep the list short.</system-reminder>", False)):
            with self.subTest(text=text):
                svc, engine = made([call(SCRIPT), "</think>\n\nOk."])
                client = Client(svc)
                client.results(client.send())
                client.messages.append({"role": "user", "content": text})
                calls = client.send()
                self.assertEqual(bool(calls), not ends)
                if ends:
                    prompt = svc.tok.decode(engine.requests[1][0])
                    self.assertLess(prompt.index("the user wrote a message meanwhile"), prompt.index(text))
                else:
                    client.results(calls)
                    self.assertEqual(client.send(), [])
                    self.assertIn(text, svc.tok.decode(engine.requests[1][0]))

    def test_anthropic_messages_lead_back_to_the_script_too(self):
        svc, engine = made([call(SCRIPT), "</think>\n\nDone."])
        messages = [{"role": "user", "content": "Count"}]
        for _ in range(3):
            got, tools, kw = anthropic_to_messages({"messages": messages, "tools": [{"name": "read", "input_schema": READ["parameters"]}], "thinking": {"type": "enabled", "budget_tokens": 2000}})
            _, evs, _ = reply(svc, got, kw, tools)
            calls = [e.call for e in evs if e.kind == "tool_call"]
            if not calls:
                break
            messages += [{"role": "assistant", "content": [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in calls]},
                         {"role": "user", "content": [*({"type": "tool_result", "tool_use_id": c.id, "content": [{"type": "text", "text": "a.txt b.txt c.txt" if c.arguments["path"] == "list" else FILES[c.arguments["path"]]}]}
                                                        for c in calls), {"type": "text", "text": "<note>x</note>"}]}]
        self.assertEqual(joined(evs, "content"), "Done.")
        self.assertIn("a.txt 1\\nc.txt 2", svc.tok.decode(engine.requests[1][0]))


    def test_a_script_can_run_a_skill_before_and_after_the_client_s_calls(self):
        class Skills:
            client_items = staticmethod(lambda *_: None)
            asked = []

            def start(self, tools, sandbox, args, stop, place=None):
                self.asked.append(args)
                return lambda: {"output": args["command"].upper()}, time.monotonic() + 5, "failed", "late"
        run_it = 'print(tools.internal_run_skill(name="rep", command="%s")["output"])\n'
        svc, engine = made([call(run_it % "one" + 'tools.read(path="a.txt")\n' + run_it % "two"), "</think>\n\nDone."])
        svc.alias_skills_requested, svc.alias_skill_runs, svc.alias_skill_session = lambda: True, lambda: [{"name": "rep"}], Skills
        was = svc.prepare
        def prepare(*args, **kw):
            got = was(*args, **kw)
            svc.request_ctx.prepared["mini_skills"] = True
            return got
        svc.prepare = prepare
        client = Client(svc)
        client.results(client.send())
        self.assertEqual(client.send(), [])
        self.assertEqual([a["command"] for a in Skills.asked], ["one", "two"])
        self.assertIn("ONE\\nTWO", svc.tok.decode(engine.requests[1][0]))

    def test_the_responses_api_keeps_the_ids_for_the_script(self):
        from serve.api.responses import input_messages
        runs, run = magic_call.Runs(), magic_call.new("print(1)")
        run["calls"] = [{"name": "read", "args": {"path": "list"}}, {"name": "read", "args": {"path": "b"}}]
        runs.put(run)
        ids = [c.id for c in magic_call.waits(run)]
        messages = input_messages({"input": [{"role": "user", "content": "Count"},
                                             *({"type": "function_call", "call_id": i, "name": "read", "arguments": "{}"} for i in ids),
                                             *({"type": "function_call_output", "call_id": i, "output": o} for i, o in zip(ids[::-1], "ba"))]})
        got, live, at = magic_call.folded(messages, runs)
        self.assertEqual([c["value"] for c in live["calls"]], ["a", "b"])
        self.assertEqual((at, len(got), got[-1]["tool_calls"][0]["function"]["name"]), (2, 2, "magic_call"))


class TheScript(unittest.TestCase):
    def go(self, code, client=None, own=(), rows=None, answer=None):
        """The row at its end, the client's calls answered by `answer`."""
        def run(items):
            yield "ping", None
            return [rows(i) for i in items]
        runs, script = magic_call.Runs(), magic_call.new(code)
        around = magic_call.Around(Box(), client or {}, frozenset(own), run)
        while waiting := mini_batch.ended(magic_call.steps(runs, script, around)):
            for c in script["calls"]:
                if "ok" not in c:
                    magic_call._answer(c, answer(c["name"], c["args"]))
        self.assertEqual(runs.get(script["id"])["row"], script["row"])
        return script["row"]

    def test_the_server_s_tools_answer_within_the_reply(self):
        row = self.go('for g in together([("internal_x", {"q": i}) for i in range(10)]): print(g if isinstance(g, ToolError) else g["n"])', own=["internal_x"],
                      rows=lambda item: {"error": "no"} if item["q"] == 3 else {"n": item["q"] * 2})
        self.assertEqual(row["stdout"].split(), ["0", "2", "4", "no", "8", "10", "12", "14", "16", "18"])
        self.assertEqual(row["calls"], 10)

    def test_errors_reach_the_script_and_the_model(self):
        self.assertIn("path is missing", self.go("try: tools.read()\nexcept ToolError as e: print(e)", {"read": READ["parameters"]})["stdout"])
        row = self.go('print("before")\ntools.nothing(a=1)', {"read": {}})
        self.assertEqual(row["stdout"], "before\n")
        self.assertIn("there is no tool 'nothing' for a script; there are read (line 2)", row["error"])
        self.assertIn("SyntaxError", self.go("print(")["error"])
        self.assertIn("print() what you need", self.go("1")["note"])

    def test_names_that_are_no_python_names_and_arguments_as_a_dict(self):
        row = self.go('print(tools["mcp__a-b"]({"x": 1}), tools["mcp__a-b"](x=1), tools["mcp__a-b"](x="ă\\ud800" * 2) )', {"mcp__a-b": {}}, answer=lambda n, a: f"<{a['x']!r}>")
        self.assertEqual(row["stdout"], "<1> <1> <'ă\\ud800ă\\ud800'>\n")

    def test_a_script_that_never_asks_the_same_is_ended(self):
        row = self.go("import os\nwhile True: tools.read(path=os.urandom(4).hex())", {"read": {}}, answer=lambda n, a: "x")
        self.assertIn("more than 64 tool calls", row["error"])

    def test_long_output_is_cut_and_says_so(self):
        row = self.go('print("x" * 50000)')
        self.assertTrue(row["truncated"])
        self.assertLess(len(row["stdout"]), 17000)

    def test_a_client_that_left_ends_it(self):
        cancel = threading.Event()
        cancel.set()
        began, script = time.monotonic(), magic_call.new("import time\ntime.sleep(20)")
        self.assertEqual(mini_batch.ended(magic_call.steps(magic_call.Runs(), script, magic_call.Around(Box(), {}, frozenset(), None, cancel))), [])
        self.assertLess(time.monotonic() - began, 2)

    def test_old_runs_go(self):
        now = [1000.0]
        runs = magic_call.Runs(clock=lambda: now[0])
        runs.put({**magic_call.new("1"), "id": "a" * 16})
        now[0] += magic_call.KEPT_S + 1
        runs.put({**magic_call.new("1"), "id": "b" * 16})
        self.assertIsNone(runs.get("a" * 16))
        self.assertIsNotNone(runs.get("b" * 16))


class ThePrompt(unittest.TestCase):
    def test_off_nothing_changes_and_on_the_tool_stands_behind_the_batch(self):
        (off, _), (on, _) = made(["x"], on=False), made(["x"])
        plain, _ = service(["x"], box=Box())
        ask = [{"role": "user", "content": "Hi"}], [READ], {"reasoning_effort": "high"}
        text = [svc.prepare(*ask, 100, mini=True)[0] for svc in (plain, off, on)]
        said = [svc.tok.decode(t) if isinstance(t, list) else t.body for svc, t in zip((plain, off, on), text)]
        self.assertEqual(said[0], said[1])
        self.assertNotIn("magic_call", said[0])
        batch, magic, client = (said[2].index(f'"name": "{n}"') for n in (mini_batch.TOOL_NAME, "magic_call", "read"))
        self.assertTrue(batch < magic < client)
        self.assertNotIn('"internal_context", "magic_call"', said[2])
        self.assertIn("use that one for the client's tools", said[2])

    def test_the_own_part_ends_behind_both_tools(self):
        from serve.prompt import PromptText
        svc, _ = made(["x"])
        ids = svc.prepare([{"role": "user", "content": "Hi"}], [READ], {"reasoning_effort": "high"}, 100, mini=True)[0]
        body = svc.tok.decode(ids)
        end = svc._own_end(PromptText(svc.tok, body, [], "", clip=True, cuts=[]))
        self.assertIn('"magic_call"', body[:end])
        self.assertTrue(body[end:].startswith('{') and '"read"' in body[end:body.index("\n", end)])

    def test_the_guide_names_what_a_script_may_call(self):
        tools = tool_prompt.ToolSet(frozenset(), ({"name": tool_prompt.MAGIC}, {"name": tool_prompt.VIEW}, {"name": tool_prompt.SEARCH}))
        self.assertEqual(tool_prompt.scripted(tools, True), [tool_prompt.SEARCH, *mini_batch.SKILL_TOOLS])

    def test_without_a_jail_it_is_not_offered(self):
        svc, _ = made(["x"])
        self.assertEqual([t["name"] for t in svc.system_tools.chosen({}, None).own], [])
        self.assertIn("runs no Python", svc.system_tools.entry("magic_call")["why"])

    def test_beside_other_items_it_is_refused(self):
        svc, _ = made(["x"])
        session = svc.system_tools.session(svc.system_tools.chosen({}, Box()), "m", Box())
        rows = mini_batch.execute(json.dumps({"calls": [{"id": "a", "tool": "magic_call", "code": "1"}, {"id": "b", "tool": "internal_calculate", "expr": "1+1"}]}), "", 1, tools=session)
        self.assertIn("by itself", rows[0]["error"])
        self.assertEqual(rows[1]["value"], "2")


if __name__ == "__main__":
    unittest.main()
