"""The conversations of the Requests page (serve/talks.py) and the private calls in them."""
import os
import tempfile
import threading
import types
import unittest

from serve import monitor, talks
from serve.request_log import RequestLog

U, A = (lambda t: {"role": "user", "content": t}), (lambda t, **k: {"role": "assistant", "content": t, **k})


class Talk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "requests.sqlite")
        self.start()

    def start(self):
        self.svc = types.SimpleNamespace(status_lock=threading.Lock(), model="m", last_timings=None, live_reqs={}, request_log=RequestLog(self.path),
                                         request_ctx=types.SimpleNamespace(background=None))
        self.mon = self.svc.monitor = monitor.Monitor(self.svc)

    def ask(self, messages, answer="fine", think="", session=None, calls=(), private=(), end=True, headers=None):
        rec = self.mon.begin("/v1/chat/completions", {"model": "m", "messages": messages}, headers=headers, peer=("192.0.2.57", 1))
        self.mon.talk(messages, session)
        chunks = [{"choices": [{"delta": {"reasoning_content": think}}]}]
        for body, rows, shown in private:
            with self.mon.step(body) as step:
                self.running = self.mon.benches()
            self.mon.stepped(step, rows, shown)
            chunks.append({"choices": [{"delta": {"reasoning_content": shown}}]})
        chunks += [{"choices": [{"delta": {"content": answer}}]}, *({"choices": [{"delta": {"tool_calls": [{"index": i, "id": f"c{i}", "function": {"name": n, "arguments": "{}"}}]}}]} for i, n in enumerate(calls)),
                   {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}]
        list(self.mon.capture(iter(chunks), "openai"))
        if end:
            self.mon.finish()
            self.svc.request_log.flush()
        return rec

    def rows(self, **kw):
        return monitor.conversations([self.svc], **kw)["sessions"]

    def test_a_conversation_has_the_client_that_its_address_is_known_for(self):
        python = {"User-Agent": "Python/3.11 aiohttp/3.12.15"}
        self.ask([U("a tide clock")], headers=python)
        self.assertEqual([s["who"]["id"] for s in self.rows()], ["python"])
        self.ask([U("### Task:\nGenerate a concise title summarizing the chat history.\n")], headers=python)
        self.ask([U("one that runs")], headers=python, end=False)
        got = monitor.conversations([self.svc], who="open-webui")
        self.assertEqual(({s["who"]["id"] for s in got["sessions"]}, len(got["sessions"]), {g["who"] for g in got["groups"]}), ({"open-webui"}, 3, {"open-webui"}))
        self.assertEqual(monitor.conversation([self.svc], got["sessions"][0]["id"])["session"]["who"]["id"], "open-webui")

    def test_a_conversation_is_found_by_what_was_said_also_after_a_restart(self):
        one = [U("Make a page")]
        self.ask(one, "", calls=["bash"])
        two = [*one, A("", tool_calls=[{"function": {"name": "bash", "arguments": "{}"}}]), {"role": "tool", "content": "x" * 30000, "tool_call_id": "c0"}]
        self.ask(two, "Done.")
        self.start()
        self.ask([*two, A("Done. ![p](data:image/png;base64,AAA)"), U("And now?")], "Yes.")
        self.ask([U("Something else")])
        first, second = self.rows()
        self.assertEqual((first["title"], first["requests"]), ("Something else", 1))
        self.assertEqual((second["title"], second["requests"], second["client"], second["out"]), ("Make a page", 3, 1, 12))
        got = monitor.conversation([self.svc], second["id"])
        self.assertEqual([[f["role"] for f in t["fresh"]] for t in got["turns"]], [["user"], ["tool"], ["user"]])
        tool = got["turns"][1]["fresh"][0]
        self.assertEqual((len(tool["text"]), tool["cut"], tool["id"], got["turns"][1]["before"]), (talks.NEW, 10000, "c0", 2))
        self.assertEqual([t["title"] for t in self.rows(find="ELSE")], ["Something else"])
        self.assertIsNone(monitor.conversation([self.svc], "nothing"))

    def test_a_client_that_names_it(self):
        for text in ("one", "two"):
            self.ask([U(text)], session="s-1")
        self.assertEqual([(t["title"], t["requests"]) for t in self.rows()], [("one", 2)])

    def test_the_list_by_client_alias_and_state(self):
        for i, (model, agent) in enumerate((("a", "opencode/1.19.6"), ("b", "opencode/1.19.6"), ("a", "curl/8.14.1"))):
            self.mon.begin("/v1/chat/completions", {"model": model, "messages": [U(f"talk {i}")]}, headers={"User-Agent": agent})
            self.mon.talk([U(f"talk {i}")], f"s{i}")
            if i == 1:
                self.mon.json(500, {"error": {"message": "broke"}})
            if i < 2:
                self.mon.finish()
        self.svc.request_log.flush()
        titles = lambda **kw: [t["title"] for t in self.rows(**kw)]
        self.assertEqual((titles(who="opencode"), titles(model="a"), titles(state="failed"), titles(state="running")), (["talk 1", "talk 0"], ["talk 2", "talk 0"], ["talk 1"], ["talk 2"]))
        got = monitor.conversations([self.svc], limit=1, who="opencode")
        self.assertEqual((got["more"], [w["id"] for w in got["whos"]], sum(g["count"] for g in got["groups"])), (True, ["curl", "opencode"], 3))
        self.assertEqual(titles(who="opencode", before=got["sessions"][0]["last"]), ["talk 0"])

    def test_the_steps_and_where_they_stand(self):
        shown = "\n\n**🧮 Tools** · 1/1 ok · 0123456789ab\n```\n6*7 → 42\n```\n"
        rec = self.ask([U("6*7?")], think="Hm 🙂", private=[([{"id": "a", "tool": "internal_bash", "command": "ls"}], [{"id": "a", "expr": "ls", "value": "42"}], shown)])
        for d in (self.mon.detail(rec), monitor.gather([self.svc], rec["id"]), monitor.conversation([self.svc], self.rows()[0]["id"])["turns"][0]):
            (step,) = d["steps"]
            text = d["reasoning"].encode("utf-16-le")
            self.assertEqual(text[step["from"] * 2:step["to"] * 2].decode("utf-16-le"), shown.strip())
            (call,) = step["calls"]
            self.assertEqual((call["tool"], call["ok"], call["result"]), ("internal_bash", True, '{"value":"42"}'))
            self.assertIn("ls", call["args"])
            self.assertIsInstance(step["ms"], int)
        self.assertEqual(self.rows()[0]["own"], 1)
        ((bench,), (rest,)) = self.running, self.mon.benches()
        self.assertEqual((bench["running"], bench["busy"], bench["tool"], rest["running"], rest["busy"]), (True, True, "bash", False, False))
        self.mon._benches[next(iter(self.mon._benches))]["at"] -= monitor.BENCH_S + 1
        self.assertEqual(self.mon.benches(), [])

    def test_a_running_request_is_in_it_and_a_cleared_list_has_none(self):
        self.ask([U("one")], session="s")
        self.ask([U("two")], session="s", end=False)
        (row,) = self.rows()
        self.assertEqual((row["requests"], row["running"]), (2, 1))
        got = monitor.conversation([self.svc], row["id"])
        self.assertEqual([(t["asked"], t["state"]) for t in got["turns"]], [("one", "completed"), ("two", "generating")])
        after = monitor.conversation([self.svc], row["id"], after=got["turns"][0]["started_at"])
        self.assertEqual([t["asked"] for t in after["turns"]], ["two"])
        self.mon.finish()
        monitor.clear([self.svc])
        self.assertEqual(self.rows(), [])


if __name__ == "__main__":
    unittest.main()
