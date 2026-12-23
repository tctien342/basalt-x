"""The owner's script that prepares rows (serve/prepare.py), in the real sandbox: order, failing rows, limits, no way out, the draft and its tries,
and what a knowledge source and a training job make of it. Needs what test_sandbox.py needs; the hub and the model are stand-ins."""
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import closing
from unittest import mock
from urllib.parse import urlencode

from serve import helper, hf, prepare, prepare_ask
from serve.helper import Away, Endpoint
from serve.knowledge import dataset
from serve.tests import test_train_sources
from serve.tests.test_knowledge import Written
from serve.tests.test_sandbox import _REASON, _SB, need
from serve.tests.test_train import Base, until
from serve.tests.test_train_sources import Hub, lines
from serve.train.data import DataError
from serve.train.runner import Cancelled

JAIL = prepare.jail(_SB.venv) if _REASON is None else None
BOOKS = [{"q": f"who wrote the valley of glass {n}?", "a": f"mira holt {n}", "name": f"the valley of glass {n}"} for n in range(6)]
FACTS = 'def prepare(row):\n    return {"subject": row["name"], "answer": row["a"], "question": row["q"]}\n'
CHATS = 'def prepare(row):\n    if row["lang"] != "vi":\n        return None\n    return {"messages": [{"role": "user", "content": row["question"].upper()}, {"role": "assistant", "content": row["answer"]}]}\n'


@need
class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.scripts = prepare.Scripts(self.tmp, JAIL)

    def run_(self, body, rows, workers=2, strict=True, head=""):
        run = self.scripts.run(prepare.checked({"text": f"{head}\ndef prepare(row):\n    {body}\n", "workers": workers}), rows)
        run.strict = strict
        with closing(run):
            return [got for _, got in run.pairs], run.told()

    def test_the_order_is_the_rows_with_many_workers(self):
        rows = [{"n": n} for n in range(1500)]
        got, told = self.run_('import time; time.sleep(0.002 * (row["n"] % 5 == 0))\n    n = row["n"]\n    return None if n % 3 == 0 else [{"n": n}] * 2 if n % 3 == 1 else {"n": n}', rows, 8)
        self.assertEqual([[x["n"] for x in one] for one in got], [[] if n % 3 == 0 else [n, n] if n % 3 == 1 else [n] for n in range(1500)])
        self.assertEqual((told["in"], told["out"], told["left_out"], told["failed"]), (1500, 1500, 500, 0))

    def test_failing_rows_are_counted_and_shown_and_too_many_end_it(self):
        got, told = self.run_('return {"n": 10 // row["n"]}', [{"n": n % 10} for n in range(100)])
        self.assertEqual((told["in"], told["out"], told["failed"], told["errors"][0]), (100, 90, 10, {"row": 1, "error": "ZeroDivisionError: integer division or modulo by zero (line 3)"}))
        self.assertEqual(len(told["errors"]), prepare.ERRORS_SHOWN)
        with self.assertRaisesRegex(prepare.ScriptError, r"failed on \d+ of \d+ rows. Row 1: KeyError: 'x' \(line 3\)"):
            self.run_('return row["x"]', [{"n": 1}] * 400)
        got, _ = self.run_('return [None, 7, "text", [1], {"x": {1}}, {"x": float("nan")}][row["n"]]', [{"n": n} for n in range(6)], strict=False)
        self.assertEqual([got[0], *["dict" in g or "JSON" in g for g in got[1:]]], [[], True, True, True, True, True])

    def test_a_script_that_does_not_run(self):
        for text, why in (("def prepare(row)\n    pass", r"SyntaxError: expected ':' \(line 1\)"), ("x = 1", "there is no function prepare"), ("import requests\ndef prepare(row): pass", "No module named 'requests'")):
            with self.assertRaisesRegex(prepare.ScriptError, why), closing(self.scripts.run(prepare.checked(text), [{}])) as run:
                list(run)
        for bad in ("x" * (prepare.SCRIPT_MAX + 1), {"text": "x", "workers": 25}, {"text": "x", "workers": True}, {"code": "x"}, 5):
            with self.assertRaises(DataError):
                prepare.checked(bad)
        self.assertIsNone(prepare.checked({"text": " \n"}))

    def test_an_endless_row_is_the_only_one_lost(self):
        with mock.patch.object(prepare, "ROW_S", 1.0):
            got, told = self.run_('while row["n"] == 3: pass\n    return row', [{"n": n} for n in range(8)], 1, strict=False)
        self.assertEqual([g if isinstance(g, str) else g[0]["n"] for g in got], [0, 1, 2, "it took longer than 1 s", 4, 5, 6, 7])
        self.assertEqual(told["failed"], 1)

    def test_all_rows_together_have_a_limit_and_a_stop(self):
        began = time.monotonic()
        with mock.patch.object(prepare, "RUN_S", 1.0), self.assertRaisesRegex(prepare.ScriptError, "minutes for all rows"):
            self.run_("import time; time.sleep(0.5); return row", [{}] * 200)
        with self.assertRaisesRegex(prepare.ScriptError, "stopped"), closing(self.scripts.run(prepare.checked("def prepare(row):\n    while True: pass"), [{}], lambda: True)) as run:
            list(run)
        self.assertLess(time.monotonic() - began, 9)

    def test_memory_and_output_have_limits(self):
        got, _ = self.run_('return {"n": len(bytearray(4 << 30))} if row["n"] == 1 else {"x": "x" * (9 << 20)} if row["n"] == 2 else [{}] * 500 if row["n"] == 3 else (print("y" * 5000000), {"n": 0})[1]', [{"n": n} for n in range(5)], 1, strict=False)
        self.assertEqual(got, [[{"n": 0}], "MemoryError (line 3)", "it became more than 4 MiB", "it became 500 rows, and 200 are the most", [{"n": 0}]])
        got, _ = self.run_('os._exit(3) if row["n"] == 1 else None\n    return row', [{"n": n} for n in range(3)], 1, strict=False, head="import os, sys")
        self.assertEqual([got[0], "process ended" in got[1], got[2]], [[{"n": 0}], True, [{"n": 2}]])

    def test_no_network_and_no_host(self):
        got, _ = self.run_('''out = {}
    for name, go in {"net": lambda: socket.create_connection(("192.168.14.30", 8080), 1), "file": lambda: open("/root/.bashrc"), "write": lambda: open("/usr/x", "w")}.items():
        try: go(); out[name] = "ESCAPED"
        except OSError: out[name] = "blocked"
    return out''', [{}], 1, head="import socket")
        self.assertEqual(got, [[{"net": "blocked", "file": "blocked", "write": "blocked"}]])

    def test_the_line_to_the_server_holds(self):
        got, _ = self.run_('os.write(4, b"{}\\n" * 3)\n    return row', [{"n": n} for n in range(3)], 1, strict=False, head="import os")
        self.assertTrue(all(isinstance(g, str) or g == [{"n": n}] for n, g in enumerate(got)), got)
        self.assertEqual(len(got), 3)

    def test_nothing_is_left_behind(self):
        with closing(self.scripts.run(prepare.checked("def prepare(row): return row"), ({"n": n} for n in range(9999)))) as run:
            next(iter(run))
            kept = [w for w in run.pairs.gi_frame.f_locals["workers"] if w.proc]
            pids = [w.proc.pid for w in kept]
        self.assertTrue(pids)
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_rows_of_claude_are_not_shown_to_it(self):
        dropped = {}
        rows = list(prepare.ours([{"x": 1, "model": "claude-x"}, {"x": 2, "model": "me"}], dropped))
        self.assertEqual((rows, dropped), ([{"x": 2, "model": "me"}], {prepare.CLAUDE: 1}))


class Made(unittest.TestCase):
    """What the pack's checks say of made rows."""
    def test_facts(self):
        name = "the valley of glass"
        self.assertEqual(dataset.fact_made({"subject": name, "answer": "mira holt", "question": "who wrote the valley of glass?"}), (name, "who wrote the valley of glass?", "mira holt", ""))
        self.assertEqual(dataset.fact_made({"subject": name, "answer": 1931, "fact": "in 1931 the valley of glass was written"})[1], "Fill the gap: in ____ the valley of glass was written")
        self.assertEqual(dataset.fact_made({"subject": "annie's town", "answer": "x", "question": "Where is Annie's Town?", "fact": "Annie's Town is in X."})[0], "Annie's Town")      # a model writes it as it likes
        for subject in ("who", "Who's", "who's the guard of the bridge", "Who's the guard of the bridge?"):
            with self.assertRaisesRegex(DataError, "no name"):
                dataset.fact_made({"subject": subject, "answer": "x", "question": "Who's the guard of the bridge?" if "'" in subject else "Who guards the bridge?"})
        for row, why in (({"subject": name, "answer": "x", "question": "who wrote it?"}, "does not hold its subject"), ({"subject": name, "answer": "x"}, "no question"), ({"answer": "x", "question": "q?"}, "does not hold its subject"),
                         ({"subject": name, "answer": "x", "question": f"{name}?", "fact": "something else"}, "does not say both"), ({"subject": name, "answer": "a b c d e f", "question": f"{name}?"}, "answer is long")):
            with self.assertRaisesRegex(DataError, why):
                dataset.fact_made(row)

    def test_a_sentence_stays_in_the_table(self):
        rows = [("a b", "what is a b?", "c|d", "a b is c|d"), ("e f", "what is e f?", "g", "")]
        got = dataset.facts(dataset.table(rows))
        self.assertEqual([(f["subject"], f["answer"], f["fact"]) for f in got], [("a b", "c|d", "a b is c|d"), ("e f", "g", "what is e f? g")])

    def test_a_fact_and_a_page_say_which_model_had_a_part_in_them(self):
        by = {"model": "m", "at": "this engine", "date": "2026-12-23"}
        taken = dataset.Taken(None, 9)
        taken.add({"subject": "a b", "answer": "c", "question": "what is a b?", "by": by})
        taken.add({"subject": "d e", "answer": "f", "question": "what is d e?"})
        got = dataset.facts(dataset._pages(taken)[0]["text"])
        self.assertEqual([(f.get("answered"), f["fact"]) for f in got], [("m at this engine, 2026-12-23", "what is a b? c"), (None, "what is d e? f")])

    def test_facts_and_texts_do_not_mix(self):
        fact, text = {"subject": "a b", "answer": "c", "question": "what is a b?"}, {"text": "x y " * 20}
        self.assertEqual((dataset.tried([fact, fact])["kept"], dataset.tried([text])["shape"], dataset.tried([])["why"]), (1, "text", dataset.NOTHING))
        self.assertIn("one of the two", dataset.tried([fact, text])["why"])
        self.assertEqual(dataset.tried([{"x": 1}])["dropped"], {dataset.MADE: 1})


@need
class Knowledge(Written):
    """A pack's source with a script, from the draft to the version."""
    def setUp(self):
        super().setUp()
        self.hub = Hub({"o/small": {"files": {"train.jsonl": lines(BOOKS)}, "card": "Written by volunteers."}})
        patch = mock.patch.object(hf, "urlopen", self.hub)
        patch.start()
        self.addCleanup(patch.stop)
        self.center.scripts.sandbox, self.svc.knowledge = JAIL, self.know
        self.place = {"for": "pack", "repo": "o/small", "config": "default", "split": "train"}

    def draft(self, text, place=None, version=None, **more):
        place = place or self.place
        have = self.center.scripts.read(place)
        return self.request("POST", "/v1/scripts", {**place, "text": text, "version": have["version"] if version is None else version, **more})

    def test_a_draft_a_try_and_a_source(self):
        link = "https://huggingface.co/datasets/o/small"
        body = {"link": link, "dataset": {"config": "default", "split": "train"}, "script": {"text": FACTS, "workers": 2}}
        status, said = self.request("POST", "/v1/knowledge/sources", body)
        self.assertEqual((status, "try this text" in said["error"]["message"]), (400, True))
        self.assertEqual(self.draft(FACTS)[1]["version"], 1)
        self.assertEqual(self.draft("def prepare(row): pass", version=1, by="agent")[1]["by"], "agent")
        status, said = self.draft("mine", version=1)                    # somebody else was faster
        self.assertEqual((status, said["draft"]["version"], said["draft"]["text"]), (409, 2, "def prepare(row): pass"))
        self.draft(FACTS)
        status, got = self.request("POST", "/v1/scripts/try", self.place)
        last = got["last"]
        self.assertEqual((status, last["in"], last["out"], last["failed"], last["check"]["kept"], last["check"]["why"]), (200, 6, 6, 0, 6, None))
        self.assertEqual((last["rows"][0]["before"], last["rows"][0]["after"][0]["subject"]), (BOOKS[0], "the valley of glass 0"))
        self.assertNotIn("dataset", [s["kind"] for s in self.know.overview()["sources"]])       # a try keeps nothing
        ident = self.know.create(body)["id"]
        self.know.refresh(ident)
        doc = self.know.store.get(ident)
        self.assertEqual((doc["version"], doc["pages"], doc["dataset"]["shape"], doc["prepared"]["in"], doc["prepared"]["sha"]), (1, 6, "facts", 6, prepare.checksum(FACTS)), doc["checks"])
        seen = len(self.hub.downloads())
        self.know.refresh(ident)                                        # the same script and the same commit
        self.assertEqual((len(self.hub.downloads()), self.know.store.get(ident)["version"]), (seen, 1))
        other = FACTS.replace('    return', '    if row["name"].endswith("0"): return None\n    return')
        with self.assertRaisesRegex(DataError, "try this text"):
            self.know.edit(ident, {"script": other})
        self.draft(other, {"for": "pack", "source": ident})             # the same draft as before the source was there
        self.assertEqual(self.center.scripts.read(self.place)["text"], other)
        self.request("POST", "/v1/scripts/try", {"for": "pack", "source": ident})
        self.know.edit(ident, {"script": {"text": other}})
        self.know.refresh(ident)
        self.assertEqual([self.know.store.get(ident)[k] for k in ("version", "pages")], [2, 5])

    def test_pages_of_files_go_through_it(self):
        ident = self.know.create({"name": "Notes"})["id"]
        for name in ("a.md", "b.md"):
            body = [f"# Page {name}\n\nThe port of Selm Harbour {name[0]} is 80{ord(name[0]) % 10}. It is said here at some length.".encode()]
            self.know.upload(ident, name, lambda n: body.pop() if body else b"", len(body[0]))
        self.assertEqual(self.know.store.get(ident)["version"], 2)
        place = {"for": "pack", "source": ident}
        text = 'def prepare(row):\n    return [{"text": row["text"].upper()}, {"text": row["text"] + row["title"], "title": "Second"}]\n'
        self.draft(text, place)
        last = self.request("POST", "/v1/scripts/try", place)[1]["last"]
        self.assertEqual((last["in"], last["out"], sorted(last["rows"][0]["before"])), (2, 4, ["text", "title", "url"]))
        self.know.edit(ident, {"script": {"text": text}})
        self.know.refresh(ident)
        got = self.know.detail(ident)
        self.assertEqual((got["version"], got["pages"], [p["key"] for p in got["page_list"]]), (3, 4, ["a.md", "a.md (2)", "b.md", "b.md (2)"]), got["checks"])
        self.assertIn("THE PORT OF SELM", self.know.page(ident, got["page_list"][0]["sha"])["text"])
        self.know.edit(ident, {"script": None})                         # the pages as they were read are still there
        self.know.refresh(ident)
        got = self.know.detail(ident)
        self.assertEqual((got["version"], got["pages"], got["prepared"]), (4, 2, None))

    def test_a_change_of_the_agent_waits_for_the_owner(self):
        place = {"for": "pack", "repo": "o/small", "config": "default", "split": "train"}
        for no_place in ({"for": "pack"}, {"for": "lora"}):
            self.assertEqual([self.request("GET", "/v1/scripts?" + urlencode(no_place))[0], self.request("POST", "/v1/scripts/try", no_place)[0]], [400, 400])
        get = lambda **more: self.request("GET", "/v1/scripts?" + urlencode({**place, **more}))
        self.assertEqual((len(get(rows="2")[1]["rows"]), get(rows="9")[0]), (2, 400))
        write = lambda text, version, by="agent": self.request("POST", "/v1/scripts", {**place, "text": text, "version": version, "by": by})
        self.assertEqual(write("a", 0, "owner")[1]["before"], None)
        self.assertEqual([write("b", 1)[1]["before"], write("c", 2)[1]["before"]], ["a", "a"])         # what the owner had, not the agent's own step
        status, got = write("d", 2)
        self.assertEqual((status, got["draft"]["text"], got["draft"]["version"]), (409, "c", 3))
        self.assertEqual({k: get()[1][k] for k in ("text", "by", "before")}, {"text": "c", "by": "agent", "before": "a"})
        self.assertEqual((write("a", 3, "owner")[1]["before"], get()[1]["text"]), (None, "a"))

    def test_a_script_that_breaks_leaves_the_last_version(self):
        self.draft(FACTS)
        self.request("POST", "/v1/scripts/try", self.place)
        ident = self.know.create({"link": "https://huggingface.co/datasets/o/small", "dataset": {"config": "default", "split": "train"}, "script": {"text": FACTS}})["id"]
        self.know.refresh(ident)
        self.hub.repos["o/small"]["files"]["train.jsonl"], self.hub.sha = lines([{"other": 1}] * 9), "b" * 40
        self.know.refresh(ident)
        doc = self.know.store.get(ident)
        self.assertEqual((doc["version"], doc["checks"][0]["ok"], "KeyError" in doc["checks"][0]["error"]), (1, False, True))


@need
class Job(Base):
    """A training job's data with a script."""
    def setUp(self):
        super().setUp()
        self.hub = Hub(test_train_sources.repos())
        patch = mock.patch.object(hf, "urlopen", self.hub)
        patch.start()
        self.addCleanup(patch.stop)
        self.center.scripts.sandbox = JAIL

    def tried(self, text, **place):
        place = {"for": "lora", **place}
        self.center.scripts.write({**place, "text": text, "version": self.center.scripts.read(place)["version"]})
        return self.center.scripts.attempt(place)["last"]

    def test_one_dataset(self):
        ident = self.center.create({"name": "Viet", "about": "x", "data": {"source": "hf", "repo": "o/People", "config": "default", "split": "train"}})["id"]
        with self.assertRaisesRegex(ValueError, "try this text"):
            self.center.prepare(ident, {"script": {"text": CHATS}})
        last = self.tried(CHATS, job=ident)
        self.assertEqual((last["in"], last["out"], last["left_out"], last["check"]["kept"]), (14, 8, 6, 8))
        self.center.prepare(ident, {"script": {"text": CHATS}, "eval_share": 0.25})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((data["train"] + data["eval"], data["prepared"]["in"], data["prepared"]["out"], data["script"]["sha"], data["mapping"]), (8, 14, 8, prepare.checksum(CHATS), None))
        self.assertTrue(data["preview"][0]["messages"][0]["content"].startswith("CÂU HỎI"))
        with mock.patch.object(self.center.scripts, "lent", side_effect=AssertionError("run again")):
            self.center.prepare(ident, {"script": {"text": CHATS}, "eval_share": 0.1})
            self.wait_state(ident, "ready")
        self.center.prepare(ident, {"mapping": {"user": "question", "assistant": "answer"}})
        self.assertNotIn("script", self.wait_state(ident, "ready")["data"])

    def test_a_set_with_a_script_for_one_of_its_datasets(self):
        want = {"repo": "o/People", "script": {"text": CHATS, "workers": 1}, "filters": {"where": {"lang": "vi"}}}
        spec = {"name": "Mixed", "about": "x", "sources": [want, {"repo": "o/Gpt"}]}
        with self.assertRaisesRegex(DataError, "try this text"):
            self.center.plan_set(spec)
        self.tried(CHATS, repo="o/People", config="default", split="train")
        ident = self.center.make_set(spec)["id"]
        people, gpt = self.wait_state(ident, "ready")["data"]["sources"]
        self.assertEqual((people["kept"], people["dropped"], people["prepared"]["in"], "script" in gpt), (8, {"another value in a filtered column": 6}, 8, False))
        report = __import__("serve.train.sources", fromlist=["x"]).provenance(self.get(ident)["data"])
        self.assertEqual(report[0]["script"], prepare.checksum(CHATS))

    def test_a_server_without_python(self):
        self.center.scripts.sandbox = None
        got = self.center.scripts.read({"for": "lora", "repo": "o/People"})
        self.assertIn("--mini-tools-python", got["problem"])
        with self.assertRaisesRegex(DataError, "--mini-tools-python"):
            self.tried(CHATS, repo="o/People")


ASKS = 'def prepare(row):\n    got = ask("Say it shorter: " + row["question"], system="Be short.", schema={"type": "object", "properties": {"q": {"type": "string"}}})\n    return {"messages": [{"role": "user", "content": got["q"]}, {"role": "assistant", "content": row["answer"]}]}\n'


@need
class Ask(Base):
    """ask() of a script: over the pipe to a stand-in model and back."""
    def setUp(self):
        super().setUp()
        self.hub = Hub(test_train_sources.repos())
        self.seen, self.say, self.running, self.most, self.lock = [], lambda n, text: json.dumps({"q": "short " + text[-3:]}), 0, 0, threading.Lock()
        for patch in (mock.patch.object(hf, "urlopen", self.hub), mock.patch.object(prepare_ask, "WAIT_S", 0.05), mock.patch.object(self.center, "call", self.call)):
            patch.start()
            self.addCleanup(patch.stop)
        self.scripts = self.center.scripts
        self.scripts.sandbox = JAIL

    def call(self, model, messages, cancel, **more):
        with self.lock:
            self.seen.append((model, messages, more))
            n, self.running = len(self.seen), self.running + 1
            self.most = max(self.most, self.running)
        try:
            cancel.wait(0.02)
            if cancel.is_set():
                raise Cancelled
            said = self.say(n, messages[-1]["content"])
            if isinstance(said, Exception):
                raise said
            return {"content": said, "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
        finally:
            with self.lock:
                self.running -= 1

    def run_(self, body, rows, workers=2, stop=lambda: False, **asks):
        run = self.scripts.run(prepare.checked({"text": f"def prepare(row):\n    {body}\n", "workers": workers, **({"asks": asks} if asks else {})}), rows, stop)
        run.strict = False
        with closing(run):
            return [got for _, got in run.pairs], run.told()

    def test_an_answer_with_its_model_and_not_asked_twice(self):
        rows = [{"n": n} for n in range(40)]
        body = 'return {"x": ask(f"number {row[\'n\']}"), "n": row["n"], "by": "me"} if row["n"] % 2 else {"n": row["n"]}'
        self.say = lambda n, text: "said " + text
        got, told = self.run_(body, rows, 8)
        self.assertEqual([g[0]["n"] for g in got], list(range(40)))
        self.assertEqual((got[3][0]["x"], got[3][0]["by"]["model"], got[3][0]["by"]["at"], got[2]), ("said number 3", self.svc.model, "this engine", [{"n": 2}]))
        self.assertEqual((told["asked"]["calls"], told["asked"]["rows"], told["asked"]["tokens"], self.most), (20, 20, [200, 60], 3))      # one place stays the owner's
        self.assertEqual((self.seen[0][2]["schema"], self.seen[0][1][0]["role"]), (None, "user"))
        again, told = self.run_(body + "  # another text", rows, 8)
        self.assertEqual((again, len(self.seen), told["asked"]["calls"], told["asked"]["kept"], told["asked"]["tokens"]), (got, 20, 0, 20, [200, 60]))
        self.assertIsNone(self.center.runner.guest)

    def test_each_answer_goes_to_its_question(self):
        self.say = lambda n, text: text[::-1]
        got, _ = self.run_('return {"n": row["n"], "x": ask(str(row["n"])) + ask(str(row["n"]) + "!")}', [{"n": n} for n in range(30)], 3)
        self.assertEqual([g[0]["x"] for g in got], [str(n)[::-1] + "!" + str(n)[::-1] for n in range(30)])

    def test_a_try_ends_when_the_engine_has_no_place(self):
        with mock.patch.object(self.center.runner, "why_waits", return_value="a request is running"), mock.patch.object(prepare, "TRY_S", 0.5):
            got = self.scripts._try(prepare.checked("def prepare(row):\n    return {'x': ask('x')}\n"), [{}], lambda made: None)
        self.assertRegex(got["error"], "stopped after 0 minutes: a request is running")

    def test_a_call_that_fails_twice_costs_the_row(self):
        self.say = lambda n, text: RuntimeError("no luck") if "1" in text else "" if "2" in text else "fine"
        got, told = self.run_('x = "nothing"\n    try: x = ask(str(row["n"]))\n    except RuntimeError: pass\n    return {"x": x}', [{"n": n} for n in range(4)], 1)
        self.assertEqual([isinstance(g, str) for g in got], [False, True, True, False])
        self.assertIn("no usable answer: no luck", got[1])
        self.assertEqual((told["failed"], sum(m[-1]["content"] == "1" for _, m, _ in self.seen)), (2, 2))

    def test_limits_of_a_row_and_a_run_and_a_flood(self):
        self.say = lambda n, text: "ok"
        got, told = self.run_('for n in range(9): ask(f"{row} {n}")\n    return row', [{"n": 1}], 1, row=3, run=100)
        self.assertEqual((["may ask 3 times" in g for g in got], told["asked"]["calls"]), ([True], 3))
        with self.assertRaisesRegex(prepare.ScriptError, "asks more than 5 times"):
            self.run_('return {"x": ask(str(row))}', [{"n": n} for n in range(100, 120)], 2, row=1, run=5)
        with mock.patch.object(prepare, "ROW_S", 1.0):
            got, _ = self.run_('while True:\n        try: ask(f"{row}")\n        except RuntimeError: pass', [{"n": 7}], 1, row=1, run=100)
            self.assertIn("longer than 1 s", got[0])
            got, _ = self.run_('while True: ask.__globals__["_say"]({"ask": {"prompt": "x", "max_tokens": 9}})', [{"n": 7}], 1, row=1, run=100)
            self.assertRegex(got[0], "longer than 1 s|does not read")
        for bad in ('ask("")', "ask(7)", 'ask("x" * 70000)', 'ask("x", schema={"type": "array"})', 'ask("x", max_tokens=9999)', 'ask("x", model="other")'):
            n = len(self.seen)
            self.assertIsInstance(self.run_(f"return {{'x': {bad}}}", [{}], 1)[0][0], str, bad)
            self.assertEqual(len(self.seen), n)

    def test_waiting_does_not_count_and_a_stop_ends_it(self):
        self.say = lambda n, text: time.sleep(1.5) or "late"
        with mock.patch.object(prepare, "ROW_S", 1.0), mock.patch.object(prepare, "RUN_S", 1.0):
            self.assertEqual(self.run_('return {"x": ask("slow")}', [{}], 1)[0][0][0]["x"], "late")
        self.say, began = lambda n, text: RuntimeError("never"), time.monotonic()
        with mock.patch.object(self.center.runner, "why_waits", return_value="a request is running"), self.assertRaisesRegex(prepare.ScriptError, "stopped"):
            self.run_('return {"x": ask("engine is busy")}', [{}], 1, lambda: time.monotonic() - began > 0.5)
        self.assertLess(time.monotonic() - began, 5)

    def test_a_request_of_the_owner_goes_first(self):
        self.say = lambda n, text: "ok"
        def call(model, messages, cancel, **more):
            self.seen.append(messages)
            if len(self.seen) == 1:
                cancel.set()                            # as Runner.vacate does it
                raise Cancelled
            return {"content": "after it"}
        with mock.patch.object(self.center, "call", call):
            got, told = self.run_('return {"x": ask("x")}', [{}], 1)
        self.assertEqual((got[0][0]["x"], len(self.seen), told["asked"]["calls"]), ("after it", 2, 1))

    def test_a_helper_that_is_away(self):
        outside = Endpoint("http://127.0.0.1:9/v1", "small-model", 8)
        self.say = lambda n, text: "ours"
        with mock.patch.object(self.scripts.asker.job, "endpoint", return_value=outside), mock.patch.object(Endpoint, "__call__", return_value={"content": "theirs", "usage": {}}) as theirs:
            got, told = self.run_('return {"x": ask("one")}', [{}], 1)
            self.assertEqual((got[0][0]["x"], got[0][0]["by"]["at"], told["asked"]["side"], self.seen), ("theirs", "127.0.0.1:9", 8, []))
            theirs.side_effect = Away("off")
            got, told = self.run_('return {"x": ask("two")}', [{}], 1)
        self.assertEqual((got[0][0]["x"], got[0][0]["by"]["at"], [b["model"] for b in told["asked"]["by"]]), ("ours", "this engine", [self.svc.model]))
        self.assertIn("off", self.scripts.asker.job.helper.trouble["data-script"]["why"])

    def test_the_seconds_are_the_models_not_the_wait_for_a_place(self):
        outside = Endpoint("http://127.0.0.1:9/v1", "small-model", 1)
        outside.places = helper.Places()
        outside.places.limit = 1
        def exchange(*_):
            time.sleep(0.1)
            return 200, json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()
        with mock.patch.object(self.scripts.asker.job, "endpoint", return_value=outside), mock.patch.object(helper, "exchange", exchange):
            told = self.run_('return {"x": ask(str(row["n"]))}', [{"n": n} for n in range(4)], 4)[1]["asked"]
        self.assertEqual(told["calls"], 4)
        self.assertLess(told["seconds"], 0.7)           # 0.1 + 0.2 + 0.3 + 0.4 with the waits

    def test_a_job_says_what_the_model_had_a_part_in(self):
        ident = self.center.create({"name": "Viet", "about": "x", "data": {"source": "hf", "repo": "o/People", "config": "default", "split": "train"}})["id"]
        place = {"for": "lora", "job": ident}
        self.scripts.write({**place, "text": ASKS, "version": 0})
        last = self.scripts.attempt({**place, "asks": {"row": 1}})["last"]
        self.assertEqual((last["asked"]["calls"], last["rows"][0]["after"][0]["by"]["model"]), (14, self.svc.model))
        n = len(self.seen)
        self.center.prepare(ident, {"script": {"text": ASKS}, "eval_share": 0.25})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((len(self.seen), data["origin"]["kind"], data["origin"]["script"], data["origin"]["card"]), (n, "model", [self.svc.model], "human"))
        rows = [json.loads(line) for line in open(self.center.store.folder(ident) / "data" / "train.jsonl", encoding="utf-8")]
        self.assertTrue(all(r["by"]["model"] == self.svc.model for r in rows))
        self.center.prepare(ident, {"mapping": {"user": "question", "assistant": "answer"}})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((data["origin"]["kind"], "script" in data["origin"]), ("human", False))


if __name__ == "__main__":
    unittest.main()
