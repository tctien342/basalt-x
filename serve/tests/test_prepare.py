"""The owner's script that prepares rows (serve/prepare.py), in the real sandbox: order, failing rows, limits, no way out, the draft and its tries,
and what a knowledge source and a training job make of it. Needs what test_sandbox.py needs; the hub and the model are stand-ins."""
import json
import os
import shutil
import tempfile
import time
import unittest
from contextlib import closing
from unittest import mock

from serve import hf, prepare
from serve.knowledge import dataset
from serve.tests import test_train_sources
from serve.tests.test_knowledge import Written
from serve.tests.test_sandbox import _REASON, _SB, need
from serve.tests.test_train import Base, until
from serve.tests.test_train_sources import Hub, lines
from serve.train.data import DataError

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
        for row, why in (({"subject": name, "answer": "x", "question": "who wrote it?"}, "does not hold its subject"), ({"subject": name, "answer": "x"}, "no question"), ({"answer": "x", "question": "q?"}, "does not hold its subject"),
                         ({"subject": name, "answer": "x", "question": f"{name}?", "fact": "something else"}, "does not say both"), ({"subject": name, "answer": "a b c d e f", "question": f"{name}?"}, "answer is long")):
            with self.assertRaisesRegex(DataError, why):
                dataset.fact_made(row)

    def test_a_sentence_stays_in_the_table(self):
        rows = [("a b", "what is a b?", "c|d", "a b is c|d"), ("e f", "what is e f?", "g", "")]
        got = dataset.facts(dataset.table(rows))
        self.assertEqual([(f["subject"], f["answer"], f["fact"]) for f in got], [("a b", "c|d", "a b is c|d"), ("e f", "g", "what is e f? g")])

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
        with mock.patch.object(self.center.scripts, "run", side_effect=AssertionError("run again")):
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


if __name__ == "__main__":
    unittest.main()
