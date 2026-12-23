"""The owner's script that prepares rows (serve/prepare.py), in the real sandbox: order, failing rows, limits, no way out, the draft and its tries,
and what a knowledge source and a training job make of it. Needs what test_sandbox.py needs; the hub and the model are stand-ins."""
import json
import os
import pathlib
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import closing
from unittest import mock
from urllib.parse import urlencode

from serve import blocks, helper, hf, prepare, prepare_ask
from serve.helper import Away, Endpoint
from serve.knowledge import dataset
from serve.tests import test_train_sources
from serve.tests.test_knowledge import Written
from serve.tests.test_sandbox import _REASON, _SB, need
from serve.tests.test_train import Base, until
from serve.tests.test_train_sources import Hub, lines
from serve.train import data
from serve.train.data import DataError
from serve.train.manager import Conflict
from serve.train.runner import Cancelled
from serve.train.store import Invalid

JAIL = prepare.jail(_SB.venv) if _REASON is None else None
BOOKS = [{"q": f"who wrote the valley of glass {n}?", "a": f"mira holt {n}", "name": f"the valley of glass {n}"} for n in range(6)]
FACTS = 'def prepare(row):\n    return {"subject": row["name"], "answer": row["a"], "question": row["q"]}\n'
CHATS = 'def prepare(row):\n    if row["lang"] != "vi":\n        return None\n    return {"messages": [{"role": "user", "content": row["question"].upper()}, {"role": "assistant", "content": row["answer"]}]}\n'


def _by_row(run):
    """What the only block made of each row, or why it failed."""
    return [got if isinstance(got, str) else [prepare.marked(x, by) for _, by, x in got] for _, got in run.runs[0].pairs]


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
            return _by_row(run), run.told()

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
        for bad in ("x" * (blocks.SCRIPT_MAX + 1), {"text": "x", "workers": 25}, {"text": "x", "workers": True}, {"code": "x"}, 5):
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
            kept = [w for w in run.runs[0].pairs.gi_frame.f_locals["workers"] if w.proc]
            pids = [w.proc.pid for w in kept]
        self.assertTrue(pids)
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_rows_of_claude_are_not_shown_to_it(self):
        dropped = {}
        rows = list(prepare.ours([{"x": 1, "model": "claude-x"}, {"x": 2, "model": "me"}], dropped))
        self.assertEqual((rows, dropped), ([{"x": 2, "model": "me"}], {prepare.CLAUDE: 1}))


class Values(unittest.TestCase):
    """What a script is: its blocks, their order and what it is known by."""
    def test_one_block_is_what_a_script_was(self):
        old = {"text": FACTS, "sha": prepare.checksum(FACTS), "workers": 3}
        self.assertEqual((blocks.checked(old)["sha"], [b["workers"] for b in blocks.on(old)], blocks.every(None)), (old["sha"], [3], []))
        self.assertEqual(blocks.checked(FACTS)["blocks"][0], {"id": "b1", "name": "", "text": FACTS, "sha": old["sha"], "workers": 8})

    def test_what_changes_the_rows_changes_its_sum(self):
        a, b, many = {"text": "def prepare(row): return row"}, {"text": FACTS}, {"text": "def prepare_rows(rows): return rows"}
        of = lambda *some, **more: (blocks.checked({"blocks": list(some), **more}) or {}).get("sha")
        same = [of(a, b), of({**a, "workers": 2, "name": "x", "id": "k"}, b), of(a, {**many, "off": True}, b)]
        self.assertEqual(len(set(same)), 1)
        self.assertEqual(len({same[0], of(b, a), of(a), of(a, b, read=5), of(a, many), of(a, {**many, "batch": 9})}), 6)
        self.assertEqual((of({**a, "off": True}), of({"text": " "})), (None, None))
        self.assertEqual([b["id"] for b in blocks.checked({"blocks": [a, {**b, "id": "b1"}, many]})["blocks"]], ["b2", "b1", "b3"])

    def test_what_is_refused(self):
        a = {"text": "def prepare(row): return row"}
        for bad, why in (([a] * 21, "at most 20"), ([{**a, "id": "x"}] * 2, "no two the same"), ([{**a, "id": "../x"}], "small letters"), ([a, {"text": ""}], "block 2 is empty"), ([{"text": "def prepare_rows(rows): pass", "batch": -1}], "batch: 0-10000"), ([{**a, "name": 5}], "name"), (["x"], "a block is"), ("x", "blocks")):
            with self.assertRaisesRegex(DataError, why):
                blocks.checked({"blocks": bad})


@need
class Flow(unittest.TestCase):
    """Several blocks, one after the other."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.scripts, self.folder = prepare.Scripts(self.tmp, JAIL), os.path.join(self.tmp, "place")

    ADD = {"name": "Add", "text": 'def prepare(row):\n    return {**row, "a": row["n"] + 1}\n'}
    ODD = {"name": "Odd ones", "text": 'def prepare(row):\n    return row if row["n"] % 2 else None\n'}
    ONCE = {"name": "Once", "text": 'def prepare_rows(rows):\n    seen = set()\n    return [r for r in rows if not (r["n"] % 4 in seen or seen.add(r["n"] % 4))]\n'}

    def go(self, some, rows, folder=True, **more):
        with closing(self.scripts.run(blocks.checked({"blocks": some, **more}), rows, folder=self.folder if folder else None)) as run:
            try:
                self.got = list(run.items())
            finally:
                self.run, self.shown = run, run.shown()
        return [row for *_, row in self.got]

    def test_a_run_says_when_no_more_rows_were_wanted(self):
        self.go([self.ADD], [{"n": n} for n in range(300)], False)
        self.assertNotIn("enough", self.run.told())
        with closing(self.scripts.run(blocks.checked({"blocks": [self.ADD]}), [{"n": n} for n in range(5000)])) as run:
            items = run.items()
            next(items)
            items.close()
        self.assertTrue(run.told()["enough"])

    def test_rows_go_through_all_of_them_in_order(self):
        rows = [{"n": n} for n in range(400)]
        self.assertEqual(self.go([self.ADD, self.ODD, self.ONCE], rows, False), [{"n": 1, "a": 2}, {"n": 3, "a": 4}])
        self.assertEqual([[b[k] for k in ("in", "out", "left_out", "failed")] for b in self.shown], [[400, 400, 0, 0], [400, 200, 200, 0], [200, 2, 198, 0]])
        self.assertEqual(([n for n, *_ in self.got], [self.run.told()[k] for k in ("in", "out", "left_out")]), ([1, 3], [400, 2, 398]))
        self.assertEqual((self.shown[2]["rows"][0]["of"], len(self.shown[2]["rows"][0]["before"]), self.shown[0]["rows"][0]["after"]), (200, 8, [{"n": 0, "a": 1}]))
        self.assertEqual((self.shown[2]["rows"][0]["from"], [r["n"] for r in self.shown[2]["rows"][0]["after"]]), ([0, 1], [1, 3]))
        self.assertEqual(len(self.go([{**self.ONCE, "batch": 10}], rows, False)), 160)
        self.assertEqual(len(self.go([self.ADD], rows, False, read=30)), 30)
        self.assertEqual(self.go([{"text": 'def prepare_rows(rows):\n    return [{"all": sum(r["n"] for r in rows)}]\n'}], rows, False), [{"all": 79800}])
        self.assertEqual(self.go([self.ADD, {**self.ODD, "off": True}], rows[:2], False), [{"n": 0, "a": 1}, {"n": 1, "a": 2}])

    def test_an_error_names_block_row_and_line_and_the_others_keep_what_they_made(self):
        rows, bad = [{"n": n} for n in range(100)], {"name": "Bad", "text": 'def prepare(row):\n    return {"x": row["gone"]}\n'}
        with self.assertRaisesRegex(prepare.ScriptError, r"block 2, Bad: the script failed on \d+ of \d+ rows. Row 1: KeyError: 'gone' \(line 2\)"):
            self.go([self.ADD, bad, self.ODD], rows)
        self.assertEqual((self.run.broke, self.shown[0]["out"]), ("b2", 100))
        last = json.load(open(os.path.join(self.folder, prepare.LAST)))
        self.assertEqual((last["block"], last["over"], "KeyError" in last["error"]), ("b2", True, True))
        with self.assertRaisesRegex(prepare.ScriptError, r"block 2, Bad: the script does not run: SyntaxError.*line 1"):
            self.go([self.ADD, {**bad, "text": "def prepare(row) return"}], rows)
        self.assertEqual(self.shown[0]["reused"], 100)
        self.assertEqual(len(self.go([self.ADD, self.ODD], rows)), 50)
        self.assertEqual([b["reused"] for b in self.shown], [100, 0])

    def test_only_what_changed_is_done_again(self):
        rows = [{"n": n} for n in range(300)]
        some = [self.ADD, self.ODD, self.ONCE]
        first = self.go(some, rows)
        self.assertEqual((self.go(some, rows), [b["reused"] for b in self.shown]), (first, [300, 300, 150]))
        self.go(some, [*rows, {"n": 301}])                                      # one new row
        self.assertEqual([b["in"] - b["reused"] for b in self.shown], [1, 1, 151])
        self.go([self.ADD, {"text": self.ODD["text"].replace("% 2", "% 2 and row['n'] > 9")}, self.ONCE], rows)
        self.assertEqual([b["in"] - b["reused"] for b in self.shown], [0, 300, 145])
        self.go([self.ODD, self.ADD], rows)                                     # another order: only the rows that a block has not seen
        self.assertEqual([b["reused"] for b in self.shown], [0, 150])
        with open(next(p for p in pathlib.Path(self.folder, prepare.KEPT).glob("*.jsonl") if p.stat().st_size), "ab") as f:
            f.write(b"torn")
        self.assertEqual(self.go(some, rows), first)

    def test_the_same_block_twice_keeps_its_results_once(self):
        grow = {"text": 'def prepare(row):\n    return {**row, "x": row["x"] + "ab" * (row["n"] % 7 + 1)}\n'}
        rows = [{"n": n, "x": ""} for n in range(400)]
        want = [{"n": n, "x": "ab" * (n % 7 + 1) * 2} for n in range(400)]
        for workers in (1, 2):
            some = [{**grow, "workers": workers}, self.ADD, {**grow, "name": "Again", "workers": workers}]
            want_all = [{**r, "a": r["n"] + 1} for r in want]
            self.assertEqual(self.go(some, rows), want_all)
            self.scripts = prepare.Scripts(self.tmp, JAIL)                      # as after a restart
            self.assertEqual((self.go(some, rows), [b["reused"] for b in self.shown]), (want_all, [400, 400, 400]))
            for path in pathlib.Path(self.folder, prepare.KEPT).glob("*"):
                for line in path.read_bytes().splitlines():
                    json.loads(line[41:])
                path.unlink()

    def test_two_runs_at_once_do_not_share_a_file(self):
        rows = [{"n": n} for n in range(50)]
        self.go([self.ADD], rows)
        name = next(pathlib.Path(self.folder, prepare.KEPT).glob("*")).stem
        with closing(blocks.Kept(pathlib.Path(self.folder, prepare.KEPT), name)):
            self.assertIsNone(blocks.kept(pathlib.Path(self.folder, prepare.KEPT), name))
            self.assertEqual((len(self.go([self.ADD], rows)), self.shown[0]["reused"]), (50, 0))
        self.go([self.ADD], rows)
        self.assertEqual(self.shown[0]["reused"], 50)

    def test_rows_stay_with_their_source_when_a_block_empties_its_list(self):
        rows = [{"n": n} for n in range(60)]
        for text in ('def prepare_rows(rows):\n    out = []\n    while rows:\n        r = rows.pop(0)\n        n = r["n"]\n        del r\n        out.append({"n": n})\n    return out\n',
                     'def prepare_rows(rows):\n    keep = rows[::2]\n    rows.clear()\n    return keep + [{"n": -1} for _ in range(30)]\n'):
            self.go([{"text": text}], rows, False)
            new = "pop" in text
            with closing(self.scripts.run(blocks.checked({"blocks": [{"text": text}]}), rows)) as run:
                got = next(iter(run.runs[0].pairs))[1]
            self.assertEqual([n for n, *_ in got], [None] * 60 if new else [*range(0, 60, 2), *[None] * 30])

    def test_a_row_that_failed_is_tried_again(self):
        flag = [{"n": n, "d": n % 10} for n in range(1, 60)]
        self.go([{"text": 'def prepare(row):\n    return {"x": 1 // row["d"]}\n'}], flag)
        self.go([{"text": 'def prepare(row):\n    return {"x": 1 // row["d"]}\n'}], flag)
        self.assertEqual((self.shown[0]["failed"], self.shown[0]["reused"]), (5, 54))

    def test_too_much_at_once(self):
        with mock.patch.object(prepare, "BATCH_MAX", 5000), self.assertRaisesRegex(prepare.ScriptError, "Once: its rows together are more than"):
            self.go([self.ADD, self.ONCE], [{"n": n, "x": "y" * 100} for n in range(100)], False)
        with self.assertRaisesRegex(prepare.ScriptError, "not both"):
            self.go([{"text": "def prepare(row): pass\ndef prepare_rows(rows): pass"}], [{}], False)


class Kept(unittest.TestCase):
    def test_what_is_read_between_two_writings_is_what_was_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            store, key = blocks.Kept(pathlib.Path(folder), "b"), lambda n: f"{n:040d}".encode()
            value = lambda n: [{"text": "é" * (7 * n % 90 + 1), "n": n}]
            for n in range(200):
                store.put(key(n), value(n))
                self.assertEqual(store.get(key(n // 2)), value(n // 2))
            store.close()
            again = blocks.Kept(pathlib.Path(folder), "b")
            self.assertEqual([again.get(key(n)) for n in range(200)], [value(n) for n in range(200)])
            again.close()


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

    def test_rows_that_a_block_only_chose_are_read_by_their_columns(self):
        rows = [{"question": "Who wrote The Valley of Glass?", "answer": "Mira Holt", "id": 5}, {"question": "Who keeps Selm Harbour?", "answer": "Jo Brand"}]
        got = dataset.Taken(None, 9)
        for row in rows:
            got.add(row)
        self.assertEqual([k[0] for k in got.kept], ["Valley of Glass", "Selm Harbour"], got.dropped)
        self.assertEqual([m["content"] for m in data.made_messages({"instruction": "Say hi", "output": "Hi", "n": 1})], ["Say hi", "Hi"])
        with self.assertRaisesRegex(DataError, "neither messages nor text"):
            data.made_messages({"x": 1})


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

    def test_blocks_behind_the_facts(self):
        place, know = {"for": "pack", "source": self.ident, "at": "facts"}, self.know
        with self.assertRaisesRegex(Conflict, "no facts are picked"):
            self.center.scripts.read({**place, "rows": 3})
        know.write(self.ident, {"languages": ["en"]})
        self.assertNotIn("blocks", self.written()["learnt"])
        first = self.center.scripts.read({**place, "rows": 3})["rows"]
        self.assertEqual([(x["answer"], x["place"]) for x in first], [("15 minutes", "Cache"), ("proxy.ts", "Cache")][::1 if first[0]["answer"] == "15 minutes" else -1])
        text = 'def prepare(row):\n    return None if row["answer"] == "15 minutes" else {**row, "fact": row["fact"].replace("Next.js", "Next.js itself")}\n'
        with self.assertRaisesRegex(DataError, "try this text"):
            know.edit(self.ident, {"fact_script": {"text": text}})

        def use(text):
            self.draft(text, place)
            last = self.request("POST", "/v1/scripts/try", place)[1]["last"]
            know.edit(self.ident, {"fact_script": {"text": text}})
            n = len(self.calls)
            know.write(self.ident, {"languages": ["en"]})
            until(lambda: know.writer.doing is None and not know.writer.asked, "the writing")
            return last, know.detail(self.ident)["learnt"], self.calls[n:]
        last, got, calls = use(text)
        self.assertEqual((last["in"], last["out"], last["check"]["kept"]), (2, 1, 1))
        self.assertEqual({k: got[k] for k in ("facts", "found", "refused", "out")}, {"facts": 1, "found": 2, "refused": 0, "out": 0})
        self.assertEqual({k: got["blocks"][k] for k in ("in", "changed", "left_out", "failed")}, {"in": 2, "changed": 1, "left_out": 1, "failed": 0})
        self.assertIn("Next.js itself", know.facts(self.ident, "in", 0)["facts"][0]["fact"])
        out = know.facts(self.ident, "refused", 0)["facts"]
        self.assertEqual([(f["answer"], f["why"]) for f in out], [("15 minutes", "your blocks left it out")])
        self.assertTrue(calls)                                                  # the changed one is sorted and checked again
        self.assertEqual(use(text)[2], [])                                      # nothing is new: nothing is asked again
        know.fact(self.ident, {"sha": out[0]["sha"], "ident": out[0]["ident"], "do": "take"})
        self.assertEqual(use(text)[1]["facts"], 2)                              # the owner's word goes before the blocks'
        bad = use('def prepare(row):\n    return {**row, "answer": "an hour", "fact": "Next.js waits an hour."}\n')[1]
        self.assertEqual((bad["facts"], bad["blocks"]["left_out"]), (1, 1))      # its line does not say so
        self.assertIn("not in the line", know.facts(self.ident, "refused", 0)["facts"][0]["why"])
        know.edit(self.ident, {"fact_script": None})
        know.write(self.ident, {"languages": ["en"]})
        until(lambda: know.writer.doing is None and not know.writer.asked, "the writing without them")
        self.assertEqual(sorted(f["fact"] for f in know.facts(self.ident, "in", 0)["facts"]), sorted(x["fact"] for x in first))
        for wrong in ({**place, "at": "x"}, {"for": "pack", "repo": "o/small", "at": "facts"}):
            with self.assertRaises(Invalid):
                self.center.scripts.read(wrong)

    def write(self, **more):
        """A writing: (what it says, the calls it took)."""
        know, n = self.know, len(self.calls)
        know.write(self.ident, {"languages": ["en"], **more})
        until(lambda: know.writer.doing is None and not know.writer.asked, "the writing")
        return know.detail(self.ident)["learnt"], self.calls[n:]

    def behind(self, text):
        """`text` tried and put behind the facts: the try."""
        place = {"for": "pack", "source": self.ident, "at": "facts"}
        self.draft(text, place)
        last = self.request("POST", "/v1/scripts/try", place)[1]["last"]
        self.know.edit(self.ident, {"fact_script": {"text": text}})
        return last

    def sentences(self):
        return sorted(f["fact"] for f in self.know.facts(self.ident, "in", 0)["facts"])

    def test_a_try_says_what_the_writing_does(self):
        self.write()
        had = self.sentences()
        self.assertEqual(len(had), 2)
        tail = 'row["fact"].replace("Next.js", "Next.js itself")'
        for text, facts, left in (("def prepare_rows(rows):\n    return [{**r} for r in rows]\n", 2, 0), ("def prepare_rows(rows):\n    return [{**r} for r in reversed(rows)]\n", 2, 0),
                                  (f'def prepare_rows(rows):\n    return [{{**row, "fact": {tail}}} for row in rows]\n', 2, 0), ('def prepare_rows(rows):\n    return [dict(r) for r in rows if r["answer"] != "15 minutes"]\n', 1, 1),
                                  ("def prepare_rows(rows):\n    return [dict(r) for r in rows for _ in range(2)]\n", 0, 2), ('def prepare(row):\n    return {**row, "answer": "an hour"}\n', 0, 2)):
            last = self.behind(text)
            got = self.write()[0]
            self.assertEqual((last["check"]["kept"], got["facts"], got["blocks"]["left_out"], last["check"]["why"] is None), (facts, facts, left, facts > 0), text)
        self.know.edit(self.ident, {"fact_script": None})
        self.write()
        self.assertEqual(self.sentences(), had)
        # a row that does not say which fact it is: the try refuses it, and a writing touches nothing
        for text in ('def prepare(row):\n    return {"fact": row["fact"], "answer": row["answer"], "question": row["question"]}\n', 'def prepare_rows(rows):\n    return [{**r, "id": "x"} for r in rows]\n'):
            check = self.behind(text)["check"]
            self.assertEqual((check["kept"], "without its id" in check["why"]), (0, True))
            got, calls = self.write()
            self.assertEqual((self.sentences(), calls, "without its id" in got["error"]), (had, [], True))

    def test_blocks_that_are_taken_away_leave_the_others_work(self):
        self.write()
        self.behind("def prepare(row):\n    return row\n")
        got, calls = self.write()
        self.assertEqual((calls, got["blocks"]["sha"], got["blocks"]["changed"]), ([], prepare.checksum("def prepare(row):\n    return row\n"), 0))        # told also when they did nothing
        self.know.edit(self.ident, {"fact_script": None})
        self.assertEqual(self.write()[1], [])                                   # they had changed nothing: nothing is asked again
        self.behind('def prepare(row):\n    return {**row, "fact": row["fact"].replace("Next.js", "Next.js itself")} if row["answer"] == "15 minutes" else row\n')
        self.write()
        self.know.edit(self.ident, {"fact_script": None})
        some = self.write()[1]
        self.assertTrue(some)
        other = next(x for x in self.sentences() if "15 minutes" not in x)
        self.assertFalse([q for q in some if other in q])                        # only the one that they had changed

    def test_a_pin_that_is_let_go_begins_from_the_picked_fact(self):
        self.write()
        had = self.sentences()
        text = 'def prepare(row):\n    return None if row["answer"] == "15 minutes" else {**row, "fact": row["fact"].replace("Next.js", "Next.js itself")}\n'
        self.behind(text)
        self.write()
        changed = self.sentences()
        for state, do in (("in", "pin"), ("refused", "take")):
            f = self.know.facts(self.ident, state, 0)["facts"][0]
            self.know.fact(self.ident, {"sha": f["sha"], "ident": f["ident"], "do": do})
        self.assertEqual(self.write()[0]["facts"], 2)
        for f in self.know.facts(self.ident, "in", 0)["facts"]:
            self.know.fact(self.ident, {"sha": f["sha"], "ident": f["ident"], "do": "unpin"})
        self.write()
        self.assertEqual(self.sentences(), changed)
        self.know.edit(self.ident, {"fact_script": None})
        self.write()
        self.assertEqual(self.sentences(), had)

    def test_a_fact_without_questions_is_listed(self):
        self.write()
        doc = self.know.store.get(self.ident)
        for page in {f["sha"] for f in self.know.facts(self.ident, "in", 0)["facts"]}:
            kept = self.know.store.facts(self.ident, page)
            for f in kept["facts"]:
                f["forms"] = dict.fromkeys(doc["learn"]["languages"])                  # as after wordings none of which could be used
            self.know.store.put_facts(self.ident, page, kept)
        got = self.know.facts(self.ident, "look", 0)
        self.assertEqual((got["counts"]["in"], got["counts"]["look"], len(got["facts"])), (0, 2, 2))
        self.assertIn("no questions could be written", got["facts"][0]["why"])

    def test_a_pack_names_the_blocks_behind_its_facts(self):
        self.write()
        self.assertIsNone(self.know.writer.pack_rows(self.ident)["fact_script"])
        text = "def prepare(row):\n    return row\n"
        self.behind(text)
        self.assertIsNone(self.know.writer.pack_rows(self.ident)["fact_script"])          # not written with them yet
        self.write()
        self.assertEqual(self.know.writer.pack_rows(self.ident)["fact_script"], {"blocks": [{"name": "", "text": text}], "sha": prepare.checksum(text), "by": []})
        self.know.edit(self.ident, {"fact_script": None})
        self.assertEqual(self.know.writer.pack_rows(self.ident)["fact_script"]["sha"], prepare.checksum(text))         # the text is still the one they made
        self.write()
        self.assertIsNone(self.know.writer.pack_rows(self.ident)["fact_script"])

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

    def test_blocks_of_a_source_and_one_run_again(self):
        place = {"for": "pack", "repo": "o/small", "config": "default", "split": "train"}
        some = [{"name": "Upper", "text": 'def prepare(row):\n    return {**row, "a": row["a"].title()}\n'}, {"name": "Facts", "text": FACTS}]
        self.assertEqual(self.request("POST", "/v1/scripts", {**place, "blocks": some, "version": 0})[1]["text"], None)
        last = self.request("POST", "/v1/scripts/try", place)[1]["last"]
        self.assertEqual((last["error"], [b["out"] for b in last["blocks"]], last["blocks"][1]["rows"][0]["before"]["a"], last["rows"][0]["after"][0]["answer"]), (None, [6, 6], "Mira Holt 0", "Mira Holt 0"))
        ident = self.know.create({"link": "https://huggingface.co/datasets/o/small", "dataset": {"config": "default", "split": "train"}, "script": {"blocks": some}})["id"]
        self.know.refresh(ident)
        mine = {"for": "pack", "source": ident}
        run = self.center.scripts.read(mine)["run"]
        self.assertEqual((run["over"], run["error"], [(b["id"], b["in"], b["reused"]) for b in run["blocks"]]), (True, None, [("b1", 6, 0), ("b2", 6, 0)]))
        self.assertEqual(self.request("POST", "/v1/scripts/again", {**mine, "block": "b9"})[0], 400)
        self.assertEqual(self.request("POST", "/v1/scripts/again", {**mine, "block": "b2"})[0], 200)
        self.assertEqual(self.know._due(), ident)
        self.know.refresh(ident)
        self.assertEqual(([b["reused"] for b in self.center.scripts.read(mine)["run"]["blocks"]], self.know.store.get(ident)["version"]), ([6, 0], 1))
        self.assertEqual(self.request("POST", "/v1/scripts", {**mine, "text": "x", "version": 1})[0], 400)      # which of the two?

    def test_a_draft_from_before_there_were_blocks(self):
        place, scripts = {"for": "pack", "repo": "o/small", "config": "default", "split": "train"}, self.center.scripts
        key = prepare.hub_key("pack", "o/small", "default", "train")
        scripts._keep({"key": key, "version": 4, "text": "new", "by": "agent", "at": 1.0, "last": {"sha": prepare.checksum("new"), "error": None, "rows": []}, "before": "old"})
        got = scripts.read(place)
        self.assertEqual((got["text"], got["sha"] == got["last"]["sha"], got["before"]["blocks"][0]["text"]), ("new", True, "old"))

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
        self.assertEqual([write(text, v)[1]["before"]["blocks"][0]["text"] for text, v in (("b", 1), ("c", 2))], ["a", "a"])         # what the owner had, not the agent's own step
        status, got = write("d", 2)
        self.assertEqual((status, got["draft"]["text"], got["draft"]["version"]), (409, "c", 3))
        self.assertEqual([get()[1][k] for k in ("text", "by")], ["c", "agent"])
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

    def test_blocks_of_a_job_and_one_run_again(self):
        ident = self.center.create({"name": "Viet", "about": "x", "data": {"source": "hf", "repo": "o/People", "config": "default", "split": "train"}})["id"]
        place, some = {"for": "lora", "job": ident}, [{"name": "Three", "text": "def prepare_rows(rows):\n    return rows[:9]\n"}, {"text": CHATS}]
        self.center.scripts.write({**place, "blocks": some, "version": 0})
        self.center.scripts.attempt(place)
        self.center.prepare(ident, {"script": {"blocks": some}, "eval_share": 0.25})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((data["prepared"]["in"], data["prepared"]["out"]), (14, data["train"] + data["eval"]))
        self.center.scripts.forget({**place, "block": "b2"})
        self.wait_state(ident, "ready")
        run = self.center.scripts.read(place)["run"]
        self.assertEqual([(b["in"], b["reused"]) for b in run["blocks"]], [(14, 14), (9, 0)])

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

    def test_blocks_over_a_whole_set(self):
        spec = {"name": "Mixed", "about": "x", "sources": [{"repo": "o/People", "mapping": {"user": "question", "assistant": "answer"}}, {"repo": "o/Gpt"}], "eval_share": 0.25}
        ident = self.center.make_set(spec)["id"]
        before = self.wait_state(ident, "ready")["data"]
        sizes = [s["train"] + s["eval"] for s in before["sources"]]
        fetched = sum(s["kept"] for s in before["sources"])                   # the blocks get them before our checks, which found a double
        self.assertEqual((fetched, [i["count"] for i in before["issues"]]), (sum(sizes) + 1, [1]))
        few = "def prepare_rows(rows):\n    had = {}\n    for row in rows:\n        had.setdefault(row['source'], []).append(row)\n    return [r for some in had.values() for r in some[:2]]\n"
        lost = self.tried("def prepare(row):\n    return {'messages': row['messages']}\n", job=ident)
        self.assertEqual((lost["check"]["kept"], "keep the column source" in next(iter(lost["check"]["dropped"]))), (0, True))
        self.assertEqual({r["before"]["source"] for r in self.tried(few, job=ident)["rows"] if r["before"]}, {"o/People", "o/Gpt"})
        self.center.prepare(ident, {"script": {"text": few}, "eval_share": 0.25})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual(([s["train"] + s["eval"] for s in data["sources"]], data["prepared"]["in"], data["prepared"]["out"]), ([min(2, n) for n in sizes], fetched, data["rows"]))
        self.assertEqual({r["set_script"] for r in __import__("serve.train.sources", fromlist=["x"]).provenance(data)}, {prepare.checked({"text": few})["sha"]})
        self.center.make_set({**spec, "job": ident, "sources": spec["sources"][:1]})                       # another set in the same job: its blocks stay
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((data["rows"], data["script"]["sha"], len(data["sources"])), (min(2, sizes[0]), prepare.checked({"text": few})["sha"], 1))
        self.center.prepare(ident, {"eval_share": 0.25})
        data = self.wait_state(ident, "ready")["data"]
        self.assertEqual((data["rows"], "script" in data, "prepared" in data), (sizes[0], False, False))

    def test_blocks_that_leave_nothing_of_a_set_can_be_changed(self):
        ident = self.center.make_set({"name": "Mixed", "about": "x", "sources": [{"repo": "o/People", "mapping": {"user": "question", "assistant": "answer"}}, {"repo": "o/Gpt"}], "eval_share": 0.25})["id"]
        rows = self.wait_state(ident, "ready")["data"]["rows"]
        none = "def prepare(row):\n    return None\n"
        self.tried(none, job=ident)
        self.center.prepare(ident, {"script": {"text": none}, "eval_share": 0.25})
        job = self.wait_state(ident, "draft")
        self.assertEqual((job["why"], job["data"]["rows"], job["data"]["script"]["sha"]), ("the blocks over all rows left none that can be used", 0, prepare.checksum(none)))
        self.assertTrue(self.tried("def prepare(row):\n    return row\n", job=ident)["check"]["kept"])           # its rows are there to try others on
        self.center.prepare(ident, {"eval_share": 0.25})
        self.assertEqual(self.wait_state(ident, "ready")["data"]["rows"], rows)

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
            return _by_row(run), run.told()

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

    def test_who_answered_stays_with_the_row_through_later_blocks(self):
        self.say = lambda n, text: "said " + text
        some = [{"text": 'def prepare(row):\n    return {**row, "x": ask(str(row["n"]))} if row["n"] % 2 else row\n'}, {"text": "def prepare(row): return row"}, {"text": "def prepare_rows(rows):\n    return rows[::-1] + [{'n': -1}]\n"}]
        with tempfile.TemporaryDirectory() as tmp:
            for again in (False, True):
                with closing(self.scripts.run(blocks.checked({"blocks": some}), [{"n": n} for n in range(6)], folder=tmp)) as run:
                    got = list(run)
                    told = run.told()
                self.assertEqual([(r["n"], (r.get("by") or {}).get("model")) for r in got], [(n, self.svc.model if n % 2 else None) for n in range(5, -1, -1)] + [(-1, self.svc.model)])      # a row made of several says so when one of them does
                self.assertEqual((len(self.seen), told["asked"]["calls"], told["asked"]["kept"], told["asked"]["by"][0]["answers"]), (3, 0 if again else 3, 3 if again else 0, 3))
        run = self.scripts.run(blocks.checked({"blocks": [{**some[0], "workers": 1}, some[1]]}), ({"n": n} for n in range(1, 999, 2)))
        with closing(run):
            next(iter(run))
        self.assertLess(len(self.seen), 12)             # no more is asked than what is wanted soon

    def test_a_batch_may_ask_for_each_of_its_rows(self):
        self.say = lambda n, text: "ok"
        text = "def prepare_rows(rows):\n    for n in range(9): ask(f'q {n}')\n    return rows\n"
        got = []
        for size in (3, 2):
            with closing(self.scripts.run(blocks.checked({"text": text, "asks": {"row": 3}}), [{"n": n} for n in range(size)])) as run:
                run.strict = False
                got.append(len(list(run)))
            self.scripts.asker.kept = lambda sha: None
        self.assertEqual(got, [3, 0])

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

    def test_a_set_says_for_each_dataset_what_the_model_had_a_part_in(self):
        ident = self.center.make_set({"name": "Mixed", "about": "x", "sources": [{"repo": "o/People", "mapping": {"user": "question", "assistant": "answer"}}, {"repo": "o/Gpt"}], "eval_share": 0.25})["id"]
        before = [s["origin"] for s in self.wait_state(ident, "ready")["data"]["sources"]]
        place, self.say = {"for": "lora", "job": ident}, lambda n, text: "said " + text
        part = lambda which: f'def prepare(row):\n    if {which}:\n        row["messages"][-1]["content"] = ask("Shorter: " + row["messages"][-1]["content"])\n    return row\n'
        def use(text):
            self.scripts.write({**place, "text": text, "version": self.scripts.read(place)["version"]})
            self.assertIsNone(self.scripts.attempt(place)["last"]["error"])
            self.center.prepare(ident, {"script": {"text": text}, "eval_share": 0.25})
            data = self.wait_state(ident, "ready")["data"]
            self.assertNotIn("of", data["prepared"])
            return [s["origin"] for s in data["sources"]]
        people, gpt = use(part('row["source"] == "o/People"'))
        self.assertEqual((people["kind"], people["script"], people["card"], gpt), ("model", [self.svc.model], "human", before[1]))      # all of one, none of the other
        people, gpt = use(part('row["source"] == "o/People" and len(row["messages"][0]["content"]) % 2'))
        self.assertEqual((people["kind"], people["script"], gpt), ("mixed", [self.svc.model], before[1]))
        self.center.prepare(ident, {"eval_share": 0.25})
        self.assertEqual([s["origin"] for s in self.wait_state(ident, "ready")["data"]["sources"]], before)

    def test_a_job_says_what_the_model_had_a_part_in(self):
        ident = self.center.create({"name": "Viet", "about": "x", "data": {"source": "hf", "repo": "o/People", "config": "default", "split": "train"}})["id"]
        place = {"for": "lora", "job": ident}
        self.scripts.write({**place, "text": ASKS, "version": 0})
        last = self.scripts.attempt(place)["last"]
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
