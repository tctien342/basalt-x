"""Every ready-made block (serve/ready.py) in the real sandbox: what it does to rows that show it. Needs what test_sandbox.py needs; the model is a stand-in."""
import re
import shutil
import tempfile
import unittest
from contextlib import closing

from serve import blocks, prepare, ready
from serve.tests.test_prepare import JAIL
from serve.tests.test_sandbox import need
from serve.train import data

LONG = "The harbour master of Selm keeps the ledger in the north tower and opens it every Monday at nine"
VI = "Trong thành phố này có một người giữ cuốn sách và không cho ai xem được"


class Model:
    """Asker and Asking in one: answers by the question."""
    why, calls = "", 1
    def begin(self, limits): return self
    def end(self, run): pass
    def mark(self): return "m"
    def idle_s(self): return 0.0
    def told(self): return {"calls": 0, "kept": 0, "tokens": [0, 0], "seconds": 0.0, "side": 1, "by": []}
    def __call__(self, spec, row):
        self.last = spec
        text = spec["prompt"]
        if spec["schema"] is None:
            return {"answer": "[" + text.rsplit("\n\n", 1)[1] + "]"}
        want = spec["schema"]["properties"]
        return {"answer": {"why": "w", "yes": "good" in text} if "yes" in want else {"question": "Who is Selm?", "answer": "a town"}}


@need
class Ready(unittest.TestCase):
    done: set = set()

    def go(self, ident, rows, **settings):
        """The block with some of its settings changed, as the page changes them: the value in its line."""
        Ready.done.add(ident)
        block = next(b for b in ready.READY if b["id"] == ident)
        text = block["text"]
        for name, value in settings.items():
            text, n = re.subn(rf"(?m)^{name} = .*?(?=  #|$)", lambda _: f"{name} = {value!r}", text)
            self.assertEqual(n, 1, name)
        with tempfile.TemporaryDirectory() as tmp:
            scripts = prepare.Scripts(tmp, JAIL)
            scripts.asker = Model()
            with closing(scripts.run(blocks.checked({"text": text, "workers": 1}), rows)) as run:
                got = list(run.items())
                self.assertEqual(run.told()["failed"], 0, run.told()["errors"])
        return [x for *_, x in got]

    def test_shapes(self):
        book = {"title": "Selm", "author": "Mira Holt", "text": "x", "year": 1931}
        self.assertEqual(self.go("facts", [book, {"title": "No author"}]), [{"subject": "Selm", "question": "Who wrote Selm?", "answer": "Mira Holt"}])
        self.assertEqual(self.go("texts", [{"text": "long"}]), [{"title": "", "text": "long"}])
        chat = self.go("chats", [{"question": "q", "answer": 5, "sys": "s"}], SYSTEM="sys")[0]
        self.assertEqual([m["role"] for m in data.made_messages(chat)], ["system", "user", "assistant"])
        self.assertEqual(self.go("rename", [book], NAMES="author: who, year: when"), [{"title": "Selm", "text": "x", "who": "Mira Holt", "when": 1931}])
        self.assertEqual(self.go("rename", [book], NAMES="author: who", KEEP_OTHERS=False), [{"who": "Mira Holt"}])
        self.assertEqual(self.go("clean", [{"text": "<p>One &amp;  two</p>\n\n\n\nsee https://a.b/c now", "n": 1}]), [{"text": "One & two\n\nsee now", "n": 1}])
        text = "\n\n".join(f"{n} " + "word " * 30 for n in range(5)) + "\n\n" + "x" * 950
        parts = self.go("cut", [{"text": text, "n": 1}, {"text": ""}], MOST=400)
        self.assertTrue(all(0 < len(p["text"]) <= 400 and p["n"] == 1 for p in parts))
        self.assertEqual("".join("".join(p["text"] for p in parts).split()), "".join(text.split()))
        self.assertEqual(self.go("join", [{"id": 1, "a": "x"}, {"id": 2, "a": "z"}, {"id": 1, "a": "y", "b": 3}]), [{"id": 1, "a": "x\ny", "b": 3}, {"id": 2, "a": "z"}])

    def test_choices(self):
        texts = lambda rows: [r["text"][:9] for r in rows]
        self.assertEqual(texts(self.go("length", [{"text": "short"}, {"text": LONG}, {"text": "y" * 9000}, {}])), [LONG[:9]])
        rows = [{"text": "As an AI language model I cannot"}, {"text": "fine"}]
        self.assertEqual((texts(self.go("pattern", rows)), texts(self.go("pattern", rows, KEEP=True))), (["fine"], ["As an AI "]))
        self.assertEqual(texts(self.go("language", [{"text": VI}, {"text": LONG}, {"text": "42"}, {"text": "\u6e2f\u6e7e\u662f\u4e00\u5ea7\u57ce\u5e02"}])), [LONG[:9]])
        self.assertEqual(texts(self.go("language", [{"text": VI}, {"text": LONG}], LANGUAGE="vi")), [VI[:9]])
        self.assertEqual(self.go("doubles", [{"text": "A  b", "n": 1}, {"text": "a B", "n": 2}, {"text": "c", "n": 3}]), [{"text": "A  b", "n": 1}, {"text": "c", "n": 3}])
        self.assertEqual(len(self.go("doubles", [{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1}], COLUMN="")), 2)
        self.assertEqual([r["n"] for r in self.go("near", [{"text": LONG, "n": 1}, {"text": LONG + " sharp", "n": 2}, {"text": VI, "n": 3}, {"text": "ab", "n": 4}, {"text": "ab", "n": 5}])], [1, 3, 4])
        many = [{"n": n, "category": "a" if n % 10 else "b"} for n in range(200)]
        some = self.go("sample", many, ROWS=30)
        self.assertEqual((len(some), some, sorted(r["n"] for r in some)), (30, self.go("sample", many, ROWS=30), [r["n"] for r in some]))
        self.assertEqual(len(self.go("sample", many[:5])), 5)
        even = self.go("balance", many)
        self.assertEqual([sum(r["category"] == k for r in even) for k in "ab"], [20, 20])
        self.assertEqual(len(self.go("balance", many, MOST=50)), 70)

    def test_held_rows(self):
        rows = [{"n": n, "who": n // 10} for n in range(100)]
        self.assertEqual(sum(r["held_out"] for r in self.go("held", rows)), 10)
        got = self.go("held", rows, PERCENT=20, BY="who")
        self.assertEqual((sum(r["held_out"] for r in got), len({r["who"] for r in got if r["held_out"]})), (20, 2))
        turns = lambda n: [{"role": "user", "content": f"q{n}"}, {"role": "assistant", "content": "a"}]
        with tempfile.TemporaryDirectory() as tmp:
            told = data.prepare(tmp, [data.made_row({"messages": turns(r["n"]), "held_out": r["held_out"]}) for r in got], {"messages": "messages"}, limit=999, eval_share=0.5, max_len=99, seed=1, count_tokens=len, made=True)
            self.assertEqual((told["train"], told["eval"]), (80, 20))

    def test_asking(self):
        self.assertEqual(self.go("translate", [{"text": "one", "n": 1}, {"text": " "}]), [{"text": "[one]", "n": 1}])
        self.assertEqual(self.go("rewrite", [{"text": "one"}]), [{"text": "[one]"}])
        self.assertEqual(self.go("judge", [{"text": "good one"}, {"text": "other"}]), [{"text": "good one"}])
        self.assertEqual(self.go("ask-facts", [{"text": LONG, "title": "Selm"}]), [{"subject": "Selm", "question": "Who is Selm?", "answer": "a town"}])
        self.assertEqual(data.made_messages(self.go("ask-chats", [{"text": LONG}])[0])[1]["content"], "a town")

    def test_the_empty_ones(self):
        self.assertEqual((self.go("own", [{"n": 1}]), self.go("own-rows", [{"n": 1}])), ([{"n": 1}], [{"n": 1}]))

    @classmethod
    def tearDownClass(cls):
        assert not (left := {b["id"] for b in ready.READY} - cls.done), f"no test: {left}"


class Lists(unittest.TestCase):
    def test_what_each_kind_gets(self):
        ids = lambda kind: {b["id"] for b in ready.of(kind)}
        self.assertEqual((ids("pack") - ids("lora"), ids("lora") - ids("pack")), ({"facts", "texts", "ask-facts"}, {"chats", "ask-chats", "held"}))
        for b in ready.READY:
            got = blocks.checked({"blocks": [{"id": "x", "name": b["name"], "text": b["text"]}]})["blocks"][0]
            self.assertEqual(("batch" in got, "asks" in got), ("batch" in b, b["group"] == "Ask a model"), b["id"])

    def test_flows_under_a_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = prepare.Scripts(tmp)
            scripts.takers = {"pack": None, "lora": None}
            one = [{"name": "x", "text": "def prepare(row): return row"}]
            scripts.save_flow({"for": "pack", "name": "Books", "blocks": one})
            got = scripts.save_flow({"for": "pack", "name": "books ", "blocks": [*one, {"text": "y"}]})["flows"]
            self.assertEqual(([(f["name"], len(f["blocks"])) for f in got], scripts.ready({"for": "lora"})["flows"]), ([("books", 2)], []))
            self.assertEqual(scripts.drop_flow({"for": "pack", "id": got[0]["id"]})["flows"], [])
            for bad in ({"for": "pack", "name": "", "blocks": one}, {"for": "pack", "name": "x", "blocks": []}, {"for": "x", "name": "x", "blocks": one}):
                with self.assertRaises(ValueError):
                    scripts.save_flow(bad)
            with self.assertRaises(ValueError):
                scripts.drop_flow({"for": "pack", "id": "../x"})


if __name__ == "__main__":
    unittest.main()
