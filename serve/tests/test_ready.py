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
        if "label" in want:
            return {"answer": {"label": want["label"]["enum"][0]}}
        if "questions" in want:
            return {"answer": {"questions": ["1", "2", "3"]}}
        if "points" in want:
            return {"answer": {"why": "w", "points": 5 if "good" in text else 2}}
        return {"answer": {"why": "w", "yes": "good" in text} if "yes" in want else {"question": "Who is Selm?", "answer": "a town"}}


@need
class Ready(unittest.TestCase):
    done: set = set()

    def fails(self, ident, rows, **settings):
        with self.assertRaises((AssertionError, prepare.ScriptError)) as said:
            self.go(ident, rows, **settings)
        return str(said.exception)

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

    def test_more_shapes(self):
        self.assertEqual(self.go("template", [{"title": "Selm", "text": None}, {"title": "b", "text": "c"}]), [{"title": "Selm", "text": "Selm\n\n"}, {"title": "b", "text": "b\n\nc"}])
        rows = [{"text": "so 6 * 7\n#### 42 "}, {"text": "none"}]
        self.assertEqual(self.go("part", rows), [{**rows[0], "answer": "42"}])
        self.assertEqual(self.go("part", rows, NEEDED=False)[1], rows[1])
        self.assertEqual(self.go("unpack", [{"n": 1, "text": [{"q": "a"}, "b"]}, {"n": 2, "text": '["c"]'}, {"n": 3, "text": "d\n\ne"}]),
                         [{"n": 1, "q": "a"}, {"n": 1, "text": "b"}, {"n": 2, "text": "c"}, {"n": 3, "text": "d"}, {"n": 3, "text": "e"}])
        said = self.go("private", [{"text": "Write to ann.b@mail.example.org or +84 912 345 678, host 10.0.0.12, key hf_abcdefghijklmnopqrst, on 2026-12-23 at 1855 - 1926, v1.2.3"}])[0]["text"]
        self.assertEqual(said, "Write to [email] or [phone], host [address], key [key], on 2026-12-23 at 1855 - 1926, v1.2.3")
        turn = lambda role, text: {"role": role, "content": text}
        chat = [turn("system", "old"), turn("user", "q1"), turn("assistant", "a1"), turn("user", "q2"), turn("assistant", "a2"), turn("user", "q3")]
        self.assertEqual(self.go("system", [{"messages": chat}], TEXT="new")[0]["messages"][:2], [turn("system", "new"), chat[1]])
        self.assertEqual([len(self.go("system", [{"messages": chat}], TEXT="")[0]["messages"]), self.go("system", [{"messages": chat}], ONLY_MISSING=True)[0]["messages"][0]["content"]], [5, "old"])
        self.assertEqual([len(self.go("turns", [{"messages": chat}], MOST=n)[0]["messages"]) for n in (1, 2, 3)], [3, 5, 5])
        self.assertEqual(self.go("turns", [{"messages": chat[:2]}]), [])

    def test_a_column_of_chat_turns(self):
        chat = lambda *texts: {"messages": [{"role": "user" if n % 2 == 0 else "assistant", "content": t} for n, t in enumerate(texts)]}
        said = lambda rows: [[m["content"] for m in r["messages"]] for r in rows]
        self.assertEqual(said(self.go("clean", [chat("<b>one</b>", "two  three")], COLUMN="messages")), [["one", "two three"]])
        self.assertEqual(self.go("clean", [{"c": [{"from": "human", "value": "<i>x</i>"}]}], COLUMN="c"), [{"c": [{"from": "human", "value": "x"}]}])
        self.assertEqual(len(self.go("length", [chat("a", "b"), chat(LONG, LONG)], COLUMN="messages")), 1)
        self.assertEqual(said(self.go("pattern", [chat("q", "As an AI language model"), chat("q", "fine")], COLUMN="messages")), [["q", "fine"]])
        self.assertEqual(said(self.go("language", [chat(VI, VI), chat(LONG, LONG)], COLUMN="messages")), [[LONG, LONG]])
        self.assertEqual(len(self.go("doubles", [chat("a", "b"), chat("A", "b "), chat("a", "c")], COLUMN="messages")), 2)
        self.assertEqual(len(self.go("near", [chat(LONG, "yes"), chat(LONG, "yes yes")], COLUMN="messages")), 1)
        self.assertEqual(said(self.go("translate", [chat("one", "two")], COLUMN="messages")), [["[one]", "[two]"]])
        self.assertEqual(said(self.go("rewrite", [chat("one", "two")], COLUMN="messages")), [["one", "[two]"]])
        self.assertEqual(len(self.go("judge", [chat("one", "good"), chat("one", "bad")], COLUMN="messages")), 1)
        self.assertEqual(said(self.go("other-ways", [chat("one", "two")], COLUMN="messages", WAYS=2)), [["one", "two"], ["1", "two"], ["2", "two"]])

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
        rows = [{"category": "a", "n": 1}, {"category": "B ", "n": 5}, {"category": "c", "n": "x"}]
        self.assertEqual(self.go("value", rows, IS="a, b"), rows[:2])
        self.assertEqual((self.go("value", rows, COLUMN="n", LEAST="2"), self.go("value", rows, COLUMN="n", MOST="4")), (rows[1:2], rows[:1]))
        many = [{"n": n, "category": "a" if n % 10 else "b"} for n in range(200)]
        some = self.go("sample", many, ROWS=30)
        self.assertEqual((len(some), some, sorted(r["n"] for r in some)), (30, self.go("sample", many, ROWS=30), [r["n"] for r in some]))
        self.assertEqual(len(self.go("sample", many[:5])), 5)
        other = self.go("shuffle", many)
        self.assertEqual((sorted(r["n"] for r in other), other == many, other), (list(range(200)), False, self.go("shuffle", many)))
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
        self.assertEqual(self.go("label", [{"text": "x"}]), [{"text": "x", "category": "easy"}])
        self.assertEqual(self.go("score", [{"text": "good"}, {"text": "poor"}]), [{"text": "good", "points": 5}])
        self.assertEqual([r["question"] for r in self.go("other-ways", [{"question": "one", "answer": "a"}], WAYS=2)], ["one", "1", "2"])
        self.assertEqual(data.made_messages(self.go("ask-chats", [{"text": LONG}])[0])[1]["content"], "a town")

    # -- rows as they really come: empty, missing and odd values, code, ShareGPT, Vietnamese --
    CODE = "def f(x):\n    if x < 3 and y > 2:\n        return vector<int>(x)  # xong"
    NAN = float("nan")

    def share(self, *texts, system=None):
        return ([{"from": "system", "value": system}] if system else []) + [{"from": "gpt" if n % 2 else "human", "value": t} for n, t in enumerate(texts)]

    def test_clean_leaves_code_alone(self):
        for text in (self.CODE, f"Chạy thử:\n```python\n{self.CODE}\n\n\n\nx  =  1\n```\nxong", "`a  <b>  c` và <think>nghĩ</think> xong", "    indented\n  less\nnone", "if a < b and c > d: Map<String, List<T>>"):
            self.assertEqual(self.go("clean", [{"text": text}])[0]["text"], text)
        for text in ("a<b and c>d", "nếu a<b và c>d thì", "List<Button> và Promise<Table>", "x<i>y, Array<a>", "Thẻ <title> và <input> nằm trong <head>.", "if (i<p && q>r)", "<Button onClick={go}>Lưu</Button>", "1 <2> 3, <https://a>", "for i<s or t>u"):
            self.assertEqual(self.go("clean", [{"text": text}], LINKS=False)[0]["text"], text)
        got = self.go("clean", [{"text": t} for t in ('<a href="x" target=_blank>Xem</a> <img src=a.png alt="a > b"/><input disabled>đây', "<P>Một\n<P>Hai<BR>Ba", "<p>Một\n<li>hai", "<details open><summary>Tên</summary>x</details>")], LINKS=False)
        self.assertEqual([r["text"] for r in got], ["Xem đây", "Một\n\nHai\nBa", "Một\nhai", "Tênx"])
        got = self.go("clean", [{"text": t} for t in ("<ul><li>Hà Nội</li><li>Huế &lt;3</li></ul>", "<b>Đậm</b>đặc <!-- ẩn --><script>x()</script>", "[Trang](https://a.vn/b) và ![h](h.png) https://a.vn/c, xong", "<td>a</td><td>b</td>")])
        self.assertEqual([r["text"] for r in got], ["Hà Nội\nHuế <3", "Đậmđặc", "Trang và , xong", "a b"])
        self.assertEqual(self.go("clean", [{"text": "a https://b.c"}], LINKS=False)[0]["text"], "a https://b.c")
        odd = [{"text": None}, {"text": 5}, {"n": 1}, {"text": ""}]
        self.assertEqual(self.go("clean", odd), odd)
        tool = [{"role": "assistant", "content": None, "tool_calls": [1]}, {"role": "tool", "content": "<b>x</b>"}]
        self.assertEqual(self.go("clean", [{"messages": tool}], COLUMN="messages")[0]["messages"], [tool[0], {"role": "tool", "content": "x"}])

    def test_sharegpt_chats(self):
        chat, roles = {"messages": self.share("Câu hỏi", "Trả lời", "Nữa", "Đây", system="Cũ")}, lambda rows: [[m.get("role") for m in r["messages"]] for r in rows]
        got = self.go("system", [chat], TEXT="Mới")
        self.assertEqual((roles(got), got[0]["messages"][0]["content"], len(data.made_messages(got[0]))), ([["system", "user", "assistant", "user", "assistant"]], "Mới", 5))
        self.assertEqual(self.go("system", [chat], ONLY_MISSING=True)[0]["messages"][0], {"role": "system", "content": "Cũ"})
        got = self.go("turns", [chat], MOST=1)
        self.assertEqual((roles(got), got[0]["messages"][-1]["content"]), ([["system", "user", "assistant"]], "Trả lời"))
        self.assertEqual([m["content"] for m in self.go("rewrite", [chat], COLUMN="messages")[0]["messages"]], ["Cũ", "Câu hỏi", "[Trả lời]", "Nữa", "[Đây]"])
        got = self.go("other-ways", [chat], COLUMN="messages", WAYS=1)
        self.assertEqual([[m["content"] for m in data.made_messages(r)] for r in got], [["Cũ", "Câu hỏi", "Trả lời", "Nữa", "Đây"], ["Cũ", "1", "Trả lời", "Nữa", "Đây"]])
        self.assertEqual([m["value"] for m in self.go("translate", [chat], COLUMN="messages")[0]["messages"]][:2], ["[Cũ]", "[Câu hỏi]"])
        for ident in ("clean", "private", "length", "pattern", "judge", "score", "label", "doubles", "near"):
            some = {} if ident in ("clean", "private") else {"judge": {}, "score": {}, "label": {}}.get(ident, {})
            rows = [{"messages": self.share("Câu hỏi good", "Trả lời " + VI)}]
            got = self.go(ident, rows, COLUMN="messages", **some)
            self.assertEqual([r["messages"] for r in got], [rows[0]["messages"]], ident)
        self.assertEqual(self.go("system", [{"messages": None}]) + self.go("turns", [{"messages": None}]), [])

    def test_an_empty_cell_is_no_text(self):
        for bad in (None, "", " \n", self.NAN):
            self.assertEqual(self.go("chats", [{"question": "Hỏi", "answer": bad}, {"question": bad, "answer": "Đáp"}]), [], bad)
            self.assertEqual(self.go("texts", [{"text": bad}, {}]) + self.go("ask-facts", [{"title": bad, "text": "x"}, {"title": "x", "text": bad}]) + self.go("ask-chats", [{"text": bad}]), [], bad)
            self.assertEqual(self.go("facts", [{"title": "Selm", "author": bad}, {"title": bad, "author": "x"}]), [], bad)
            self.assertEqual([self.go(i, [{"text": bad}, {}]) for i in ("judge", "label", "score")], [[], [], []], bad)
        self.assertEqual(self.go("facts", [{"title": "Sao Kim", "author": 0, "kind": None}], QUESTION="{title} có mấy mặt trăng?"), [{"subject": "Sao Kim", "question": "Sao Kim có mấy mặt trăng?", "answer": "0"}])
        self.assertEqual(self.go("facts", [{"title": "Sao Kim", "author": "x", "kind": None}], QUESTION="{title} {kind}?"), [])
        self.assertEqual(self.go("chats", [{"question": "q", "answer": "a", "s": None}], SYSTEM="s")[0]["messages"][0]["role"], "user")
        self.assertEqual(self.go("texts", [{"text": "x", "title": self.NAN}]), [{"title": "", "text": "x"}])
        self.assertEqual(self.go("other-ways", [{"question": None}, {"question": "x" * 9000}, {}]), [{"question": None}, {"question": "x" * 9000}, {}])
        self.assertEqual(self.go("value", [{"category": self.NAN}, {"category": 3}, {}], LEAST="2"), [{"category": 3}])

    def test_doubles_by_what_is_said(self):
        rule = " ".join(f"luật{n}" for n in range(200))
        chats = [{"messages": self.share(q, a, system=rule)} for q, a in (("Thủ đô của Pháp là gì", "Là Paris"), ("Hai cộng hai bằng mấy", "Bằng bốn"), ("Viết một bài thơ", "Mưa rơi trên phố cũ"))]
        self.assertEqual(len(self.go("near", chats, COLUMN="messages")), 3)
        self.assertEqual(len(self.go("near", chats + chats[:1], COLUMN="messages")), 3)
        bare = [{"title": "a"}, {"title": "b"}, {"text": None}, {"text": " "}]
        self.assertEqual((self.go("near", bare), self.go("doubles", bare)), (bare, bare))
        self.assertEqual(len(self.go("near", [{"text": self.CODE}, {"text": self.CODE + "\n"}, {"text": VI}])), 2)

    def test_personal_data(self):
        hide = lambda *texts: [r["text"] for r in self.go("private", [{"text": t} for t in texts])]
        self.assertEqual(hide("Gọi 0912345678 hoặc +84912345678, 0912.345.678, 0912 345 678, (028) 3823 4567 hay +1-202-555-0123 nhé.", "Năm 2021. 0912345678 là số mới; 415-555-2671", "0084 912 345 678 0912345679"),
                         ["Gọi [phone] hoặc [phone], [phone], [phone], [phone] hay [phone] nhé.", "Năm 2021. [phone] là số mới; [phone]", "[phone] [phone]"])
        self.assertEqual(hide("IP 2001:db8::8a2e:370:7334 và fe80::1ff:fe23:4567:890a, 10.0.0.1:80. AKIAIOSFODNN7EXAMPLE, ghp_abcdefghijklmnop1234, thẻ 4111 1111 1111 1111, thư hà.anh@ví-dụ.vn"),
                         ["IP [address] và [address], [address]:80. [key], [key], thẻ [card], thư [email]"])
        fine = ("Trong 2021 2022 2023 2024 bán 1 234 567 890 cái", "lúc 12:30:45 ngày 23.12.2026 18.30 hoặc 2026-12-23 18", "x[::2], a::b, std::vector, 3.14159265358979 và 0.0912345678", "bits 0010110011010, id 1234567890, v1.2.3, 5 10 15 20 25 30 35", self.CODE, "12 34 56 78 90 11 22")
        self.assertEqual(hide(*fine), list(fine))
        chat = [{"role": "user", "content": "số 0912345678"}, {"role": "assistant", "content": None, "tool_calls": [1]}, {"role": "user", "content": [{"type": "text"}]}]
        self.assertEqual(self.go("private", [{"messages": chat}], COLUMN="messages")[0]["messages"], [{"role": "user", "content": "số [phone]"}, *chat[1:]])
        odd = [{"text": None}, {"text": 912345678}, {"n": 1}]
        self.assertEqual(self.go("private", odd), odd)

    def test_join_by_key_alone(self):
        rows = [{"id": 1, "t": "a\nb"}, {"t": "x"}, {"id": 1, "t": "a\nb"}, {"id": None, "t": "y"}, {"id": self.NAN, "t": "z"}, {"id": "1", "t": "b", "u": None}, {"id": 1, "u": "Huế"}]
        got = self.go("join", rows)
        self.assertEqual((got[0], [r["t"] for r in got[1:]]), ({"id": 1, "t": "a\nb\nb", "u": "Huế"}, ["x", "y", "z"]))
        self.assertIsNone(got[3]["id"])                                                           # an empty number in any column stops no row
        self.assertEqual(self.go("join", [{"id": 1, "t": "a"}, {"id": 1, "t": "b"}], BETWEEN=""), [{"id": 1, "t": "ab"}])

    def test_a_long_text_is_asked_in_pieces(self):
        text = "\n".join(f"Đoạn {n}: " + "từ " * 400 for n in range(8)) + "HẾT\n"
        for ident in ("translate", "rewrite"):
            got = self.go(ident, [{"text": text}])[0]["text"]
            self.assertGreater(got.count("["), 1)
            self.assertEqual(got.replace("[", "").replace("]", ""), text)
            self.assertEqual(self.go(ident, [{"text": 5}, {"text": None}, {}]), [{"text": 5}])
        tool = [{"role": "tool", "content": '{"a": 1}'}, {"role": "assistant", "content": None}, {"role": "assistant", "content": "Xong"}]
        self.assertEqual([m["content"] for m in self.go("translate", [{"m": tool}], COLUMN="m")[0]["m"]], ['{"a": 1}', None, "[Xong]"])

    def test_short_texts_have_a_language(self):
        says = {"en": ("How do I sort a list in Python?", "What is the capital of Spain?", "Can you help me with this?"), "es": ("¿Cuál es la capital de España?", "¿Cómo se dice esto en inglés?"), "vi": ("Làm thế nào để sắp xếp danh sách?", "Xin chào, bạn khỏe không?"),
                "fr": ("Quelle est la capitale de la France ?",), "de": ("Wie sortiere ich eine Liste?",), "pt": ("Qual é a capital do Brasil?",), "it": ("Qual è la capitale della Spagna?",), "id": ("Bagaimana cara mengurutkan daftar ini?",), "ja": ("リストを並べ替える方法は？",)}
        rows = [{"text": t} for some in says.values() for t in some]
        for lang, some in says.items():
            self.assertEqual([r["text"] for r in self.go("language", rows, LANGUAGE=lang)], list(some), lang)
        self.assertEqual([len(self.go("language", [{"text": "42"}, {"text": None}, {}, {"text": VI}], UNSURE=on)) for on in (False, True)], [0, 3])
        self.assertEqual(len(self.go("language", [{"messages": self.share(VI, VI, system=LONG)}], COLUMN="messages", LANGUAGE="vi")), 1)

    def test_pieces_entries_and_parts(self):
        code = "\n".join(f"    dòng_{n} = {n}" for n in range(60))
        parts = [p["text"] for p in self.go("cut", [{"text": code}], MOST=200)]
        self.assertEqual("\n".join(parts), code)                                                  # whole lines, with what stands before them
        chat = {"text": self.share("a", "b")}
        self.assertEqual(self.go("cut", [chat, {"text": None}, {}, {"text": ""}, {"text": "a\r\n\r\nb"}]), [chat, {"text": "a\n\nb"}])
        self.assertIn("at least 100", self.fails("cut", [{"text": "abc"}], MOST=0))
        self.assertEqual(len(self.go("unpack", [{"text": list(range(200))}, {"text": None}, {}, {"text": []}])), 200)
        self.assertIn("200", self.fails("unpack", [{"text": list(range(300))}]))
        self.assertEqual(self.go("part", [{"text": "abc"}, {"text": "axbc"}], PATTERN="a(x)?bc"), [{"text": "axbc", "answer": "x"}])
        self.assertEqual(self.go("part", [{"text": None}, {}]), [])
        self.assertEqual(self.go("part", [{"text": ["Tính", "#### 5"]}])[0]["answer"], "5")
        self.assertIn("LABELS", self.fails("label", [{"text": "a"}], LABELS=" , "))

    def test_a_few_rows_are_held_back(self):
        self.assertEqual([sum(r["held_out"] for r in self.go("held", [{"n": n} for n in range(some)])) for some in (0, 1, 2, 4)], [0, 0, 1, 1])
        self.assertEqual(sum(r["held_out"] for r in self.go("held", [{"n": n} for n in range(4)], PERCENT=0)), 0)
        self.assertIn("no row has a column who", self.fails("held", [{"n": 1}, {"n": 2}], BY="who"))

    def test_code_and_vietnamese_go_through_every_block(self):
        """What a block does not mean to change comes out letter for letter."""
        row = {"text": self.CODE + "\n" + VI, "title": "Selm", "id": 1, "category": "khó", "question": "Hỏi?", "answer": "Đáp", "n": None}
        for ident, some in {"rename": {"NAMES": "x: y"}, "template": {"INTO": "neu"}, "part": {"NEEDED": False}, "length": {}, "pattern": {}, "value": {"IS": "khó"}, "language": {"LANGUAGE": "vi"}, "doubles": {}, "near": {}, "sample": {}, "balance": {}, "join": {}, "shuffle": {}, "clean": {}, "private": {},
                            "label": {}, "chats": {}, "held": {}, "own": {}, "own-rows": {}, "cut": {}, "other-ways": {}}.items():
            got = self.go(ident, [row], **some)
            self.assertEqual({k: got[0].get(k) for k in row}, {**row, **({"category": "easy"} if ident == "label" else {})}, ident)

    def test_the_empty_ones(self):
        self.assertEqual((self.go("own", [{"n": 1}]), self.go("own-rows", [{"n": 1}])), ([{"n": 1}], [{"n": 1}]))

    @classmethod
    def tearDownClass(cls):
        assert not (left := {b["id"] for b in ready.READY} - cls.done), f"no test: {left}"


class Lists(unittest.TestCase):
    def test_what_each_kind_gets(self):
        ids = lambda kind: {b["id"] for b in ready.of(kind)}
        self.assertEqual((ids("pack") - ids("lora"), ids("lora") - ids("pack")), ({"facts", "texts", "ask-facts"}, {"chats", "ask-chats", "held", "system", "turns"}))
        for b in ready.READY:
            got = blocks.checked({"blocks": [{"id": "x", "name": b["name"], "text": b["text"]}]})["blocks"][0]
            self.assertEqual(("batch" in got, "asks" in got), ("batch" in b, b["group"] == "Ask a model"), b["id"])

    def test_the_ready_flows(self):
        for kind in ("pack", "lora"):
            of = {b["id"] for b in ready.of(kind)}
            self.assertTrue(all(i in of for f in ready.FLOWS if f["for"] == kind for i, _ in f["blocks"]))
            for f in ready.flows(kind):
                got = blocks.checked({"blocks": [{"id": f"b{n}", **b} for n, b in enumerate(f["blocks"])]})["blocks"]
                self.assertEqual([b["name"] for b in got], [b["name"] for b in f["blocks"]])
        self.assertIn('COLUMN = "messages"', ready.flows("lora")[0]["blocks"][0]["text"])
        with self.assertRaises(ValueError):
            ready.with_settings('A = "x"\n', {"B": 1})

    def test_flows_under_a_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = prepare.Scripts(tmp)
            scripts.takers = {"pack": None, "lora": None}
            one = [{"name": "x", "text": "def prepare(row): return row"}]
            scripts.save_flow({"for": "pack", "name": "Books", "blocks": one})
            mine = lambda got: [f for f in got["flows"] if "id" in f]
            got = mine(scripts.save_flow({"for": "pack", "name": "books ", "blocks": [*one, {"text": "y"}]}))
            self.assertEqual(([(f["name"], len(f["blocks"])) for f in got], mine(scripts.ready({"for": "lora"}))), ([("books", 2)], []))
            self.assertEqual(mine(scripts.drop_flow({"for": "pack", "id": got[0]["id"]})), [])
            for bad in ({"for": "pack", "name": "", "blocks": one}, {"for": "pack", "name": "x", "blocks": []}, {"for": "x", "name": "x", "blocks": one}):
                with self.assertRaises(ValueError):
                    scripts.save_flow(bad)
            with self.assertRaises(ValueError):
                scripts.drop_flow({"for": "pack", "id": "../x"})


if __name__ == "__main__":
    unittest.main()
