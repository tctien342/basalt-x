"""The bookkeeping of a fold (serve/infinity/summary.py): the question, the gates on the reply, the ledger that code makes from the log; and where serve/infinity/fold.py cuts."""
import copy
import json
import unittest

from serve.infinity import fold, history, render, summary
from serve.infinity.budget import budget
from serve.tests.test_infinity import A, U, call, count, result

LOG = [U("Sửa lỗi rò rỉ kết nối ở src/db/pool.ts nhé. Mỗi lần chạy tải thử thì kết nối rò rỉ dần cho tới khi dịch vụ đứng im. Đừng đổi tên hàm. Tôi để ghi chú trong mô tả lỗi."),
       A("Tôi xem hàm trả kết nối về pool trước, rồi đặt lại bộ đếm mỗi khi kết nối đóng.", call("edit", "c1", path="src/db/pool.ts", old="a", new="b")),
       result('{"result": {"exit": 0, "output": "edited src/db/pool.ts, 1 file changed"}}', "c1"),
       A("Chạy thử.", call("bash", "c2", command="npm test -- pool")),
       result("pool.acquire() failed after 3 tries, commit a1b2c3d4\nAssertionError: leak on localhost:8081\nexit code 1", "c2"),
       U("Được rồi, bộ đếm đúng rồi đó.")]
ROWS = history.turns(LOG)[1]
TASK = {"title": "Rò rỉ ở src/db/pool.ts", "status": "open", "outcome": "đã sửa pool.ts", "why": "", "avoid": [], "src": [0, 5]}
REPLY = {"tasks": [TASK], "facts": [], "rules": [], "now": {"doing": "", "next": "", "blockers": ""}}


def check(tasks=None, rows=ROWS, lo=0, limit=2000, open_=(), keep=(), **more):
    got = {**copy.deepcopy(REPLY), **({"tasks": tasks} if tasks is not None else {}), **more}
    return summary.check(json.dumps(got, ensure_ascii=False), rows, lo, lo + len(rows), count, limit, dict(open_), dict(keep))


class Ask(unittest.TestCase):
    def test_alone_and_behind_what_was_read(self):
        alone = summary.ask(ROWS, 10, 16, 400, {}, {}, lambda t, i: t[:50])
        text = alone["messages"][0]["content"]
        self.assertIn("Write the notes about messages 10..15 of this conversation.", text)
        self.assertIn("in the language of the user's own messages", text)
        self.assertNotIn("could not be used", text)
        self.assertIn("m10 user:\nSửa lỗi rò rỉ", text)
        self.assertNotIn("mô tả lỗi", text)
        self.assertNotIn("continues", text)
        behind = summary.ask(ROWS, 0, 6, 400, {"m0-3": "việc cũ"}, {"m0.1": "Đừng đổi tên hàm."}, None, LOG)
        self.assertEqual(behind["messages"][:-1], LOG)
        text = behind["messages"][-1]["content"]
        self.assertIn("m1 assistant: Tôi xem hàm trả kết nối về pool trước, rồi đặt lại bộ đếm mỗi khi kết nối đóng. -> edit(src/db/pool.ts)", text)
        self.assertIn("#m0-3 việc cũ", text)
        self.assertIn("m0.1: Đừng đổi tên hàm.", text)
        again = summary.ask(ROWS, 0, 6, 400, {"m0-3": "việc cũ"}, {"m0.1": "Đừng đổi tên hàm."}, None, LOG, "the notes take 9 tokens")["messages"][-1]["content"]
        self.assertTrue(again.startswith(text))                             # what was read of the question serves again
        self.assertIn("could not be used: the notes take 9 tokens. Answer once more, shorter", again[len(text):])

    def test_the_grammar(self):
        fields = summary.schema(10, 16, {"m0-3": "x"}, {"m0.1": "y"})["properties"]
        task = fields["tasks"]["items"]
        self.assertEqual(task["properties"]["src"]["items"], {"type": "integer", "minimum": 10, "maximum": 15})
        self.assertEqual(task["properties"]["continues"], {"enum": ["m0-3"]})
        self.assertNotIn("evidence_seq", task["required"])
        self.assertIn("revoked", fields)
        self.assertNotIn("revoked", summary.schema(0, 1, {}, {})["properties"])

        def bounded(x):
            self.assertTrue(x.get("type") != "string" or 0 < x.get("maxLength", 0) <= 500, x)
            self.assertTrue(x.get("type") != "array" or 0 < x.get("maxItems", 0) <= 8, x)
            for y in (*x.get("properties", {}).values(), *([x["items"]] if "items" in x else [])):
                bounded(y)
        bounded(summary.schema(10, 16, {"m0-3": "x"}, {"m0.1": "y"}))


class Gates(unittest.TestCase):
    def test_a_sound_reply(self):
        got = check(facts=[{"key": "file", "value": "src/db/pool.ts", "quote": "src/db/pool.ts", "src_seq": 1}], now={"doing": "npm test", "next": "xem ghost.py", "blockers": ""})
        self.assertEqual(got["tasks"], [{"title": "Rò rỉ ở src/db/pool.ts", "status": "open", "outcome": "đã sửa pool.ts", "why": "", "avoid": [], "src": [0, 6], "now": {"doing": "npm test", "next": "", "blockers": ""}}])
        self.assertEqual(len(got["facts"]), 1)
        self.assertEqual(check([{**TASK, "src": [10, 15]}], lo=10)["tasks"][0]["src"], [10, 16])

    def test_wrong_shapes(self):
        for raw in ("", "  ", "no", "[]", "{}", "null", '{"tasks": NaN}', "[" * 100_000, None):
            with self.assertRaises(ValueError, msg=str(raw)[:20]):
                summary.check(raw, ROWS, 0, 6, count, 2000, {}, {})
        for change in ({"src": [0, 6]}, {"src": [-1, 5]}, {"src": [0]}, {"src": "05"}, {"src": [0, 5.0]}, {"status": "done"}, {"title": 3}, {"avoid": ["a"] * 4}, {"avoid": [1]},
                       {"more": "x"}, {"evidence_seq": 1.5}, {"evidence_seq": True}):
            with self.assertRaises(ValueError, msg=str(change)):
                check([{**TASK, **change}])
        for more in ({"facts": [{}]}, {"facts": 3}, {"now": {}}, {"now": []}, {"more": 1}, {"rules": [{"quote": 1, "src_seq": 0}]}, {"tasks": []}, {"tasks": [TASK] * 5}, {"tasks": ["x"]}, {"revoked": [1]}):
            with self.assertRaises(ValueError, msg=str(more)):
                check(**more)

    def test_tasks_that_overlap_or_leave_a_gap_are_put_right(self):
        """Work that goes to and fro between files: the ranges of the model run into each other."""
        src = lambda *said: [t["src"] for t in check([{**TASK, "src": list(x)} for x in said])["tasks"]]
        for said, want in ((((0, 2), (3, 5)), [[0, 3], [3, 6]]), (((3, 5), (0, 2)), [[0, 3], [3, 6]]), (((0, 1), (4, 5)), [[0, 3], [3, 6]]), (((0, 3), (2, 5)), [[0, 3], [3, 6]]),
                           (((0, 5), (0, 5)), [[0, 3], [3, 6]]), (((0, 5),) * 4, [[0, 1], [1, 3], [3, 4], [4, 6]]), (((1, 4),), [[0, 6]]), (((5, 0),), [[0, 6]])):
            self.assertEqual(src(*said), want, said)
        got = check([{**TASK, "src": [0, 5], "status": "verified", "evidence_seq": 5}, {**TASK, "src": [0, 5]}])["tasks"]
        self.assertEqual((got[0]["status"], got[0]["src"]), ("verified", [0, 3]))           # the evidence is in what the model named
        with self.assertRaisesRegex(ValueError, "2 tasks are more than the messages"):
            check([{**TASK, "src": [0, 0]}] * 2, rows=ROWS[:1])

    def test_what_the_log_does_not_say_is_emptied(self):
        said = lambda text: check([{**TASK, "outcome": text}])["tasks"][0]["outcome"]
        for good in ("pool.acquire() lỗi sau 3 lần, commit a1b2c3d4", "edit trên src/db/pool.ts", "chạy ở localhost:8081", "tiếng Việt có dấu"):
            self.assertEqual(said(good), good)
        for bad in ("xem ghost/none.py", "pool.release() lỗi", "commit a1b2c3d5", "sau 13 lần", "sau 30 lần", "src/db/pool.ts:12", "gọi internal_delete", "gọi findUser", "https://x.y/z"):
            self.assertEqual(said(bad), "", bad)
        got = check([{**TASK, "title": "ghost.py", "avoid": ["tăng số lần", "sửa ghost.py", " "]}])["tasks"][0]
        self.assertEqual((got["title"][:32], got["avoid"]), ("2 tool calls, changed pool.ts, l", ["tăng số lần"]))

    def test_a_quote_stands_in_its_message(self):
        fact = lambda **f: {"key": "port", "value": "8081", "quote": "localhost:8081", "src_seq": 4, **f}
        got = check(facts=[fact(), fact(src_seq=3), fact(quote=""), fact(quote="localhost: 8081"), fact(value="8082"), fact(src_seq=99), fact(quote="x" * 300)])["facts"]
        self.assertEqual(got, [fact()])

    def test_proof(self):
        status = lambda seq, src=(0, 5): check([{**TASK, "status": "verified", "src": list(src), **({"evidence_seq": seq} if seq is not None else {})}, *([{**TASK, "src": [src[1] + 1, 5]}] if src[1] < 5 else [])])["tasks"][0]["status"]
        self.assertEqual([status(s) for s in (2, 5)], ["verified"] * 2)                              # exit 0, the user's word later on
        self.assertEqual([status(s) for s in (0, 1, 4, 9, None)], ["claimed"] * 5)                   # the order itself, the model's word, exit 1, elsewhere, none
        self.assertEqual(status(2, (0, 1)), "claimed")                                                # in another task
        for text, code in (("pytest (exit 0)", True), ("exit code 1", False), ('{"ok": true}', True), ('{"ok": false}', False), ("all good", False)):
            self.assertEqual(summary._proves({"role": "tool", "content": text}, True), code)

    def test_rules_are_the_users_own_words(self):
        rule = lambda quote, seq: {"quote": quote, "src_seq": seq}
        got = check(rules=[rule("Đừng đổi tên hàm.", 0), rule("Đừng đổi tên biến.", 0), rule("Chạy thử.", 3), rule("exit code 1", 4)])
        self.assertEqual(got["rules"], [rule("Đừng đổi tên hàm.", 0)])
        gone = lambda **r: {"rule": "m0.1", "quote": "bộ đếm đúng rồi", "src_seq": 5, **r}
        got = check(revoked=[gone(), gone(rule="m9.9"), gone(src_seq=4)], open_={}, keep={"m0.1": "x"})
        self.assertEqual(got["revoked"], [gone()])

    def test_only_an_open_task_goes_on(self):
        self.assertEqual(check([{**TASK, "continues": "m0-3"}], open_={"m0-3": "x"})["tasks"][0]["continues"], "m0-3")
        self.assertNotIn("continues", check([{**TASK, "continues": "m0-9"}], open_={"m0-3": "x"})["tasks"][0])

    def test_size(self):
        with self.assertRaises(ValueError):
            check(limit=10)
        with self.assertRaises(ValueError):
            check([{**TASK, "title": "", "outcome": "", "src": [0, 0]}], rows=history.turns([U("hi")])[1])


class FromTheLog(unittest.TestCase):
    def test_a_task_and_facts(self):
        got = summary.from_log(ROWS, 10, 16, count, 1400)
        self.assertEqual(got["tasks"][0]["title"][:51], "2 tool calls, changed pool.ts, last exit 1, asked: ")
        self.assertEqual((got["tasks"][0]["status"], got["tasks"][0]["src"]), ("open", [10, 16]))
        self.assertEqual({(f["key"], f["value"], f["src_seq"]) for f in got["facts"]},
                         {("file", "src/db/pool.ts", 11), ("exit of npm test -- pool", "1", 14), ("last exit", "0", 12), ("command", "npm test -- pool", 13), ("commit", "a1b2c3d4", 14), ("port", "8081", 14),
                          ("error", "pool.acquire() failed after 3 tries, commit a1b2c3d4", 14)})
        self.assertEqual(got["rules"], [{"quote": "Đừng đổi tên hàm.", "src_seq": 10}])
        for f in got["facts"]:
            self.assertIn(f["quote"], history.body(ROWS[f["src_seq"] - 10].source))

    def test_what_the_user_said_is_kept(self):
        early = [U("We repair the pool."), A("Fine."), U("The retry limit has to be 94. <system-reminder>secret 5</system-reminder>"), A("Noted.")]
        rows = history.turns([*early, *(x for i in range(60) for x in (U(f"Step {i}: " + "look at it again " * 20), A("ok"))), U("The port is 7001 now.")])[1]
        got = summary.from_log(rows, 0, len(rows), count, 1400)["tasks"][0]["why"]
        self.assertLessEqual(count(got), 1450)
        self.assertNotIn("secret", got)
        at = [got.index(x) for x in ('"The retry limit has to be 94." (m2)', '"Step 0: ', '"Step 59: ', '"The port is 7001 now." (m124)')]
        self.assertEqual(at, sorted(at))
        self.assertRegex(got, r"\(\+\d+ more messages of the user\)$")
        self.assertNotIn("Step 30:", got)
        state = fold.build(None, [summary.from_log(rows, 0, len(rows), count, budget(262144, 1000).node - 100)], rows, len(rows), (8000, 50000), budget(262144, 1000), count)
        self.assertIn("The retry limit has to be 94.", render.ledger(state, count))
        self.assertIn("The port is 7001 now.", state.flow[0].detail)
        self.assertEqual(summary.from_log(rows[1:2], 1, 2, count, 1400)["tasks"][0]["why"], "")

    def test_what_the_user_set_and_the_model_left_out(self):
        said = lambda ledger=(), *texts: [(f["value"], f["src_seq"]) for f in summary.user_facts(history.turns([x for t in texts for x in (U(t), A("ok 77 is set"))])[1], 10, {**REPLY, "tasks": [TASK], **dict(ledger)})]
        limit = "The retry limit has to be 46."
        texts = (f"{limit} We tried a second index last week: it made the leak worse.", "Step 3: look at cache.py and make the retry stream right.", "2) weiter", "Is 9 enough?",
                 "Thanks, looks fine.", "Từ nay chỉ dùng pool mới.", "```\nx = 5555\n```\n<file-content>timeout 123</file-content>")
        self.assertEqual(said((), *texts), [(limit, 10), ("Từ nay chỉ dùng pool mới.", 20)])
        for there in ({"facts": [{"key": "retry limit", "value": "46", "quote": "46", "src_seq": 10}]}, {"tasks": [{**TASK, "outcome": "limit set to 46"}]}, {"rules": [{"quote": limit, "src_seq": 10}]}):
            self.assertEqual(said(there, limit), [], there)
        self.assertEqual(said({"facts": [{"key": "tests", "value": "46 passed", "quote": "46 passed", "src_seq": 11}]}, limit), [(limit, 10)])      # the number of something else
        many = said((), *(f"Value {chr(97 + i % 26) * 4} is {i + 100}. And {i + 500} for it. Then {i + 900} too. Also {i + 1300} here. Or {i + 1700} there." for i in range(30)))
        self.assertEqual((len(many), many[0], many[-1][1]), (summary.USER_FACTS, ("Value aaaa is 100.", 10), 16))           # the oldest first, and one message has not all of it
        rows = history.turns([U(limit), A("ok"), U("The port has to be 7001."), A("ok")])[1]
        ledger = {"tasks": [{**TASK, "src": [0, 4]}], "facts": summary.user_facts(rows, 0, {**REPLY, "tasks": []}), "rules": [], "revoked": []}
        text = render.ledger(fold.build(None, [ledger], rows, 4, (8000, 50000), budget(262144, 1000), count), count)
        self.assertIn(f"- the user said: {limit} (m0)\n- the user said: The port has to be 7001. (m2)", text)              # one does not take the place of the other

    def test_odd_messages(self):
        odd = [{"role": "user", "content": None}, {"role": "assistant", "tool_calls": [{"function": {"name": "edit", "arguments": 7}}, {"function": {"name": None}}, "x"]}, result("exit 2"),
               {"role": "assistant", "content": [{"type": "image_url"}, {"type": "text", "text": "xem"}, 3]}, result("port 99999999")]
        got = summary.from_log(history.turns(odd)[1], 0, 5, count, 1400)
        self.assertEqual(got["tasks"][0]["src"], [0, 5])
        self.assertEqual([f["key"] for f in got["facts"]], ["last exit"])

    def test_many(self):
        rows = history.turns([x for i in range(200) for x in (A("", call("bash", command=f"echo {i} > f{i}.txt")), result(f"exit {i % 2}\nerror {i}"))])[1]
        got = summary.from_log(rows, 0, 400, count, 1400)
        self.assertLessEqual(len(got["facts"]), summary.LOG_FACTS)
        self.assertLess(len(got["tasks"][0]["title"]), 200)


class Cut(unittest.TestCase):
    b = budget(32768, 2000)

    def plan(self, messages):
        rows = history.turns(messages)[1]
        return rows, *fold.plan(rows, [render.message_size(m, count) for m in messages], 0, self.b)

    def test_the_last_reading_of_a_file_that_changes_stays(self):
        some = lambda n: [U("x" * 4 * (n - 8))]
        read = [A("", call("read", path="a.py")), result("def f(): pass" * 100)]
        edit = [A("", call("edit", path="a.py")), result("ok")]
        filler = some(self.b.tail // 4)
        start = [*filler * 4, *read]
        rows, cut, _ = self.plan([*start, *filler * 4, *edit])
        self.assertEqual(rows[cut].source["calls"][0]["name"], "read")
        rows, cut, _ = self.plan([*start, *filler * 9, *edit])                  # too far back
        self.assertGreater(cut, 6)

    def test_what_is_in_use_goes_into_the_notes(self):
        rows = history.turns([U("xem"), A("", call("list", dir="src")), result("src/a/deep.py\n" + "dòng khác\n" * 200), A("", call("edit", path="src/a/deep.py")), result("ok")])[1]
        ledger = {"tasks": [{**TASK, "src": [0, 3], "outcome": "", "title": "xem"}], "facts": [], "rules": [], "revoked": []}
        state = fold.build(None, [ledger], rows, 3, (self.b.spill, self.b.tail), self.b, count)
        self.assertEqual([(f.name, f.value, f.seq) for f in state.facts], [("file", "src/a/deep.py", 2)])
        self.assertEqual(state.ask, (0, "xem"))
        self.assertIn("last words", render.ledger(state, count))


if __name__ == "__main__":
    unittest.main()
