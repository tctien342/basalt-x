"""Thinking templates (serve/thinking_templates.py): the files, the rules of the steer, the reply they lead through Service.run on a scripted
engine, with and without the engine's `think_hold`, and the routes. No GPU, weights or engine."""
import http.client
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path

from serve import thinking_templates as tt
from serve.engine import lora
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.live import LiveRequest
from serve.models.qwen4 import Qwen4
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_text_service import TextEngine
from serve.tests.test_thinking_batch import Tok, calc, frame

USER = [{"role": "user", "content": "Why?"}]
TWO = {"target_tokens": 100, "phases": [{"text": "Look first.", "share": 0.4}, {"text": "Then decide.", "share": 0.6}]}


def template(name="two", **over):
    return tt.parse(name, {**TWO, **over})


def lead(steer, text):
    """Every character a token; [(where in `text`, what the steer wrote)]."""
    steer.start()
    out = []
    for i, c in enumerate(text):
        got = steer.feed(c)
        if steer.asked is not None:
            out.append((i + 1, got[0]))
            steer.wrote()
            if got[1]:
                steer.close()
                break
    return out


class Rules(unittest.TestCase):
    def test_a_heading_waits_for_its_budget_and_then_for_the_paragraphs_end(self):          # T2, T3
        text = "Short.\n\n" + "a" * 60 + " and on.\n" + "b" * 10 + ".\n\nMore."
        at = text.index("\n\nMore") + 2
        s = tt.ThinkingSteer(template())
        self.assertEqual(lead(s, text), [(at, "Then decide.\n")])
        self.assertEqual([e["kind"] for e in s.take()], ["start", "insert"])
        self.assertEqual(s.report()["phases"], [{"text": "Look first.", "budget": 40, "tokens": at}, {"text": "Then decide.", "budget": 60, "tokens": 5}])

    def test_no_heading_goes_into_a_code_block(self):                                       # T2
        text = "x" * 50 + "\n```py\na = 1\n\nb = 2\n```\nSo it is.\n\n"
        self.assertEqual(lead(tt.ThinkingSteer(template()), text), [(len(text), "Then decide.\n")])

    def test_a_doubt_a_question_and_a_list_put_it_off_three_times_at_most(self):            # T4
        s = tt.ThinkingSteer(template())
        text = "y" * 50 + ". Is it so?\n\nWait, no.\n\n- one\n\nHmm.\n\nEnd."
        self.assertEqual(lead(s, text), [(text.index("End."), "Then decide.\n")])
        self.assertEqual([e.get("why") for e in s.take() if e["kind"] == "defer"], ["question", "hedge", "list"])

    def test_a_heading_the_model_opens_itself_is_not_written_again(self):
        s = tt.ThinkingSteer(template())
        self.assertEqual(lead(s, "Fine.\n\nthen decide.\n" + "z" * 80 + "\n\n"), [])
        self.assertEqual((s.report()["self"], s.i), (1, 1))

    def test_an_endless_thinking_is_closed_at_a_break_or_after_the_grace(self):             # T9
        t = template(total_cap=200, cap_grace=100)
        (_, first), (at, close) = lead(tt.ThinkingSteer(t), "loop loop.\n\n" * 100)
        self.assertEqual((first, close), ("Then decide.\n", tt.HANDOVER))
        self.assertTrue(200 <= at <= 212)
        s = tt.ThinkingSteer(t)
        self.assertEqual(lead(s, "loop " * 1000), [(300, "\n\n" + tt.HANDOVER)])
        self.assertTrue(s.report()["capped"])

    def test_the_hold_names_the_first_token_that_matters(self):
        s = tt.ThinkingSteer(template())
        s.start()
        self.assertEqual(s.hold(), (40, 0))
        for c in "```\nabc":
            s.feed(c)
        self.assertEqual(s.hold(), (33, 1))
        s.close()
        self.assertIsNone(s.hold())


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "t"

    def test_a_new_folder_has_the_shipped_ones_and_an_emptied_one_stays_empty(self):
        self.assertEqual([r["name"] for r in tt.Library(str(self.folder)).rows({})[0]], ["agent-step", "chat", "code", "deep-analyze", "fix-bug", "harness"])
        for f in self.folder.iterdir():
            f.unlink()
        self.assertEqual(tt.Library(str(self.folder)).rows({})[0], [])

    def test_an_edited_file_is_read_and_a_broken_one_keeps_the_last_good_version(self):     # T10
        lib = tt.Library(str(self.folder))
        old = lib.save("mine", TWO)
        file = self.folder / "mine.json"
        file.write_text(json.dumps({**TWO, "target_tokens": 300}))
        self.assertEqual((lib.get("mine").target_tokens, old.target_tokens), (300, 100))
        file.write_text("{ not json")
        self.assertEqual(lib.get("mine").target_tokens, 300)
        self.assertEqual([b["file"] for b in lib.rows({})[1]], ["mine.json"])
        file.unlink()
        self.assertIsNone(lib.get("mine"))
        self.assertEqual(lib.rows({})[1], [])

    def test_what_is_wrong_is_named_by_its_field(self):
        p = TWO["phases"]
        for field, name, doc in (("name", "Bad", TWO), ("name", "free", TWO), ("target_tokens", "a", {**TWO, "target_tokens": "9"}),
                                 ("phases", "a", {**TWO, "phases": []}), ("phases", "a", {**TWO, "phases": p[:1]}), ("phases", "a", {**TWO, "phases": p * 4}),
                                 ("phases.1.share", "a", {**TWO, "phases": [p[0], {"text": "x", "share": 0}]}),
                                 ("phases.0.text", "a", {**TWO, "phases": [{"text": "end </think> now", "share": 1}]}),
                                 ("phases.0.text", "a", {**TWO, "phases": [{"text": "a\nb", "share": 1}]}), ("color", "a", {**TWO, "color": 1})):
            with self.subTest(field=field, doc=doc), self.assertRaises(tt.TemplateError) as e:
                tt.parse(name, doc)
            self.assertEqual(e.exception.field, field)


class Writer(MockEngine):
    """An engine whose next token follows from the prompt and the reply so far alone, as a model's at temperature 0: `script` continues
    behind whatever stands there. `hold`: it ends a pass where the engine's `think_hold` does; without, it writes on."""

    def __init__(self, script, hold=True, **kw):
        super().__init__(Tok(), "", max_context=65536, **kw)
        self.text, self.info = script, {"think_hold": 1} if hold else {}
        self.last = {}

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        ids = list(ids.ids() if hasattr(ids, "ids") else ids)
        self.requests.append((ids, dict(sampling or {})))
        said = self.tok.decode(ids).rsplit("<think>", 1)[1]
        said = re.sub(r"(Then decide|Red two|Blue two)\.\n", "", said)
        rest = self.tok.encode(self.text[len(said):] if "</think>" not in said else "Closed.", parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        held, self.last = (sampling or {}).get("_think_hold"), {}
        after, close, _, state = held or (0, 0, 0, 0)
        text = ("```" if state & 1 else "") + ("\n" if state & 2 else "")
        for k, t in enumerate(rest[:max_new]):
            if cancel.is_set():
                return
            yield t
            text += self.tok.decode([t])
            held = held if t != close else None
            if held and k + 1 >= after and text.endswith("\n\n") and text.count("```") % 2 == 0:
                self.last = {"loop_guard": "think_hold"}
                return


THOUGHT = "First I read the code of it.\n\nIt has two parts, and one of them fails.\n\nThe second part is fine as it stands.\n\nSo I change the first.\n\n"
REPLY = THOUGHT + "Done thinking.</think>\n\nThe answer."


class Base(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, tt, "LIBRARY", tt.LIBRARY)
        tt.LIBRARY = tt.Library(str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "t"))
        tt.LIBRARY.save("two", TWO)

    def service(self, script=REPLY, hold=True, engine=None):
        engine = engine or Writer(script, hold)
        dialect = Qwen4()
        svc = Service(engine, engine.tok, dialect.template(""), dialect=dialect, model_name="m")
        svc.answer_room = 0
        return svc, engine

    def run_one(self, svc, req, kwargs=None, cap=4096, sampling=None, tools=None, live=None):
        mini = svc.mini_tools_on(None, tools, kwargs or {})
        ids, thinking, cap = svc.prepare(USER, tools, kwargs or {}, cap, mini=mini, template=svc.thinking_template(req))
        out = list(svc.run(ids, thinking, tools, cap, dict(sampling or {}), threading.Event(), live=live))
        text = {k: "".join(e.text or "" for kind, e in out if kind == "event" and e.kind == k) for k in ("reasoning", "content")}
        text["content"] = text["content"].lstrip()          # this dialect keeps the blank line behind </think>
        return text, [e for kind, e in out if kind == "steer"], out[-1][1]


class Led(Base):
    def test_free_and_none_change_nothing(self):                                            # T1
        seen = []
        for req in ({}, {"thinking_template": "free"}):
            svc, engine = self.service()
            text, marks, done = self.run_one(svc, req)
            self.assertEqual((marks, "thinking_template" in done, len(engine.requests)), ([], False, 1))
            seen.append((text, engine.requests))
        self.assertEqual(seen[0], seen[1])
        self.assertNotIn("_think_hold", seen[0][1][0][1])

    def test_the_slot_says_what_leads_the_thinking_while_it_goes_on(self):
        svc, engine = self.service()
        engine.batch, seen = 1, []
        ids, thinking, cap = svc.prepare(USER, None, {}, 4096, mini=False, template=svc.thinking_template({"thinking_template": "two"}))
        for _ in svc.run(ids, thinking, None, cap, {}, threading.Event()):
            seen += [row["thinking_template"] for row in svc.slot_table()[0] if row["is_processing"]]
        self.assertEqual({(t["name"], t["pending"]) for t in seen}, {("two", False)})
        phases = [t["phase"] for t in seen]
        self.assertEqual([p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]], [0, 1, None])
        json.dumps(seen)
        svc, engine = self.service()
        engine.batch = 1
        ids, thinking, cap = svc.prepare(USER, None, {}, 4096, mini=False, template=None)
        self.assertEqual({row["thinking_template"] for _ in svc.run(ids, thinking, None, cap, {}, threading.Event()) for row in svc.slot_table()[0] if row["is_processing"]}, {None})

    def test_the_heading_goes_in_and_both_engines_give_the_same_reply(self):                # T6 on fakes
        first, second = THOUGHT.split("fails.\n\n")
        for hold in (True, False):
            with self.subTest(hold=hold):
                svc, engine = self.service(hold=hold)
                text, marks, done = self.run_one(svc, {"thinking_template": "two"})
                self.assertEqual(text["reasoning"], "" + first + "fails.\n\nThen decide.\n" + second + "Done thinking.")
                self.assertEqual(text["content"], "The answer.")
                self.assertEqual([m["kind"] for m in marks], ["start", "insert", "done"])
                self.assertEqual(marks[1]["at"], len(first) + 8)
                self.assertEqual(done["finish"], "stop")
                report = done["thinking_template"]
                self.assertEqual((report["inserts"], report["thinking_tokens"]), (1, len(THOUGHT) + len("Done thinking.")))
                # the second pass reads what the client got, to the token: the engine only has the heading left to read
                self.assertTrue(engine.tok.decode(engine.requests[1][0]).endswith("<think>" + first + "fails.\n\nThen decide.\n"))
        self.assertEqual(tt.LIBRARY.rows({})[0][-1]["stats"], {"replies": 2, "inserts": 2, "defers": 0, "capped": 0, "thinking_tokens_median": len(THOUGHT) + 14})

    def test_the_prompt_is_that_of_a_plain_request(self):
        for text in (False, True):                                                          # an id prompt, and one the engine tokenizes
            got = []
            for req in ({}, {"thinking_template": "two"}):
                if text:
                    engine = TextEngine(Tok(), ["Fine.\n</think>\n\nYes."], max_context=4096)
                    svc = Service(engine, engine.tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"), model_name="m")
                    svc.answer_room = 0
                else:
                    svc, engine = self.service()
                prompt, thinking, cap = svc.prepare(USER, None, {}, 1000, mini=False, template=svc.thinking_template(req))
                self.assertEqual("steer" in svc.request_ctx.prepared, bool(req))
                self.assertIs(isinstance(prompt, PromptText), text)
                got.append((prompt.body, prompt.plain, prompt.cuts, prompt.tail, thinking, cap) if text else (list(prompt), thinking, cap))
                _, _, done = self.run_one(svc, req, cap=1000)
                got[-1] += (list(engine.requests[0][0]), "thinking_template" in done)
            with self.subTest(text=text):
                self.assertEqual(got[0][:-1], got[1][:-1])
                self.assertEqual([g[-1] for g in got], [False, True])

    def test_a_reply_of_several_passes_counts_its_whole_prompt(self):
        class Told(Writer):
            def _run(self, ids, max_new, sampling, cancel, embeddings=None):
                passes = len(self.requests)
                size = len(list(ids.ids() if hasattr(ids, "ids") else ids))
                try:
                    yield from super()._run(ids, max_new, sampling, cancel, embeddings)
                finally:                                                                    # also when the server ends the pass
                    self.last = {**self.last, "reused": 4 if not passes else size - 3, "prompt_read": size - 4 if not passes else 3,
                                 "prompt_ms": 5.0, "decode_ms": 5.0, "generated": 9, "finish": "cancel"}
        svc, engine = self.service(engine=Told(REPLY))
        self.run_one(svc, {"thinking_template": "two"})
        size = len(engine.requests[0][0])
        self.assertEqual(len(engine.requests), 2)
        self.assertEqual((svc.history[-1]["prompt_tokens"], svc.history[-1]["reused"]), (size, 4))
        self.assertEqual(svc.accounting.totals["prompt"], size)

    def test_a_put_off_heading_lets_the_reply_go_on(self):
        script = "I read all of it now, but is it so that it fails?\n\nIt does.\n\nFine.</think>\n\nYes."
        for hold in (True, False):
            text, marks, _ = self.run_one(self.service(script, hold)[0], {"thinking_template": "two"})
            self.assertEqual([m["kind"] for m in marks], ["start", "defer", "insert", "done"])
            self.assertEqual(text, {"reasoning": "I read all of it now, but is it so that it fails?\n\nIt does.\n\nThen decide.\nFine.", "content": "Yes."})

    def test_a_thinking_that_ends_early_gets_nothing(self):                                 # T5
        text, marks, done = self.run_one(self.service("Clear.</think>\n\n" + "Long answer.\n\n" * 30)[0], {"thinking_template": "two"})
        self.assertEqual([m["kind"] for m in marks], ["start", "done"])
        self.assertEqual(text["reasoning"], "Clear.")
        self.assertEqual(done["thinking_template"]["inserts"], 0)

    def test_an_endless_thinking_is_closed_and_answered(self):                              # T9
        for script in ("Again and again.\n\n" * 400, "again " * 1000):
            for hold in (True, False):
                with self.subTest(script=script[:20], hold=hold):
                    draft = {**TWO, "total_cap": 200, "cap_grace": 100}
                    text, marks, done = self.run_one(self.service(script, hold)[0], {"thinking_template": draft})
                    self.assertTrue(text["reasoning"].rstrip().endswith("\n\n" + tt.HANDOVER))
                    self.assertEqual(text["content"].strip(), "Closed.")
                    self.assertLessEqual(done["thinking_template"]["thinking_tokens"], 300)
                    self.assertEqual([m["kind"] for m in marks][-2:], ["cap", "done"])

    def test_the_requests_budget_and_answer_now_come_first(self):
        text, marks, done = self.run_one(self.service("again " * 1000)[0], {"thinking_template": "two"}, sampling={"reasoning_budget_tokens": 30})
        self.assertFalse(done["thinking_template"]["capped"])
        self.assertEqual(marks[-1]["kind"], "done")
        self.assertLessEqual(done["thinking_template"]["thinking_tokens"], 31)
        self.assertEqual(done["finish"], "stop")
        live = LiveRequest("r1", None, None)
        live.answer_now.set()
        text, marks, done = self.run_one(self.service("again\n\n" * 200)[0], {"thinking_template": "two"}, live=live)
        self.assertEqual([m["kind"] for m in marks], ["start", "done"])
        self.assertEqual((text["content"], done["finish"]), ("Closed.", "stop"))

    def test_a_private_call_in_the_thinking_keeps_the_phase(self):
        tok = Tok()
        engine = MockEngine(tok, ["Let me see.\n" + frame(calc("a", "6*7")), "It is 42, as the tool says here.\n\n", "Good.</think>\n\n42."], max_context=16384)
        engine.info = {"think_hold": 1}
        svc, _ = self.service(engine=engine)
        svc.mini_tools_helper = True
        text, marks, done = self.run_one(svc, {"thinking_template": "two"})
        self.assertEqual([m["kind"] for m in marks], ["start", "insert", "done"])
        self.assertIn("here.\n\nThen decide.\nGood.", text["reasoning"])
        self.assertEqual(text["content"], "42.")
        self.assertIn("_think_hold", engine.requests[1][1])

    def test_two_replies_at_once_keep_their_own_template(self):                             # T11
        svc, engine = self.service(engine=Writer(REPLY, batch=2, delay_s=0))
        drafts = [{**TWO, "phases": [{"text": f"{c} one.", "share": 0.4}, {"text": f"{c} two.", "share": 0.6}]} for c in ("Red", "Blue")]
        got = [None, None]
        def one(k):
            got[k] = self.run_one(svc, {"thinking_template": drafts[k]})
        threads = [threading.Thread(target=one, args=(k,)) for k in (0, 1)]
        [t.start() for t in threads], [t.join() for t in threads]
        for (text, _, _), mine, other in zip(got, ("Red", "Blue"), ("Blue", "Red")):
            self.assertIn(f"{mine} two.\n", text["reasoning"])
            self.assertNotIn(other, text["reasoning"])

    def test_the_request_wins_over_its_alias_and_no_thinking_ignores_both(self):
        svc, _ = self.service()
        svc.lora_plan = lora.parse_plan({}, {"m": {"adapters": [], "defaults": {"thinking_template": "two"}}})
        svc.request_ctx.model = "m"
        self.assertEqual(svc.thinking_template({}).name, "two")
        self.assertIsNone(svc.thinking_template({"thinking_template": "free"}))
        self.assertEqual(svc.thinking_template({"chat_template_kwargs": {"thinking_template": "chat"}}).name, "chat")
        with self.assertRaisesRegex(ValueError, "no template 'nope'"):
            svc.thinking_template({"thinking_template": "nope"})
        _, marks, done = self.run_one(svc, {}, kwargs={"enable_thinking": False})
        self.assertEqual((marks, "thinking_template" in done), ([], False))
        with self.assertRaises(lora.AdapterError):
            lora.parse_plan({}, {"m": {"adapters": [], "defaults": {"thinking_template": 3}}})

    def test_a_prompt_the_engine_tokenizes(self):
        engine = TextEngine(Tok(), ["I read all of it now, line by line, once.\n\n", "Fine.\n</think>\n\nYes."], max_context=4096)
        svc = Service(engine, engine.tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"), model_name="m")
        svc.answer_room = 0
        engine.info = {"think_hold": 1}
        text, marks, done = self.run_one(svc, {"thinking_template": "two"}, cap=1000)
        self.assertEqual(text, {"reasoning": "I read all of it now, line by line, once.\n\nThen decide.\nFine.\n", "content": "Yes."})
        self.assertEqual([m["kind"] for m in marks], ["start", "insert", "done"])
        self.assertTrue(engine.tok.decode(engine.requests[1][0]).endswith("<think>\nI read all of it now, line by line, once.\n\nThen decide.\n"))
        line = PromptText(engine.tok, "x" + svc.dialect.gen_prompt + "[context 50%]\n")
        for prepared, led in (({"ctx_line": "[context 50%]"}, True), ({}, False)):          # without the line it does not end where the thinking opens
            svc._lead(line, prepared, template(), USER)
            self.assertEqual("steer" in prepared, led)

    def test_the_wire_key(self):
        self.assertIn(" think_hold=40,257,-1,2", ProcessEngine.sampling_keys({"_think_hold": (40, 257, -1, 2)}))


class Http(Base):
    def ask(self, httpd, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read().decode()
        finally:
            conn.close()

    def test_the_routes_and_the_three_surfaces(self):
        svc, _ = self.service()
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        status, body = self.ask(httpd, "GET", "/v1/thinking/templates")
        listed = json.loads(body)
        self.assertEqual((status, listed["supported"], listed["handover"]), (200, True, tt.HANDOVER))
        self.assertEqual([t["name"] for t in listed["templates"]], ["agent-step", "chat", "code", "deep-analyze", "fix-bug", "harness", "two"])
        status, body = self.ask(httpd, "PUT", "/v1/thinking/templates/new", TWO)
        self.assertEqual((status, json.loads(body)["max_defers"]), (200, 3))
        status, body = self.ask(httpd, "PUT", "/v1/thinking/templates/new", {**TWO, "phases": [{"text": "x", "share": 2}]})
        self.assertEqual((status, json.loads(body)["error"]["field"]), (400, "phases.0.share"))
        self.assertEqual(self.ask(httpd, "DELETE", "/v1/thinking/templates/new"), (200, '{"deleted": true}'))
        self.assertEqual(self.ask(httpd, "DELETE", "/v1/thinking/templates/new")[0], 404)
        svc.lora_plan = lora.parse_plan({}, {"m": {"adapters": [], "defaults": {"thinking_template": "two"}}})
        status, body = self.ask(httpd, "DELETE", "/v1/thinking/templates/two")
        self.assertEqual((status, json.loads(body)["used_by"]), (409, ["m"]))
        svc.lora_plan = None

        chat = {"model": "m", "messages": USER, "max_tokens": 4096, "thinking_template": "two"}
        status, body = self.ask(httpd, "POST", "/v1/chat/completions", {**chat, "stream": True})
        chunks = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
        steers = [(c["thinking_steer"], (c["choices"][0]["delta"] if c["choices"] else {})) for c in chunks if "thinking_steer" in c]
        self.assertEqual([s["kind"] for s, _ in steers], ["start", "insert", "done"])
        self.assertEqual(steers[1][1]["reasoning_content"], "Then decide.\n")
        self.assertEqual(steers[2][1], {})
        self.assertEqual([c["thinking_template"]["inserts"] for c in chunks if "thinking_template" in c], [1])
        for path, req in (("/v1/chat/completions", chat), ("/v1/messages", {**chat, "thinking": {"type": "enabled", "budget_tokens": 4000}}),
                          ("/v1/responses", {"model": "m", "input": "Why?", "max_output_tokens": 4096, "thinking_template": "two"})):
            with self.subTest(path=path):
                status, body = self.ask(httpd, "POST", path, req)
                self.assertEqual((status, json.loads(body)["thinking_template"]["name"]), (200, "two"), body[:300])
                status, body = self.ask(httpd, "POST", path, {**req, "thinking_template": "nope"})
                self.assertEqual(status, 400)
                self.assertIn("nope", body)
        self.assertEqual(svc.history[-1]["thinking_template"]["name"], "two")


if __name__ == "__main__":
    unittest.main()
