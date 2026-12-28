"""One of several thinking templates picked by the decision model while the reply runs (serve/thinking_pick.py): whole replies through Service.run
on a scripted engine that also answers decisions, with the moment of the answer chosen by the test. No GPU, weights or engine."""
import json
import math
import threading
import time
from unittest.mock import patch

from serve import thinking_pick as tp, thinking_templates as tt
from serve.api import systemone, thinking
from serve.api.logprobs import Token
from serve.engine import lora
from serve.frontend import anthropic_to_messages
from serve.handler import serve
from serve.tests.test_thinking_templates import REPLY, THOUGHT, TWO, USER, Base, Http as Routes, Writer

BLUE = {"target_tokens": 100, "phases": [{"text": "Blue one.", "share": 0.4}, {"text": "Blue two.", "share": 0.6}]}
LIST = {"thinking_template": ["two", "blue"]}
PLAIN = THOUGHT + "Done thinking."


class Engine(Writer):
    """Its decisions answer `letter` with probability `p` once `go` is set; `at`: the token of the first reply before which that happens."""

    def __init__(self, letter="A", p=0.9, at=None, hold=True, script=REPLY, batch=4):
        super().__init__(script, hold, batch=batch, delay_s=0)
        self.letter, self.p, self.at, self.go, self.asked, self.fail = letter, p, at, threading.Event(), [], None
        self.written = 0

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        if "_lpids" in (sampling or {}):
            text = self.tok.decode(list(ids.ids() if hasattr(ids, "ids") else ids))
            self.asked.append((text, dict(sampling)))
            if self.fail:
                raise self.fail
            while not self.go.wait(0.01):
                if cancel.is_set():
                    return
            letter = self.letter(text) if callable(self.letter) else self.letter
            lp = {i: math.log(self.p if chr(i) == letter else (1 - self.p) / 2) for i in sampling["_lpids"]}
            pick = Token(max(lp, key=lp.get))
            pick.lp = (max(lp.values()), list(lp.items()))
            yield pick
            return
        for t in super()._run(ids, max_new, sampling, cancel, embeddings):
            self.written += 1
            if self.written == self.at:
                self.go.set()
                choice = next(reversed(tp._kept.values()))
                assert choice.settled.wait(5)
            yield t


class Pick(Base):
    def setUp(self):
        super().setUp()
        tt.LIBRARY.save("two", {**TWO, "title": "Two", "about": "For questions with a why."})
        tt.LIBRARY.save("blue", {**BLUE, "title": "Blue", "about": "For the sky."})
        tp._kept.clear()

    def service(self, engine=None, **kw):
        svc, engine = super().service(engine=engine or Engine(**kw))
        svc.lora_plan = lora.parse_plan({}, {"m": {"adapters": []}})
        svc.decisions = systemone.parse_decisions("t", {"arms": {"base": {"alias": "m"}}, "max_slots": 2}, {"m"})
        return svc, engine

    def settled(self):
        choice = next(reversed(tp._kept.values()))
        self.assertTrue(choice.settled.wait(5))
        return choice.row()


class Picked(Pick):
    def test_it_leads_from_the_moment_it_is_there(self):
        first, second = THOUGHT.split("fails.\n\n")
        third = THOUGHT.split("stands.\n\n")
        for at, want in ((2, f"{first}fails.\n\nThen decide.\n{second}"), (35, f"{first}fails.\n\nThen decide.\n{second}"),       # before and in the first phase
                         (len(first) + 20, f"{third[0]}stands.\n\nThen decide.\n{third[1]}")):                               # behind its share
            for hold in (True, False):
                with self.subTest(at=at, hold=hold):
                    tp._kept.clear()
                    svc, engine = self.service(at=at, hold=hold)
                    text, marks, done = self.run_one(svc, LIST)
                    self.assertEqual(text, {"reasoning": want + "Done thinking.", "content": "The answer."})
                    self.assertEqual([m["kind"] for m in marks], ["pick", "start", "insert", "done"])
                    report = done["thinking_template"]
                    self.assertEqual((report["name"], report["inserts"], report["thinking_tokens"], sum(p["tokens"] for p in report["phases"])), ("two", 1, len(PLAIN), len(PLAIN)))
                    picked = report["picked"]
                    self.assertEqual((picked["from"], picked["name"], picked["p"], picked["model"], picked["why"]), (["two", "blue"], "two", 0.9, "base", None))
                    self.assertEqual(picked["probabilities"], {"two": 0.9, "blue": 0.05, "free": 0.05})
                    self.assertEqual(svc.history[-1]["thinking_template"], report)
                    self.assertEqual(engine.requests[0][1].get("_think_hold", (None,))[0], 40 if hold else None)      # where the shortest first phase ends
        rows = {r["name"]: r["stats"]["replies"] for r in tt.LIBRARY.rows({})[0]}
        self.assertEqual((rows["two"], rows["blue"]), (6, 0))

    def test_the_slot_says_that_it_is_being_picked_and_then_which(self):
        svc, engine = self.service(at=35)
        seen = []
        ids, thinking, cap = svc.prepare(USER, None, {}, 4096, mini=False, template=svc.thinking_template(LIST))
        for _ in svc.run(ids, thinking, None, cap, {}, threading.Event()):
            seen += [(t["name"], t["pending"], t["phase"]) for r in svc.slot_table()[0] if (t := r.get("thinking_template"))]
        self.assertEqual(list(dict.fromkeys(seen)), [(None, True, None), ("two", False, 0), ("two", False, 1), ("two", False, None)])

    def test_a_mode_and_a_template_are_two_questions_of_one_decision(self):
        svc, engine = self.service(letter=lambda text: "C" if tp.ASK_LEVEL in text else "B")
        engine.go.set()
        choice = tp.choice_of(USER, tt.resolve(["two", "blue"]), ("off", "low", "xhigh"))
        self.assertIs(choice, tp.choice_of(USER, tt.resolve(["two", "blue"]), ("off", "low", "xhigh")))
        choice.begin(svc)
        self.assertTrue(choice.settled.wait(5))
        level = choice.level_row()
        self.assertEqual((level["mode"], level["p"], level["why"], choice.row()["name"], len(engine.asked)), ("xhigh", 0.9, None, "blue", 2))
        texts = sorted(t for t, _ in engine.asked)
        shared = texts[0].index("The user's last message:\nWhy?") + 30
        self.assertEqual(texts[0][:shared], texts[1][:shared])                # the engine reads the message once
        self.assertIn("A: None: a greeting", next(t for t in texts if tp.ASK_LEVEL in t))

    def test_the_route_tries_modes(self):
        svc, engine = self.service(letter="B", p=0.45)
        engine.go.set()
        status, got = thinking.pick(svc, {"message": "Why?", "modes": ["off", "low", "high"]})
        self.assertEqual((status, got["mode"]["mode"], got["mode"]["p"], got["mode"]["why"], list(got["mode"]["probabilities"])), (200, None, 0.45, "unsure", ["off", "low", "high"]))
        self.assertEqual(thinking.pick(svc, {"message": "Why?", "modes": ["lots", "low"]})[0], 400)
        self.assertEqual(thinking.pick(svc, {"message": "Why?", "modes": ["low"]})[0], 400)

    def test_what_it_reads(self):
        svc, engine = self.service(at=2)
        self.run_one(svc, LIST)
        (text, sampling), = engine.asked
        self.assertIn("The user's last message:\nWhy?", text)
        self.assertIn("A: Two: For questions with a why.\nB: Blue: For the sky.\nC: None of these fits the message.", text)
        self.assertEqual(sampling["quality_mode"], "performance")

    def test_without_one_the_reply_is_a_plain_one(self):
        plain = self.run_one(self.service()[0], {})[0]
        no_model, busy, broken = (self.service(at=2) for _ in range(3))
        no_model[0].decisions = None
        busy[0].decisions.gate.cap, busy[0].decisions.gate.running = 0, 2
        broken[1].fail = RuntimeError("no such thing")
        for why, (svc, engine) in {"none": self.service(at=2, letter="C"), "unsure": self.service(at=2, p=0.5), "error": broken, "no model": no_model, "busy": busy}.items():
            with self.subTest(why=why):
                tp._kept.clear()
                text, marks, done = self.run_one(svc, LIST)
                self.assertEqual((text, done["finish"]), (plain, "stop"))
                self.assertEqual([(m["kind"], m["name"], m["why"]) for m in marks], [("pick", None, "error" if why == "no model" else why)])
                self.assertEqual((done["thinking_template"]["name"], done["thinking_template"]["phases"]), (None, []))

    def test_an_answer_that_never_comes_costs_the_reply_nothing(self):
        with patch.object(tp, "WAIT_S", 0.05):
            svc, engine = self.service(at=2)                # `at` waits for the choice: the time limit settles it
            engine.go = type("Never", (), {"set": lambda s: None, "wait": lambda s, t: time.sleep(t)})()
            text, marks, done = self.run_one(svc, LIST)
        self.assertEqual((text["reasoning"], marks[0]["why"]), (PLAIN, "timeout"))
        end = time.monotonic() + 5
        while svc.decisions.gate.running and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual((svc.decisions.gate.running, engine.busy), (0, 0))         # its place is free again

    def test_the_rounds_of_a_task_keep_the_choice_of_its_message(self):
        svc, engine = self.service()                                                # the first round thinks shorter than the decision takes
        _, marks, done = self.run_one(svc, LIST)
        self.assertEqual((marks[0]["why"], done["thinking_template"]["picked"]["why"]), ("late", "late"))
        engine.go.set()
        self.assertEqual(self.settled()["name"], "two")
        def ask(messages):
            template = svc.thinking_template(LIST)
            ids, thinking, cap = svc.prepare(messages, None, {}, 4096, template=template)
            return list(svc.run(ids, thinking, None, cap, {}, threading.Event()))[-1][1]["thinking_template"]
        call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {}}}]}
        rounds = [*USER, call, {"role": "tool", "content": "SECRET result"}]
        self.assertEqual((ask(rounds)["name"], ask([*rounds, call, {"role": "tool", "content": "more"}])["name"], len(engine.asked)), ("two", "two", 1))
        self.assertEqual(ask([*rounds, {"role": "user", "content": "<system-reminder>Be brief.</system-reminder>"}])["name"], "two")
        self.assertEqual(len(engine.asked), 1)
        ask([*rounds, {"role": "assistant", "content": "So."}, {"role": "user", "content": "And now?"}])
        self.settled()
        self.assertEqual(len(engine.asked), 2)
        self.assertIn("The conversation before:\nUser: Why?\nAssistant: So.\n\nThe user's last message:\nAnd now?", engine.asked[1][0])
        self.assertNotIn("SECRET", engine.asked[1][0])

    def test_two_replies_at_once_get_their_own(self):
        engine = Engine(letter=lambda text: "B" if "sky" in text.split("last message:")[1].split("Task:")[0] else "A")
        engine.go.set()
        engine.delay = 0.001
        svc, _ = self.service(engine=engine)
        got = {}
        def one(ask):
            ids, thinking, cap = svc.prepare([{"role": "user", "content": ask}], None, {}, 4096, template=svc.thinking_template(LIST))
            got[ask] = "".join(e.text or "" for kind, e in svc.run(ids, thinking, None, cap, {}, threading.Event()) if kind == "event")
        with patch.object(Writer, "_run", slow(Writer._run)):
            threads = [threading.Thread(target=one, args=(a,)) for a in ("Why?", "What of the sky?")]
            [t.start() for t in threads], [t.join(20) for t in threads]
        self.assertIn("Then decide.\n", got["Why?"])
        self.assertIn("Blue two.\n", got["What of the sky?"])

    def test_with_every_slot_busy_nothing_stands_still(self):
        engine = Engine(batch=2)
        engine.go.set()
        svc, _ = self.service(engine=engine)
        both, out, met = threading.Barrier(2), [], set()
        run = Writer._run
        def together(self_, ids, max_new, sampling, cancel, embeddings=None):       # both replies hold their slot before either writes
            for k, t in enumerate(run(self_, ids, max_new, sampling, cancel, embeddings)):
                if k == 3 and threading.get_ident() not in met:
                    met.add(threading.get_ident())
                    both.wait(5)
                yield t
        def one(ask):
            ids, thinking, cap = svc.prepare([{"role": "user", "content": ask}], None, {}, 4096, template=svc.thinking_template(LIST))
            out.append(list(svc.run(ids, thinking, None, cap, {}, threading.Event()))[-1][1])
        with patch.object(Writer, "_run", together):
            threads = [threading.Thread(target=one, args=(a,)) for a in ("One?", "Two?")]
            [t.start() for t in threads], [t.join(20) for t in threads]
        self.assertEqual([d["finish"] for d in out], ["stop", "stop"])
        for choice in tp._kept.values():                                            # they had their turn once a slot was free
            self.assertTrue(choice.settled.wait(5))
            self.assertEqual(choice.row()["name"], "two")

    def test_no_thinking_asks_nothing(self):
        svc, engine = self.service()
        _, marks, done = self.run_one(svc, LIST, kwargs={"enable_thinking": False})
        self.assertEqual((marks, "thinking_template" in done, len(tp._kept)), ([], False, 0))


def slow(run):
    def wrapped(self, ids, max_new, sampling, cancel, embeddings=None):
        for t in run(self, ids, max_new, sampling, cancel, embeddings):
            time.sleep(0.002)
            yield t
    return wrapped


class Text(Base):
    def test_the_text_is_cut_to_its_budget_with_the_newest_first(self):
        talk = [("user", f"old {i} " + "x" * 700) for i in range(10)] + [("assistant", "a" * 5000), ("user", "Ask. " + "y" * 9000 + " End.")]
        state = tp.state_of(talk)
        self.assertLess(len(state), tp.CHARS + 200)
        self.assertTrue("Ask. y" in state and state.endswith(" End."))
        self.assertNotIn("old 0", state)
        self.assertIn("Assistant: aaa", state)

    def test_what_counts_as_the_users_words(self):
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "<system-reminder>notes\n</system-reminder>"}, {"type": "text", "text": "Fix it. <system-reminder>x</system-reminder>"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "tool_use", "id": "1", "name": "f", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "result"}]},
            {"role": "system", "content": "The date changed."}]})
        self.assertEqual(tp.talk_of(messages), [("user", "Fix it.")])
        self.assertEqual(tp.talk_of([{"role": "user", "content": [{"type": "image", "source": "x"}]}]), [("user", "[a picture]")])
        self.assertIsNone(tp.choice_of([{"role": "system", "content": "s"}], ()))


class Lists(Base):
    def test_a_list_is_checked_and_an_aliass_missing_one_is_left_out(self):
        for bad in ([], ["two"], ["two", "two"], ["two", "free"], ["two", 3], ["two", "Bad"], [f"t{i}" for i in range(9)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tt.alias_value(bad)
            with self.assertRaises(ValueError):
                tt.resolve(bad)
        with self.assertRaisesRegex(ValueError, "no template 'gone'"):
            tt.resolve(["two", "gone"])
        self.assertEqual([t.name for t in tt.resolve(None, ["two", "gone", "chat"])], ["two", "chat"])
        self.assertIsNone(tt.resolve(None, ["gone", "lost"]))
        self.assertEqual((tt.unknown(["two", "gone"]), tt.unknown("two"), tt.unknown(None), tt.unknown("free")), (["gone"], [], [], []))
        plan = lora.parse_plan({}, {"m": {"adapters": [], "defaults": {"thinking_template": ["two", "chat"]}}})
        self.assertEqual(dict(plan.aliases["m"].defaults)["thinking_template"], ["two", "chat"])


class Route(Pick):
    ask = Routes.ask

    def test_which_one_would_be_picked_and_a_list_in_a_request(self):
        svc, engine = self.service(at=2)
        engine.go.set()
        svc.lora_plan = lora.parse_plan({}, {"m": {"adapters": [], "defaults": {"thinking_template": ["two", "blue"]}}, "n": {"adapters": []}})
        self.assertEqual({k: v for k, v in thinking.used_by(svc).items()}, {"two": ["m"], "blue": ["m"]})
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for body in ({"message": "Why?", "templates": ["two", "blue"]}, {"messages": USER, "alias": "m"}):
            status, got = self.ask(httpd, "POST", "/v1/thinking/pick", body)
            got = json.loads(got)
            self.assertEqual((status, got["name"], got["p"], got["sure"], got["why"]), (200, "two", 0.9, tp.SURE, None), got)
        for body in ({"message": "Why?"}, {"templates": ["two", "blue"]}, {"message": "Why?", "alias": "n"}, {"message": "Why?", "alias": "x"}, {"message": " ", "templates": ["two", "blue"]},
                     {"message": "Why?", "templates": ["two", "gone"]}):
            self.assertEqual(self.ask(httpd, "POST", "/v1/thinking/pick", body)[0], 400, body)
        self.assertEqual(self.ask(httpd, "DELETE", "/v1/thinking/templates/blue")[0], 409)
        self.assertEqual(len(tp._kept), 0)                                          # a try is not remembered
        for path, req in (("/v1/chat/completions", {"messages": USER, **LIST}), ("/v1/messages", {"messages": USER, "thinking": {"type": "enabled", "budget_tokens": 4000}}),
                          ("/v1/responses", {"input": "Why?", **LIST})):             # by request, and by the alias
            status, body = self.ask(httpd, "POST", path, {"model": "m", "max_tokens": 4096, **req})
            self.assertEqual((status, json.loads(body)["thinking_template"]["picked"]["from"]), (200, ["two", "blue"]), body[:300])
        self.assertEqual(self.ask(httpd, "POST", "/v1/chat/completions", {"model": "m", "messages": USER, "thinking_template": ["two"]})[0], 400)


del Base, Routes                    # their tests run in their own file
