"""/v1/systemone and /v1beta/decisions: schema and limits, the prompt (byte for byte as the reference server writes it),
label tokens, calibration and scoring, hierarchical choice, and the real Service and HTTP handler over a fake engine
that records every request (prompt, mark, label ids) and answers with log probabilities. CPU only."""
import json
import math
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import expert_modes, web_guard
from serve.api import systemone as s1
from serve.api.logprobs import Token
from serve.config import build_parser, load_config_file
from serve.engine import lora
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models import dialect_for
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"

# the reference server's strings (decisions_quickstart.py), written out again here, not imported
REF_CHOICE = ("You are a precise decision engine. Evaluate the input against the criteria and output ONLY the single "
              "option letter. Do not explain.")
REF_NOUL = "You are a precise decision engine. Evaluate whether the statement is true for the input. Output ONLY Yes or No."
REF_SCORE = "You are a precise decision engine. Rate the input using the ordered rubric and output ONLY the single integer score."
REF_BUNDLED = ("You are a precise decision engine. Follow the task instructions exactly and output ONLY the single "
               "requested decision token (letter, Yes/No, or digit).")


class LabelTok(ByteTokenizer):
    """Bytes, with Yes/No in every case and " A".." Z" as single tokens, as a BPE vocabulary has them."""
    WORDS = {w: 1000 + i for i, w in enumerate(f"{c}{w}" for w in ("Yes", "yes", "YES", "No", "no", "NO") for c in ("", " "))}
    WORDS.update({" " + chr(65 + i): 2000 + i for i in range(26)})

    def encode(self, text, parse_special=False, plain=(), cuts=()):
        return [self.WORDS[text]] if text in self.WORDS else super().encode(text, parse_special, plain, cuts)


def letter_of(token_id):
    return chr(token_id) if 65 <= token_id <= 90 else chr(65 + token_id - 2000) if 2000 <= token_id < 2026 else None


def choice(n, **extra):
    return {"type": "choice", "instructions": "Which one?", "criteria": {f"k{i}": f"option {i}" for i in range(n)}, **extra}


class Schema(unittest.TestCase):
    def bad(self, body, why):
        with self.assertRaisesRegex(ValueError, why):
            s1.parse_systemone(body)

    def test_the_quality_mode_of_a_request(self):
        body = {"state": "hi", "questions": {"a": choice(2)}}
        self.assertIsNone(s1.parse_systemone(body).mode)
        self.assertEqual([s1.parse_systemone({**body, "quality_mode": m}).mode for m in ("quality", "performance")], ["quality", "performance"])
        self.assertEqual(s1.parse_decisions_request({"input": [{"type": "text", "text": "hi"}], "questions": body["questions"], "quality_mode": "performance"}).mode, "performance")
        self.bad({**body, "quality_mode": "fast"}, "quality_mode: expected quality, performance")

    def test_the_october_request(self):
        r = s1.parse_systemone({"state": "hi", "questions": {
            "a": choice(2), "b": {"type": "noul", "instructions": "x?"},
            "c": {"type": "score", "instructions": "how?", "criteria": ["low", {"k": "high"}]}}})
        self.assertEqual([q.id for q in r.questions], ["a", "b", "c"])
        self.assertEqual(r.questions[2].keys, ["0", "1"])
        self.assertEqual(r.questions[2].texts[1], '{\n  "k": "high"\n}')
        self.assertEqual(r.parts, [{"type": "text", "text": "hi"}])
        self.assertEqual(s1.parse_systemone({"state": {"a": 1}, "questions": {"b": choice(2)}}).parts[0]["text"],
                         '{\n  "a": 1\n}')

    def test_errors(self):
        q = {"a": choice(2)}
        self.bad({"questions": q}, "state")
        self.bad({"state": None, "questions": q}, "state")
        self.bad({"state": 3, "questions": q}, "text, an object or an array")
        self.bad({"state": "x"}, "questions")
        self.bad({"state": "x", "questions": {}}, "non-empty object")
        self.bad({"state": "x", "questions": q, "stream": True}, "streaming")
        self.bad({"state": "x", "questions": q, "videos": ["data:video/mp4;base64,AA"]}, "videos")
        self.bad({"state": "x", "questions": {"a": {"type": "choice", "instructions": "i"}}}, "questions.a: .*criteria")
        self.bad({"state": "x", "questions": {"a": {"type": "choice", "instructions": "i", "criteria": {"only": None}}}}, "at least 2")
        self.bad({"state": "x", "questions": {"a": {"type": "choice", "instructions": "", "criteria": {"a": 1, "b": 2}}}}, "instructions")
        self.bad({"state": "x", "questions": {"a": {"type": "wat", "instructions": "i"}}}, "one of: choice, score, noul")
        self.bad({"state": "x", "questions": {"a": {"type": "score", "instructions": "i", "criteria": ["only"]}}}, "2 to 10")
        self.bad({"state": "x", "questions": {"a": {"type": "score", "instructions": "i", "criteria": list("abcdefghijk")}}}, "2 to 10")
        self.bad({"state": "x", "questions": {"a": {"type": "noul", "instructions": "i", "criteria": {"maybe": "m"}}}}, "false.*true")
        self.bad({"state": "x", "questions": {"a": {"type": "noul", "instructions": "i", "criteria": ["a"]}}}, "object")

    def test_limits(self):
        many = {f"q{i}": choice(2) for i in range(33)}
        self.bad({"state": "x", "questions": many}, "at most 32 questions")
        self.assertEqual(len(s1.parse_systemone({"state": "x", "questions": dict(list(many.items())[:32])}).questions), 32)
        self.bad({"state": "x", "questions": {"a": choice(256)}}, "too many options")
        self.assertEqual(len(s1.parse_systemone({"state": "x", "questions": {"a": choice(255)}}).questions[0].keys), 255)
        # 256 criteria over the whole request (a noul question counts 2)
        self.bad({"state": "x", "questions": {"a": choice(255), "b": choice(2)}}, "at most 256 criteria")
        s1.parse_systemone({"state": "x", "questions": {"a": choice(254), "b": choice(2)}})
        self.bad({"state": "x", "questions": {"a": choice(255), "b": {"type": "noul", "instructions": "i"}}}, "at most 256 criteria")
        # 4096 bytes: the instructions plus one criterion
        big = {"type": "choice", "instructions": "x" * 4000, "criteria": {"a": "é" * 48, "b": "b"}}   # 4000 + 96 bytes
        s1.parse_systemone({"state": "x", "questions": {"a": big}})
        big["criteria"]["a"] = "é" * 49
        self.bad({"state": "x", "questions": {"a": big}}, "4096 bytes")

    def test_media_and_audio(self):
        png = "data:image/png;base64,AAAA"
        parts = s1.state_parts(["a", {"type": "image_url", "image_url": {"url": png}}, {"k": 1},
                                {"type": "input_image", "image_url": png}], files=[png])
        self.assertEqual([p["type"] for p in parts], ["image_url", "text", "image_url", "text", "input_image"])
        self.assertEqual(parts[3]["text"], '{\n  "k": 1\n}')
        for bad, why in (([{"type": "image_url", "image_url": {"url": "http://x/y.png"}}], "inline data"),
                         ([{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}], "audio"),
                         (["x"], None)):
            if why:
                with self.assertRaisesRegex(ValueError, why):
                    s1.state_parts(bad)
        with self.assertRaisesRegex(ValueError, "audio"):
            s1.state_parts("x", files=["data:audio/wav;base64,AA"])
        with self.assertRaisesRegex(ValueError, "at most 8 media"):
            s1.state_parts([{"type": "image_url", "image_url": {"url": png}}] * 9)
        self.assertEqual(len(s1.state_parts([{"type": "image_url", "image_url": {"url": png}}] * 8)), 8)

    def test_decisions_input(self):
        r = s1.parse_decisions_request({"model": "base", "input": [{"type": "text", "text": "hello"}, {"type": "text", "text": ""},
                                        {"type": "image", "data": "AAAA", "mime_type": "image/png"}],
                                        "questions": {"a": choice(2)}})
        self.assertEqual(r.parts, [{"type": "text", "text": "hello"},
                                   {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
        self.assertTrue(r.beta)
        for body in ({"questions": {"a": choice(2)}}, {"input": [{"type": "audio"}], "questions": {"a": choice(2)}},
                     {"input": [{"type": "image", "data": "A", "mime_type": "text/plain"}], "questions": {"a": choice(2)}}):
            with self.assertRaises(ValueError):
                s1.parse_decisions_request(body)


class Prompts(unittest.TestCase):
    """The question text against format_question_prompt of the reference server."""
    tokens = s1.Tokens(LabelTok())

    def suffix(self, q, system="x"):
        p = s1.prompt_for(system, q, self.tokens)
        return s1.LEAD + p.rest

    def parse(self, q):
        return s1.parse_systemone({"state": "s", "questions": {"q": q}}).questions[0]

    def test_noul(self):
        q = self.parse({"type": "noul", "instructions": "Is it red?"})
        self.assertEqual(self.suffix(q), "\n\nPredicate: Is it red?\n\nRespond with a single word: Yes or No.\nAnswer:")
        both = self.parse({"type": "noul", "instructions": "Is it red?", "criteria": {"true": "red", "false": "blue"}})
        self.assertIn("Predicate: Is it red? (Yes = red; No = blue)\n\n", self.suffix(both))
        self.assertIn("Predicate: Is it red? (Yes = red)\n\n", self.suffix(self.parse(
            {"type": "noul", "instructions": "Is it red?", "criteria": {"true": "red"}})))
        self.assertIn("Predicate: Is it red? (No = blue)\n\n", self.suffix(self.parse(
            {"type": "noul", "instructions": "Is it red?", "criteria": {"false": "blue"}})))

    def test_choice(self):
        q = self.parse({"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Duplicate payment",
                                                                                      "tech": None, "other": "Else"}})
        self.assertEqual(self.suffix(q), "\n\nTask: Which team?\n\nOptions:\nA: Duplicate payment\nB: tech\nC: Else\n\n"
                                         "Answer (single letter A-C):")

    def test_score(self):
        q = self.parse({"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]})
        self.assertEqual(self.suffix(q), "\n\nTask: How urgent?\n\nRubric:\n0: low\n1: mid\n2: high\n\nAnswer (single digit 0-2):")

    def test_system_prompts(self):
        qs = [self.parse(choice(2)), self.parse({"type": "noul", "instructions": "x"}),
              self.parse({"type": "score", "instructions": "x", "criteria": ["a", "b"]})]
        self.assertEqual([s1.system_for([q]) for q in qs], [REF_CHOICE, REF_NOUL, REF_SCORE])
        self.assertEqual(s1.system_for(qs[:2]), REF_BUNDLED)
        self.assertEqual(s1.SYSTEM, {"choice": REF_CHOICE, "noul": REF_NOUL, "score": REF_SCORE, "bundled": REF_BUNDLED})

    def test_label_ids(self):
        ids, labels = self.tokens.labels("choice", 3)
        self.assertEqual([[ids[p] for p in label] for label in labels], [[65, 2000 + 0], [66, 2001], [67, 2002]])
        ids, labels = self.tokens.labels("noul", 2)
        no, yes = ([ids[p] for p in label] for label in labels)
        self.assertEqual(sorted(yes), sorted(LabelTok.WORDS[w] for w in ("Yes", " Yes", "yes", " yes", "YES", " YES")))
        self.assertEqual(sorted(no), sorted(LabelTok.WORDS[w] for w in ("No", " No", "no", " no", "NO", " NO")))
        ids, labels = self.tokens.labels("score", 4)
        self.assertEqual([[ids[p] for p in label] for label in labels], [[48], [49], [50], [51]])   # " 0" is two tokens
        self.assertEqual(len(set(ids)), len(ids))
        ids, _ = self.tokens.labels("choice", 26)
        self.assertEqual(len(ids), 52)


class Scoring(unittest.TestCase):
    tokens = s1.Tokens(LabelTok())
    cal = s1.Calibration(temperature_choice=2.0, temperature_noul=4.0, temperature_score=0.5, noul_yes_bias=0.5,
                         choice_prior_biases={"A": 1.0})

    def prompt(self, kind, n=2):
        ids, labels = self.tokens.labels(kind, n)
        return s1.Prompt("s", "r", ids, labels)

    def test_choice(self):
        p = self.prompt("choice", 3)
        lp = {65: -2.0, 2000: -3.0, 66: -1.5, 2001: -9.0, 67: -4.0, 2002: -4.0}
        la = math.log(math.exp(-2.0) + math.exp(-3.0)) - 1.0           # the prior bias of A
        lb = math.log(math.exp(-1.5) + math.exp(-9.0))
        lc = math.log(2 * math.exp(-4.0))
        z = [math.exp(x / 2.0) for x in (la, lb, lc)]
        got = s1.choice_probs(self.cal, p, lp)
        for g, e in zip(got, z):
            self.assertAlmostEqual(g, e / sum(z), places=12)
        self.assertAlmostEqual(sum(got), 1.0, places=12)

    def test_noul(self):
        p = self.prompt("noul")
        lp = {1000: -1.0, 1002: -2.0, 1006: -0.5}                       # Yes, yes, No (the rest missing: the floor -20)
        yes = math.log(math.exp(-1.0) + math.exp(-2.0) + 4 * math.exp(-20.0)) - 0.5
        no = math.log(math.exp(-0.5) + 5 * math.exp(-20.0))
        want = 1.0 / (1.0 + math.exp((no - yes) / 4.0))
        a = s1.noul_answer(self.cal, p, lp, beta=False)
        self.assertEqual(set(a), {"type", "noul"})
        self.assertAlmostEqual(a["noul"], want, places=12)
        b = s1.noul_answer(self.cal, p, lp, beta=True)
        self.assertAlmostEqual(b["confidence"], max(want, 1 - want), places=12)

    def test_score(self):
        q = s1.parse_systemone({"state": "s", "questions": {"q": {"type": "score", "instructions": "i",
                                                                  "criteria": ["lo", {"m": 1}, "hi"]}}}).questions[0]
        p = self.prompt("score", 3)
        lp = {48: -1.0, 49: -0.5, 50: -3.0}
        w = [math.exp(x / 0.5) for x in (-1.0, -0.5, -3.0)]
        probs = [x / sum(w) for x in w]
        a = s1.score_answer(self.cal, q, p, lp)
        self.assertAlmostEqual(a["score"], sum(i * x for i, x in enumerate(probs)), places=12)
        self.assertAlmostEqual(a["confidence"], max(probs), places=12)
        self.assertEqual(a["legend"], {"0": "lo", "1": {"m": 1}, "2": "hi"})
        self.assertEqual(list(a["probabilities"]), ["0", "1", "2"])
        self.assertAlmostEqual(a["probabilities"]["1"], probs[1], places=12)

    def test_never_invalid(self):
        p = self.prompt("choice", 2)
        for lp in ({}, {65: float("nan"), 66: float("-inf")}, {65: -1e9, 66: -1e9}):
            probs = s1.choice_probs(s1.Calibration(), p, lp)
            self.assertTrue(all(math.isfinite(x) for x in probs))
            self.assertAlmostEqual(sum(probs), 1.0)

    def test_the_probabilities_are_not_rounded(self):
        p = self.prompt("noul")
        a = s1.noul_answer(s1.Calibration(), p, {1000: -0.123456789, 1006: -2.7182818284}, False)
        self.assertNotEqual(a["noul"], round(a["noul"], 6))


def ask_for(targets, calls=None):
    """An `ask` that makes each question's prompt prefer the option whose text is the question's target."""
    def ask(prompt):
        if calls is not None:
            calls.append(prompt)
        lines = [l for l in prompt.rest.split("\n") if len(l) > 3 and l[1:3] == ": "]
        want = next((l[0] for l in lines if l[3:] == targets), None)
        lp = {i: (-0.1 if letter_of(i) == want else -6.0) for i in prompt.ids}
        return s1.Reply(lp, 100, 40)
    return ask


class Hierarchical(unittest.TestCase):
    tokens = s1.Tokens(LabelTok())
    decisions = s1.Decisions("d", {"d": s1.Arm("d", "alias", s1.Calibration(), False)}, 2)

    def go(self, n, target):
        req = s1.parse_systemone({"state": "s", "questions": {"q": choice(n)}})
        calls = []
        res = s1.run(req, self.decisions.arms["d"], self.tokens, self.decisions, ask_for(f"option {target}", calls),
                     threading.Event())
        return res, calls

    def test_the_state_is_marked_only_when_prompts_share_it(self):
        _, calls = self.go(5, 2)                      # one plain choice: one engine prompt
        self.assertEqual([c.mark for c in calls], [False])
        _, calls = self.go(30, 2)                     # two groups, then the final round: all of them share the state
        self.assertTrue(len(calls) >= 3 and all(c.mark for c in calls))

    def test_groups(self):
        self.assertEqual([len(g) for g in s1.groups_of(27)], [14, 13])
        self.assertEqual([len(g) for g in s1.groups_of(77)], [26, 26, 25])
        self.assertEqual([len(g) for g in s1.groups_of(255)], [26] * 5 + [25] * 5)
        self.assertEqual(sum(s1.groups_of(255), []), list(range(255)))

    def test_77_options(self):
        res, calls = self.go(77, 60)
        answer = res.answers["q"]
        self.assertEqual(answer["choice"], "k60")
        self.assertEqual(len(calls), 4)                                   # three groups, then the finalists
        sizes = [sum(1 for l in c.rest.split("\n") if len(l) > 3 and l[1:3] == ": ") for c in calls]
        self.assertEqual(sizes, [26, 26, 25, 24])                         # 77 // 26 -> k = 8 per group
        self.assertEqual((res.input_tokens, res.cached_tokens), (400, 160))
        probs = answer["probabilities"]
        self.assertEqual(list(probs), [f"k{i}" for i in range(77)])
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=12)
        self.assertEqual(answer["confidence"], probs["k60"])
        self.assertEqual(max(probs, key=probs.get), "k60")
        # k24 is a group-1 option below its group's top 8: it keeps its group probability over the 3 groups
        self.assertAlmostEqual(probs["k50"], (1 / 26) / 3, places=12)

    def test_255_options(self):
        res, calls = self.go(255, 200)
        answer = res.answers["q"]
        self.assertEqual(answer["choice"], "k200")
        self.assertEqual(len(calls), 11)
        self.assertEqual(sum(1 for l in calls[-1].rest.split("\n") if len(l) > 3 and l[1:3] == ": "), 20)   # k = 2 of 10 groups
        self.assertEqual(len(answer["probabilities"]), 255)
        self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0, places=12)

    def test_the_prompts_of_one_question_share_system_and_label_tokens(self):
        _, calls = self.go(77, 3)
        self.assertEqual({c.system for c in calls}, {s1.SYSTEM["choice"]})

    def test_the_first_prompt_goes_alone(self):
        order, lock = [], threading.Lock()

        def ask(prompt):
            with lock:
                order.append(("start", prompt.rest))
            time.sleep(0.03)
            with lock:
                order.append(("end", prompt.rest))
            return s1.Reply({i: -1.0 for i in prompt.ids}, 10, 0)
        req = s1.parse_systemone({"state": "s", "questions": {f"q{i}": choice(2) for i in range(5)}})
        s1.run(req, self.decisions.arms["d"], self.tokens, self.decisions, ask, threading.Event())
        self.assertEqual([o[0] for o in order[:2]], ["start", "end"])        # the first ends before another starts
        self.assertEqual(len(order), 10)

    def test_an_engine_that_reads_in_passes_gets_them_all_at_once(self):
        together, seen = threading.Barrier(5), []

        def ask(prompt):
            together.wait(5)                     # broken unless all five are on their way
            seen.append(prompt.mark)
            return s1.Reply({i: -1.0 for i in prompt.ids}, 10, 0)
        req = s1.parse_systemone({"state": "s", "questions": {f"q{i}": choice(2) for i in range(5)}})
        with patch.object(self.decisions, "gate", s1.Gate(8)), patch.object(self.decisions, "max_slots", 8):
            got = s1.run(req, self.decisions.arms["d"], self.tokens, self.decisions, ask, threading.Event(), True)
        self.assertEqual((len(got.answers), seen), (5, [True] * 5))
        engine = SimpleNamespace(info={"decision_batch": 16})
        text, picture = [{"type": "text", "text": "s"}], [{"type": "image_url"}]
        self.assertTrue(s1.in_passes(engine, {}, {}, text))
        for other in ((SimpleNamespace(info={}), {}, {}, text), (SimpleNamespace(), {}, {}, text), (engine, {"packs": ()}, {"_experts": "code"}, text),
                      (engine, {"packs": "x"}, {}, text), (engine, {}, {}, picture), (engine, {}, {}, [{"type": "text", "text": "s" * 8193}])):
            self.assertFalse(s1.in_passes(*other))

    def test_a_failure_cancels_the_rest(self):
        cancel = threading.Event()

        def ask(prompt):
            raise RuntimeError("engine fell over")
        req = s1.parse_systemone({"state": "s", "questions": {"q": choice(2)}})
        with self.assertRaisesRegex(RuntimeError, "fell over"):
            s1.run(req, self.decisions.arms["d"], self.tokens, self.decisions, ask, cancel)
        self.assertTrue(cancel.is_set())

    def test_gate_is_first_come_first_served_and_leaves_on_cancel(self):
        gate, order, hold = s1.Gate(1), [], threading.Event()
        entered = threading.Event()

        def first():
            with gate.slot(threading.Event()):
                entered.set()
                hold.wait(2)

        def waiter(name):
            with gate.slot(threading.Event()):
                order.append(name)
        t0 = threading.Thread(target=first)
        t0.start()
        entered.wait(2)
        ts = []
        for name in "abc":
            ts.append(threading.Thread(target=waiter, args=(name,)))
            ts[-1].start()
            time.sleep(0.05)
        gone = threading.Event()
        err = []

        def leaver():
            try:
                with gate.slot(gone):
                    err.append("ran")
            except s1.Cancelled:
                err.append("cancelled")
        tl = threading.Thread(target=leaver)
        tl.start()
        time.sleep(0.05)
        gone.set()
        tl.join(2)
        hold.set()
        for t in [t0, *ts]:
            t.join(2)
        self.assertEqual(order, ["a", "b", "c"])
        self.assertEqual(err, ["cancelled"])


    def hold_gate(self, n, cap):
        """A gate with `n` requests in flight (held until `release` is set) and `cap` waiting: (gate, release, waiters' order)."""
        gate, release, order, threads = s1.Gate(n, cap), threading.Event(), [], []
        entered = threading.Barrier(n + 1)

        def runner():
            with gate.slot(threading.Event(), True):
                entered.wait(2)
                release.wait(5)

        def waiter(name):
            with gate.slot(threading.Event(), True):
                order.append(name)
        for _ in range(n):
            threads.append(threading.Thread(target=runner))
            threads[-1].start()
        entered.wait(2)
        for name in range(cap):
            threads.append(threading.Thread(target=waiter, args=(name,)))
            threads[-1].start()
            time.sleep(0.05)
        self.addCleanup(release.set)
        return gate, release, order, threads

    def test_a_full_queue_refuses_the_next_call_and_the_waiting_ones_finish_in_order(self):
        gate, release, order, threads = self.hold_gate(2, 3)
        self.assertEqual((gate.running, len(gate.queue)), (2, 3))
        with self.assertRaises(s1.Busy) as refused:
            with gate.slot(threading.Event(), True):
                self.fail("ran")
        self.assertGreaterEqual(refused.exception.retry_after, 1)
        self.assertIsInstance(refused.exception.retry_after, int)
        self.assertEqual(len(gate.queue), 3)                                  # the refused one never queued
        with gate.slot(threading.Event()):                                     # the rest of an admitted call is not refused
            pass
        release.set()
        for t in threads:
            t.join(3)
        self.assertEqual(order, [0, 1, 2])

    def test_a_cancelled_waiter_gives_its_place_back(self):
        gate, release, order, threads = self.hold_gate(1, 0)                   # one runs, nobody waits
        gate.cap = 1
        gone, err = threading.Event(), []

        def leaver():
            try:
                with gate.slot(gone):
                    err.append("ran")
            except s1.Cancelled:
                err.append("cancelled")
        t = threading.Thread(target=leaver)
        t.start()
        time.sleep(0.1)
        with self.assertRaises(s1.Busy):                                       # one waits: the cap of 1 is reached
            with gate.slot(threading.Event(), True):
                pass
        gone.set()
        t.join(2)
        self.assertEqual((err, len(gate.queue)), (["cancelled"], 0))
        got = []

        def late():
            with gate.slot(threading.Event(), True):
                got.append("ran")
        t = threading.Thread(target=late)
        t.start()
        time.sleep(0.1)
        self.assertEqual((len(gate.queue), got), (1, []))                      # queued now, not refused
        release.set()
        t.join(3)
        self.assertEqual(got, ["ran"])

    def test_an_idle_gate_never_refuses(self):
        gate = s1.Gate(2, 1)
        for _ in range(5):
            with gate.slot(threading.Event(), True):
                with gate.slot(threading.Event(), True):                      # both in flight, nobody waits: no refusal
                    pass
        self.assertEqual(s1.Gate(1).cap, None)
        gate = s1.Gate(1)                                                      # no cap: never refused
        gate.queue.extend(object() for _ in range(100))
        gate.running = 1
        self.assertIsNone(gate.cap)
        self.assertEqual(s1.parse_decisions("t", {"arms": {"d": {"alias": "a"}}, "max_slots": 5}, {"a"}).gate.cap, 5)

    def test_no_bridge_timeout_is_shorter_than_the_longest_wait_a_refusal_promises(self):
        from serve.engine import process
        self.assertGreater(process.ENGINE_SILENCE_S, s1.RETRY_MAX_S)           # the watchdog on a decision's block outlasts any queue
        gate = s1.Gate(1, 1)
        self.assertEqual(gate.cap, 1)                                          # a waiter has no timeout of its own (see Gate.slot)

    def test_retry_after_is_the_queue_over_the_recent_rate(self):
        gate, now = s1.Gate(2, 16), 1000.0
        with patch.object(s1.time, "monotonic", lambda: now):
            gate.queue.extend(object() for _ in range(16))
            self.assertEqual(gate.retry_after(), 6)                            # no completions: 3 a second, 16 waiting
            gate.done.extend(now - i * 0.5 for i in range(20))                 # 20 in the last 10 s: 2 a second
            self.assertEqual(gate.retry_after(), 8)
            gate.done.extend(now - 0.1 * i for i in range(100))                # 100 more in the last 10 s: 12 a second
            self.assertEqual(gate.retry_after(), 2)                            # ceil(16 / 12)
            gate.done.clear()
            gate.done.extend(now - 20 - i for i in range(50))                  # all older than the window: the default again
            self.assertEqual(gate.retry_after(), 6)
            gate.queue.clear()
            self.assertEqual(gate.retry_after(), 1)                            # at least one second
            gate.queue.extend(object() for _ in range(1000))
            gate.done.extend(now - 9.9 for _ in range(2))                      # 0.2 a second: 5000 s, at most a minute
            self.assertEqual(gate.retry_after(), 60)


class Config(unittest.TestCase):
    aliases = {"qwen4-35b-base": [], "qwen4-decision-system15": ["x"], "qwen4-decision-system1": ["y"]}
    block = {"default": "system-1.5", "max_slots": 2, "arms": {
        "base": {"alias": "qwen4-35b-base", "calibration": {"temperature_choice": 2.15, "temperature_noul": 6.0,
                                                            "temperature_score": 2.9, "noul_yes_bias": 0.0,
                                                            "choice_prior_biases": {}}},
        "system-1.5": {"alias": "qwen4-decision-system15", "calibration": {"temperature_choice": 1.2}},
        "system1": {"alias": "qwen4-decision-system1"}}}

    def test_valid(self):
        d = s1.parse_decisions("m", self.block, self.aliases)
        self.assertEqual((d.default, d.max_slots, d.own_slot), ("system-1.5", 2, False))
        self.assertTrue(s1.parse_decisions("t", {"arms": {"d": {"alias": "a"}}, "own_slot": True}, {"a"}).own_slot)
        self.assertEqual(d.arms["base"].calibration.temperature_noul, 6.0)
        self.assertEqual(d.arms["system-1.5"].calibration.temperature_noul, 1.0)
        self.assertEqual([a.calibrated for a in d.arms.values()], [True, True, False])
        self.assertEqual(d.arm(None).name, "system-1.5")
        self.assertEqual(d.arm("qwen4-decision-system1").name, "system1")
        self.assertEqual(d.arm("base").alias, "qwen4-35b-base")
        with self.assertRaisesRegex(ValueError, "unknown decision model 'nope'"):
            d.arm("nope")

    def test_named_errors(self):
        def broken(change, why):
            block = json.loads(json.dumps(self.block))
            change(block)
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                s1.parse_decisions("m.decisions", block, self.aliases)
        broken(lambda b: b.update(extra=1), r"m\.decisions\.extra: not a decisions key")
        broken(lambda b: b.update(default="nope"), r"m\.decisions\.default: 'nope'")
        broken(lambda b: b.update(max_slots=0), r"max_slots: a whole number of 1 or more")
        broken(lambda b: b.update(own_slot=1), r"own_slot: true or false")
        broken(lambda b: b.update(arms={}), r"arms: an object of at least one arm")
        broken(lambda b: b["arms"]["base"].update(alias="ghost"), r"arms\.base\.alias: 'ghost' is not an alias")
        broken(lambda b: b["arms"]["base"].update(extra=1), r"arms\.base\.extra: not an arm key")
        broken(lambda b: b["arms"]["base"]["calibration"].update(temperature_choice=0), r"temperature_choice: a temperature above 0")
        broken(lambda b: b["arms"]["base"]["calibration"].update(noul_yes_bias="a"), r"noul_yes_bias: a number")
        broken(lambda b: b["arms"]["base"]["calibration"].update(choice_prior_biases={"a": 1}), r"choice_prior_biases\.a")
        broken(lambda b: b["arms"]["base"]["calibration"].update(knob=1), r"calibration\.knob: not a calibration key")

    def test_config_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "serve.json"
            entry = {"model": "m.basalt", "alias": "qwen4-35b-base",
                     "adapters": {"x": {"kind": "lora", "path": "x"}, "y": {"kind": "lora", "path": "y"}},
                     "aliases": self.aliases, "decisions": self.block}
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            got = load_config_file(str(cfg), build_parser()).models[0]
            self.assertEqual(got.decisions.default, "system-1.5")
            self.assertNotIn("--decisions", got.own_words + got.shared_words)
            self.assertEqual(got.own_words, ["--decision-batch", "2"])             # max_slots 2: the engine's pass takes up to 2
            for slots, want in ((16, "16"), (40, "16"), (1, "1")):               # at most the engine's 16
                entry["decisions"] = dict(self.block, max_slots=slots)
                cfg.write_text(json.dumps({"version": 2, "engine": {"spec": 8}, "models": [entry]}))
                got = load_config_file(str(cfg), build_parser()).models[0]
                self.assertEqual(got.own_words, ["--decision-batch", want])
                self.assertEqual(got.shared_words, ["--spec", "8"])
            entry.pop("decisions")                                                # no decisions block: no flag
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            got = load_config_file(str(cfg), build_parser()).models[0]
            self.assertEqual(got.own_words + got.shared_words, [])
            entry["decisions"] = self.block
            entry["decisions"] = dict(self.block, default="gone")
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            with self.assertRaisesRegex(ValueError, r"models\[0\]\.decisions\.default: 'gone'"):
                load_config_file(str(cfg), build_parser())


class FakeEngine(MockEngine):
    """Answers every decision with log probabilities for the asked ids and records each request."""
    takes_text = True

    def __init__(self, tok, delay=0.0, text=True, lora_info="d15:r,d1:r"):
        super().__init__(tok, "x", batch=4)
        self.delay, self.calls, self.now, self.peak, self.lock = delay, [], 0, 0, threading.Lock()
        self.takes_text = text
        self.info = {"text_prompt": 1 if text else 0, "lora": lora_info}
        self.pick = lambda ids: {i: -0.1 if letter_of(i) == "B" else -4.0 for i in ids}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        text = ids if isinstance(ids, PromptText) else None
        entry = {"text": text.text if text else None, "cuts": text.byte_cuts() if text else None,
                 "ids": None if text else list(ids), "sampling": dict(sampling), "kw": kw, "max_new": max_new,
                 "start": time.monotonic(), "slot": None}
        with self.lock:
            self.calls.append(entry)
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            time.sleep(self.delay)
            n = len(text.ids()) if text else len(ids)
            if text:
                text.set_counted(n, 1)
            entry["end"] = time.monotonic()
            self.last = {"reused": 7, "prompt_tokens": n, "finish": "length", "prompt_ms": 41.5, "decode_ms": 11.0}
            lp = self.pick(sampling["_lpids"])
            pick = Token(max(lp, key=lp.get))
            pick.lp = (max(lp.values()), [(i, lp[i]) for i in sampling["_lpids"]])
            yield pick
        finally:
            with self.lock:
                self.now -= 1


class Http(unittest.TestCase):
    PLAN = lora.parse_plan({"d15": {"kind": "lora", "path": "a"}, "d1": {"kind": "lora", "path": "b"}},
                           {"q-base": [], "qwen4-decision-system15": {"adapters": ["d15"], "hidden": True},
                            "qwen4-decision-system1": {"adapters": ["d1"], "hidden": True}})
    BLOCK = {"default": "system-1.5", "max_slots": 2, "arms": {
        "base": {"alias": "q-base", "calibration": {"temperature_choice": 2.0, "temperature_noul": 2.0, "temperature_score": 2.0}},
        "system-1.5": {"alias": "qwen4-decision-system15", "calibration": {"temperature_choice": 1.0}},
        "system1": {"alias": "qwen4-decision-system1"}}}

    def start(self, delay=0.0, text=True, block="default", lora_info="d15:r,d1:r", dialect=None, engine=None):
        self.engine = engine or FakeEngine(LabelTok(), delay, text, lora_info)
        template = ChatTemplate.from_file(TEMPLATE)
        if dialect:
            src = TEMPLATE.read_text()
            dialect = dialect_for("qwen4exp", src, "qwen4")
            template = dialect.template(src)
        self.svc = Service(self.engine, LabelTok(), template, model_name="q-base", dialect=dialect)
        self.svc.lora_plan, self.svc.lora_kv = self.PLAN, {}
        if block == "default":
            block = self.BLOCK
        self.svc.decisions = s1.parse_decisions("t", block, self.PLAN.aliases) if block else None
        with patch("serve.router.Router.start_telemetry"):
            self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.load(r), dict(r.headers)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e), dict(e.headers)

    QUESTIONS = {
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"a": "first", "b": "second", "c": "third"}},
        "refund": {"type": "noul", "instructions": "Is a refund asked?"},
        "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]}}

    def test_systemone_answers_headers_and_usage(self):
        self.start()
        code, body, headers = self.post("/v1/systemone", {"state": "I was charged twice.", "questions": self.QUESTIONS})
        self.assertEqual(code, 200, body)
        self.assertEqual(headers["X-Decision-Backend"], "qwen4-logprob-v1")
        self.assertEqual((headers["X-Decision-Model"], headers["X-Decision-Calibrated"]), ("system-1.5", "true"))
        a = body["answers"]
        self.assertEqual(list(a), ["team", "refund", "urgency"])
        self.assertEqual(a["team"]["choice"], "b")                          # the fake prefers the letter B
        self.assertEqual(set(a["team"]), {"type", "choice", "probabilities", "confidence"})
        self.assertEqual(list(a["team"]["probabilities"]), ["a", "b", "c"])
        self.assertEqual(set(a["refund"]), {"type", "noul"})
        self.assertEqual(set(a["urgency"]), {"type", "score", "legend", "probabilities", "confidence"})
        usage = body["usage"]
        self.assertEqual((usage["output_tokens"], usage["cached_tokens"]), (0, 21))      # 3 prompts, 7 reused each
        self.assertEqual(usage["input_tokens"], sum(len(PromptText.ids(PromptText(LabelTok(), c["text"]))) for c in self.engine.calls))
        self.assertEqual(len(self.engine.calls), 3)
        row = self.svc.monitor.snapshot()["requests"][0]                    # it is on the Requests page, with its answers
        self.assertEqual((row["kind"], row["model"], row["asked"]), ("decision", "qwen4-decision-system15", "Which team? (+2 more)"))
        self.assertEqual(json.loads(self.svc.monitor.snapshot(row["id"])["response"])["answers"], a)

    def test_a_full_decision_queue_answers_503_with_retry_after_at_once(self):
        self.start(delay=0.6)                                        # max_slots 2: two in flight, two may wait
        one = {"refund": self.QUESTIONS["refund"]}
        out, began = [], time.monotonic()

        def call(i):
            t0 = time.monotonic()
            out.append((i, *self.post("/v1/systemone", {"state": f"state {i}", "questions": one}), time.monotonic() - t0))
        threads = []
        for i in range(6):
            threads.append(threading.Thread(target=call, args=(i,)))
            threads[-1].start()
            time.sleep(0.05)                                         # in this order: the first four are admitted
        for t in threads:
            t.join(20)
        by = {i: (code, body, headers, took) for i, code, body, headers, took in out}
        self.assertEqual(sorted(i for i, v in by.items() if v[0] == 200), [0, 1, 2, 3])
        for i in (4, 5):
            code, body, headers, took = by[i]
            self.assertEqual(code, 503, body)
            self.assertEqual(body["error"]["type"], "server_error")
            self.assertIn("try again in", body["error"]["message"])
            self.assertTrue(headers["Retry-After"].isdigit() and int(headers["Retry-After"]) >= 1, headers)
            self.assertLess(took, 0.4)                               # at once: well before a decision of 0.6 s ends
        self.assertEqual(self.engine.peak, 2)                        # never more than max_slots in flight
        self.assertEqual(len(self.engine.calls), 4)                  # the refused two never reached the engine
        starts = [c["start"] for c in sorted(self.engine.calls, key=lambda c: c["start"])]
        self.assertEqual(starts, sorted(starts))                     # the waiting ones ran after the two in flight
        code, body, _ = self.post("/v1/systemone", {"state": "again", "questions": one})
        self.assertEqual(code, 200, body)                            # the queue drained: the same call is served

    def test_a_decision_queue_that_is_not_full_never_refuses(self):
        self.start(delay=0.05)
        one = {"refund": self.QUESTIONS["refund"]}
        for i in range(4):                                           # one after another: nothing waits
            code, body, _ = self.post("/v1beta/decisions", {"input": [{"type": "text", "text": f"s{i}"}], "questions": one})
            self.assertEqual(code, 200, body)

    def test_server_timing_header_carries_the_engines_figures(self):
        self.start()
        one = {"team": self.QUESTIONS["team"]}
        for path, body in (("/v1/systemone", {"state": "I was charged twice.", "questions": one}),
                           ("/v1beta/decisions", {"input": [{"type": "text", "text": "I was charged twice."}], "questions": one})):
            code, out, headers = self.post(path, body)
            self.assertEqual(code, 200, out)
            fields = dict(item.split(";dur=") for item in headers["Server-Timing"].split(", "))
            self.assertEqual(list(fields), ["parse", "queue", "prefill", "pick", "wire", "post"])
            self.assertEqual((float(fields["prefill"]), float(fields["pick"])), (41.5, 11.0))   # the engine's own, one request
            self.assertTrue(all(float(v) >= 0.0 for v in fields.values()), fields)

    def test_server_timing_of_several_requests_is_the_first_and_the_slowest_later_one(self):
        self.start()
        code, out, headers = self.post("/v1/systemone", {"state": "I was charged twice.", "questions": self.QUESTIONS})
        self.assertEqual(code, 200, out)
        fields = dict(item.split(";dur=") for item in headers["Server-Timing"].split(", "))
        self.assertEqual((float(fields["prefill"]), float(fields["pick"])), (83.0, 22.0))   # two requests on the path, not three

    def test_a_decision_keeps_no_conversation_and_takes_no_turn_checkpoint(self):
        self.start()
        code, body, _ = self.post("/v1/systemone", {"state": "I was charged twice.", "questions": self.QUESTIONS})
        self.assertEqual(code, 200, body)
        for c in self.engine.calls:
            self.assertEqual((c["sampling"]["_wread"], c["sampling"]["_turn"], c["sampling"]["_keep"]), (0, 0, 0))

    def test_a_call_with_one_engine_prompt_marks_the_end_of_the_system_turn(self):
        """No state to share: the mark is where the user turn starts, the same for every state of one system text."""
        self.start(dialect=True)
        prefixes = set()
        for state in ("I was charged twice.", "A different state, much longer than the first one."):
            self.engine.calls.clear()
            code, body, _ = self.post("/v1/systemone", {"state": state, "questions": {"refund": self.QUESTIONS["refund"]}})
            self.assertEqual(code, 200, body)
            self.assertEqual(len(self.engine.calls), 1)
            c = self.engine.calls[0]
            text, mark = c["text"].encode("utf-8"), c["sampling"]["_mark"]
            self.assertIn(mark, c["cuts"])
            self.assertTrue(text[:mark].endswith(f"<|im_start|>system\n{s1.SYSTEM['noul']}<|im_end|>\n".encode()), text[:mark])
            self.assertTrue(text[mark:].startswith(b"<|im_start|>user\n" + state.encode()))
            self.assertEqual((c["sampling"]["_turn"], c["sampling"]["_keep"]), (0, 0))
            prefixes.add(text[:mark])
        self.assertEqual(len(prefixes), 1)

    def test_the_system_mark_of_each_type_and_of_the_bundled_prompt(self):
        self.start(dialect=True)
        from serve.frontend import openai_to_messages
        for kind, system in s1.SYSTEM.items():
            with self.subTest(kind=kind):
                req = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": [
                    {"type": "text", "text": "state"}, {"type": "text", "text": s1.LEAD}, {"type": "text", "text": "Task: t"}]}],
                    "chat_template_kwargs": {"reasoning_effort": "off"}}
                messages, _, kwargs = openai_to_messages(req)
                prompt, _, _ = self.svc.prepare(messages, None, kwargs, 1)
                mark = self.svc._decision_system_mark(prompt, system, messages, kwargs)
                head = prompt.body.encode("utf-8")[:mark].decode()
                self.assertEqual(head, f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                                       f"<|im_start|>system\n{system}<|im_end|>\n")
                self.assertIn(mark, prompt.byte_cuts())
                self.assertIsNone(self.svc._decision_system_mark(prompt, "not the system text", messages, kwargs))
                # the id prompt: the token index of the same place, the tokens before it those of the head alone
                ids = prompt.ids()
                n = self.svc._decision_system_mark(ids, system, messages, kwargs)
                self.assertEqual(LabelTok().decode(ids[:n]), head)
                self.assertEqual(ids[:n], LabelTok().encode(head, parse_special=True))

    def test_the_system_mark_of_a_prompt_with_an_image(self):
        self.start(text=False, dialect=True)
        from serve.frontend import openai_to_messages
        req = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": s1.LEAD}, {"type": "text", "text": "Task: t"}]}],
            "chat_template_kwargs": {"reasoning_effort": "off"}}
        messages, _, kwargs = openai_to_messages(req)
        ids = self.svc._expand_images(self.svc.encode_prompt(messages, None, kwargs), [5])
        n = self.svc._decision_system_mark(ids, "S", messages, kwargs)
        self.assertTrue(LabelTok().decode(ids[:n]).endswith("<|im_start|>system\nS<|im_end|>\n"))
        self.assertTrue(LabelTok().decode(ids[n:]).startswith("<|im_start|>user\n<|vision_start|>"))

    def test_a_decision_sends_its_affinity_key(self):
        self.start(dialect=True)
        for model, mask in (("system-1.5", 1), ("system1", 2), ("base", 0)):
            self.engine.calls.clear()
            code, _, _ = self.post("/v1/systemone", {"state": "x", "model": model, "questions": {"r": self.QUESTIONS["refund"]}})
            self.assertEqual(code, 200)
            self.assertEqual(self.engine.calls[0]["sampling"]["_affinity"], (mask, s1.SYSTEM["noul"]), model)

    def test_the_prompt_is_the_reference_format_and_the_state_is_shared(self):
        self.start(dialect=True)
        code, body, _ = self.post("/v1/systemone", {"state": "I was charged twice.", "questions": self.QUESTIONS})
        self.assertEqual(code, 200, body)
        calls = sorted(self.engine.calls, key=lambda c: c["start"])
        first = calls[0]["text"]
        self.assertTrue(first.endswith("<|im_start|>assistant\n<think></think>"), first[-60:])
        self.assertIn("<|im_start|>user\nI was charged twice.\n\n", first)
        self.assertIn(f"<|im_start|>system\n{s1.SYSTEM['bundled']}<|im_end|>", first)       # three questions: the bundled one
        marks = set()
        for c in calls:
            text = c["text"].encode("utf-8")
            mark = c["sampling"]["_mark"]
            marks.add(text[:mark])
            self.assertIn(mark, c["cuts"])                                 # a cut of the prompt: a token boundary
            self.assertTrue(text[:mark].endswith(b"I was charged twice.\n\n"))
            self.assertTrue(text[mark:].startswith((b"Task:", b"Predicate:")))
            self.assertEqual(c["sampling"]["temperature"], 0.0)
            self.assertEqual(c["max_new"], 1)
            self.assertNotIn("_grammar", c["sampling"])
        self.assertEqual(len(marks), 1)                                    # byte for byte the same prefix
        self.assertEqual(len({tuple(c["sampling"]["_lpids"]) for c in calls}), 3)    # choice, noul and score id sets

    def test_one_question_has_its_own_system_prompt(self):
        self.start(dialect=True)
        code, _, _ = self.post("/v1/systemone", {"state": "x", "questions": {"r": self.QUESTIONS["refund"]}})
        self.assertEqual(code, 200)
        self.assertIn(f"<|im_start|>system\n{s1.SYSTEM['noul']}<|im_end|>", self.engine.calls[0]["text"])

    def test_the_first_request_reads_the_state_alone(self):
        self.start(delay=0.05)
        questions = {f"q{i}": self.QUESTIONS["team"] for i in range(5)}
        code, _, _ = self.post("/v1/systemone", {"state": "x", "questions": questions})
        self.assertEqual(code, 200)
        calls = sorted(self.engine.calls, key=lambda c: c["start"])
        self.assertLessEqual(calls[0]["end"], min(c["start"] for c in calls[1:]))
        self.assertEqual(self.engine.peak, 2)                              # then max_slots at a time

    def test_the_slot_cap_is_bridge_wide(self):
        self.start(delay=0.05)
        questions = {f"q{i}": self.QUESTIONS["team"] for i in range(4)}
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.post("/v1/systemone", {"state": "x", "questions": questions})[0]))
                   for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual(results, [200] * 3)
        self.assertEqual(len(self.engine.calls), 12)
        self.assertLessEqual(self.engine.peak, 2)

    def test_the_id_prompt_mark_is_a_token_index(self):
        self.start(text=False, dialect=True)
        code, body, _ = self.post("/v1/systemone", {"state": "abc", "questions": {"t": self.QUESTIONS["team"], "n": self.QUESTIONS["refund"]}})
        self.assertEqual(code, 200, body)
        tok = LabelTok()
        for c in self.engine.calls:
            mark = c["sampling"]["_mark"]
            self.assertTrue(tok.decode(c["ids"][:mark]).endswith("abc\n\n"))
            self.assertTrue(tok.decode(c["ids"][mark:]).startswith(("Task:", "Predicate:")))
        self.assertEqual(len({tuple(c["ids"][:c["sampling"]["_mark"]]) for c in self.engine.calls}), 1)

    def test_the_mark_of_a_prompt_with_an_image(self):
        from serve.frontend import openai_to_messages
        self.start(text=False, dialect=True)
        req = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [
            {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "\n\n"}, {"type": "text", "text": "Task: t"}]}],
            "chat_template_kwargs": {"reasoning_effort": "off"}}
        messages, _, kwargs = openai_to_messages(req)
        ids = self.svc._expand_images(self.svc.encode_prompt(messages, None, kwargs), [5])      # the image is 5 rows
        mark = self.svc._decision_token_mark(ids, "Task: t", messages, kwargs)
        tok = LabelTok()
        self.assertTrue(tok.decode(ids[:mark]).endswith("<|vision_end|>\n\n"))
        self.assertEqual(tok.decode(ids[:mark]).count("<|image_pad|>"), 5)
        self.assertTrue(tok.decode(ids[mark:]).startswith("Task: t"))
        self.assertIsNone(self.svc._decision_token_mark(ids, "never written", messages, kwargs))

    def test_every_question_after_the_first_restores_the_checkpointed_state(self):
        """The mock engine's `mark=` as the engine keeps it: one checkpoint (the state), the later questions reuse all of it."""
        for text in (True, False):
            with self.subTest(text_prompt=text):
                engine = MockEngine(LabelTok(), "x", batch=4)
                engine.takes_text = text
                self.start(dialect=True, engine=engine)
                questions = {**self.QUESTIONS, "more": choice(40)}               # a hierarchical one too: 2 groups, then 1
                code, body, _ = self.post("/v1/systemone", {"state": "I was charged twice.", "model": "base",
                                                        "questions": questions})       # the mock takes no `lora=`: the base arm
                self.assertEqual(code, 200, body)
                self.assertEqual(len(engine.requests), 6)
                self.assertEqual(len(engine.checkpoints), 1)                       # the same state, token for token
                state = len(engine.checkpoints[0])
                self.assertEqual(engine.reused[0], 0)
                self.assertEqual(engine.reused[1:], [state] * 5)
                self.assertTrue(LabelTok().decode(list(engine.checkpoints[0])).endswith("I was charged twice.\n\n"))

    def test_model_selection(self):
        self.start()
        q = {"state": "x", "questions": {"t": self.QUESTIONS["team"]}}
        seen = {}
        for model, arm, mask in ((None, "system-1.5", 1), ("base", "base", None), ("system1", "system1", 2),
                                 ("system-1.5", "system-1.5", 1), ("qwen4-decision-system1", "system1", 2), ("q-base", "base", None)):
            self.engine.calls.clear()
            code, body, headers = self.post("/v1/systemone", dict(q, **({"model": model} if model else {})))
            self.assertEqual(code, 200, (model, body))
            self.assertEqual(headers["X-Decision-Model"], arm)
            kw = self.engine.calls[0]["kw"]
            self.assertEqual(kw.get("lora"), mask, model)
            seen[arm] = headers["X-Decision-Calibrated"]
        self.assertEqual(seen, {"system-1.5": "true", "base": "true", "system1": "false"})
        code, body, _ = self.post("/v1/systemone", dict(q, model="gpt-9"))
        self.assertEqual(code, 400)
        self.assertIn("unknown decision model 'gpt-9'", body["error"]["message"])

    def with_aliases(self, **start):
        """The server with aliases that are no arms: a LoRA, a LoRA with a weight and a list of experts, and one without its adapter."""
        self.start(**{"lora_info": "d15:r,d1:r,dx:-", **start})
        more = [lora.Alias("tone", ("d1",)), lora.Alias("judge", ("d1",), weights=(("d1", 0.5),), defaults=(("expert_mode", "few"), ("quality_mode", "performance"), ("temperature", 0.7), ("adaptive_k", 12))),
                lora.Alias("whole", (), defaults=(("expert_mode", "few"), ("expert_reads", "full"))), lora.Alias("gone-list", (), defaults=(("expert_mode", "lost"),)),
                lora.Alias("broken", ("dx",)), lora.Alias("base", ("d15",)), lora.Alias("secret", (), hidden=True)]
        plan = lora.parse_plan({"d15": {"kind": "lora", "path": "a"}, "d1": {"kind": "lora", "path": "b"}, "dx": {"kind": "lora", "path": "c"}},
                               {"q-base": [], "qwen4-decision-system15": ["d15"], "qwen4-decision-system1": ["d1"]})
        plan.aliases.update({a.name: a for a in more})
        self.svc.lora_plan = plan
        ready = []

        def digest(mode):
            if mode != "few":
                raise ValueError(f"expert_mode: no list {mode!r} on this server")
            return "00ff"
        lists = patch.object(expert_modes, "LIBRARY", SimpleNamespace(digest=digest, ready=ready.append))
        lists.start()
        self.addCleanup(lists.stop)
        return ready

    ONE = {"state": "x", "questions": {"t": {"type": "noul", "instructions": "Is it?"}}}

    def test_any_alias_decides_with_its_weights_and_its_experts(self):
        ready = self.with_aliases()
        for model, lora_mask, experts in (("tone", 2, None), ("judge", 2, "00ff"), ("whole", None, None), ("secret", None, None)):
            self.engine.calls.clear()
            code, body, headers = self.post("/v1/systemone", {**self.ONE, "model": model})
            self.assertEqual(code, 200, body)
            self.assertEqual((headers["X-Decision-Model"], headers["X-Decision-Calibrated"]), (model, "false"))
            call = self.engine.calls[0]
            self.assertEqual((call["kw"].get("lora"), call["sampling"].get("_experts")), (lora_mask, experts), model)
            self.assertEqual({"quality_mode", "adaptive_k"} & set(call["sampling"]), set())       # its replies' defaults
            self.assertEqual(call["sampling"]["temperature"], 0.0)
            prompts = {c["text"] for c in self.engine.calls}
            self.post("/v1/systemone", {**self.ONE, "model": "system1"})
            self.assertEqual({self.engine.calls[-1]["text"]}, prompts)                            # the arms' prompt, byte for byte
        self.assertEqual(ready, ["00ff"])
        self.engine.calls.clear()
        self.assertEqual(self.post("/v1beta/decisions", {"model": "judge", "input": [{"type": "text", "text": "x"}], "questions": self.ONE["questions"], "quality_mode": "quality"})[1]["model"], "judge")
        call = self.engine.calls[0]
        self.assertEqual((call["sampling"]["quality_mode"], call["kw"]["lweights"]), ("quality", ((1, 0.5),)))

    def test_an_arms_alias_says_how_often_the_repeated_layers_run(self):
        self.with_aliases()
        self.svc.lora_plan.aliases["q-base"] = lora.Alias("q-base", (), hidden=True, defaults=(("layer_runs", 1),))
        sent = []
        for made in (3, 1, 0):                                   # a model whose layers repeat three times; once; none that repeat
            self.engine.info["runs"] = made
            self.engine.calls.clear()
            code, body, _ = self.post("/v1/systemone", {**self.ONE, "model": "base"})
            self.assertEqual(code, 200, body)
            sent.append(self.engine.calls[0]["sampling"])
        self.assertEqual([s.get("layer_runs") for s in sent], [1, None, None])
        self.assertEqual(len({s["_affinity"] for s in sent}), 2)                 # another prefix than the one read with all
        self.assertEqual(sent[1]["_affinity"], sent[2]["_affinity"])
        self.engine.info["runs"] = 3
        self.engine.calls.clear()
        self.post("/v1/systemone", {**self.ONE, "model": "tone"})                # an alias that says nothing: the whole model
        self.assertNotIn("layer_runs", self.engine.calls[0]["sampling"])

    def test_an_arm_wins_over_an_alias_of_its_name_and_the_rest_is_refused_with_a_reason(self):
        self.with_aliases()
        code, _, headers = self.post("/v1/systemone", {**self.ONE, "model": "base"})
        self.assertEqual((code, headers["X-Decision-Calibrated"], self.engine.calls[0]["kw"].get("lora")), (200, "true", None))
        self.engine.calls.clear()
        code, body, _ = self.post("/v1/systemone", {**self.ONE, "model": "broken"})
        self.assertEqual((code, body["error"]["code"]), (400, "model_not_available"))
        code, body, _ = self.post("/v1/systemone", {**self.ONE, "model": "gone-list"})
        self.assertEqual(code, 400)
        self.assertIn("no list 'lost'", body["error"]["message"])
        code, body, _ = self.post("/v1/systemone", {**self.ONE, "model": "nobody"})
        self.assertEqual(code, 400)
        self.assertRegex(body["error"]["message"], r"unknown decision model 'nobody'; use one of base, system-1\.5, system1, .*tone, judge")
        self.assertNotIn("secret", body["error"]["message"])
        self.assertNotIn("broken", body["error"]["message"])
        self.assertEqual(self.engine.calls, [])

    def test_the_chosen_alias_decides_and_a_lost_one_gives_way_to_the_built_in(self):
        self.with_aliases()
        chosen, said = self.svc.engine_settings.stored, []
        with patch("builtins.print", lambda *a, **k: said.append(a[0])):
            for name, who in (("judge", "judge"), ("system1", "system1"), ("deleted", "system-1.5"), ("deleted", "system-1.5"),
                              ("broken", "system-1.5"), ("gone-list", "system-1.5"), ("judge", "judge")):
                chosen["decision-alias"] = name
                code, body, headers = self.post("/v1/systemone", self.ONE)
                self.assertEqual((code, headers.get("X-Decision-Model")), (200, who), (name, body))
            self.assertEqual(self.post("/v1/systemone", {**self.ONE, "model": "base"})[2]["X-Decision-Model"], "base")
        warned = [s for s in said if "warning: decisions" in s]
        self.assertEqual([s.split("'")[1] for s in warned], ["deleted", "broken", "gone-list"])       # each once

    def test_the_web_guard_keeps_the_built_in_arm_whoever_is_chosen(self):
        self.with_aliases()
        self.svc.engine_settings.stored["decision-alias"] = "judge"
        decide = web_guard.http_decide("127.0.0.1", self.httpd.server_address[1])
        for questions in (web_guard.QUESTIONS, web_guard.CARRIES):
            self.engine.calls.clear()
            self.assertEqual(set(decide("a page", questions)), set(questions))
            self.assertEqual({(c["kw"].get("lora"), c["sampling"].get("_experts")) for c in self.engine.calls}, {(1, None)})      # system-1.5
        self.assertEqual(self.post("/v1/systemone", self.ONE)[2]["X-Decision-Model"], "judge")
        self.assertEqual(self.post("/v1/systemone", {**self.ONE, "decider": "built-in"})[2]["X-Decision-Model"], "system-1.5")
        self.assertEqual(self.post("/v1beta/decisions", {"input": [], "questions": self.ONE["questions"], "decider": "built-in"})[1]["model"], "system-1.5")
        self.svc.helper.services = [self.svc]
        jobs = {"web-check": self.svc.helper.job("web-check", lambda: "built-in"), "thinking-pick": self.svc.helper.job("thinking-pick", lambda: None)}
        who = lambda job: self.post("/v1/systemone", {**self.ONE, "decider": job})[2]["X-Decision-Model"]      # noqa: E731
        self.assertEqual((who("web-check"), self.svc.decision_choice("thinking-pick")), ("system-1.5", ("judge", None)))
        jobs["web-check"].choose("base")
        jobs["thinking-pick"].choose("base")
        self.assertEqual((who("web-check"), who("agent-check"), self.svc.helper.last["web-check"]["by"], self.svc.decision_choice("thinking-pick")), ("base", "system-1.5", "base", ("base", None)))
        for wrong in ({"decider": "judge"}, {"decider": "built-in", "model": "judge"}):
            self.assertEqual(self.post("/v1/systemone", {**self.ONE, **wrong})[0], 400)

    def test_an_arm_whose_adapter_is_not_loaded_is_refused(self):
        self.start(lora_info="d15:r,d1:-")
        code, body, _ = self.post("/v1/systemone", {"state": "x", "model": "system1", "questions": {"t": self.QUESTIONS["team"]}})
        self.assertEqual((code, body["error"]["code"]), (400, "model_not_available"))
        self.assertIn("system1", body["error"]["message"])
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.post("/v1/systemone", {"state": "x", "questions": {"t": self.QUESTIONS["team"]}})[0], 200)

    def test_decisions_route(self):
        self.start()
        body = {"model": "base", "input": [{"type": "text", "text": "I was charged twice."}], "questions": self.QUESTIONS}
        code, out, headers = self.post("/v1beta/decisions", body)
        self.assertEqual(code, 200, out)
        self.assertEqual(out["model"], "base")
        self.assertEqual(headers["X-Decision-Backend"], "qwen4-logprob-v1")
        self.assertEqual(set(out["answers"]["refund"]), {"type", "noul", "confidence"})
        self.assertEqual(set(out["answers"]["team"]), {"type", "choice", "probabilities", "confidence"})
        self.assertEqual(set(out["answers"]["urgency"]), {"type", "score", "confidence", "probabilities", "legend"})
        usage = out["usage"]
        self.assertEqual((usage["total_output_tokens"], usage["total_tokens"]), (0, usage["total_input_tokens"]))
        self.assertGreater(usage["total_input_tokens"], 0)
        self.assertEqual(self.engine.calls[0]["kw"].get("lora"), None)              # the base arm: no adapter
        self.assertEqual(self.post("/v1beta/decisions", {"input": [{"type": "audio"}], "questions": self.QUESTIONS})[0], 400)

    def test_errors_are_400s_with_a_message(self):
        self.start()
        for body, why in (({"questions": {"t": self.QUESTIONS["team"]}}, "state"),
                          ({"state": "x", "questions": {"t": {"type": "choice", "instructions": "i"}}}, "criteria"),
                          ({"state": [{"type": "input_audio", "input_audio": {"data": "AA"}}], "questions": {"t": self.QUESTIONS["team"]}}, "audio"),
                          ({"state": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
                            "questions": {"t": self.QUESTIONS["team"]}}, "image input")):
            code, out, _ = self.post("/v1/systemone", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, out["error"]["message"])
        self.assertEqual(self.engine.calls, [])

    def test_no_decisions_block_no_route(self):
        self.start(block=None)
        code, _, _ = self.post("/v1/systemone", {"state": "x", "questions": {"t": self.QUESTIONS["team"]}})
        self.assertEqual(code, 404)
        code, _, _ = self.post("/v1beta/decisions", {"input": [], "questions": {"t": self.QUESTIONS["team"]}})
        self.assertEqual(code, 404)


class SlotAffinity(unittest.TestCase):
    """ProcessEngine.pick_slot / claim_slot for decisions: the slot that kept the same system prompt state first, never a wait."""
    A, B = (1, "system A"), (2, "system B")

    def engine(self, slots=8, busy=()):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine.__new__(ProcessEngine)
        e.slot_order, e.slot_busy = list(range(slots)), [b in busy for b in range(slots)]
        e.slot_held, e.slot_used, e.slot_owner, e.slot_affinity = [0] * slots, [0.0] * slots, {}, {}
        e.slot_thread, e.slot_cancelled, e.info = [None] * slots, [False] * slots, {}
        return e

    def pick(self, e, affinity):
        return e.pick_slot([0] * len(e.slot_order), 130, None, False, affinity=affinity)

    def test_the_slot_with_the_same_key_comes_first(self):
        e = self.engine()
        e.claim_slot(5, None, self.A)
        e.claim_slot(2, None, self.B)
        self.assertEqual(self.pick(e, self.A), 5)
        self.assertEqual(self.pick(e, self.B), 2)
        e.slot_used[3] = 99.0
        self.assertEqual(self.pick(e, self.A), 5)            # not the lowest or the least recently used

    def test_without_a_same_key_a_slot_with_no_key_then_any_but_never_a_wait(self):
        e = self.engine(slots=4)
        for b, key in enumerate((self.A, self.B, self.B, self.B)):
            e.claim_slot(b, None, key)
        self.assertIn(self.pick(e, (3, "system C")), range(4))          # all keyed: any free slot, no wait
        e.slot_busy[0] = e.slot_busy[1] = True
        self.assertEqual(self.pick(e, self.A), 2)                       # the A slot is busy: the free one, not a wait for slot 0
        e.claim_slot(3, None)                                           # a chat run left slot 3: no key
        self.assertEqual(self.pick(e, (3, "system C")), 3)
        e.slot_busy[2] = e.slot_busy[3] = True
        self.assertIsNone(self.pick(e, self.A))                         # nothing free

    def test_a_chat_run_takes_the_key_away(self):
        e = self.engine(slots=4)
        e.claim_slot(1, None, self.A)
        e.claim_slot(1, None)
        self.assertNotIn(1, e.slot_affinity)

    def test_chat_picks_as_before(self):
        e = self.engine(slots=4)
        self.assertEqual(self.pick(e, None), 0)
        e.slot_busy[0] = True
        self.assertEqual(self.pick(e, None), 1)


if __name__ == "__main__":
    unittest.main()
