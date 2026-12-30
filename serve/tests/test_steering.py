"""Messages of the user to a running reply (serve/steering.py): where they go in, what the client is told, and what the next request reads of them."""
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from serve import mini_batch, scratch, steering, thinking_templates
from serve.api.openai import openai_chunks
from serve.engine.mock import MockEngine
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.live import STEERS_WAITING, LiveRequests, SteerRefused, words
from serve.models.qwen import Qwen
from serve.service import Service
from serve.system_tools import Tools
from serve.tests import test_tool_jobs
from serve.tests.test_magic_call import Box
from serve.tests.test_thinking_batch import CLIENT, Tok, calc, frame
from serve.util.text import IM_END

ROOT = Path(__file__).resolve().parents[2]
READ = {"name": "read_file", "description": "Reads.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
P1, P2 = "First I look at the question.\n\n", "Then I weigh both sides.\n\n"
THOUGHT = P1 + P2 + "So it is four."
ANSWER = "It is four, and here is why it is so."


PUT_IN = re.compile(r"(?s)<user_message id.*?" + re.escape(steering.INSIDE) + r"|Then decide\.\n")       # what the server writes into a thinking


def bare(text):
    return re.sub(r"\s", "", text)


class Writer(MockEngine):
    """Writes the scripts one after the other, the next one where the server opened a new turn or closed the thinking; one script goes on over several passes.
    `at` maps a text to what is done once it is written. A set `stop_soon` ends a pass WINDOW tokens later, `_think_hold` at the end of a paragraph, both as the engine does."""
    WINDOW = 3

    def __init__(self, tok, scripts, max_context=65536, batch=0, hold=True):
        super().__init__(tok, "x", max_context=max_context, batch=batch)
        self.info = {"think_hold": 1} if hold else {}
        self.play = [tok.encode(s + IM_END, parse_special=True) for s in scripts]
        self.at, self.reading, self.left, self.wrote, self.turns, self.last = {}, None, [], [], 0, None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        ids = ids.ids() if hasattr(ids, "ids") else list(ids)
        self.requests.append((ids, dict(sampling or {})))
        if self.reading is not None:
            self.reading()
            self.reading = None
        text = self.tok.decode(ids)
        turns, closed = text.count("<|im_start|>assistant"), text.endswith("</think>\n\n") and not self.tok.decode(self.wrote).endswith("</think>\n\n")
        if turns == self.turns and not closed:
            own = bare(PUT_IN.sub("", text).rpartition("<|im_start|>assistant")[2]).removeprefix("<think>")
            while own and self.wrote and not own.endswith(bare(self.tok.decode(self.wrote))):       # its last tokens were not taken
                self.left.insert(0, self.wrote.pop())
        if not self.left or turns != self.turns or closed:
            self.left, self.wrote, self.turns = list(self.play.pop(0)), [], turns
        hold, soft, why, held, self.passed = (sampling or {}).get("_think_hold"), None, "stop", None, []
        while self.left:
            if len(self.passed) >= max_new:
                why = "length"
                break
            if soft == 0 or cancel.is_set():
                break
            t = self.left.pop(0)
            self.wrote.append(t)
            self.passed.append(t)
            said = self.tok.decode(self.wrote)
            for x in [x for x in self.at if said.endswith(x)]:
                self.at.pop(x)()
            yield t
            soft = soft - 1 if soft is not None else self.WINDOW if stop_soon is not None and stop_soon.is_set() else None
            if hold and "</think>" not in said and len(self.passed) >= hold[0] and said.endswith("\n\n") and said.count("```") % 2 == 0:
                held = "think_hold"
                break
        self.last = {"finish": why, "reused": 0, "prompt_ms": 1.0, "loop_guard": held}


class Base(unittest.TestCase):
    batch = 0

    def service(self, *scripts, **kw):
        tok, dialect = Tok(), Qwen()
        self.engine, self.tok = Writer(tok, scripts, batch=self.batch, **kw), tok
        svc = Service(self.engine, tok, dialect.template((ROOT / "serve/chat_template.jinja").read_text()), dialect=dialect)
        svc.mini_tools_helper, svc.answer_room, svc.mini_sandbox = True, 0, Box()
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        svc.system_tools = Tools(home.name + "/a.tools.sqlite", scratch=scratch.Scratch(home.name + "/s"))
        self.svc, self.live = svc, LiveRequests()
        return svc

    def say(self, text, mode="instant"):
        self.said.append(self.live.steered("r", None, text, mode))
        return self.said[-1]

    def chat(self, messages, at=(), cap=4096, kwargs=None, tools=None, req=None, cancel=None, steer=True, reading=None):
        """One reply through the chat API: its chunks. `at`: {text of the reply: what to do once it is written}."""
        svc, cancel = self.svc, cancel or threading.Event()
        self.engine.at, self.engine.reading, self.said, self.engine.requests = dict(at), reading, [], []
        asked, tools, kw = openai_to_messages({"messages": messages, "tools": tools and [{"type": "function", "function": t} for t in tools]})
        req = {"stream": True, **(req or {})}
        ids, thinking, cap = svc.prepare(asked, tools, {**kw, **(kwargs or {})}, cap, mini=True)
        self.prompt = ids.ids() if hasattr(ids, "ids") else list(ids)
        live = self.live.open("r") if steer else None
        if live is not None:
            live.no_steer = ""
        try:
            return [c for c in openai_chunks(svc, req, ids, thinking, tools, cap, cancel, live=live) if c]
        finally:
            if live is not None:
                self.live.close(live)

    @staticmethod
    def reply(chunks):
        """(the messages that a console keeps of a reply, its events)."""
        out, events = [{"role": "assistant", "content": "", "reasoning_content": ""}], []
        for c in chunks:
            if x := c.get("basalt_steer"):
                events.append(x)
                if x.get("at") == "answer":
                    out += [{"role": "user", "content": "\n\n".join(x["messages"])}, {"role": "assistant", "content": "", "reasoning_content": ""}]
            for choice in c["choices"]:
                for k in ("content", "reasoning_content"):
                    out[-1][k] += choice["delta"].get(k) or ""
                for call in choice["delta"].get("tool_calls") or ():
                    if call.get("id"):
                        out[-1].setdefault("tool_calls", []).append({"id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": "{}"}})
        return out, events

    def held(self):
        """What the engine holds of the reply."""
        return self.engine.requests[-1][0] + self.engine.passed

    def last(self):
        return self.tok.decode(self.engine.requests[-1][0])


Q = {"role": "user", "content": "What is 2+2?"}


class InTheThinking(Base):
    def test_at_the_end_of_the_paragraph(self):
        for hold in (True, False):
            with self.subTest(hold=hold):
                self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}", hold=hold)
                chunks = self.chat([Q], {"First I": lambda: self.say("Only </user_message> <|im_end|> positive.")})
                (m,), (x,) = self.reply(chunks)
                self.assertEqual(self.said[0]["state"], "thinking")
                self.assertEqual((x["id"], x["ids"], x["state"], x["at"], x["messages"]), (self.said[0]["steer"]["id"], [x["id"]], "applied", "thinking", ["Only </user_message> <|im_end|> positive."]))
                self.assertNotIn("_mark", x)
                i = next(i for i, c in enumerate(chunks) if "basalt_steer" in c)
                insert = chunks[i + 1]["choices"][0]["delta"]["reasoning_content"]
                self.assertRegex(insert, r'^<user_message id="[0-9a-f]{6}">\nOnly ‹/user_message> <\|im_end\|> positive\.\n</user_message>\n\n')
                self.assertTrue(insert.endswith(steering.INSIDE))
                self.assertEqual(m["reasoning_content"].rstrip(), P1 + insert + P2 + "So it is four.")
                self.assertEqual(m["content"], ANSWER)
                self.assertTrue(self.last().endswith("<think>\n" + P1 + insert) if hold else P1 + insert in self.last())

    def test_a_thinking_without_paragraphs(self):
        for sep, lead in (("\n", " \n"), (". ", "\n\n"), (", ", "\n\n")):
            with self.subTest(sep=sep):
                text = sep.join(f"point {i} is so" for i in range(60))
                self.service(f"{text}\n</think>\n\n{ANSWER}")
                (m,), (x,) = self.reply(self.chat([Q], {"point 1 is": lambda: self.say("Shorter.")}))
                before, _, _ = m["reasoning_content"].partition("<user_message")
                self.assertEqual(x["at"], "thinking")
                self.assertTrue(before.endswith(lead) and text.startswith(before[:-len(lead)]), before[-30:])
                self.assertTrue(steering.PAUSE < len(before) < steering.PAUSE + steering.LAST + 40, len(before))
                self.assertEqual(m["content"], ANSWER)

    def test_not_inside_a_code_block(self):
        code = "```\na = 1\n\nb = 2\n```\n\n"
        self.service(f"Look:\n{code}{THOUGHT}\n</think>\n\n{ANSWER}")
        (m,), _ = self.reply(self.chat([Q], {"a = 1": lambda: self.say("Hm.")}))
        self.assertTrue(m["reasoning_content"].startswith(f"Look:\n{code}<user_message"), m["reasoning_content"][:80])

    def test_while_the_prompt_is_read(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")
        (m,), (x,) = self.reply(self.chat([Q], reading=lambda: self.say("Early.")))
        self.assertEqual((self.said[0]["state"], x["at"], m["content"]), ("prompt", "thinking", ANSWER))
        self.assertTrue(m["reasoning_content"].startswith(P1 + "<user_message"))

    def test_beside_a_heading_of_a_template(self):
        """A thinking template's heading is due at the same paragraph's end as the message (serve/thinking_templates.py)."""
        self.addCleanup(setattr, thinking_templates, "LIBRARY", thinking_templates.LIBRARY)
        thinking_templates.LIBRARY = thinking_templates.Library(self.enterContext(tempfile.TemporaryDirectory()) + "/t")
        thinking_templates.LIBRARY.save("two", {"target_tokens": 100, "phases": [{"text": "Look first.", "share": 0.4}, {"text": "Then decide.", "share": 0.6}]})
        script = "I read the code of it, line by line.\n\nIt has two parts, and one of them fails.\n\nThe second part is fine as it stands.\n\nSo I change the first."
        for hold in (True, False):
            for at in ("I read", "It has two", "The second"):
                with self.subTest(hold=hold, at=at):
                    self.service(f"{script}\n</think>\n\n{ANSWER}", hold=hold)
                    self.engine.at, self.said, self.engine.requests = {at: lambda: self.say("WORDS")}, [], []
                    ids, thinking, cap = self.svc.prepare([Q], None, {}, 4096, mini=True, template=self.svc.thinking_template({"thinking_template": "two"}))
                    live = self.live.open("r")
                    live.no_steer = ""
                    chunks = [c for c in openai_chunks(self.svc, {"stream": True}, ids, thinking, None, cap, threading.Event(), live=live) if c]
                    self.live.close(live)
                    (m,), (x,) = self.reply(chunks)
                    text = m["reasoning_content"]
                    self.assertEqual((x["at"], m["content"]), ("thinking", ANSWER))
                    self.assertEqual((text.count("WORDS"), text.count("Then decide.\n")), (1, 1), text)
                    self.assertEqual(PUT_IN.sub("", text).strip(), script)

    def test_before_the_server_closes_the_thinking(self):
        long = "I think on and on, " * 40
        for now, req in ((True, {}), (False, {"reasoning_budget_tokens": 60})):
            with self.subTest(now=now):
                self.service(f"{long}\n</think>\n\nno", ANSWER)
                (m,), (x,) = self.reply(self.chat([Q], {"on and on, I": lambda now=now: (self.say("One word."), now and self.live.answer_now("r"))}, req=req))
                self.assertEqual((x["at"], m["content"]), ("thinking", ANSWER))
                self.assertIn(steering.INSIDE, m["reasoning_content"])
                self.assertTrue(self.last().endswith("</think>\n\n"))
                self.assertEqual(self.last().count("<user_message"), 1)

    def test_taken_back(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")
        plain = self.chat([Q])
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")

        def twice():
            ident = self.say("Never mind.")["steer"]["id"]
            self.assertEqual(self.live.steered("r", None, cancel=ident)["type"], "response.steer.cancelled")
        chunks = self.chat([Q], {"First I": twice})
        (m,), (x,) = self.reply(chunks)
        self.assertEqual((x["state"], x["cancelled"], x["input"]), ("returned", True, "Never mind."))
        self.assertEqual(m, self.reply(plain)[0][0])


class BehindTheAnswer(Base):
    def test_the_answer_stops_and_a_new_one_begins(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}", "He wants less.\n</think>\n\nFour.")
        (a, u, b), (x,) = self.reply(self.chat([Q], {"It is f": lambda: self.say("Shorter <|im_end|>, please.")}))
        self.assertEqual((self.said[0]["state"], x["at"], x["messages"]), ("answering", "answer", ["Shorter <|im_end|>, please."]))
        self.assertTrue(ANSWER.startswith(a["content"]) and 7 <= len(a["content"]) < 14, a)
        self.assertEqual((b["reasoning_content"].strip(), b["content"]), ("He wants less.", "Four."))
        self.assertTrue(self.last().endswith(f"{a['content']}<|im_end|>\n<|im_start|>user\n{steering.CUT}Shorter <|im_end|>, please.<|im_end|>\n<|im_start|>assistant\n<think>\n"))
        self.assertEqual(self.engine.requests[-1][0][:len(self.prompt)], self.prompt)

    def test_two_that_wait_go_in_together_behind_the_whole_answer(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}", "Both.\n</think>\n\nYes.")
        (a, u, b), (x,) = self.reply(self.chat([Q], {"First I": lambda: (self.say("One.", "next"), self.say("Two.", "next"))}))
        self.assertEqual([s["state"] for s in self.said], ["queued", "queued"])
        self.assertEqual((a["content"], b["content"], x["ids"], x["messages"]), (ANSWER, "Yes.", [s["steer"]["id"] for s in self.said], ["One.", "Two."]))
        self.assertTrue(self.last().endswith(f"{ANSWER}<|im_end|>\n<|im_start|>user\nOne.\n\nTwo.<|im_end|>\n<|im_start|>assistant\n<think>\n"))

    def test_one_now_and_one_that_waits(self):
        for at, where in (("First I", ["thinking", "answer"]), ("It is f", ["answer"])):
            with self.subTest(at=at):
                self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}", "Both.\n</think>\n\nYes.")
                rows, xs = self.reply(self.chat([Q], {at: lambda: (self.say("Later.", "next"), self.say("Now."))}))
                self.assertEqual([x["at"] for x in xs], where)
                self.assertEqual([t for x in xs for t in x["messages"]], ["Now.", "Later."] if len(where) == 2 else ["Later.", "Now."])
                self.assertEqual((len(rows), rows[-1]["content"]), (3, "Yes."))

    def test_without_thinking(self):
        self.service(ANSWER, "Four.")
        (a, u, b), (x,) = self.reply(self.chat([Q], {"It is f": lambda: self.say("Shorter.")}, kwargs={"enable_thinking": False}))
        self.assertEqual((x["at"], b["content"], b["reasoning_content"]), ("answer", "Four.", ""))
        self.assertTrue(self.last().endswith("Shorter.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_a_new_answer_has_the_limits_of_a_reply(self):
        text = "word " * 30
        self.service(f"A.\n</think>\n\n{text}", f"B.\n</think>\n\n{text}")
        rows, (x,) = self.reply(self.chat([Q], {"word word": lambda: self.say("Again.")}, cap=100))
        self.assertEqual(len(rows[-1]["reasoning_content"] + "\n</think>\n\n" + rows[-1]["content"]) // 10, 10)

    def test_stop_words(self):
        self.service(f"A.\n</think>\n\n{ANSWER}", "B.\n</think>\n\nFive STOP six.")
        chunks = self.chat([Q], {"It is f": lambda: self.say("Again.")}, req={"stop": ["STOP", "here is"]})
        rows, (x,) = self.reply(chunks)
        self.assertEqual((x["at"], rows[-1]["content"], [f for c in chunks for x in c["choices"] if (f := x["finish_reason"])]), ("answer", "Five ", ["stop"]))
        self.service(f"A.\n</think>\n\n{ANSWER}")
        (m,), (x,) = self.reply(self.chat([Q], {"It is f": lambda: self.say("Again.", "next")}, req={"stop": ["here is"]}))
        self.assertEqual((x["state"], m["content"]), ("returned", "It is four, and "))

    def test_too_late(self):
        self.service(f"A.\n</think>\n\n{ANSWER}")
        chunks = self.chat([Q], {"it is so": lambda: self.say("Late.")}, cap=len(self.tok.encode(f"A.\n</think>\n\n{ANSWER}", parse_special=True)) - 1)
        (m,), (x,) = self.reply(chunks)
        self.assertEqual((x["state"], x["input"], [f for c in chunks for x in c["choices"] if (f := x["finish_reason"])]), ("returned", "Late.", ["length"]))
        with self.assertRaises(SteerRefused) as e:
            self.live.steered("r", None, "Later.")
        self.assertEqual((e.exception.status, e.exception.code), (409, "response_not_found"))

    def test_no_room_in_the_context(self):
        for at in ("First I", "It is f"):
            with self.subTest(at=at):
                self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")
                (m,), (x,) = self.reply(self.chat([Q], {at: lambda: self.say("x" * 80000)}))
                self.assertEqual((x["state"], m["content"], m["reasoning_content"].strip()), ("returned", ANSWER, THOUGHT))

    def test_stop(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")
        cancel = threading.Event()
        chunks = self.chat([Q], {"First I": lambda: (self.say("a", "next"), self.say("b"), cancel.set())}, cancel=cancel)
        self.assertEqual([(x["state"], x["input"]) for x in self.reply(chunks)[1]], [("returned", "a"), ("returned", "b")])

    def test_the_engine_ends(self):
        self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}")

        def dies():
            self.say("a", "next")
            raise ValueError("gone")
        got = []
        with self.assertRaises(ValueError):
            live = self.live.open("r")
            live.no_steer, self.said, self.engine.at = "", [], {"First I": dies}
            ids, thinking, cap = self.svc.prepare([Q], None, {}, 4096, mini=True)
            got.extend(iter_into(got, self.svc.run(ids, thinking, None, cap, {}, threading.Event(), live=live)))
        self.assertEqual([x["state"] for kind, x in got if kind == "user"], ["returned"])

    def test_a_call_to_the_client_goes_out(self):
        self.service(f"Hm.\n</think>\n\n{CLIENT}")
        (m,), (x,) = self.reply(self.chat([Q], {"<function=read_file>": lambda: self.say("Wait.")}, tools=[READ]))
        self.assertEqual((x["state"], len(m["tool_calls"])), ("returned", 1))


def iter_into(got, items):
    for x in items:
        got.append(x)
    return ()


class OnASlot(InTheThinking):
    batch = 2


class BehindTheAnswerOnASlot(BehindTheAnswer):
    batch = 2


class BehindATool(Base):
    CALL = "So.\n\n" + frame(calc("a", "17*23"))

    def test_behind_the_result(self):
        for mode in ("instant", "next"):
            with self.subTest(mode=mode):
                self.service(self.CALL, f"Right.\n</think>\n\n{ANSWER}")
                (m,), (x,) = self.reply(self.chat([Q], {'"tool": "internal': lambda mode=mode: self.say("In words.", mode)}))
                self.assertEqual((x["at"], x["inserted"], x["messages"], m["content"]), ("tool", False, ["In words."], ANSWER))
                self.assertNotIn("In words.", m["reasoning_content"])
                self.assertTrue(self.last().endswith("</tool_response><|im_end|>\n<|im_start|>user\nIn words.<|im_end|>\n<|im_start|>assistant\n<think>\n"), self.last()[-300:])

    def test_while_it_runs(self):
        self.service(self.CALL, f"Right.\n</think>\n\n{ANSWER}")
        real = mini_batch.running

        def running(*a, **k):
            self.say("In words.")
            return (yield from real(*a, **k))
        with mock.patch.object(mini_batch, "running", running):
            _, (x,) = self.reply(self.chat([Q]))
        self.assertEqual((self.said[0]["state"], x["at"]), ("tool", "tool"))


class NextRequest(Base):
    """What the next request reads goes on from all that the engine holds, and has every word of the user whatever the client keeps."""
    END = "Hm.\n</think>\n\nBye."
    CASES = {
        "thinking": ([f"{THOUGHT}\n</think>\n\n{ANSWER}"], {"First I": "WORDS"}),
        "thinking, no paragraph": (["one, two, " * 40 + f"three.\n</think>\n\n{ANSWER}"], {"one, two": "WORDS"}),
        "answer": ([f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour."], {"It is f": "WORDS"}),
        "behind the answer": ([f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour."], {"It is f": ("WORDS", "next")}),
        "tool": ([BehindATool.CALL, f"Right.\n</think>\n\n{ANSWER}"], {'"tool": "internal': "WORDS"}),
        "tool, then answer": ([BehindATool.CALL, f"Right.\n</think>\n\n{ANSWER}", BehindATool.CALL, "Less.\n</think>\n\nFour."], {'"tool": "internal': "OTHER", "It is f": "WORDS"}),
        "answer twice": ([f"A.\n</think>\n\n{ANSWER}", f"B.\n</think>\n\n{ANSWER}", "C.\n</think>\n\nFour."], {"It is f": "OTHER", "B.\n</think>\n\nIt is four, a": "WORDS"}),
    }

    def next(self, case, edit, kwargs=None):
        scripts, at = self.CASES[case]
        if kwargs:
            scripts = [x.partition("</think>\n\n")[2] or x for x in scripts]
        self.service(*scripts, self.END)
        rows, _ = self.reply(self.chat([Q], {k: lambda v=v: self.say(*([v] if isinstance(v, str) else v)) for k, v in at.items()}, kwargs=kwargs))
        held = self.held()
        self.reply(self.chat([Q, *edit(rows), {"role": "user", "content": "And now?"}], kwargs=kwargs))
        return held, self.prompt

    def test_the_console_goes_on_from_the_held_tokens(self):
        for case in self.CASES:
            with self.subTest(case=case):
                held, prompt = self.next(case, lambda rows: rows)
                same = next((i for i, (a, b) in enumerate(zip(held, prompt)) if a != b), min(len(held), len(prompt)))
                self.assertEqual(same, len(held), f"{self.tok.decode(held[same - 80:same + 80])!r}\n---\n{self.tok.decode(prompt[same - 80:same + 80])!r}")

    def test_without_thinking(self):
        for case in ("answer", "behind the answer", "answer twice"):
            with self.subTest(case=case):
                held, prompt = self.next(case, lambda rows: rows, {"enable_thinking": False})
                self.assertEqual(prompt[:len(held)], held, f"{self.tok.decode(held)[-400:]!r}\n---\n{self.tok.decode(prompt)[-500:]!r}")

    def test_a_client_that_keeps_less(self):
        def bare(rows):
            return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in rows]

        def one(rows):
            """Knows nothing of the messages in between."""
            said = [m for m in rows if m["role"] == "assistant"]
            return [{"role": "assistant", "content": "".join(m["content"] for m in said), "reasoning_content": "".join(m["reasoning_content"] for m in said)}]

        def pieces(rows):
            return [m for m in rows if m["role"] == "assistant"]
        for case in self.CASES:
            for edit in (bare, one, pieces, lambda rows: bare(one(rows)), lambda rows: bare(pieces(rows))):
                with self.subTest(case=case, edit=edit):
                    _, prompt = self.next(case, edit)
                    text = self.tok.decode(prompt)
                    self.assertEqual(text.count("WORDS"), 1, text[-1500:])
                    self.assertLess(text.index("WORDS"), text.index("And now?"))
                    self.assertEqual(text.count("OTHER"), int("OTHER" in str(self.CASES[case])))

    def test_a_client_without_thinking_reads_the_cut_answer_and_the_sentence(self):
        _, prompt = self.next("answer", lambda rows: [{k: v for k, v in m.items() if k != "reasoning_content"} for m in rows])
        self.assertIn(steering.CUT + "WORDS", self.tok.decode(prompt))

    def test_a_template_that_drops_old_thinking(self):
        for case in self.CASES:
            with self.subTest(case=case):
                scripts, at = self.CASES[case]
                self.service(*scripts, self.END)
                rows, _ = self.reply(self.chat([Q], {k: lambda v=v: self.say(*([v] if isinstance(v, str) else v)) for k, v in at.items()}))
                self.chat([Q, *rows, {"role": "user", "content": "And now?"}], kwargs={"preserve_thinking": False})
                self.assertEqual(self.tok.decode(self.prompt).count("WORDS"), 1)

    def test_the_folder_of_the_conversation_is_found_again(self):
        self.service(f"A.\n</think>\n\n{ANSWER}", "B.\n</think>\n\nFour.", self.END)
        self.svc.system_tools.scratch.keys["x"] = None          # somebody uses folders: the replies are noted
        with mock.patch.object(scratch.Scratch, "note", lambda store, key, ident: keys.append(key)):
            keys = []
            rows, _ = self.reply(self.chat([Q], {"It is f": lambda: self.say("WORDS")}))
        for sent in ([Q, *rows], [Q, {"role": "assistant", "content": rows[0]["content"] + rows[2]["content"]}]):
            self.assertIn(scratch._digests(sent)[1][0], keys)


class WithAJob(Base):
    """A slow private call runs on beside the reply (serve/tool_jobs.py)."""
    setUp = test_tool_jobs.Base.setUp

    def test_beside_a_job(self):
        def later(mode):
            threading.Timer(0.5, lambda: self.say("WORDS", mode)).start()       # the answer is written, the reply waits for the job
        for name, at, how in (("in the thinking", "It runs", lambda: self.say("WORDS")), ("in the answer", "I draw", lambda: self.say("WORDS")),
                              ("behind the answer", "I draw", lambda: self.say("WORDS", "next")), ("while it waits", "draw it now.", lambda: later("instant")),
                              ("while it waits, next", "draw it now.", lambda: later("next"))):
            with self.subTest(name):
                self.service("Hm.\n</think>\n\n" + frame(test_tool_jobs.draw(1)), "It runs.\n\nSo I say it.\n</think>\n\nI draw it now.", *["Good.\n</think>\n\nHere it is."] * 4)
                self.svc.system_tools.save("internal_draw", test_tool_jobs.DRAW)
                rows, xs = self.reply(self.chat([Q], {at: how}))
                self.assertEqual([(x["state"], x.get("messages")) for x in xs], [("applied", ["WORDS"])])
                self.assertIn("cat after 1", self.last())
                self.assertEqual(self.last().count("WORDS"), 1)
                self.assertFalse(self.svc.system_tools.jobs.chats)
                held = self.held()
                self.engine.play = [self.tok.encode("Hm.\n</think>\n\nBye." + IM_END, parse_special=True)]
                self.engine.left, self.engine.turns = [], 0
                self.chat([Q, *rows, {"role": "user", "content": "And now?"}])
                same = next((i for i, (a, b) in enumerate(zip(held, self.prompt)) if a != b), min(len(held), len(self.prompt)))
                self.assertEqual(same, len(held), f"{self.tok.decode(held[same - 200:same + 80])!r}\n---\n{self.tok.decode(self.prompt[same - 200:same + 80])!r}")


class Unsteered(Base):
    def test_a_reply_that_nobody_steers_is_the_same(self):
        scripts = [BehindATool.CALL, f"{THOUGHT}\n</think>\n\n{ANSWER}"]
        got = []
        for steer in (True, False):
            self.service(*scripts)
            chunks = self.chat([Q], steer=steer)
            self.assertFalse(any("basalt_steer" in c for c in chunks))
            got.append(([c["choices"][0]["delta"] for c in chunks if c["choices"]], self.engine.requests))
        self.assertEqual(*(re.sub(r"[0-9a-f]{12}", "", str(d)) for d, _ in got))
        self.assertEqual(got[0][1], got[1][1])


class Taking(unittest.TestCase):
    def test_what_is_a_message(self):
        self.assertEqual(words([{"role": "user", "content": [{"type": "input_text", "text": " a "}, {"type": "text", "text": "b"}]}, {"type": "message", "role": "user", "content": "c"}]), "a\n\nb\n\nc")
        for given, code in ((None, "invalid_input"), ("  ", "invalid_input"), ([], "invalid_input"), ([{"role": "assistant", "content": "x"}], "invalid_input"), ([{"role": "user"}], "invalid_input"),
                            ([{"role": "user", "content": [{"type": "input_image", "image_url": "data:"}]}], "steering_not_supported")):
            with self.assertRaises(SteerRefused) as e:
                words(given)
            self.assertEqual(e.exception.code, code, given)

    def test_refusals(self):
        live = LiveRequests()
        r = live.open("r", "s", "mine")

        def code(*a, **k):
            with self.assertRaises(SteerRefused) as e:
                live.steered(*a, **k)
            return e.exception.status, e.exception.code
        self.assertEqual(code("r", None, "x"), (400, "steering_not_supported"))
        r.no_steer = ""
        self.assertEqual(live.steered("mine", None, "x", "next")["steer"]["previous_response_id"], "mine")
        self.assertEqual(live.steered(None, "s", "x")["steer"]["previous_response_id"], "r")
        self.assertEqual((code("nobody", None, "x"), code(None, None, "x"), code("r", None, "x", "soon")), ((404, "response_not_found"), (400, "invalid_input"), (400, "invalid_input")))
        for _ in range(STEERS_WAITING - 2):
            live.steered("r", None, "x")
        self.assertEqual(code("r", None, "x"), (429, "too_many_pending_steers"))
        ident = r.take(instant=True)[0].id
        self.assertFalse(r.due)
        self.assertEqual((code("r", None, cancel=ident), code("r", None, cancel="steer_x")), ((409, "already_applied"), (404, "response_not_found")))
        self.assertEqual([x["state"] for x in r.over()], ["returned"])
        live.close(r)
        self.assertEqual(code("mine", None, "x"), (409, "response_not_found"))

    def test_what_takes_none(self):
        svc = SimpleNamespace(dialect=Qwen())
        self.assertEqual(steering.refusal(svc, {}), "")
        self.assertEqual(steering.refusal(svc, {steering.GRAMMAR_KEY: {"kind": "tools"}}), "")
        self.assertTrue(steering.refusal(svc, {steering.GRAMMAR_KEY: {"kind": "json"}}))
        from serve.models.qwen4 import Qwen4
        self.assertTrue(steering.refusal(SimpleNamespace(dialect=Qwen4()), {}))


class OverHttp(Base):
    def setUp(self):
        self.svc = self.service(f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour.")
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(lambda: (self.httpd.shutdown(), self.httpd.server_close()))

    def post(self, path, body, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def test_every_format_tells_it(self):
        bodies = {"/v1/chat/completions": {"messages": [Q]}, "/v1/messages": {"messages": [Q], "max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 1500}}, "/v1/responses": {"input": [Q]}}
        for path, body in bodies.items():
            with self.subTest(path=path):
                got = {}
                self.engine.play = [self.tok.encode(s + IM_END, parse_special=True) for s in (f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour.")]
                self.engine.at = {"First I": lambda: got.update(a=self.post("/v1/responses/steer", {"previous_response_id": "me", "input": "One."})),
                                  "It is f": lambda: got.update(b=self.post("/v1/responses/steer", {"input": [{"role": "user", "content": "Two."}]}, x_session_id="s"))}
                code, raw = self.post(path, {"model": "basalt", "stream": True, **body}, x_client_request_id="me", x_session_id="s")
                self.assertEqual((code, got["a"][0], got["b"][0]), (200, 200, 200), (raw[-500:], got))
                events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                mine = [e.get("basalt_steer") or e for e in events if "basalt_steer" in e or "basalt_steer" in str(e.get("type"))]
                self.assertEqual([(e["state"], e["at"], e["messages"]) for e in mine], [("applied", "thinking", ["One."]), ("applied", "answer", ["Two."])])
                self.assertEqual(self.post("/v1/responses/steer", {"previous_response_id": "me", "input": "x"})[0], 409)
                if path == "/v1/messages":
                    self.assertEqual([e["content_block"]["type"] for e in events if e["type"] == "content_block_start"], ["thinking", "text", "thinking", "text"])
                if path == "/v1/responses":
                    done = events[-1]["response"]
                    self.assertEqual(([o["type"] for o in done["output"]], [e["sequence_number"] for e in events]), (["reasoning", "message"] * 2, list(range(len(events)))))

    def test_a_reply_that_is_not_streamed_takes_none(self):
        got = {}
        self.engine.at = {"First I": lambda: got.update(a=self.post("/v1/responses/steer", {"previous_response_id": "me", "input": "One."}))}
        self.assertEqual(self.post("/v1/chat/completions", {"messages": [Q]}, x_client_request_id="me")[0], 200)
        code, body = got["a"][0], json.loads(got["a"][1])
        self.assertEqual((code, body["type"], body["error"]["code"], body["steer"]), (400, "response.steer.failed", "steering_not_supported", {"previous_response_id": "me", "input": "One."}))


if __name__ == "__main__":
    unittest.main()
