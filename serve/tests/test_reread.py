"""The next turn of a chat goes on from all that the engine holds of the turn before, whatever private calls that one made (serve/private_calls.py)."""
import base64
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch, private_calls
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.tests.test_magic_call import call as script
from serve.tests.test_thinking_batch import calc, frame
from serve.tests.test_tool_jobs import Base, draw
from serve.util.text import IM_END

OUT = "Plan.\n</think>\n\n"                       # the call stands behind the thinking
CALLS = {
    "a batch": OUT + frame(calc("a", "17*23"), calc("b", "a+1")),
    "a batch in the thinking": "So.\n\n" + frame(calc("a", "17*23")),
    "a native call read as an item": OUT + "<tool_call>\n<function=internal_draw>\n<parameter=s>\n0\n</parameter>\n</function>\n</tool_call>",
    "a call that is no JSON": OUT + '<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n[{"id": "a", "tool": \n</parameter>\n</function>\n</tool_call>',
    "a call that fails": OUT + frame(calc("a", "1/0"), {"id": "x", "tool": "internal_nothing"}),
    "a script": OUT + script("print(6 * 7)"),
    "answer text before the call": OUT + "One moment.\n\n" + frame(calc("a", "17*23")),
    "a picture": OUT + frame({"id": "picture", "tool": "internal_read", "path": "a.png"}),
    "a picture and answer text": OUT + "I look at it.\n\n" + frame({"id": "picture", "tool": "internal_read", "path": "b.png"}),
}
PNG = b"\x89PNG\r\n\x1a\n"


class Eyes:
    """An encoder that gives a picture as many rows as it has bytes."""
    mode = "fake"

    def read(self, sources, allowed=None):
        return [base64.b64decode(s.split(",", 1)[1]) for s in sources]

    def alive(self):
        return True

    def encode(self, pictures, **_):
        if any(b"gone" in p for p in pictures):
            raise ValueError("no picture")
        handle, path = tempfile.mkstemp()
        os.close(handle)
        return Path(path), [len(p) for p in pictures]


class NextTurn(Base):
    def setUp(self):
        super().setUp()
        self.homes = self.home                     # a chat has its own
        real = mini_batch.running

        def running(body, *args, **kw):
            if '"picture"' not in (body or ""):
                return (yield from real(body, *args, **kw))
            return [{"id": "picture", "note": "the picture follows", "images": [PNG + body.encode()[-30:], PNG]}]
        patch = mock.patch.object(mini_batch, "running", running)
        patch.start()
        self.addCleanup(patch.stop)

    def chat(self, *turns, client="console", edit=None):
        """Runs the turns, each a list of what the model writes from call to call, and looks before every one at what the engine holds: [(held, prompt)] in tokens."""
        self.home = tempfile.mkdtemp(dir=self.homes)
        svc = self.service(*(text for turn in turns for text in turn))
        svc.vision = Eyes()
        svc.system_tools.save("magic_call", {"default": True})
        messages, held, seen = [], None, []
        for n, turn in enumerate(turns):
            messages.append({"role": "user", "content": f"Question {n}"})
            first = len(self.engine.requests)
            said = (self.anthropic if client == "anthropic" else self.console)(messages)
            if held is not None:
                seen.append((held, list(self.engine.requests[first][0])))
            self.assertEqual(len(self.engine.requests), first + len(turn))
            held = list(self.engine.requests[-1][0]) + self.tok.encode(turn[-1] + IM_END, parse_special=True)
            messages.append(edit(said) if edit else said)
        return seen

    def console(self, messages):
        return self.turn(openai_to_messages({"messages": messages})[0])

    def anthropic(self, messages):
        req = {"messages": messages, "max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 4000}}
        asked, tools, kwargs = anthropic_to_messages(req)
        ids, thinking, cap = self.svc.prepare(asked, tools, {}, 4096, mini=True)
        got = anthropic_collect(anthropic_events(self.svc, req, ids, thinking, tools, cap, threading.Event()))
        return {"role": "assistant", "content": [{**b, **({"text": b["text"].strip()} if b["type"] == "text" else {})} for b in got["content"]]}     # some clients trim

    def assert_goes_on(self, seen):
        for held, prompt in seen:
            common = next((i for i, (a, b) in enumerate(zip(held, prompt)) if a != b), min(len(held), len(prompt)))
            self.assertEqual(common, len(held), f"parts at {common} of {len(held)}: {self.tok.decode(held[common - 60:common + 80])!r}\n--- asked ---\n{self.tok.decode(prompt[common - 60:common + 80])!r}")

    def test_after_every_kind_of_call(self):
        end = "Fine.\n</think>\n\nDone."
        for client in ("console", "anthropic"):
            for name, text in CALLS.items():
                with self.subTest(client=client, call=name):
                    self.assert_goes_on(self.chat([text, end], [CALLS["a batch"], text, end], [end], client=client))

    def test_after_all_of_them_in_one_reply(self):
        for client in ("console", "anthropic"):
            with self.subTest(client=client):
                self.assert_goes_on(self.chat([*CALLS.values(), "Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."], ["Hm.\n</think>\n\nNo."], client=client))

    def test_after_a_job_that_was_waited_for(self):
        for text in (OUT + frame(draw(0.5)), OUT + "It takes a while.\n\n" + frame(draw(0.5))):
            self.assert_goes_on(self.chat([text, "It runs.\n</think>\n\nI draw it.", "There.\n</think>\n\nA look at it.\n\n" + frame(calc("a", "1+1")), "So.\n</think>\n\nHere."], ["Hm.\n</think>\n\nYes."]))

    def test_after_more_calls_than_a_reply_has(self):
        with mock.patch.object(mini_batch, "MAX_BATCHES", 2):
            for text in (CALLS["a batch"], CALLS["answer text before the call"]):
                self.assert_goes_on(self.chat([text, text, text, "Three are too many."], ["Hm.\n</think>\n\nYes."]))

    def test_what_a_client_changed_parts_there_and_not_earlier(self):
        first, second = OUT + "One moment.\n\n" + frame(calc("a", "17*23")), "Then.\n</think>\n\nAnd again.\n\n" + frame(calc("b", "2+2"))
        turns = ([first, second, "Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."])

        def without_thinking(m):
            return {k: v for k, v in m.items() if k != "reasoning_content"}

        for edit, where in ((lambda m: {**m, "content": m["content"].replace("Done", "Gone")}, "Done"),
                            (lambda m: {**m, "content": m["content"].replace("And again.", "Once more.")}, "And again"),
                            (lambda m: {**m, "reasoning_content": m["reasoning_content"].replace("Then.", "Now.")}, "Then."),
                            (lambda m: {**m, "content": m["content"].replace("One moment.", "")}, "One moment"),
                            (without_thinking, "Plan.")):
            with self.subTest(where=where):
                (held, prompt), = self.chat(*turns, edit=edit)
                held, prompt = self.tok.decode(held), self.tok.decode(prompt)
                self.assertTrue(prompt.startswith(held[:held.index(where)]), prompt[-1500:])
                for text in ("And again.", "Once more.", "One moment."):
                    self.assertLessEqual(prompt.count(text), 1)

    def test_an_older_chat_keeps_the_calls_before_the_one_that_is_not_known_word_for_word(self):
        real, n = private_calls.keep, iter(range(9))
        with mock.patch.object(private_calls, "keep", lambda runs, shown, body, results, held=None, told="": real(runs, shown, body, results, held if next(n) != 1 else None, told)):
            (held, prompt), = self.chat([CALLS["a batch"]] * 3 + ["Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."])
        held, prompt = self.tok.decode(held), self.tok.decode(prompt)
        results = [i for i in range(len(held)) if held.startswith("<tool_response>\n[", i)]
        first = held.index("Plan.", results[0])                    # of the second call: its thinking is the same, its call is written by the template
        self.assertTrue(prompt.startswith(held[:first + len("Plan.\n</think>\n\n<tool_call>")]), prompt[-2500:])

    def test_the_pictures_of_a_call_come_back_in_their_places(self):
        self.chat([CALLS["a picture"], "Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."])
        self.assertEqual([len(p) for p in self.svc.embeddings.sent or []], [])         # a closer look counts what the user sent
        prompt = self.tok.decode(self.engine.requests[-1][0])
        self.assertEqual(prompt.count("<|image_pad|>"), 2 * len(PNG) + 30)
        # also when the call cannot stand word for word
        self.chat([CALLS["a picture"], "Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."], edit=lambda m: {**m, "reasoning_content": m["reasoning_content"].replace("Plan.", "Plans.")})
        self.assertEqual(self.tok.decode(self.engine.requests[-1][0]).count("<|image_pad|>"), 2 * len(PNG) + 30)

    def test_a_picture_that_cannot_be_read_any_more_is_left_out(self):
        self.chat([CALLS["a picture"], "Fine.\n</think>\n\nDone."], ["Hm.\n</think>\n\nYes."])
        text, plain = private_calls._noted("ab<P>c<P>de", [(9, 11)], [{"type": "text", "text": "gone!"}, {"type": "image"}], "<P>")
        self.assertEqual((text, plain), ("abgone!c<P>de", [(11, 13)]))


class Kept(unittest.TestCase):
    def test_a_release_before_this_one_takes_only_what_it_can_write(self):
        from serve.tests.test_thinking_batch import Tok
        tok, got = Tok(), []
        for text, picture in (("", None), ("One moment.", None), ("", b"p")):
            held = private_calls.Held(tok, tok.control_tokens, "<|image_pad|>")
            held.said += [text] if text else []
            held.pictures += [picture] if picture else []
            got.append(sorted(held.take(tok.encode("Hm."), 0)))
        self.assertEqual(got, [["whole"], ["held", "said"], ["held", "pictures"]])


class AsText(unittest.TestCase):
    def test_spelled_tokens_stay_text_and_a_picture_is_one_pad(self):
        from serve.tests.test_thinking_batch import Tok
        tok = Tok()
        ids = tok.encode("a <tool_call> é", parse_special=False) + tok.encode("<think>b<|vision_start|><|image_pad|><|image_pad|><|vision_end|>", parse_special=True)
        text, plain = private_calls.as_text(tok, ids, tok.control_tokens, "<|image_pad|>")
        self.assertEqual((text, plain), ("a <tool_call> é<think>b<|vision_start|><|image_pad|><|vision_end|>", [(2, 13)]))
        self.assertEqual(tok.encode(text, parse_special=True, plain=plain), [t for i, t in enumerate(ids) if i != len(ids) - 2])


if __name__ == "__main__":
    unittest.main()
