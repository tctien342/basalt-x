"""A call that repeats itself is dropped and written again: private, the client's before and after its first part went out, twice in a reply, and the turn after."""
import json
import tempfile
import threading
import unittest
from unittest import mock

from serve import private_calls, scratch
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.api.openai import openai_chunks, openai_collect
from serve.api.responses import Assembler
from serve.frontend import openai_to_messages
from serve.tests.test_thinking_batch import calc, frame
from serve.tests.test_tool_jobs import ASK, Base
from serve.util.text import IM_END

OUT = "Plan.\n</think>\n\n"
WRITE = {"name": "write", "description": "Writes a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path", "text"]}}
END = "\n</parameter>\n</function>\n</tool_call>"
PRIVATE = '<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n[{"id": "p", "code": "x = [' + "'ai'," * 40
AGAIN = f"<|im_end|>\n<|im_start|>system\n{private_calls.AGAIN}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def write(text, end=END):
    return f"<tool_call>\n<function=write>\n<parameter=path>\na.html\n</parameter>\n<parameter=text>\n{text}{end}"


HALF, GOOD = write("Đđ" * 60, ""), write("short")


class Again(Base):
    def replies(self, *script):
        """A service whose engine writes these texts; the loop guard stops each that is not `ok`."""
        self.home = tempfile.mkdtemp(dir=self.home)
        svc = self.service(*(text for text, _ in map(self.pair, script)))
        causes, real = [cause for _, cause in map(self.pair, script)], self.engine.generate

        self.sampling = []

        def generate(ids, cap, sampling, *args, **kw):
            cause = causes.pop(0)
            self.sampling.append(sampling or {})
            for t in real(ids, cap, sampling, *args, **kw):
                if not (cause and t in svc.stop_ids):       # the guard stops it in the middle
                    yield t
            self.engine.last = {"finish": "stop", "loop_guard": cause}
        self.engine.generate = generate
        return svc

    @staticmethod
    def pair(x):
        return x if isinstance(x, tuple) else (x, "loop_stop")

    def ask(self, api, *script, tools=(WRITE,), console=False, stream=True, thinking=True, messages=ASK, force=None, svc=None):
        svc = self.svc = svc or self.replies(*script)
        req = {"messages": messages, "stream": stream, "max_tokens": 4096, **({"console": True} if console else {})}
        ids, thinks, cap = svc.prepare(messages, list(tools), {} if thinking else {"enable_thinking": False}, 4096, mini=True)
        args = (svc, req, ids, thinks, list(tools), cap, threading.Event())
        if api == "openai":
            return [c for c in openai_chunks(*args, force) if c]
        if api == "anthropic":
            return [e for e in anthropic_events(*args, force) if e]
        asm, out = Assembler(req, "m", len(ids), {}, False), []
        for kind, x in svc.run(ids, thinks, list(tools), cap, req, threading.Event(), stream_tools=stream):
            out += asm.feed(x) if kind == "event" else asm.finish(x) if kind == "done" else []
        return out

    def engine_read(self, i):
        return self.tok.decode(list(self.engine.requests[i][0]))

    def banned(self, i):
        (call,) = self.tok.encode("<tool_call>", parse_special=True)
        return call in (self.sampling[i].get(BIAS_KEY) or {})

    def counts(self):
        return tuple(self.svc.engine_settings.guarded.values())


def ok(text):
    return text, None


class PrivateCalls(Again):
    def test_it_is_told_and_writes_the_call_again(self):
        for lead, close in ((OUT, ""), (OUT + "One moment.\n\n", ""), ("So.\n\n", "</think>\n\n")):
            with self.subTest(lead=lead):
                body = openai_collect(self.ask("openai", lead + PRIVATE, ok("Shorter.\n</think>\n\n" + frame(calc("a", "6*7"))), ok("Fine.\n</think>\n\n42."), tools=()))
                first, second, third = (self.engine_read(i) for i in range(3))
                self.assertEqual(second, first + lead + close + AGAIN)
                self.assertIn('"value":"42"', third)
                self.assertFalse(self.banned(1) or self.banned(2))
                msg = body["choices"][0]["message"]
                self.assertTrue(msg["content"].endswith("42."))
                self.assertRegex(msg["reasoning_content"], r"\*\*🧮 Tools\*\* · a call repeated itself, so it was dropped and is written again · [0-9a-f]{12}\n")
                self.assertNotIn("'ai'", json.dumps(body))
                self.assertEqual((body["choices"][0]["finish_reason"], body["usage"].get("loop_guard"), self.counts()), ("stop", None, (0, 0, 1)))

    def test_a_second_loop_is_dropped_and_no_call_follows(self):
        body = openai_collect(self.ask("openai", OUT + PRIVATE, "Again.\n</think>\n\n" + PRIVATE, ok("I cannot."), tools=()))
        self.assertEqual(self.engine_read(2), self.engine_read(1) + "Again.\n</think>\n\n")
        self.assertEqual([self.banned(i) for i in range(3)], [False, False, True])
        self.assertEqual((body["choices"][0]["message"]["content"], body["choices"][0]["finish_reason"], self.counts()), ("I cannot.", "stop", (0, 0, 2)))

    def test_without_room_for_the_words_it_goes_on_without_calls(self):
        svc = self.replies(OUT + PRIVATE, ok("17."))
        with mock.patch.object(type(svc), "_limit_in_context", lambda self, max_new, n, held: n):
            self.ask("openai", tools=(), svc=svc)
        self.assertEqual(self.engine_read(1), self.engine_read(0) + OUT)
        self.assertTrue(self.banned(1))


class ClientCalls(Again):
    def test_before_a_part_went_out_it_is_written_again(self):
        for lead, close in ((OUT, ""), ("So.\n\n", "</think>\n\n")):
            with self.subTest(lead=lead):
                body = openai_collect(self.ask("openai", lead + HALF, ok("Shorter.\n</think>\n\n" + GOOD), stream=False))
                self.assertEqual(self.engine_read(1), self.engine_read(0) + lead + close + AGAIN)
                (call,) = body["choices"][0]["message"]["tool_calls"]
                self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "a.html", "text": "short"})
                self.assertEqual((body["choices"][0]["finish_reason"], self.counts()), ("tool_calls", (0, 0, 1)))
                self.assertNotIn("Đđ", json.dumps(body, ensure_ascii=False))
        msg = anthropic_collect(self.ask("anthropic", OUT + HALF, ok("Shorter.\n</think>\n\n" + GOOD), stream=False))
        self.assertEqual((msg["stop_reason"], [b["input"] for b in msg["content"] if b["type"] == "tool_use"]), ("tool_use", [{"path": "a.html", "text": "short"}]))
        done = self.ask("responses", OUT + HALF, ok("Shorter.\n</think>\n\n" + GOOD), stream=False)[-1]
        self.assertEqual((done["type"], [i["status"] for i in done["response"]["output"] if i["type"] == "function_call"]), ("response.completed", ["completed"]))

    def test_a_second_loop_is_dropped_and_no_call_follows(self):
        body = openai_collect(self.ask("openai", OUT + HALF, "Again.\n</think>\n\n" + HALF, ok("I cannot."), stream=False))
        self.assertTrue(self.banned(2))
        self.assertEqual((body["choices"][0]["message"]["content"], body["choices"][0]["message"].get("tool_calls")), ("I cannot.", None))

    def test_without_thinking_the_answer_goes_on_and_no_record_is_shown(self):
        body = openai_collect(self.ask("openai", "Hm.\n\n" + HALF, ok(GOOD), thinking=False, stream=False))
        self.assertTrue(self.engine_read(1).endswith("Hm.\n\n" + AGAIN + "\n</think>\n\n"))
        self.assertNotIn("reasoning_content", body["choices"][0]["message"])
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")

    def test_a_half_call_that_went_out_ends_as_one_cut_at_the_limit(self):
        chunks = self.ask("openai", OUT + HALF)
        arguments = "".join(c["function"].get("arguments", "") for x in chunks for c in x["choices"][0]["delta"].get("tool_calls", ()))
        with self.assertRaises(ValueError):
            json.loads(arguments)
        self.assertEqual((chunks[-1]["choices"][0]["finish_reason"], chunks[-1]["usage"]["loop_guard"], len(self.engine.requests)), ("length", "terminated", 1))
        self.assertFalse(any("loop_guard" in c for c in chunks))
        events = self.ask("anthropic", OUT + HALF)
        self.assertEqual([e["delta"]["stop_reason"] for name, e in events if name == "message_delta"], ["max_tokens"])
        self.assertFalse([b for b in anthropic_collect(events)["content"] if b["type"] == "tool_use"])
        last = self.ask("responses", OUT + HALF)[-1]
        self.assertEqual((last["type"], last["response"]["incomplete_details"]), ("response.incomplete", {"reason": "max_output_tokens"}))
        self.assertEqual([i["status"] for i in last["response"]["output"] if i["type"] == "function_call"], ["incomplete"])
        self.assertEqual(self.counts(), (0, 1, 0))

    def test_the_consoles_chat_takes_it_back(self):
        for more in ((), (GOOD,)):                      # and it may write several calls then
            chunks = self.ask("openai", OUT + HALF, ok("Shorter.\n</think>\n\n" + "\n".join((GOOD, *more))), console=True)
            calls, backs = [], 0
            for c in chunks:                            # as ui/src/features/chat/store.ts does
                if c.get("loop_guard") == "call":
                    calls.pop()
                    backs += 1
                for p in c["choices"][0]["delta"].get("tool_calls", ()):
                    while len(calls) <= p["index"]:
                        calls.append(None)
                    calls[p["index"]] = calls[p["index"]] or {"arguments": ""}
                    calls[p["index"]]["arguments"] += p["function"].get("arguments", "")
            self.assertEqual([json.loads(c["arguments"])["text"] for c in calls if c], ["short"] * (1 + len(more)))
            self.assertEqual((backs, chunks[-1]["choices"][0]["finish_reason"], self.counts()), (1, "tool_calls", (0, 0, 1)))

    def test_taken_back_and_not_written_again_is_no_call(self):
        chunks = self.ask("openai", OUT + HALF, ok("Fine.\n</think>\n\nI leave it."), console=True)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_the_request_log_forgets_it_too(self):
        svc = self.replies(OUT + HALF, ok("Shorter.\n</think>\n\n" + GOOD))
        svc.monitor.begin("/v1/chat/completions", {"stream": True})
        list(svc.monitor.capture(iter(self.ask("openai", console=True, svc=svc)), "openai"))
        self.assertEqual([json.loads(c["arguments"])["text"] for c in svc.monitor.trace.record["tool_calls"]], ["short"])

    def test_the_conversation_is_known_by_the_calls_that_stayed(self):
        svc, keys = self.replies(OUT + HALF, ok("Shorter.\n</think>\n\nIt is short.")), []
        prepare = svc.prepare

        def prepared(*args, **kw):
            out = prepare(*args, **kw)
            svc.request_ctx.prepared["scratch"].heard = keys.append
            return out
        with mock.patch.object(svc, "prepare", prepared):
            self.ask("openai", console=True, svc=svc)
        self.assertEqual(keys, [scratch.after(scratch._digests(ASK)[0], "It is short.", [])])

    def test_calls_that_are_whole_run_and_end_the_reply(self):
        for console in (False, True):
            with self.subTest(console=console):
                chunks = self.ask("openai", OUT + GOOD + "\n" + HALF, stream=console, console=console)
                if console:
                    self.assertEqual((chunks[-1]["choices"][0]["finish_reason"], sum("loop_guard" in c for c in chunks)), ("tool_calls", 1))
                else:
                    body = openai_collect(chunks)
                    self.assertEqual((body["choices"][0]["finish_reason"], len(body["choices"][0]["message"]["tool_calls"]), body["choices"][0]["message"]["content"]), ("tool_calls", 1, None))
                self.assertEqual(len(self.engine.requests), 1)

    def test_a_call_the_client_asked_for_is_cut_off(self):
        body = openai_collect(self.ask("openai", ok("Plan.\n</think>\n\n"), "a.html\n</parameter>\n<parameter=text>\n" + "Đđ" * 60, stream=False, force="<tool_call>\n<function=write>\n<parameter=path>\n"))
        self.assertEqual((body["choices"][0]["finish_reason"], body["choices"][0]["message"].get("tool_calls")), ("length", None))
        self.assertNotIn("Đđ", json.dumps(body, ensure_ascii=False))


class NextTurn(Again):
    def goes_on(self, *script, tools=(), edit=None, stream=False, offered=True):
        """What the engine holds after a reply, and the next prompt."""
        svc = self.replies(*script, ok("Hm.\n</think>\n\nYes."))
        svc.mini_tools_helper = offered
        msg = openai_collect(self.ask("openai", tools=tools, svc=svc, stream=stream))["choices"][0]["message"]
        held = list(self.engine.requests[-1][0]) + self.tok.encode(self.pair(script[-1])[0] + IM_END, parse_special=True)
        rows = [*ASK, edit(msg) if edit else msg, *({"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in msg.get("tool_calls", ())), *([] if msg.get("tool_calls") else [{"role": "user", "content": "Nice?"}])]
        self.ask("openai", tools=tools, svc=svc, messages=openai_to_messages({"messages": rows})[0])
        return self.tok.decode(held), self.engine_read(-1)

    def test_nothing_is_read_again(self):
        fine = ok("Fine.\n</think>\n\nDone.")
        for name, tools, script in (
                ("behind the thinking", (), (OUT + PRIVATE, fine)), ("in the thinking", (), ("So.\n\n" + PRIVATE, fine)),
                ("behind answer text", (), (OUT + "One moment.\n\n" + PRIVATE, fine)),
                ("a call before it and one behind", (), (ok(OUT + frame(calc("a", "1+1"))), "Then.\n</think>\n\n" + PRIVATE, ok("Shorter.\n</think>\n\n" + frame(calc("a", "6*7"))), fine)),
                ("twice", (), (OUT + PRIVATE, "Again.\n</think>\n\n" + PRIVATE, ok("I cannot."))),
                ("the client's", (WRITE,), (OUT + HALF, fine)), ("the client's, in the thinking", (WRITE,), ("So.\n\n" + HALF, fine)),
                ("the client's, written again", (WRITE,), (OUT + HALF, ok("Shorter.\n</think>\n\n" + GOOD)))):
            for offered in (True, False) if tools else (True,):
                with self.subTest(name, offered=offered):
                    held, prompt = self.goes_on(*script, tools=tools, offered=offered)
                    self.assertTrue(prompt.startswith(held), f"\n--- held ---\n{held[-900:]}\n--- asked ---\n{prompt[-1500:]}")

    def test_where_the_client_changed_the_thinking_the_words_alone_stand(self):
        held, prompt = self.goes_on(OUT + PRIVATE, ok("Fine.\n</think>\n\nDone."), edit=lambda m: {**m, "reasoning_content": m["reasoning_content"].replace("Plan.", "Plans.")})
        self.assertIn("Plans.\n</think>\n\n" + AGAIN, prompt)
        self.assertNotIn("internal_mini_batch", prompt[prompt.index("Plans."):])
        self.assertNotIn("🧮", prompt)


if __name__ == "__main__":
    unittest.main()
