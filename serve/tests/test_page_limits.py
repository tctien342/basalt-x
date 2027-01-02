"""The console's chat and the server's own tools: no limit of calls unless one is set, the page's reminder behind a result, and the guard against one call again and again."""
import threading
import unittest

from serve.api.openai import openai_chunks
from serve.service import REPEAT_END, REPEATED
from serve.tests.test_thinking_batch import frame
from serve.tests.test_thinking_modes import service

ASK = [{"role": "user", "content": "Count."}]


def calc(n):
    return f"Hm {n}.\n" + frame({"id": "a", "tool": "internal_calculator", "args": {"expression": f"{n}+1"}})


class Limits(unittest.TestCase):
    def run_(self, rounds, defaults=None, same=False, **req):
        svc, engine = service(defaults or {}, [calc(1 if same else i) for i in range(rounds)] + ["Done.\n</think>\n\nThe end."])
        engine.max_context = 1 << 20
        self.svc, self.engine = svc, engine
        req = {"messages": ASK, "stream": True, "max_tokens": 100_000, **req}
        svc.takes_chat_template(req)
        ids, thinking, cap = svc.prepare(ASK, None, {}, 100_000, mini=True)
        svc.monitor.begin("/v1/chat/completions", req)
        chunks = [c for c in svc.monitor.capture(openai_chunks(svc, req, ids, thinking, None, cap, threading.Event()), "openai") if c]
        svc.monitor.finish()
        self.said = {"role": "assistant", "content": "", "reasoning_content": ""}
        for c in chunks:
            for k in ("content", "reasoning_content") if c.get("choices") else ():
                self.said[k] += c["choices"][0]["delta"].get(k) or ""
        self.steps = {c["private_step"]["index"] for c in chunks if "private_step" in c}
        self.guards = [c["loop_guard"] for c in chunks if "loop_guard" in c]
        return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))

    def read(self, i):
        return self.svc.tok.decode(list(self.engine.requests[i][0]))

    def test_the_console_has_none_and_other_clients_keep_theirs(self):
        self.assertIn("The end.", self.run_(30, console=True))
        self.assertEqual(len(self.steps), 30)
        self.assertNotIn("budget:", self.read(-1))
        self.run_(30)
        self.assertEqual(len(self.engine.requests), 18)             # 16 batches, the one over the limit, and its answer
        self.assertIn("budget: 1 helper call left", self.read(15))

    def test_what_is_set_holds_the_request_before_the_alias(self):
        for asked, alias, ran in ((None, 3, 3), (5, 3, 5), ("none", 3, 30), (2, None, 2)):
            with self.subTest(asked=asked, alias=alias):
                self.run_(30, {"max_tool_calls": alias} if alias else None, console=True, **({"max_tool_calls": asked} if asked else {}))
                self.assertEqual(len(self.engine.requests), ran + 2 if ran < 30 else 31)
        self.run_(30, {"max_tool_calls": 3}, max_tool_calls=9)      # a field of other clients with this name says nothing
        self.assertEqual(len(self.engine.requests), 5)

    def test_bad_fields_are_refused_from_the_console_alone(self):
        svc, _ = service({}, ["x"])
        for bad in ({"max_tool_calls": 0}, {"max_tool_calls": True}, {"max_tool_calls": "many"}, {"chat": "../x"}, {"chat": 5}, {"remind": {"after": 0, "every": 8, "text": "x"}},
                    {"remind": {"after": 1, "text": "x"}}, {"remind": {"after": 1, "every": 8, "text": "x" * 5000}}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    svc.takes_chat_template({"console": True, **bad})
                svc.takes_chat_template(bad)
                self.assertEqual((svc.request_ctx.chat, svc.request_ctx.most_calls, svc.request_ctx.remind), (None, None, None))

    def test_the_reminder_stands_behind_the_results_it_is_due_at(self):
        say = "Two steps of your list are open."
        self.run_(13, console=True, remind={"after": 3, "every": 8, "text": say})
        turn = f"<|im_start|>system\n{say}<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual([self.read(i).count(say) for i in range(14)], [0] * 3 + [1] * 8 + [2] * 3)
        self.assertIn(turn, self.read(3))
        held = self.read(13)                                        # the next request reads the same words in the same places
        ids, _, _ = self.svc.prepare([*ASK, self.said, {"role": "user", "content": "Go on."}], None, {}, 1000, mini=True)
        self.assertTrue(ids.text.startswith(held[:-len("<think>\n")]))
        self.run_(4, remind={"after": 1, "every": 1, "text": say})
        self.assertNotIn(say, self.read(-1))

    def test_one_call_again_and_again(self):
        self.run_(30, same=True, console=True)
        self.assertEqual((len(self.engine.requests), self.guards), (REPEAT_END, ["repeat"]))
        self.assertEqual([self.read(i).count(REPEATED) for i in range(REPEAT_END)], [0] * 5 + [1] * 3)
        self.run_(30, {"max_tool_calls": 12}, same=True)            # another client: its limit alone
        self.assertEqual((len(self.engine.requests), self.guards), (14, []))


if __name__ == "__main__":
    unittest.main()
