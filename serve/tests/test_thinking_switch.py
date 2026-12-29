"""A conversation that changes its thinking level (`Service._thinking_switch`): the prompt before the change stays as it was."""
from __future__ import annotations

import unittest

from serve import mini_batch
from serve.engine.lora import AdapterError, alias_defaults
from serve.service_prompt import THINKING_TOLD
from serve.tests.test_notes import store
from serve.tests.test_notes_prompt import SYSTEM, assistant, user
from serve.tests.test_warm import prompt, service

LOW, HIGH, MEDIUM, MAX = ({"reasoning_effort": e} for e in ("low", "high", "medium", "max"))
OFF = {"enable_thinking": False}
OPEN, SHUT = "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def before_reply(text):
    return text[:text.rindex("<|im_start|>assistant")]


class Switch(unittest.TestCase):
    ONE = [SYSTEM, user("first")]
    TWO = [*ONE, assistant("one"), user("second")]
    THREE = [*TWO, assistant("two"), user("third")]

    def setUp(self):
        self.svc, self.engine = service(store())

    def text(self, messages, level, **kw):
        return prompt(self.svc, messages, None, kwargs=level, prefs=True, **kw).body

    def test_each_change_is_told_once_and_all_before_it_stays(self):
        one = self.text(self.ONE, HIGH)
        two = self.text(self.TWO, LOW)
        three = self.text(self.THREE, MEDIUM)
        four = self.text([*self.THREE, assistant("three"), user("fourth")], MEDIUM)
        five = self.text([*self.THREE, assistant("three"), user("fourth"), assistant("four"), user("fifth")], HIGH)
        for was, now in ((one, two), (two, three), (three, four), (four, five)):
            self.assertTrue(now.startswith(before_reply(was)))
            self.assertTrue(now.endswith(OPEN))
        self.assertIn("second<|im_end|>\n<|im_start|>system\n" + THINKING_TOLD["low"], two)
        self.assertEqual([five.count(THINKING_TOLD[k]) for k in ("low", "medium", "xhigh")], [1, 1, 2])

    def test_off_and_on_again_keeps_the_helper_in_the_prompt(self):
        one = self.text(self.ONE, HIGH)
        two = self.text(self.TWO, OFF)
        three = self.text(self.THREE, HIGH)
        self.assertTrue(two.startswith(before_reply(one)) and two.endswith(SHUT))
        self.assertTrue(three.startswith(before_reply(two)) and three.endswith(OPEN))
        self.assertIn(mini_batch.TOOL_NAME, two)
        self.assertIn("second<|im_end|>\n<|im_start|>system\n" + THINKING_TOLD["off"], two)
        self.assertIn("third<|im_end|>\n<|im_start|>system\nThinking is on again. " + THINKING_TOLD["xhigh"], three)

    def test_a_chat_that_begins_without_thinking_has_the_opening_of_one_with_it(self):
        one = self.text(self.ONE, OFF)
        self.assertEqual(one[:one.index("<|im_start|>user")], (other := self.text([SYSTEM, user("another")], {}))[:other.index("<|im_start|>user")])
        self.assertTrue(self.text(self.TWO, HIGH).startswith(before_reply(one)))
        self.assertEqual(self.svc.mini_tools_on(None, None, OFF), "python")

    def test_the_same_message_again_at_another_level_and_a_tools_result(self):
        self.text(self.ONE, HIGH)
        self.assertIn(THINKING_TOLD["low"], self.text(self.TWO, LOW))
        again = self.text(self.TWO, HIGH)
        self.assertNotIn(THINKING_TOLD["low"], again)
        self.assertEqual(again.count(THINKING_TOLD["xhigh"]), 1)
        self.assertEqual(self.text(self.TWO, HIGH), again)
        max_ = prompt(self.svc, self.TWO, None, kwargs=MAX, prefs=True)
        self.assertEqual((max_.body, type(max_).__name__), (again, "_MaxThinkingText"))
        call = {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": {"path": "x"}}}
        chat = [*self.TWO, {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c", "content": "a result"}]
        self.assertIn("a result\n</tool_response><|im_end|>\n<|im_start|>system\n" + THINKING_TOLD["low"], self.text(chat, LOW))

    def test_a_level_from_the_start_is_at_the_top_alone(self):
        text = self.text([user("quick")], LOW)
        self.assertEqual(text.count(THINKING_TOLD["low"]), 1)
        self.assertLess(text.index(THINKING_TOLD["low"]), text.index("<|im_start|>user"))
        self.assertNotIn(THINKING_TOLD["xhigh"], text)

    def test_turned_off_for_the_alias_or_a_program_reading_the_answer(self):
        self.text(self.ONE, HIGH)
        plain = prompt(self.svc, self.TWO, None, kwargs=OFF, prefs=False)     # mini_tools_on in there: tool choice auto
        self.assertIn(mini_batch.TOOL_NAME, plain.body)
        ids, _, _ = self.svc.prepare(self.TWO, None, dict(OFF), 64, mini=self.svc.mini_tools_on("none", None, OFF), prefs=False)
        self.assertNotIn(mini_batch.TOOL_NAME, ids.body)
        self.assertNotIn(THINKING_TOLD["off"], ids.body)
        self.svc.alias_defaults = lambda: {"thinking_switch": "off"}
        self.assertFalse(self.svc.mini_tools_on(None, None, OFF))
        two = self.text(self.TWO, LOW)
        self.assertLess(two.index(THINKING_TOLD["low"]), two.index("<|im_start|>user"))

    def test_the_alias_page_is_told_of_the_model_whatever_an_alias_says(self):
        self.svc.alias_defaults = lambda: {"thinking_switch": "off"}
        self.assertEqual((self.svc.can_switch_thinking(), self.svc.switches_thinking()), (True, False))
        store_, self.svc.notes = self.svc.notes, None                             # the server gives the store after the library
        ask = self.svc.can_switch_thinking
        self.assertFalse(ask())
        self.svc.notes = store_
        self.assertTrue(ask())

    def test_the_setting_is_on_or_off_and_no_sampling_field(self):
        self.assertEqual(alias_defaults("a", {"thinking_switch": "off"}), (("thinking_switch", "off"),))
        with self.assertRaises(AdapterError):
            alias_defaults("a", {"thinking_switch": True})
        self.svc.alias_defaults = lambda: {"thinking_switch": "off", "top_k": 5}
        self.assertEqual(self.svc.with_defaults({}), {"top_k": 5})


if __name__ == "__main__":
    unittest.main()
