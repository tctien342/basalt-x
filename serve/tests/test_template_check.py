"""The checks and hints of a chat template (serve/template_check.py, template_hints.py): each with a template that has exactly its fault; the original has none."""
import re
import unittest
from pathlib import Path
from unittest import mock

from serve import chat_templates, template_check, template_hints, template_view, template_words
from serve.api import chat_templates as api
from serve.models.qwen import IDENTITY, Qwen
from serve.template_env import environment
from serve.tests import test_chat_templates
from serve.tests.test_chat_templates import ORIGINAL, WORDED, Base


def swap(old: str, new: str, source: str = ORIGINAL, count: int = 1) -> str:
    assert source.count(old) >= 1, old
    return source.replace(old, new, count)


USER_TURN = "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}"
OLD_REPLY = "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}"
PICTURE = "{{- '<|vision_start|><|image_pad|><|vision_end|>' }}"
LATE = "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}"
OPENS = "{{- '<think>\\n' }}"
# check -> (level, a template with its fault, the checks that may speak too because the same words break them)
FAULTS = {
    "compiles": ("stop", swap("{%- endmacro %}", "{%- endmacr %}"), ()),
    "samples": ("stop", swap("{%- set num_sys", "{%- if messages[-1].content == '' %}{{ nothing.here }}{%- endif %}\n{%- set num_sys"), ("odd-input",)),
    "odd-input": ("stop", swap("{%- set num_sys", "{%- if messages[0].role == 'assistant' %}{{ nothing.here }}{%- endif %}\n{%- set num_sys"), ()),
    "settings": ("stop", swap("not in ('xhigh', 'medium', 'low')", "not in ('xhigh', 'medium')"), ()),
    "repeatable": ("stop", swap("{{- '\\n\\n' + merged_system }}", "{{- '\\n\\n' + merged_system }}{%- endif %}{%- if tools %}{{- range(9999)|random }}"), ("next-turn", "private-calls")),
    "content": ("stop", swap(USER_TURN, USER_TURN.replace("+ content +", "+ content|upper +")), ("markers", "steering", "pictures", "late-system")),
    "markers": ("stop", swap("'\\n\\n' + merged_system", "'\\n\\n<|im_sep|>' + merged_system"), ()),
    "turns": ("stop", swap(USER_TURN, USER_TURN.replace("'<|im_end|>' + '\\n'", "'\\n'")), ("steering",)),
    "generation": ("stop", swap(OPENS, "{{- '<think>' }}"), ("next-turn", "private-calls", "results")),
    "thinking": ("stop", swap(OLD_REPLY, OLD_REPLY.replace("<think>", "Thought:").replace("</think>", "Answer:")), ("next-turn", "private-calls")),
    "next-turn": ("stop", swap(OLD_REPLY, OLD_REPLY.replace("+ content }}", "+ ' ' + content }}")), ("private-calls",)),
    "old-thinking": ("warn", swap("{%- if preserve_thinking is undefined or preserve_thinking is true or loop", "{%- if preserve_thinking is true or loop"), ()),
    "private-calls": ("stop", swap("message.reasoning_content is string", "message.reasoning_content is string and message.reasoning_content[:5] != 'held-'"), ()),
    "tools": ("stop", swap("{{- tool | tojson }}", "{{- tool.function.name }}"), ()),
    "taught-form": ("stop", swap("<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\nthat can span\\nmultiple lines\\n</parameter>\\n</function>",
                                 '{\\"name\\": \\"example\\", \\"arguments\\": {}}'), ()),
    "calls": ("stop", swap("args_value | tojson | safe", "args_value | string"), ()),
    "results": ("stop", swap("{{- '\\n<tool_response>\\n' }}", "{{- '\\n<tool_response>' }}"), ()),
    "late-system": ("stop", swap(LATE, LATE.replace("system", "user")), ()),
    "steering": ("stop", swap(USER_TURN, USER_TURN.replace("'\\n' + content", "'\\n' + ('(later) ' if loop.index0 > 1 else '') + content")), ()),
    "pictures": ("stop", swap(PICTURE, PICTURE.replace("<|vision_start|>", "")), ()),
    "plain-text": ("stop", swap(USER_TURN, USER_TURN.replace("+ content +", "+ content|replace('<i></i>', '') +")), ()),
    "effort": ("warn", swap("{%- elif resolved_reasoning_effort == 'low' %}", "{%- elif resolved_reasoning_effort == 'nothing' %}"), ()),
    "own-part": ("warn", swap("{{- \"\\n\" }}\n        {{- tool | tojson }}", "{{- \" \" }}\n        {{- tool | tojson }}"), ()),
    "length": ("warn", swap("{{- '<|im_end|>\\n' }}\n{%- else %}", "{{- '<|im_end|>\\n' }}\n{%- else %}\n{%- if not merged_system %}{%- set merged_system = 'Be good. ' * 200 %}{%- endif %}"), ()),
    "limits": ("stop", swap("{%- set num_sys", "{%- if messages|length > 50 %}{%- for a in range(99999) %}{%- for b in range(99999) %}{%- endfor %}{%- endfor %}{%- endif %}\n{%- set num_sys"), ()),
}


class Looks(Base):
    def setUp(self):
        super().setUp()
        self.svc, _ = self.service()
        self.svc.chat_templates.studio.seconds = 2.0

    def look(self, source):
        got = template_check.check(self.svc.chat_templates, source)
        return got, {c["id"]: c for c in got["checks"] if c["level"] != "ok"}


class ModelsOwnWords(Looks):
    """Agnes-3.1-Pro: the text about the model stands in the original; an alias goes without it by a template of its own."""

    def setUp(self):
        own = Path(__file__).with_name("fixtures").joinpath("agnes_chat_template.jinja").read_text(encoding="utf-8")
        self.original = Qwen().template(own).source
        self.enterContext(mock.patch.object(test_chat_templates, "ORIGINAL", self.original))
        super().setUp()

    def test_the_original_and_one_without_the_words_pass(self):
        without = IDENTITY.sub('{%- set forced_system = "" %}', self.original)
        self.assertNotEqual(without, self.original)
        for source in (self.original, without):
            got, found = self.look(source)
            self.assertEqual((got["ok"], got["error"], found), (True, None, {}))
        self.assertIn("You are Agnes", self.prompt(self.svc))
        self.save(self.svc, "plain", without)
        self.aliases(self.svc, quiet="plain", m=None)
        self.assertNotIn("Agnes", self.prompt(self.svc, "quiet"))
        self.assertIn("You are Agnes", self.prompt(self.svc, "m"))


class Checks(Looks):
    def test_the_original_passes_all(self):
        got, found = self.look(ORIGINAL)
        self.assertEqual((got["ok"], got["error"], found, got["hints"]), (True, None, {}, []))
        self.assertEqual(tuple(c["id"] for c in got["checks"]), template_check.IDS)
        self.assertEqual(self.look(WORDED)[1], {})

    def test_what_a_fault_does_at_a_syntax_error(self):
        got, found = self.look("{%- if x %}\n  {{ messages }}")
        self.assertEqual((got["ok"], [c["id"] for c in got["checks"]], got["error"]["line"]), (False, ["compiles"], 2))

    def test_a_template_that_leaves_old_thinking_out_has_the_servers_calls_as_messages(self):
        svc = self.svc
        self.save(svc, "mine", FAULTS["old-thinking"][1])
        mine = svc.chat_templates.of("mine")
        self.assertFalse(svc.chat_templates.keeps_thinking(mine))
        self.assertTrue(svc.chat_templates.keeps_thinking(svc.template))
        self.assertTrue(chat_templates.keeps_thinking(svc.template))

    def test_an_alias_cannot_have_one_that_stops_and_keeps_its_own_when_the_text_is_saved(self):
        svc = self.svc
        self.save(svc, "bad", FAULTS["turns"][1])
        self.assertIn("does not pass the checks", svc.chat_templates.refusal("bad"))
        self.assertIsNone(svc.chat_templates.of("bad"))
        self.save(svc, "good", WORDED)
        self.assertIsNone(svc.chat_templates.refusal("good"))
        self.aliases(svc, a="good")
        status, got = api.change(svc, "PUT", "/v1/chat-templates/good", {"source": FAULTS["turns"][1], "rev": 1})
        self.assertEqual((status, [c["id"] for c in got["checks"] if c["level"] == "stop"][0]), (409, "turns"))
        self.assertEqual(api.change(svc, "PUT", "/v1/chat-templates/good", {"source": ORIGINAL, "rev": 1})[0], 200)
        listed = {t["id"]: t["status"] for t in api.get(svc, "/v1/chat-templates")[1]["templates"]}
        self.assertEqual(listed["bad"], "stop")


class Faulty(Looks):
    def each(self, part):
        self.assertEqual(set(FAULTS), set(template_check.IDS))
        for ident in template_check.IDS[part::3]:
            level, source, others = FAULTS[ident]
            with self.subTest(check=ident):
                got, found = self.look(source)
                self.assertIn(ident, found)
                self.assertEqual(found[ident]["level"], level)
                self.assertRegex(found[ident]["detail"], r"^[^\n]*[^.]\.$")
                self.assertEqual(set(found) - {ident} - set(others), set())
                self.assertEqual(got["ok"], level == "warn")
                line = found[ident]["line"]
                self.assertTrue(line is None or 1 <= line <= len(source.splitlines()))


class FaultsA(Faulty):
    def test_each_finds_its_fault(self):
        self.each(0)


class FaultsB(Faulty):
    def test_each_finds_its_fault(self):
        self.each(1)


class FaultsC(Faulty):
    def test_each_finds_its_fault(self):
        self.each(2)


# (what is wrong with a line, the word of the message, the text after the fix; None: no fix)
HINTS = (
    ("{%- if tools %}\nx\n", "never closed", "{%- if tools %}\nx\n{%- endif %}"),
    ("{%- for m in messages %}\n{%- if m.role %}\nx\n{%- endfor %}", "never closed", "{%- for m in messages %}\n{%- if m.role %}\nx\n{%- endif %}\n{%- endfor %}"),
    ("{%- if tools %}x{%- endfi %}", "no statement endfi", "{%- if tools %}x{%- endif %}"),
    ("{{- messages|lenght }}", "no filter lenght", "{{- messages|length }}"),
    ("{%- if tools is defind %}x{%- endif %}", "no test defind", "{%- if tools is defined %}x{%- endif %}"),
    ("{%- if enable_thinkng is defined %}x{%- endif %}", "no enable_thinkng", "{%- if enable_thinking is defined %}x{%- endif %}"),
    ("{{- bos_token }}", "passes no bos_token", None),
    ("{%- for message in messages %}{{- message.reasoning }}{%- endfor %}", "no reasoning", "{%- for message in messages %}{{- message.reasoning_content }}{%- endfor %}"),
    ("{%- for message in messages[::-1] %}{{- message['contnt'] }}{%- endfor %}", "no contnt", "{%- for message in messages[::-1] %}{{- message['content'] }}{%- endfor %}"),
    ("{%- for tool in tools %}{{- tool }}{%- endfor %}", "tojson", "{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}"),
    ("{%- set c = messages[0].tool_calls[0] %}{{- c.function.arguments }}", "tojson", "{%- set c = messages[0].tool_calls[0] %}{{- c.function.arguments | tojson }}"),
    ("{{- '<|im_strat|>user' }}", "no marker", "{{- '<|im_start|>user' }}"),
    ("ế<|im_end>\n", "no marker", "ế<|im_end|>\n"),
    ("{{- 'a' }}\n{{ 'b' }}", "line break", "{{- 'a' }}\n{{- 'b' }}"),
    ("{%- set seen = false %}{%- for m in messages %}{%- set seen = true %}{%- endfor %}{{- seen }}", "forgets seen", None),
)
# right as they are, though they look like one of these
FINE = (
    "{%- if tools_in_user is defined and tools_in_user %}x{%- endif %}", "{%- for message in messages %}{{- message.get('role') }}{%- endfor %}",
    "{{- 'a\\n' }}\n{{- 'b' }}\n{#- c #}", "{%- set text %}\nabc\n{%- endset %}{{- text }}", "{%- raw %}{% if %}{%- endraw %}", "{%- macro f(x, y=1) %}{{- x ~ y }}{%- endmacro %}{{- f('<tools>', y=2) }}",
    "{%- set ns = namespace(seen=false) %}{%- for m in messages %}{%- set ns.seen = true %}{%- endfor %}{{- ns.seen }}", "{{- reasoning_effort|default('low') }}", "{# {% if %} #}x",
    "{%- for name, value in {'a': 1}|items %}{{- name ~ value }}{%- endfor %}",
)


def fixed(source, fix):
    lines = source.split("\n")

    def at(place):
        return sum(len(x) + 1 for x in lines[:place[0] - 1]) + place[1] - 1
    return source[:at(fix["from"])] + fix["insert"] + source[at(fix["to"]):]


class SaidInOtherWords(Looks):
    """Templates that are right and say more than the original does."""
    def test_a_sentence_about_the_marks_is_no_example_and_a_tools_word_may_stand_elsewhere(self):
        self.assertIn("</IMPORTANT>", ORIGINAL)
        more = ORIGINAL.replace("</IMPORTANT>", "- Write the <tool_call> block first. Each <tool_call></tool_call> block is closed. Do not nest <tool_call> blocks.\\n</IMPORTANT>")
        more = "{%- set ns0 = 'Always keep the text and its tags.' %}\n" + more.replace("{{- '# Tools", "{{- ns0 + '# Tools").replace("<|im_start|>assistant\\n", "<|im_start|>assistant\\n")
        found = self.look(more)[1]
        self.assertEqual({"tools", "taught-form"} & set(found), set())

    def test_other_names_asked_for_with_care_get_no_hint(self):
        svc = self.svc
        care = ("{%- set _terse = 'x' %}{%- if terse is defined and terse %}{{ _terse }}{%- endif %}"
                "{%- for message in messages %}{%- if message.reasoning_content %}{{ message.reasoning_content }}{%- elif message.thinking is defined %}{{ message.thinking }}{%- endif %}{%- endfor %}")
        self.assertEqual([h["message"] for h in template_hints.hints(svc, care) if "terse" in h["message"] or "thinking" in h["message"]], [])
        typo = "{%- if enable_thinkin is defined and enable_thinkin %}x{%- endif %}{%- for message in messages %}{{ message.thinking }}{%- endfor %}"
        self.assertEqual(sorted({h["message"] for h in template_hints.hints(svc, typo)}), ["A message has no thinking.", "There is no enable_thinkin."])


class Hints(Base):
    def test_each_hint_and_its_fix(self):
        svc, _ = self.service()
        for source, said, want in HINTS:
            with self.subTest(source=source):
                got = template_hints.hints(svc, source)
                self.assertEqual(len(got), 1, got)
                self.assertIn(said, got[0]["message"])
                self.assertEqual(got[0]["fix"] and fixed(source, got[0]["fix"]), want)
                if want is not None:
                    self.assertEqual(template_hints.hints(svc, want), [])

    def test_a_field_that_the_models_own_template_reads_is_no_mistake(self):
        svc, _ = self.service()
        source = "{%- for message in messages %}{{- message.reasoning }}{%- endfor %}"
        self.assertEqual(len(template_hints.hints(svc, source)), 1)
        svc.template.source += "{#- message['reasoning'] -#}"
        self.assertEqual(template_hints.hints(svc, source), [])

    def test_none_where_nothing_is_wrong(self):
        svc, _ = self.service()
        for source in (ORIGINAL, WORDED, *FINE):
            with self.subTest(source=source[:60]):
                self.assertEqual(template_hints.hints(svc, source), [])

    def test_what_the_editor_puts_in_can_be_read(self):
        svc, _ = self.service()
        env, words = environment(), template_words.words(svc)
        for w in words["snippets"]:
            env.parse(re.sub(r"\$\{(\w*)\}", r"\1", w["insert"]))
        own = {w["name"]: re.sub(r"\$\{(\w*)\}", r"\1", w["insert"]) for w in words["statements"]}
        for name, said in {**own, "filter": "filter upper"}.items():
            around = "{% for x in y %}" + "{% " + said + " %}" + "{% endfor %}" if name in ("break", "continue") else \
                "{% if a %}{% " + said + " %}{% endif %}" if name in ("elif", "else") else "{% " + said + " %}" + ("{% end" + name + " %}" if "end" + name in own and name != "set" else "")
            if not name.startswith("end"):
                with self.subTest(statement=name):
                    env.from_string(around)
        for kind, line in (("filters", "{{ x|%s }}"), ("functions", "{{ %s }}")):
            for w in words[kind]:
                with self.subTest(word=w["name"]):
                    env.from_string(line % re.sub(r"\$\{(\w*)\}", r"\1", w["insert"]))

    def test_it_stands_any_text(self):
        svc, _ = self.service()
        for source in ("", "{%", "{{", "{% %}", "}}{{", "{% endif %}", "{{ a.b.c[", "{% set %}", "'" * 99, "{%- if " * 500, "((" * 3000 + "{{" + "(" * 3000):
            with self.subTest(source=source[:20]):
                self.assertIsInstance(template_hints.hints(svc, source), list)


class Docs(Looks):
    """docs/chat-templates.md: what it shows is so."""

    def setUp(self):
        super().setUp()
        self.text = api.DOCS.read_text(encoding="utf-8")

    def fences(self, kind, text=None):
        return re.findall(rf"^```{kind}\n(.*?)\n```$", self.text if text is None else text, re.M | re.S)

    def example(self, number):
        """The original with each first block of the example's pairs replaced by the second."""
        part = re.search(rf"^## Example {number}:.*?(?=^## )", self.text, re.M | re.S)[0]
        blocks, source = self.fences("jinja", part), ORIGINAL
        self.assertTrue(blocks and len(blocks) % 2 == 0)
        for old, new in zip(blocks[::2], blocks[1::2]):
            self.assertEqual(source.count(old), 1, old)
            source = source.replace(old, new)
        return source

    def prompt_of(self, source, sample, **settings):
        return template_view.render(self.svc, {"sample": sample, "settings": settings}, source)

    def test_the_first_look_and_every_piece_of_jinja(self):
        want = self.fences("text")[0]
        self.assertEqual(self.prompt_of(ORIGINAL, "system")["prompt"], want + "\n")
        for piece in self.fences("jinja"):
            if "elif" not in piece.split("%}")[0] and piece.count("{%- if ") == piece.count("{%- endif"):
                environment().from_string(piece)

    def test_other_words_for_the_levels(self):
        source = self.example(1)
        self.assertEqual(self.look(source)[1], {})
        self.assertIn("check the result once.", self.prompt_of(source, "plain", effort="medium")["prompt"])
        self.assertIn("one or two sentences", self.prompt_of(source, "plain", effort="low")["prompt"])
        self.assertTrue(self.prompt_of(source, "plain", effort="high")["versus_original"]["same"])

    def test_tools_told_shorter(self):
        source = self.example(2)
        self.assertEqual(self.look(source)[1], {})
        got = self.prompt_of(source, "tool")
        self.assertLess(got["count"], got["versus_original"]["count"] - 100)

    def test_old_thinking_dropped(self):
        source = self.example(3)
        got, found = self.look(source)
        self.assertEqual((got["ok"], list(found)), (True, ["old-thinking"]))
        self.assertNotIn("17 times 3 is 51.", self.prompt_of(source, "thinking")["prompt"])
        self.assertIn("I need the files", self.prompt_of(source, "calls")["prompt"])
        self.assertIn("17 times 3 is 51.", self.prompt_of(source, "thinking", preserve_thinking=True)["prompt"])

    def test_the_whole_template(self):
        source, = self.fences("jinja template")
        got, found = self.look(source)
        self.assertEqual((got["ok"], found, got["hints"]), (True, {}, []))

    def test_each_check_and_word_has_its_place(self):
        self.assertEqual(tuple(re.findall(r"^### Check `([a-z-]+)`$", self.text, re.M)), template_check.IDS)
        words = template_words.words(self.svc)
        plain = self.text
        for kind in ("variables", "settings", "functions"):
            for w in words[kind]:
                self.assertTrue(f"`{w['name']}`" in plain or f"`{w['name']}(" in plain, w["name"])
        for f in template_words.MESSAGE:
            self.assertIn(f"`{f['name']}`", plain)
        for m in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"):
            self.assertIn(f"`{m}`", plain)
        self.assertIn(f"last {chat_templates.VERSIONS} versions", plain)


if __name__ == "__main__":
    unittest.main()
