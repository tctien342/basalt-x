"""The owner's chat templates: the library, their use in a request, the routes (serve/chat_templates.py, template_box.py, template_view.py, api/chat_templates.py).
The checks have a file of their own (test_template_check.py)."""
import dataclasses
import hashlib
import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve import chat_templates as ct
from serve import template_box, template_samples, template_view, template_words, warm
from serve.engine import lora
from serve.engine.mock import MockEngine
from serve.models.qwen import BUNDLED, Qwen
from serve.server import serve
from serve.service import Service
from serve.tests import test_folds, test_lora_aliases, test_warm
from serve.util.text import ByteTokenizer

ORIGINAL = BUNDLED.read_text(encoding="utf-8")
USER = [{"role": "user", "content": "Why?"}]
WORDED = ORIGINAL.replace("Reasoning effort is set to xhigh. Please think", "Think long. Please think")
OTHER = ORIGINAL.replace("Reasoning effort is set to xhigh. Please think", "Take your time. Please think")
FAILS = "{%- if messages[0].content == 'Why?' and messages|length > 1 %}{{ nothing.here }}{%- endif %}" + ORIGINAL
SPINS = "{%- if messages[0].content == 'Why?' and messages|length > 1 %}{%- for a in range(99999) %}{%- for b in range(99999) %}{%- endfor %}{%- endfor %}{%- endif %}" + ORIGINAL
TOOLS = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
    ALWAYS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")

    def token_bytes(self, t):
        return self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])


def service(reply="ok</think>\n\nok"):
    tok, dialect = Tok(), Qwen()
    engine = MockEngine(tok, reply, max_context=65536)
    engine.takes_text = True
    svc = Service(engine, tok, dialect.template(ORIGINAL), dialect=dialect, model_name="m")
    svc.answer_room = 0
    return svc, engine


class Base(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, ct, "LIBRARY", ct.LIBRARY)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "x.chat-templates"
        ct.LIBRARY = ct.Library(str(self.folder))

    def service(self, **kw):
        svc, engine = service(**kw)
        svc.chat_templates.studio.seconds = 1.0
        self.addCleanup(svc.chat_templates.replies.close)
        self.addCleanup(svc.chat_templates.studio.close)
        self.addCleanup(lambda: [t.join() for t in threading.enumerate() if t.name == "chat-templates"])
        return svc, engine

    def save(self, svc, ident, source, rev=None, **more):
        return ct.LIBRARY.save(ident, {"name": ident, "source": source, "rev": rev, **more}, svc.chat_templates.family, svc.chat_templates.original_sha())

    def aliases(self, svc, **templates):
        svc.lora_plan = lora.parse_plan({}, {name: {"adapters": [], "defaults": {"chat_template": t} if t else {}} for name, t in templates.items()})

    def prompt(self, svc, model="m", messages=USER, tools=None, kwargs=None, **asked):
        svc.request_ctx.__dict__.clear()
        svc.request_ctx.model = model
        svc.takes_chat_template(asked)
        return svc.prepare(messages, tools, dict(kwargs or {}), 64)[0].body


class Store(Base):
    def test_versions_a_moved_one_and_what_is_refused(self):
        svc, _ = self.service()
        first = self.save(svc, "mine", ORIGINAL, note="as it was")
        self.assertEqual((first.rev, first.family, first.base_sha, first.sha), (1, "qwen", ct.sha_of(ORIGINAL), ct.sha_of(ORIGINAL)))
        second = self.save(svc, "mine", WORDED, rev=1)
        self.assertEqual([(v["rev"], v["note"]) for v in second.versions], [(1, "as it was"), (2, "")])
        with self.assertRaises(ct.Moved) as e:
            self.save(svc, "mine", ORIGINAL, rev=1)
        self.assertEqual(e.exception.now.rev, 2)
        with self.assertRaises(ct.Moved):
            self.save(svc, "mine", ORIGINAL)                    # new, but there is one
        for ident in ("original", "new", "check", "Big", "-a", "a" * 41, "a/b", ""):
            with self.subTest(ident=ident), self.assertRaises(ct.Wrong):
                self.save(svc, ident, ORIGINAL)
        for doc in ({"source": ""}, {"source": "x" * (ct.SOURCE + 1)}, {"source": "x", "colour": 1}, {"source": "x", "name": "a\nb"}, {"source": "x", "rev": "1"}):
            with self.subTest(doc=list(doc)), self.assertRaises(ct.Wrong):
                ct.LIBRARY.save("other", doc, "qwen", "")
        self.assertEqual(list(self.folder.glob(".*")), [])

    def test_at_least_fifty_versions_and_another_reader_sees_them(self):
        svc, _ = self.service()
        for rev in range(ct.VERSIONS + 3):
            self.save(svc, "mine", f"{{{{ {rev} }}}}", rev=rev or None)
        got = ct.Library(str(self.folder)).get("mine")
        self.assertEqual((got.rev, len(got.versions), got.versions[0]["rev"]), (ct.VERSIONS + 3, ct.VERSIONS, 4))
        self.assertGreaterEqual(ct.VERSIONS, 50)

    def test_a_broken_file_keeps_its_last_good_state_and_is_named(self):
        svc, _ = self.service()
        self.save(svc, "mine", ORIGINAL)
        (self.folder / "mine.json").write_text("{")
        (self.folder / "bad.json").write_text("[]")
        found, broken = ct.LIBRARY.all()
        self.assertEqual(([t.id for t in found], sorted(broken)), (["mine"], ["bad", "mine"]))
        self.assertTrue(ct.LIBRARY.delete("mine"))
        self.assertFalse(ct.LIBRARY.delete("mine"))
        with self.assertRaises(ct.Wrong):
            ct.Library(None).save("a", {"source": "x"}, "qwen", "")


class InARequest(Base):
    def test_without_a_template_the_prompt_is_byte_for_byte_the_same_and_no_process_starts(self):
        svc, _ = self.service()
        self.aliases(svc, m=None, a=None)
        for sample in template_samples.SAMPLES:
            messages, tools, kwargs, _ = template_view.asked(svc, {"sample": sample["id"]})
            with self.subTest(sample=sample["id"]):
                plain = svc.template.render(*([messages] if sample["id"] != "markers" else [[{"role": "user", "content": "x"}]]), tools=tools, **svc.template_args(svc.thinking_kwargs(kwargs)))
                if sample["id"] != "markers":
                    self.assertEqual(svc.render_text(messages, tools, svc.thinking_kwargs(kwargs))[0], plain)
                self.assertIs(svc.chat_template(), svc.template)
        self.assertIsNone(svc.chat_templates.replies.proc)

    def test_the_originals_text_saved_as_a_template_makes_the_same_prompts(self):
        svc, _ = self.service()
        self.save(svc, "same", ORIGINAL)
        for sample in template_samples.SAMPLES:
            if sample["id"] == "picture":
                continue
            messages, tools, kwargs, _ = template_view.asked(svc, {"sample": sample["id"]})
            for alias in (None, "m"):
                with self.subTest(sample=sample["id"], alias=alias):
                    self.assertEqual(*(template_view.prompt_of(svc, t, messages, tools, kwargs, alias) for t in (svc.template, svc.chat_templates.of("same"))))

    def test_two_aliases_with_different_templates_at_the_same_time(self):
        svc, _ = self.service()
        self.save(svc, "worded", WORDED)
        self.save(svc, "other", OTHER)
        self.aliases(svc, m=None, a="worded", b="other")
        wrong, want = [], {"m": "Reasoning effort is set to xhigh. Please", "a": "Think long. Please", "b": "Take your time. Please"}

        def ask(name):
            for _ in range(20):
                if want[name] not in self.prompt(svc, name):
                    wrong.append(name)
        threads = [threading.Thread(target=ask, args=(n,)) for n in want for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wrong, [])
        self.assertIn(want["b"], self.prompt(svc, "a", chat_template="other"))              # the request's own wins
        self.assertIn(want["m"], self.prompt(svc, "a", chat_template="original"))
        self.assertEqual(svc.effort_tiers(), self.service()[0].effort_tiers())               # the levels are the model's

    def test_a_change_of_the_template_counts_from_the_next_request(self):
        svc, _ = self.service()
        self.save(svc, "mine", WORDED)
        self.aliases(svc, a="mine")
        self.assertIn("Think long.", self.prompt(svc, "a"))
        self.save(svc, "mine", OTHER, rev=1)
        self.assertIn("Take your time.", self.prompt(svc, "a"))

    def test_the_servers_own_calls_have_the_original(self):
        svc, _ = self.service()
        self.save(svc, "mine", WORDED)
        self.aliases(svc, m="mine")
        self.assertIn("Think long.", self.prompt(svc))
        svc.request_ctx.decides = "m"
        self.assertNotIn("Think long.", svc.prepare(USER, None, {}, 1)[0].body)

    def test_a_fault_at_a_request_gives_the_original_and_is_told(self):
        svc, _ = self.service()
        self.save(svc, "mine", FAILS)
        self.aliases(svc, m=None, a="mine")
        two = [*USER, {"role": "assistant", "content": "So."}, *USER]
        self.assertIsNone(svc.chat_templates.problem("mine"))
        self.assertEqual(self.prompt(svc, "a", two), self.prompt(svc, "m", two))
        self.assertIn("'nothing' is undefined", svc.chat_templates.problem("mine"))
        self.assertEqual(self.prompt(svc, "m", two, chat_template="mine"), self.prompt(svc, "m", two))
        self.assertIn("system", self.prompt(svc, "a"))                      # one that it can write is still its own
        with self.assertRaises(ValueError):                                 # what the original refuses too is the client's fault, not the template's
            self.prompt(svc, "a", [{"role": "nobody", "content": "x"}])
        self.save(svc, "mine", WORDED, rev=1)
        self.assertIsNone(svc.chat_templates.problem("mine"))

    def test_a_template_that_never_ends_costs_one_wait(self):
        svc, _ = self.service()
        svc.chat_templates.replies.seconds = 0.5
        self.save(svc, "mine", SPINS)
        self.aliases(svc, m=None, a="mine")
        two = [*USER, {"role": "assistant", "content": "So."}, *USER]
        self.assertEqual(self.prompt(svc, "a", two), self.prompt(svc, "m", two))
        began = time.monotonic()
        self.assertEqual(self.prompt(svc, "a", two), self.prompt(svc, "m", two))
        self.assertLess(time.monotonic() - began, 0.4)
        self.assertIn("takes more than", svc.chat_templates.problem("mine"))

    def test_a_missing_one_and_one_of_another_family(self):
        svc, _ = self.service()
        self.aliases(svc, m=None, a="gone", b="foreign")
        ct.LIBRARY.save("foreign", {"source": WORDED}, "gemma4", "")
        for alias, said in (("a", "there is no template"), ("b", "another family")):
            self.assertEqual(self.prompt(svc, alias), self.prompt(svc))
            self.assertIn(said, svc.chat_templates.problem(svc.variants()[alias].defaults and dict(svc.variants()[alias].defaults)["chat_template"]))
        for asked in ("gone", "foreign", 7):
            with self.subTest(asked=asked), self.assertRaises(ValueError):
                svc.takes_chat_template({"chat_template": asked})

    def test_a_lost_picture_is_a_fault(self):
        svc, _ = self.service()
        self.save(svc, "mine", ORIGINAL.replace("<|vision_start|><|image_pad|><|vision_end|>", ""))
        self.aliases(svc, a="mine")
        messages, tools, kwargs, _ = template_view.asked(svc, {"sample": "picture"})
        svc.request_ctx.model = "a"
        self.assertIn("<|image_pad|>", svc.render_text(messages, tools, kwargs)[0])
        self.assertIn("<|image_pad|>", svc.chat_templates.problem("mine"))

    def test_a_draft_only_from_the_console_and_its_fault_is_told(self):
        svc, _ = self.service()
        self.assertIn("Think long.", self.prompt(svc, console=True, chat_template_source=WORDED))
        for bad in ({"chat_template_source": WORDED}, {"bare": True}, {"console": True, "bare": 1}, {"working_folder": True}, {"console": True, "working_folder": "yes"}, {"console": True, "chat_template_source": 5}):
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                svc.takes_chat_template(bad)
        with self.assertRaises(template_box.Fault):
            self.prompt(svc, console=True, chat_template_source="{{ a.b.c }}")

    def test_bare_has_no_notes_and_no_tools_of_the_server(self):
        svc, _ = self.service()
        svc.mini_tools_helper = True
        svc.request_ctx.__dict__.clear()
        self.assertTrue(svc.mini_tools_on(None, None, {}))
        svc.takes_chat_template({"console": True, "bare": True})
        self.assertFalse(svc.mini_tools_on(None, None, {}))
        self.assertFalse(svc.takes_notes(None))
        self.assertFalse(svc.folds_chats())

    def test_the_servers_own_part_stands_before_tools_that_are_told_otherwise(self):
        svc, _ = self.service()
        svc.mini_tools_helper = True
        short = ORIGINAL.replace("# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>", "# Your tools\\n\\n<tools>")
        self.assertNotEqual(short, ORIGINAL)
        self.save(svc, "mine", short)
        template = svc.chat_templates.of("mine")
        self.assertEqual(svc.chat_templates.own_before(template), "# Your tools\n\n<tools>\n")
        self.assertEqual(ct.tools_place(svc.dialect, svc.template), svc.dialect.own_part_before)
        self.aliases(svc, a="mine")
        svc.request_ctx.model = "a"
        prompt = svc.prepare(USER, TOOLS, {}, 64, mini=svc.mini_tools_on(None, TOOLS, {}))[0]
        self.assertLess(prompt.body.index("internal_"), prompt.body.index("# Your tools"))
        self.assertGreater(svc._own_end(prompt), prompt.body.index("# Your tools"))


class Library(test_lora_aliases.Base):
    """An alias's `defaults.chat_template` in the aliases' own list."""

    def test_it_is_checked_when_it_is_chosen_and_the_row_says_what_went_wrong(self):
        self.addCleanup(setattr, ct, "LIBRARY", ct.LIBRARY)
        ct.LIBRARY = ct.Library(str(self.tmp / "x.chat-templates"))
        svc, _ = service()
        templates = self.lib.chat_templates = svc.chat_templates
        self.addCleanup(templates.studio.close)
        for ident, source in (("good", WORDED), ("bad", "{%- if %}")):
            ct.LIBRARY.save(ident, {"source": source}, "qwen", "")
        ct.LIBRARY.save("foreign", {"source": WORDED}, "gemma4", "")
        for ident, said in (("bad", "does not pass"), ("foreign", "another family"), ("gone", "no template"), ("original", "left out it is the original"), (5, "the id of")):
            with self.subTest(ident=ident):
                got = self.lib.validate_alias({"name": "fam-new", "adapters": ["multi"], "defaults": {"chat_template": ident}})
                self.assertFalse(got["ok"])
                self.assertIn(said, " ".join(got["errors"]))
        row = self.lib.update_alias("fam-multi", {"defaults": {"chat_template": "good"}})
        self.assertEqual(row["defaults"], {"chat_template": "good"})

        def listed():
            return next(r for r in self.lib.aliases()["aliases"] if r["name"] == "fam-multi")
        self.assertNotIn("chat_template_problem", listed())
        ct.LIBRARY.delete("good")
        self.assertIn("no template 'good'", listed()["chat_template_problem"])
        self.lib.update_alias("fam-multi", {"display": "Still to be changed"})      # what is wrong already keeps nothing else from being saved
        svc.lora_library = self.lib
        self.assertEqual(ct.used_by(svc), {"good": ["fam-multi"]})


class Warmed(Base):
    def test_another_template_reads_the_fixed_part_again(self):
        svc, _ = test_warm.service()
        self.addCleanup(svc.chat_templates.replies.close)
        self.addCleanup(svc.chat_templates.studio.close)
        self.save(svc, "mine", WORDED)
        w, aliases = warm.Warm(svc, None, lambda: False), {}
        svc.variants = lambda: {"sailor": dataclasses.replace(test_warm.alias("sailor"), **aliases)}

        def made():
            return w.prepared(("sailor", None, False), [], None, False)
        (first, before), (_, again) = made(), made()
        self.assertEqual(before, again)
        aliases["defaults"] = (("chat_template", "mine"),)
        second, after = made()
        self.assertNotEqual(before, after)
        self.assertIn("Think long.", second.body)
        self.assertNotIn("Think long.", first.body)
        self.save(svc, "mine", OTHER, rev=1)
        self.assertNotEqual(after, made()[1])


class Folded(test_folds.Base):
    """A long conversation folds beside its replies (serve/folds.py) with the template that the request had."""

    def test_the_question_and_the_next_prompt_are_written_by_it(self):
        self.addCleanup(setattr, ct, "LIBRARY", ct.LIBRARY)
        ct.LIBRARY = ct.Library(str(self.tmp / "x.chat-templates"))
        ct.LIBRARY.save("mine", {"source": WORDED}, "qwen", "")
        self.addCleanup(self.svc.chat_templates.replies.close)
        self.addCleanup(self.svc.chat_templates.studio.close)
        messages = [test_folds.LEAD, *test_folds.talk(150_000)[:-1]]
        self.assertEqual(self.ask(messages, chat_template="mine")[0], 200)
        self.wait(lambda: self.states() == ["ready"])
        warm_one = self.wait(lambda: [p for p, n in self.runs() if n == 1])[-1]
        whole = [p for p, _ in self.runs() if "You are the application." in p]
        self.assertTrue(whole and all("Think long." in p for p in [warm_one, *whole]))
        self.assertEqual(self.ask([*messages, test_folds.A("ok, done."), test_folds.U("and now?")], chat_template="mine")[0], 200)
        head = warm_one[:warm_one.rindex("<|im_start|>assistant")]
        self.assertTrue(self.asked()[-1].startswith(head))


class Limits(unittest.TestCase):
    BAD = (("{%- for a in range(99999) %}{%- for b in range(99999) %}{%- endfor %}{%- endfor %}", "slow"), ("{{ 'a' * 10**10 }}", "error"), ("{{ 'a' * 10**7 }}", "error"),
           ("{%- for i in range(9999) %}{{ 'aaaaaaaaaa' * 1000 }}{%- endfor %}", "error"), ("{%- macro a() %}{{ a() }}{%- endmacro %}{{ a() }}", "error"),
           ("{{ ''.__class__.__mro__ }}", "error"), ("{{ messages.append(1) }}", "error"), ("{{ raise_exception('no') }}", "refused"), ("{%- if %}", "syntax"),
           ("{%- include 'x' %}", "error"))

    def test_none_of_them_reaches_the_server_and_the_next_render_works(self):
        for jailed in (False, None):
            box = template_box.Box(1.0, jailed)
            self.addCleanup(box.close)
            for source, kind in self.BAD:
                with self.subTest(source=source[:40], jailed=jailed), self.assertRaises(template_box.Fault) as e:
                    box.run(hashlib.sha1(source.encode()).hexdigest(), source, {"messages": []})
                self.assertEqual(e.exception.kind, kind)
                self.assertEqual(box.run("b", "{{ messages[0].content }}", {"messages": [{"content": "ế\ue000"}]})[0], "ế\ue000")

    def test_the_process_stays_when_the_thread_that_started_it_ends(self):
        for jailed in (False, None):
            box, seen = template_box.Box(5.0, jailed), []
            self.addCleanup(box.close)

            def one():
                box.run("a", "{{ 1 }}", {})
                seen.append(box.proc)
            for _ in range(3):                              # as requests do: each on its own thread
                thread = threading.Thread(target=one)
                thread.start()
                thread.join()
                time.sleep(0.1)
                self.assertIsNone(seen[-1].poll())
            self.assertEqual(len({p.pid for p in seen}), 1, f"jailed={jailed}")

    def test_what_a_template_is_not_given(self):
        box = template_box.Box(5.0)
        self.addCleanup(box.close)
        remote = template_box.Remote("a", "{{ messages|tojson }}", box)
        self.assertEqual(json.loads(remote.render(messages=[{"role": "user", "_id": 1, "content": [{"type": "image", "source": "secret"}, {"type": "text", "text": "x", "source": "s"}]}])),
                         [{"role": "user", "content": [{"type": "image", "source": ""}, {"type": "text", "text": "x", "source": "s"}]}])


class View(Base):
    def test_the_parts_the_tokens_and_the_difference(self):
        svc, _ = self.service()
        svc.mini_tools_helper = True
        for sample in template_samples.SAMPLES:
            for parts in (False, True):
                with self.subTest(sample=sample["id"], parts=parts):
                    got = template_view.render(svc, {"sample": sample["id"], "server_parts": parts}, ORIGINAL)
                    at = 0
                    for s in got["segments"]:
                        self.assertEqual(s["from"], at)
                        at = s["to"]
                    self.assertEqual(at, len(got["prompt"]))
                    self.assertEqual("".join(t["text"] for t in got["tokens"]), got["prompt"])
                    self.assertEqual((got["versus_original"]["same"], len(got["tokens"])), (True, got["count"]))
        got = template_view.render(svc, {"sample": "plain"}, WORDED)
        self.assertEqual(got["versus_original"]["first"], got["prompt"].index("Think long."))

    def test_what_each_part_is(self):
        svc, _ = self.service()
        got = template_view.render(svc, {"sample": "calls"}, ORIGINAL)
        said = {}
        for s in got["segments"]:
            said.setdefault((s["kind"], s["message"]), []).append(got["prompt"][s["from"]:s["to"]])
        text = {k: "".join(v) for k, v in said.items()}
        self.assertEqual(text["system", 0], "Use the tools before you guess.")
        self.assertEqual(text["thinking", 2].strip(), "I need the files and the weather.")
        self.assertIn("Huế", text["tool_call", 2])
        self.assertIn("diary/may.md", text["tool_result", 3])
        self.assertIn('"mm": 12', text["tool_result", 4])
        self.assertIn('"name": "get_weather"', text["tools", None])
        self.assertEqual(text["generation", None], "<|im_start|>assistant\n<think>\n")
        self.assertTrue(all(s["line"] for s in got["segments"]))
        user = next(s for s in got["segments"] if s["kind"] == "user")
        self.assertIn("message.role", ORIGINAL.splitlines()[user["line"] - 1])
        cut = template_view.render(svc, {"sample": "calls", "settings": {"add_generation_prompt": False}}, ORIGINAL)
        self.assertEqual(cut["prompt"] + text["generation", None], got["prompt"])
        self.assertTrue(cut["versus_original"]["same"])

    def test_words_all_have_a_text(self):
        svc, _ = self.service()
        words = template_words.words(svc)
        self.assertEqual(tuple(words), template_words.KINDS)
        env = svc.template.template.environment
        for kind, names in (("filters", env.filters), ("tests", env.tests), ("functions", env.globals)):
            self.assertEqual({w["name"] for w in words[kind]}, set(names))

        def look(kind, rows):
            for w in rows:
                self.assertTrue(w["doc"] and w["doc"] not in (template_words.OTHER_MARKER, template_words.OTHER_SETTING), (kind, w["name"]))
                look(kind, w.get("fields") or ())
        for kind, rows in words.items():
            self.assertTrue(rows)
            look(kind, rows)
        self.assertEqual([w["name"] for w in words["settings"]], ["add_generation_prompt", "add_vision_id", "enable_thinking", "preserve_thinking", "reasoning_effort"])
        self.assertIn("<think>", [w["name"] for w in words["markers"]])


class Http(Base):
    def setUp(self):
        super().setUp()
        self.svc, self.engine = self.service()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **headers})
            r = conn.getresponse()
            return r.status, json.loads(r.read())
        finally:
            conn.close()

    def test_the_life_of_a_template(self):
        P = "/v1/chat-templates"
        status, listed = self.ask("GET", P)
        self.assertEqual((status, listed["family"], listed["original"]["source"], listed["templates"]), (200, "qwen", ORIGINAL, []))
        new = {"name": "Mine", "about": "x", "source": WORDED, "note": "first", "rev": None}
        status, got = self.ask("PUT", P + "/mine", new)
        self.assertEqual((status, got["template"]["rev"], got["template"]["fits"], got["template"]["used_by"]), (200, 1, True, []))
        status, got = self.ask("PUT", P + "/mine", new)
        self.assertEqual((status, got["template"]["rev"], bool(got["error"]["message"])), (409, 1, True))
        self.assertEqual(self.ask("PUT", P + "/mine", {**new, "source": OTHER, "rev": 1})[1]["template"]["rev"], 2)
        status, got = self.ask("GET", P + "/mine")
        self.assertEqual((got["source"], [v["note"] for v in got["versions"]]), (OTHER, ["first", "first"]))
        self.assertEqual(self.ask("GET", P + "/mine/versions/1")[1]["source"], WORDED)
        self.assertEqual(self.ask("GET", P + "/mine/versions/9")[0], 404)
        self.assertEqual(self.ask("GET", P + "/nope")[0], 404)
        self.assertEqual(self.ask("PUT", P + "/Big", new)[0], 400)
        self.aliases(self.svc, m="mine")
        status, got = self.ask("DELETE", P + "/mine")
        self.assertEqual((status, got["used_by"]), (409, ["m"]))
        self.assertEqual(self.ask("GET", P)[1]["templates"][0]["used_by"], ["m"])
        self.aliases(self.svc, m=None)
        self.assertEqual(self.ask("DELETE", P + "/mine"), (200, {"deleted": True}))
        for name, kind in (("words", dict), ("samples", list), ("docs", dict)):
            status, got = self.ask("GET", f"{P}/{name}")
            self.assertEqual((status, type(got)), (200, kind))

    def test_render_and_its_errors(self):
        P = "/v1/chat-templates/render"
        self.assertEqual(self.ask("POST", P, {"id": "original", "sample": "plain"})[1]["versus_original"]["same"], True)
        status, got = self.ask("POST", P, {"source": "a\n{{ x.y.z }}", "sample": "plain"})
        self.assertEqual((status, got["error"]["line"]), (400, 2))
        for bad in ({"source": ORIGINAL}, {"source": ORIGINAL, "sample": "nope"}, {"id": "nope", "sample": "plain"}, {"source": ORIGINAL, "sample": "plain", "settings": {"colour": 1}},
                    {"source": ORIGINAL, "request": {"messages": []}}, {"source": ORIGINAL, "sample": "plain", "server_parts": True, "alias": "nobody"}):
            with self.subTest(bad=[*bad]):
                status, got = self.ask("POST", P, bad)
                self.assertEqual((status, got["error"]["line"]), (400, None))

    def test_guarded_as_the_other_pages(self):
        for method, path in (("PUT", "/a"), ("DELETE", "/a"), ("POST", "/check"), ("POST", "/render")):
            self.assertEqual(self.ask(method, "/v1/chat-templates" + path, {"source": "x", "rev": None}, Origin="http://evil.example")[0], 403)

    def test_all_three_surfaces_take_the_fields(self):
        self.save(self.svc, "mine", WORDED)
        chat = {"model": "m", "messages": USER, "max_tokens": 64}
        for path, req in (("/v1/chat/completions", chat), ("/v1/messages", {**chat, "thinking": {"type": "enabled", "budget_tokens": 9000}}), ("/v1/responses", {"model": "m", "input": "Why?", "max_output_tokens": 64})):
            for more, said in (({"chat_template": "mine"}, "Think long."), ({"chat_template": "original"}, "Reasoning effort is set to xhigh"), ({}, "Reasoning effort is set to xhigh"),
                               ({"console": True, "chat_template_source": OTHER, "bare": True}, "Take your time.")):
                with self.subTest(path=path, more=[*more]):
                    status, got = self.ask("POST", path, {**req, **more})
                    self.assertEqual(status, 200, got)
                    self.assertIn(said, self.svc.tok.decode(list(self.engine.requests[-1][0].ids() if hasattr(self.engine.requests[-1][0], "ids") else self.engine.requests[-1][0])))
            for more in ({"chat_template": "nope"}, {"chat_template_source": OTHER}, {"bare": True}, {"console": True, "chat_template_source": "{% if %}"}):
                with self.subTest(path=path, bad=[*more]):
                    self.assertEqual(self.ask("POST", path, {**req, **more})[0], 400)
            self.assertEqual(self.ask("POST", path, {**req, "console": True, "bare": True}, Origin="http://evil.example")[0], 403)
        self.assertIn("Think long.", self.ask("POST", "/apply-template", {"messages": USER, "chat_template": "mine"})[1]["prompt"])
        self.assertGreater(*(self.ask("POST", "/v1/messages/count_tokens", {"model": "m", "messages": USER, "chat_template": t})[1]["input_tokens"] for t in ("original", "mine")))


if __name__ == "__main__":
    unittest.main()
