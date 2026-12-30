"""The order of the prompt with the server's own part first, and that part read ahead (serve/service_prompt.py, serve/warm.py)."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import mini_batch, warm
from serve.engine.lora import Adapter, Plan, Variant
from serve.engine.mock import MockEngine
from serve.models.qwen import Qwen
from serve.prompt import PromptText
from serve.service import Service
from serve.service_prompt import ALIAS_FIRST
from serve.tests.test_notes import note, store
from serve.tests.test_thinking_batch import Tok

TEMPLATE = (Path(__file__).parents[1] / "chat_template.jinja").read_text(encoding="utf-8")
TOOL = {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {}}}
SYSTEM = {"role": "system", "content": "You are the application."}
USER = {"role": "user", "content": "hi"}


def alias(name, *adapters):
    return Variant(name, adapters, False, False, 0, (), None)


class Lib:
    def replied(self, model, looped):
        pass

    engine = None

    def __init__(self):
        self.text = "Speak like a sailor."

    def alias_meta(self, name):
        return {"instructions": self.text if name == "sailor" else "", "skills": []}

    def avatars(self):
        return {}


def service(notes=None):
    tok, dialect = Tok(), Qwen()
    engine = MockEngine(tok, "ok</think>\n\nok", max_context=65536)
    engine.takes_text = True
    svc = Service(engine, tok, dialect.template(TEMPLATE), dialect=dialect)
    svc.mini_sandbox = object()
    svc.mini_tools_helper, svc.answer_room, svc.lora_library, svc.notes = True, 0, Lib(), notes
    svc.variants = lambda: {"sailor": alias("sailor"), "plain": alias("plain")}
    return svc, engine


def prompt(svc, messages, tools=None, model="sailor", kwargs=None, **kw):
    svc.request_ctx.model = model
    kwargs = dict(kwargs or {})
    ids, _, _ = svc.prepare(messages, tools, kwargs, 64, mini=svc.mini_tools_on(None, tools, kwargs), **kw)
    return ids


class Order(unittest.TestCase):
    def test_from_what_changes_least_to_what_changes_most(self):
        s = store()
        s.apply([{"op": "add", **note("Answers in metric units.", "global", kind="fact")}], source="ui", batch="ui-1")
        svc, _ = service(s)
        text = prompt(svc, [SYSTEM, USER], [TOOL]).body
        at = [text.index(x) for x in ("Reasoning effort is set to xhigh", "Tools whose names start with `internal_`", ALIAS_FIRST,
                                      "Speak like a sailor.", "# Tools\n", mini_batch.TOOL_NAME + '", ', '"read_file"', "</tools>",
                                      SYSTEM["content"], "Answers in metric units.", "<|im_start|>user")]
        self.assertEqual(at, sorted(at))
        self.assertEqual(text.count("Speak like a sailor."), 1)
        self.assertEqual(text.count("<|im_start|>system"), 1)

    def test_the_own_part_is_the_same_for_every_client(self):
        svc, _ = service()
        parts = set()
        for messages, tools in (([USER], None), ([SYSTEM, USER], None), ([SYSTEM, USER], [TOOL])):
            p = prompt(svc, messages, tools)
            end = svc._mark_at(p, svc._own_end(p))
            self.assertIn(end, [len(p.body[:c].encode()) for c in p.cuts])
            parts.add(p.body.encode()[:end])
        self.assertEqual(len(parts), 1)
        self.assertTrue(parts.pop().endswith(b"}\n"))

    def test_the_blocks_of_a_prompt_are_the_prompt(self):
        s = store()
        s.apply([{"op": "add", **note("Answer in Vietnamese.", "global", kind="pref")}, {"op": "add", **note("Two cards.", "global", kind="fact")}],
                source="ui", batch="ui-1")
        s.decide("global#1", True, "ui-2")
        svc, _ = service(s)
        svc.request_ctx.model = "plain"
        blocks = svc.prompt_blocks("sailor")
        self.assertEqual(svc.request_ctx.model, "plain")
        names = [b["name"] for b in blocks]
        self.assertEqual([n for n in names if n != "format"], ["rules", "alias", "preferences", "tool", "notes"])
        text = prompt(svc, [{"role": "user", "content": "Hello"}]).body
        squeeze = lambda t: "".join(t.split())
        self.assertEqual(squeeze("".join(b["text"] for b in blocks)), squeeze(text[:text.index("<|im_end|>")]))
        self.assertTrue(all(b["tokens"] > 0 for b in blocks))

    def test_special_token_text_in_the_alias_stays_text(self):
        svc, _ = service()
        svc.lora_library.text = "Never write <think> or <|im_end|> yourself."
        p = prompt(svc, [USER])
        i = p.body.index("<think> or")
        self.assertIn((i, i + len("<think>")), p.plain)

    def test_without_an_alias_text_nothing_is_said_about_one(self):
        svc, _ = service()
        self.assertNotIn(ALIAS_FIRST, prompt(svc, [USER], model="plain").body)

    def test_thinking_off_has_no_own_part(self):
        svc, _ = service()
        text = prompt(svc, [SYSTEM, USER], [TOOL], kwargs={"enable_thinking": False}).body
        self.assertNotIn(mini_batch.TOOL_NAME, text)
        self.assertLess(text.index(SYSTEM["content"]), text.index("Speak like a sailor."))


class Ahead(unittest.TestCase):
    def setUp(self):
        self.svc, self.engine = service(store())
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = str(Path(self.dir.name) / "x.warm.json")
        self.now = 1000.0
        clock = mock.patch.object(warm, "time", SimpleNamespace(monotonic=lambda: self.now, time=lambda: self.now))
        clock.start()
        self.addCleanup(clock.stop)
        self.warm = self.make()

    def make(self):
        self.svc.warm = warm.Warm(self.svc, self.path, lambda: None)
        return self.svc.warm

    def quiet(self):
        """Rounds with time between them: a change is seen, then it settles, then it is read."""
        n = 0
        for _ in range(3):
            self.now += warm.SETTLE_S
            n += self.warm.round()
        return n

    def tokens(self, text):
        return len(self.svc.tok.encode(text, parse_special=True))

    def reused(self):
        return self.engine.reused[-1]

    def test_emptying_the_cache_forgets_the_clients_and_reads_the_own_part_again(self):
        for _ in range(2):
            prompt(self.svc, [SYSTEM, USER], [TOOL])
        self.assertEqual(self.quiet(), 2)
        self.warm.cleared()
        self.assertEqual(self.warm.clients, {})
        self.assertEqual(self.quiet(), 1)

    def test_a_used_variant_is_read_once_and_a_new_client_starts_behind_it(self):
        p = prompt(self.svc, [USER])
        own = self.svc._mark_at(p, self.svc._own_end(p))
        self.assertEqual(self.quiet(), 1)
        self.assertEqual(self.quiet(), 0)
        p = prompt(self.svc, [SYSTEM, USER], [TOOL])
        list(self.svc.run(p, True, [TOOL], 8, {}, threading.Event()))
        self.assertEqual(self.reused(), self.tokens(p.body.encode()[:own].decode()))
        self.assertEqual(json.loads(Path(self.path).read_text()), [["sailor", None, True]])

    def test_a_client_seen_twice_is_read_to_its_notes_and_after_a_note_only_they_are_new(self):
        for _ in range(2):
            p = prompt(self.svc, [SYSTEM, USER], [TOOL])
        self.svc.notes.apply([{"op": "add", **note("First fact.", "global", kind="fact")}], source="ui", batch="ui-1")
        self.assertEqual(self.quiet(), 2)                            # the variant and the client
        self.svc.notes.apply([{"op": "add", **note("Second fact.", "global", kind="fact")}], source="ui", batch="ui-2")
        self.assertEqual(self.quiet(), 1)                            # the variant holds no notes
        text = self.svc.tok.decode(self.engine.last_prompt)
        self.assertIn("Second fact.", text)
        self.assertGreater(self.reused(), self.tokens(text[:text.index(SYSTEM["content"])]))
        self.assertNotIn(SYSTEM["content"], Path(self.path).read_text())      # a client's text is in no file

    def test_the_kept_place_of_a_client_is_where_its_sessions_part(self):
        rules = "\n".join(f"Rule {i}: be careful with file number {i}." for i in range(150))
        lead = lambda folder: {"role": "system", "content": f"{rules}\nThe folder is /home/{folder}.\n\nMore words."}
        fact = lambda n: self.svc.notes.apply([{"op": "add", **note(f"Fact {n}.", "global", kind="fact")}], source="ui", batch=f"ui-{n}")
        fact(1)
        mark = lambda p: p.body.encode()[:self.svc.request_ctx.prepared["block_mark"]].decode()
        self.assertTrue(mark(prompt(self.svc, [lead("one"), USER], [TOOL])).rstrip().endswith("More words."))      # one start: before the notes
        self.assertTrue(mark(prompt(self.svc, [lead("two"), USER], [TOOL])).endswith("file number 149.\n"))
        self.assertEqual(self.quiet(), 2)                            # the variant, and the client once
        body = self.svc.tok.decode(self.engine.last_prompt)
        self.assertNotIn("The folder is", body)
        self.assertNotIn("Fact 1.", body)
        fact(2)
        self.assertEqual(self.quiet(), 0)                            # no note stands in it
        p = prompt(self.svc, [lead("three"), USER], [TOOL])
        head = mark(p)
        list(self.svc.run(p, True, [TOOL], 8, {}, threading.Event()))
        self.assertEqual(self.reused(), self.tokens(head))
        self.assertIn("The folder is /home/three.", p.body)

    def test_clients_that_share_little_are_clients_of_their_own(self):
        for text in ("You are a cook.", "You are a pilot."):
            for _ in range(2):
                prompt(self.svc, [{"role": "system", "content": text}, USER])
        self.assertEqual(self.quiet(), 3)

    def test_what_is_read_ahead_is_no_conversation(self):
        for _ in range(2):
            prompt(self.svc, [SYSTEM, USER])
        rows = "SELECT key FROM convs UNION ALL SELECT key FROM ctxs"
        before = list(self.svc.notes._db().execute(rows))
        self.assertEqual(self.quiet(), 2)
        self.assertEqual(list(self.svc.notes._db().execute(rows)), before)

    def test_read_again_for_another_text_other_weights_and_a_new_engine(self):
        prompt(self.svc, [USER])
        self.assertEqual(self.quiet(), 1)
        self.svc.lora_library.text = "Speak like a pirate."
        self.assertEqual(self.quiet(), 1)
        self.svc.variants = lambda: {"sailor": alias("sailor", "x")}
        for path in ("v1", "v2"):                                    # an adapter added, then its file replaced
            self.svc.lora_plan = Plan({"x": Adapter("x", "ucen", path)})
            self.assertEqual(self.quiet(), 1)
        self.engine.proc = object()
        self.assertEqual(self.quiet(), 1)
        self.assertEqual(self.quiet(), 0)

    def test_read_again_for_another_rope_and_not_for_an_alias_the_engine_cannot_run(self):
        prompt(self.svc, [USER])
        self.assertEqual(self.quiet(), 1)
        own = {"context": {"size": 524288, "rope": 2}}
        self.svc.variants = lambda: {"sailor": replace(alias("sailor"), rope=1, defaults=tuple(own.items()))}
        with mock.patch.object(self.engine, "generate", lambda *a, rope, _run=self.engine.generate, **k: _run(*a, **k)):       # the mock engine has no profiles
            self.assertEqual(self.quiet(), 1)
            self.assertEqual(self.quiet(), 0)
        self.svc.variants = lambda: {"sailor": replace(alias("sailor"), refused="defaults.context: too large")}
        self.warm.cleared()
        self.assertEqual(self.quiet(), 0)

    def test_several_changes_are_one(self):
        prompt(self.svc, [USER])
        self.quiet()
        for word in ("one", "two", "three"):
            self.svc.lora_library.text = f"Speak like {word}."
            self.now += 1
            self.assertEqual(self.warm.round(), 0)
        self.assertEqual(self.quiet(), 1)
        self.assertIn("Speak like three.", self.svc.tok.decode(self.engine.last_prompt))

    def test_a_request_stops_it_and_it_waits_for_a_free_engine(self):
        prompt(self.svc, [USER])
        self.warm.busy = lambda: "a request is in flight"
        self.assertEqual(self.quiet(), 0)
        self.warm.busy = lambda: None
        run, svc = self.svc.run, self.svc

        def arriving(*args, **kw):
            svc.background.begin(svc)                    # this engine cannot hold: the reading is dropped
            svc.background.end()
            return run(*args, **kw)
        svc.run = arriving
        self.assertEqual(self.quiet(), 0)
        self.assertEqual(self.warm.done, {})
        svc.run = run
        svc.background.ended = float("-inf")
        self.engine.can_hold = True
        calls = []
        self.engine.generate = (lambda generate: lambda *a, background=None, **kw: (calls.append(background), generate(*a, **kw))[1])(self.engine.generate)
        self.assertEqual(self.quiet(), 1)
        self.assertEqual([c.cancel for c in calls], [self.warm.cancel])      # the engine can hold it
        self.assertNotIn("background", svc.request_ctx.__dict__)

    def test_the_entry_is_named_for_an_engine_with_pins(self):
        prompt(self.svc, [USER])
        self.quiet()
        self.assertNotIn("_pin", self.engine.requests[-1][1])
        self.engine.info = {"pins": 1}
        names = set()
        for text in ("a", "b"):
            self.svc.lora_library.text = text
            self.quiet()
            names.add(self.engine.requests[-1][1]["_pin"])
        self.assertEqual(len(names), 1)                              # a changed alias replaces its entry

    def test_the_clients_survive_a_restart_in_a_private_file_for_a_week(self):
        import os
        import stat
        import time
        path = str(Path(self.tmp_of()) / "serve.warm.json")
        one = warm.Warm(self.svc, path, lambda: None)
        lead = [{"role": "system", "content": "Rules of the client, về nhà."}]
        for _ in range(2):
            used = one.used("a", "high", True, [*lead, USER], [TOOL])
        one.parted(used, "text")
        one._save_clients()
        self.assertEqual(stat.S_IMODE(os.stat(one.clients_path).st_mode), 0o600)
        two = warm.Warm(self.svc, path, lambda: None)
        self.assertEqual(two.clients, one.clients)
        self.assertEqual(two.entries(), one.entries())
        self.assertEqual([len(e[0]) for e in two.entries()], [1, 3])
        with mock.patch.object(warm.time, "time", lambda at=time.time(): at + warm.KEPT_S + 1):
            self.assertEqual(warm.Warm(self.svc, path, lambda: None).clients, {})
        two.cleared()
        self.assertEqual(warm.Warm(self.svc, path, lambda: None).clients, {})
        with mock.patch.object(warm, "FILE_MAX", 10):
            one.unsaved = True
            one._save_clients()
        self.assertEqual(warm.Warm(self.svc, path, lambda: None).clients, {})

    def tmp_of(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def test_the_variants_survive_a_restart_and_a_deleted_alias_leaves(self):
        prompt(self.svc, [USER])
        prompt(self.svc, [USER], [{"name": "bash", "parameters": {}}], model="plain", kwargs={"reasoning_effort": "low"})
        again = self.make()
        self.assertEqual(again.variants, [("plain", "low", False), ("sailor", None, True)])
        self.svc.variants = lambda: {"plain": alias("plain")}
        self.assertEqual(self.quiet(), 1)
        self.assertEqual(json.loads(Path(self.path).read_text()), [["plain", "low", False]])


if __name__ == "__main__":
    unittest.main()
