"""Note namespaces (serve/note_spaces.py) and the tags that name a user (serve/notes.py `people`): what an alias with a store
of its own reads and writes, the curator and the dream over every store, the notes API's `space`. No engine."""
from __future__ import annotations

import json
import os
import tempfile
import types
import unittest

from serve import curator, dream, note_spaces, notes, notes_api
from serve.engine import lora_library
from serve.tests.test_dream import HCM, NIGHT
from serve.tests.test_lora_aliases import registry
from serve.tests.test_notes import one, put_all, store
from serve.tests.test_notes_prompt import SYSTEM, add_global, user
from serve.tests.test_warm import prompt as flash_prompt, service as flash_next


def spaces(shared=None, used=None):
    return note_spaces.Spaces(shared or store(), used=lambda: used or {})


class Names(unittest.TestCase):
    def test_a_name_is_a_slug_and_the_shared_store_has_none(self):
        self.assertEqual([note_spaces.space_name(v) for v in (None, "", " Global ", "shared", "Trading", "a_b-2")],
                         ["", "", "", "", "trading", "a_b-2"])
        for bad in ("../x", "a/b", "a.b", "-a", "a b", "é", "x" * 41, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                note_spaces.space_name(bad)


class Stores(unittest.TestCase):
    def test_one_file_each_made_on_use_and_found_again(self):
        sp = spaces()
        self.assertIsNone(sp.get("trading"))
        self.assertIs(sp.get(""), sp.shared)
        t = sp.get("trading", make=True)
        self.assertIs(sp.get("trading"), t)
        put_all(t, ["gold opens at five"], "desk")
        put_all(sp.shared, ["tabs over spaces"], "ops")
        self.assertEqual((t.count(), sp.shared.count()), (1, 1))
        self.assertNotIn("desk", sp.shared.global_text())
        again = note_spaces.Spaces(sp.shared, used=lambda: {"law": ["lawyer"], "trading": ["b", "a"]})
        self.assertEqual(again.names(), ["trading"])
        self.assertEqual([s.space for s in again.all()], ["", "trading"])
        self.assertEqual(again.listing(), [{"name": "", "live": 1, "aliases": []}, {"name": "law", "live": 0, "aliases": ["lawyer"]},
                                           {"name": "trading", "live": 1, "aliases": ["a", "b"]}])
        self.assertFalse(os.path.exists(os.path.join(again.folder, "law.sqlite")))      # a look makes none

    def test_one_that_cannot_be_opened_is_no_store(self):
        sp = spaces()
        os.makedirs(os.path.join(sp.folder, "bad.sqlite"))
        self.assertIsNone(sp.get("bad", make=True))
        self.assertEqual(sp.all(), [sp.shared])


class Requests(unittest.TestCase):
    def setUp(self):
        self.svc, _ = flash_next(store())
        self.svc.note_spaces = spaces(self.svc.notes)
        add_global(self.svc.notes, "Shared rule.")
        add_global(self.svc.note_spaces.get("trading", make=True), "Desk rule.")
        self.space = ""
        meta = self.svc._alias_meta
        self.svc._alias_meta = lambda: {**meta(), "note_space": self.space}

    def test_the_prompt_and_the_tool_use_the_store_of_the_alias_alone(self):
        shared = flash_prompt(self.svc, [SYSTEM, user("one")]).body
        self.space = "trading"
        own = flash_prompt(self.svc, [SYSTEM, user("two")]).body
        self.assertTrue("Shared rule." in shared and "Desk rule." not in shared)
        self.assertTrue("Desk rule." in own and "Shared rule." not in own)
        self.assertEqual(self.svc.note_store().space, "trading")

    def test_no_notes_rather_than_the_shared_ones_when_the_store_fails(self):
        self.space = "bad"
        os.makedirs(os.path.join(self.svc.note_spaces.folder, "bad.sqlite"))
        self.assertFalse(self.svc.uses_notes())
        self.assertNotIn("Shared rule.", flash_prompt(self.svc, [SYSTEM, user("one")]).body)


class Background(unittest.TestCase):
    def test_the_curator_works_off_every_inbox(self):
        sp, seen = spaces(), []
        t = sp.get("trading", make=True)
        for s in (sp.shared, t):
            s.submit([{"category": "ops", "text": f"fact of {s.space or 'all'}"}])

        def ask(messages, schema, cancel):
            seen.append(messages[1]["content"])
            return '{"notes": [{"id": "inbox#1", "action": "accept", "category": "ops", "title": "t", "text": "kept", "kind": "fact"}]}'
        self.assertEqual(len(curator.Curator(sp.shared, ask, stores=sp.all).drain()), 2)
        self.assertEqual((sp.shared.count(), t.count()), (1, 1))
        self.assertTrue("fact of all" in seen[0] and "fact of trading" not in seen[0] and "fact of trading" in seen[1])

    def test_the_dream_goes_over_every_store_with_notes_and_logs_each(self):
        sp = spaces()
        sp.get("empty", make=True)
        for s in (sp.shared, sp.get("trading", make=True)):
            put_all(s, ["one fact", "another matter"], "ops")
        d = dream.Dream(sp.shared, lambda *a: '{"ops": []}', window="01:00-06:00", tz=HCM, idle_min=0, busy=lambda **kw: None,
                        clock=lambda: NIGHT, stores=sp.all)
        d.last = 0
        self.assertIsNotNone(d.run()["run"])
        self.assertEqual(d.run()["skipped"], "done tonight")
        t = sp.get("trading")
        self.assertEqual([len(d.history(store=s)) for s in (sp.shared, t, sp.get("empty"))], [1, 1, 0])
        self.assertTrue(d.history(store=t)[0]["run"].endswith("-trading"))
        self.assertIs(d.store, sp.shared)
        d.run(now=True, only=t)
        self.assertEqual([len(d.history(store=s)) for s in (sp.shared, t)], [1, 2])


class Api(unittest.TestCase):
    def test_space_names_the_store_and_an_unknown_one_is_not_found(self):
        sp = spaces(used={"law": ["lawyer"]})
        svc = types.SimpleNamespace(notes=sp.shared, note_spaces=sp, dream=None)
        new = {"category": "case", "text": "a deadline"}
        self.assertEqual(notes_api.post(svc, "/notes/create", {**new, "space": "law"})[0], 200)
        self.assertEqual((sp.shared.count(), sp.get("law").count()), (0, 1))
        self.assertEqual(notes_api.get(svc, "/notes/list", {"space": ["law"]})[1]["total"], 1)
        self.assertEqual(notes_api.get(svc, "/notes/list", {})[1]["total"], 0)
        got = notes_api.get(svc, "/notes/overview", {"space": ["law"]})[1]
        self.assertEqual((got["space"], got["spaces"][1]), ("law", {"name": "law", "live": 1, "aliases": ["lawyer"]}))
        for name in ("nope", "../law"):
            self.assertEqual(notes_api.get(svc, "/notes/list", {"space": [name]})[0], 404)
            self.assertEqual(notes_api.post(svc, "/notes/create", {**new, "space": name})[0], 404)
        self.assertEqual(sp.names(), ["law"])


class Aliases(unittest.TestCase):
    def test_an_alias_keeps_its_name_of_notes_and_the_shared_ones_are_none(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "registry.json")
            with open(path, "w") as f:
                json.dump(registry(), f)
            lib = lora_library.LoraLibrary(path, None)
            old = lib.registry()["aliases"]["fam-multi"]

            def check(spec, current=old):
                return lib._alias_check(lib.registry(), {"adapters": ["multi"], **spec}, "fam-multi", creating=False, current=current)
            own = check({"note_space": " Trading "})["entry"]
            self.assertEqual(own["note_space"], "trading")
            self.assertEqual(check({}, own)["entry"]["note_space"], "trading")            # a form that does not know it leaves it
            for shared in ("", "global", None):
                self.assertNotIn("note_space", check({"note_space": shared}, own)["entry"])
            self.assertIn("note_space", " ".join(check({"note_space": "../x"})["errors"]))
            reg = lib.registry()
            reg["aliases"]["fam-multi"] = own
            with open(path, "w") as f:
                json.dump(reg, f)
            self.assertEqual(lib.note_spaces(), {"trading": ["fam-multi"]})
            self.assertEqual([lib.alias_meta(n)["note_space"] for n in ("fam-multi", "fam-multi:looped", "fam-base")], ["trading", "trading", ""])


class People(unittest.TestCase):
    def curate(self, s, **d):
        return s.curate([{"id": "inbox#1", **d}], "curator-1", None)[0]

    def test_curator_and_dream_keep_whom_a_note_is_about(self):
        s = store()
        s.submit([{"category": "ops", "text": "likes tabs", "tags": ["u-lan", "style"]}])
        self.curate(s, action="accept", category="ops", title="t", text="likes tabs", kind="pref", tags=["style", "editor", "git"])
        self.assertEqual(s.note(1)["tags"], ["u-lan", "style", "editor"])
        s.apply([{"op": "edit", "id": "ops#1", "tags": ["git", "u-tom"]}], source="dream", batch="d")
        self.assertEqual(s.note(1)["tags"], ["u-lan", "git"])
        self.assertIn("person", s.apply([{"op": "retag", "from": "u-lan", "to": "lan"}], source="dream", batch="d")[0]["error"])
        s.apply([{"op": "edit", "id": "ops#1", "tags": ["u-tom"]}], source="ui", batch="ui-1")
        self.assertEqual(s.note(1)["tags"], ["u-tom"])

    def test_the_same_words_about_two_people_are_two_notes(self):
        s = store()
        one(s, "ops", "likes tabs", tags=["u-lan"])
        self.assertEqual(one(s, "ops", "likes tabs", tags=["u-tom"])["status"], "saved")
        self.assertEqual(one(s, "ops", "likes tabs", tags=["u-tom"])["status"], "duplicate")
        merge = {"op": "merge", "ids": ["ops#1", "ops#2"], "category": "ops", "text": "both like tabs"}
        self.assertIn("different people", s.apply([merge], source="dream", batch="d")[0]["error"])
        s.submit([{"category": "ops", "text": "uses vim", "tags": ["u-tom"]}])
        self.assertIn("different people", self.curate(s, action="merge", into="ops#1", text="x")["error"])

    def test_the_global_block_says_whom_a_preference_is_for(self):
        s = store()
        one(s, "global", "Answer in Vietnamese.", kind="pref", tags=["u-lan"])
        one(s, "global", "Be brief.", kind="pref", tags=["writing"])
        s.decide("global#1", True, "ui-1")
        text = s.global_text()
        self.assertIn("- (global#1) Answer in Vietnamese. [only for the user lan]", text)
        self.assertIn("(pref) Be brief.\n", text + "\n")


if __name__ == "__main__":
    unittest.main()
