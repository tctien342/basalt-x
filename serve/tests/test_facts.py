"""The facts of the notes (serve/facts.py): the look-up of a question, what a note must say itself, rows that follow their note, the owner's changes, the reading
in the curator's thread, the page's routes, and the lines behind a question."""
from __future__ import annotations

import json
import types
import unittest

from serve import curator, facts, notes, notes_api
from serve.service_prompt import conversation_keys
from serve.tests.test_notes import note, store
from serve.tests.test_warm import prompt as flash_prompt, service as flash_next


def row(name="Orion", answer="listens on 7081", relation="value", words=("port", "cổng"), names=()):
    return {"name": name, "names": list(names), "relation": relation, "words": list(words), "answer": answer}


def add(s, text, category="ops", title="", **kw):
    """A live note, as `waiting` gives it."""
    out = s.apply([{"op": "add", **note(text, category, kind="fact", **({"title": title} if title else {}), **kw)}], source="ui", batch=notes.ui_batch())[0]
    number = notes.parse_id(out["id"])
    return next(n for n in s.facts.waiting() if n["id"] == number)


def said(s, question):
    return [r["answer"] for r in s.facts.look_up(question)]


class LookUp(unittest.TestCase):
    def setUp(self):
        self.s = store()
        self.s.facts.put(add(self.s, "Orion listens on 7081"), [row(), row("skin.club", "95 %", words=["return", "tỷ lệ"], names=["Chợ Đen"])])

    def test_a_name_and_what_is_asked(self):
        for q in ("Which port does Orion use?", "orion: cổng nào?", "ORION's ports", "cong cua orion la gi"):
            self.assertEqual(said(self.s, q), ["listens on 7081"], q)
        for q in ("Which port does Orionis use?", "What do you know of Orion?", "Which port does it use?", "Orion công ty nào", ""):
            self.assertEqual(said(self.s, q), [], q)

    def test_a_name_together_or_apart_and_without_accents(self):
        for q in ("return of skin.club", "return of skinclub?", "return of Skin Club", "tỷ lệ của Chợ Đen", "ty le cua cho den"):
            self.assertEqual(said(self.s, q), ["95 %"], q)
        self.assertEqual(said(self.s, "tỷ lệ chờ đến"), [])                       # other accents, another word

    def test_the_name_itself_is_not_what_is_asked(self):
        self.s.facts.put(add(self.s, "Port Royal is a town"), [row("Port Royal", "a town", "is", ["port"])])
        self.assertEqual(said(self.s, "Tell me a story about Port Royal"), [])
        self.assertEqual(said(self.s, "What is Port Royal?"), ["a town"])

    def test_a_long_text_is_no_question(self):
        self.assertEqual(said(self.s, "Which port does Orion use? " + "word " * 400), [])

    def test_at_most_three_and_the_same_only_once(self):
        self.s.facts.put(add(self.s, "Vega notes"), [row("Vega", f"port {i}") for i in range(5)])
        self.s.facts.put(add(self.s, "Vega again"), [row("Vega", "port 0", "id")])
        got = said(self.s, "port of Vega")
        self.assertEqual((len(got), len(set(got))), (3, 3))

    def test_the_same_name_in_two_projects_gives_both_with_their_note(self):
        self.s.facts.put(add(self.s, "Orion of web listens on 9000", "web"), [row(answer="listens on 9000")])
        got = facts.text_of(self.s.facts.look_up("port of orion"))
        self.assertIn("Orion (ops#1", got)
        self.assertIn("Orion (web#2", got)

    def test_two_answers_in_one_project_go_to_the_owner_and_nowhere_else(self):
        self.s.facts.put(add(self.s, "Orion moved to 9000"), [row(answer="listens on 9000")])
        self.assertEqual(said(self.s, "port of orion"), [])
        got = self.s.facts.listing()
        self.assertEqual((got["clashes"], [f["clash"] for f in got["facts"][:2]]), (2, [[3], [1]]))
        self.s.facts.switch(1, False)
        self.assertEqual(said(self.s, "port of orion"), ["listens on 9000"])


class Rows(unittest.TestCase):
    def test_what_names_nothing(self):
        for name in ("the test", "42", "ab", "database", "máy chủ này là của ai đó vậy", "tệp"):
            self.assertEqual(facts.names_something(name), name == "tệp", name)    # a word it does not know may be a name
        self.assertTrue(facts.names_something("test-ram.sh"))
        with self.assertRaises(ValueError):
            facts.cleaned(row("server"))
        with self.assertRaises(ValueError):
            facts.cleaned(row(relation="colour"))

    def test_only_what_the_note_says(self):
        text = "The Orion service listens on `7081` under /srv/orion, since March."
        good = {**row(answer="listens on 7081"), "quote": "Orion service listens on 7081"}
        self.assertIsNone(facts.grounded(good, "Orion", text))
        for change, why in (({"quote": "Orion listens to 7081"}, "quote"), ({"answer": "orion"}, "its name"), ({"name": "Orion Prime"}, "name"), ({"answer": "listens on 7082"}, "number"),
                            ({"answer": "is under /srv/orion2/x"}, "number"), ({"answer": "is under /opt/orion"}, "path"), ({"answer": "quick, small and friendly"}, "other words")):
            self.assertIn(why, facts.grounded({**good, **change}, "Orion", text) or "", change)

    def test_split_drops_what_does_not_hold(self):
        n = {"title": "Orion", "text": "Orion listens on 7081. Vega listens on 7082.", "kind": "fact", "category": "ops"}
        replies = [{"facts": [{**row(names=["server"]), "quote": "Orion listens on 7081"}, {**row("Vega", "listens on 7082", names=["Vega two", "listener"]), "quote": "Vega listens on 7082"},
                              {**row("Vega", "listens on 7083"), "quote": "Vega listens on 7082"}, {**row("server"), "quote": "Orion listens on"}]}, {"good": [2], "bad_names": ["Listener"]}]
        asked = []
        rows, dropped = facts.split(*[lambda m, schema, cancel: asked.append(m) or {"content": json.dumps(replies[len(asked) - 1])}] * 2, n)
        self.assertEqual([(r["name"], r["names"]) for r in rows], [("Vega", ["Vega two"])])
        self.assertEqual(len(dropped), 3)
        self.assertIn("2. Vega (also Vega two, listener), an amount", asked[1][1]["content"])
        self.assertIn("1. Orion, an amount", asked[1][1]["content"])


class Follow(unittest.TestCase):
    """A row counts for one version of its note."""

    def setUp(self):
        self.s = store()
        self.n = add(self.s, "Orion listens on 7081")
        self.s.facts.put(self.n, [row()])

    def edit(self, text):
        self.s.apply([{"op": "edit", "id": "ops#1", "text": text}], source="dream", batch="d-1")

    def test_a_changed_note_has_none_until_it_is_read_again(self):
        self.assertEqual(self.s.facts.waiting(), [])
        self.edit("Orion listens on 9000")
        self.assertEqual((said(self.s, "port of orion"), [n["id"] for n in self.s.facts.waiting()]), ([], [1]))
        self.assertEqual(self.s.facts.put(self.n, [row()]), 0)                    # read before the change
        self.s.facts.put(self.s.facts.waiting()[0], [row(answer="listens on 9000")])
        self.assertEqual(said(self.s, "port of orion"), ["listens on 9000"])

    def test_a_deleted_note_has_none_and_a_restored_one_has_them_again(self):
        self.s.apply([{"op": "delete", "id": "ops#1", "why": "stale"}], source="dream", batch="d-1")
        self.assertEqual((said(self.s, "port of orion"), self.s.facts.waiting()), ([], []))
        self.s.undo("d-1")
        self.assertEqual(said(self.s, "port of orion"), ["listens on 7081"])

    def test_preferences_are_never_read(self):
        self.s.apply([{"op": "add", **note("Orion on 7081, always", "ops", kind="pref")}], source="ui", batch="ui-9")
        self.assertEqual(self.s.facts.waiting(), [])

    def test_what_the_owner_did_outlives_a_new_reading(self):
        self.s.facts.put(self.n, [row(), row("Vega", "listens on 7082")])
        ids = {f["name"]: f["id"] for f in self.s.facts.listing()["facts"]}
        self.s.facts.edit(ids["Orion"], {"answer": "listens on 7081, by TLS"})
        self.s.facts.switch(ids["Vega"], False)
        self.edit("Orion listens on 7081. Vega listens on 7082.")
        self.s.facts.put(self.s.facts.waiting()[0], [row(), row("Vega", "listens on 7082")])
        self.assertEqual([(f["name"], f["answer"], f["by"]) for f in self.s.facts.listing()["facts"]], [("Orion", "listens on 7081, by TLS", "ui")])
        self.s.facts.switch(ids["Vega"], True)
        self.assertEqual(said(self.s, "port of vega"), [])                         # it is of the older text
        with self.assertRaises(KeyError):
            self.s.facts.edit(99, {"answer": "x"})

    def test_a_reply_of_no_use_is_asked_for_again_later_and_not_for_ever(self):
        self.edit("Orion listens on 9000")
        now, n = 1000.0, self.s.facts.waiting()[0]
        for _ in range(facts.TRIES):
            self.assertEqual(len(self.s.facts.waiting(now)), 1)
            self.s.facts.failed(n, now)
            self.assertEqual(self.s.facts.waiting(now + 1), [])
            now += facts.RETRY_S
        self.assertEqual(self.s.facts.waiting(now), [])
        self.edit("Orion listens on 9001")
        self.assertEqual(len(self.s.facts.waiting(now)), 1)


class Reading(unittest.TestCase):
    def test_the_splitter_reads_one_note_at_a_time(self):
        s = store()
        add(s, "Orion listens on 7081"), add(s, "Vega listens on 7082")
        ask = lambda m, schema, cancel: json.dumps({"good": [1], "bad_names": []} if "good" in schema["properties"] else {"facts": [{**row(), "quote": "Orion listens on 7081"}]})
        work = facts.Splitter(ask, ask, lambda: [s])
        self.assertEqual([work.step(), said(s, "port of orion"), work.step(), work.step()], [True, ["listens on 7081"], True, False])
        self.assertFalse(facts.Splitter(ask, ask, lambda: []).step())

    def test_a_failed_call_is_not_repeated_at_once_and_one_that_gave_way_is(self):
        s = store()
        add(s, "Orion listens on 7081")

        def broken(m, schema, cancel):
            raise RuntimeError("HTTP 500")

        def gave_way(m, schema, cancel):
            cancel.set()
            raise RuntimeError("cancelled")
        self.assertFalse(facts.Splitter(gave_way, gave_way, lambda: [s], clock=lambda: 5.0).step())
        self.assertEqual(len(s.facts.waiting(6.0)), 1)
        self.assertFalse(facts.Splitter(broken, broken, lambda: [s], clock=lambda: 5.0).step())
        self.assertEqual(s.facts.waiting(6.0), [])


class Page(unittest.TestCase):
    def setUp(self):
        self.s = store()
        self.s.facts.put(add(self.s, "Orion listens on 7081"), [row()])
        self.svc = types.SimpleNamespace(notes=self.s, dream=None, curator=curator.Curator(self.s, None), fact_stores=lambda: [self.s] if self.s.facts.wanted else [])

    def test_list_edit_delete_restore_read(self):
        code, got = notes_api.get(self.svc, "/notes/facts", {"note": ["ops#1"], "q": ["7081"]})
        self.assertEqual((code, got["total"], got["reading"], got["facts"][0]["note"]), (200, 1, False, "ops#1"))
        self.assertEqual(notes_api.get(self.svc, "/notes/facts", {"q": ["vega"]})[1]["total"], 0)
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/edit", {"id": 1, "answer": "listens on 7090"})[0], 200)
        self.assertEqual(said(self.s, "port of orion"), ["listens on 7090"])
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/edit", {"id": 1, "name": "server"})[0], 400)
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/delete", {"id": 1})[0], 200)
        self.assertEqual(said(self.s, "port of orion"), [])
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/restore", {"id": 1})[0], 200)
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/delete", {"id": 7})[0], 400)
        self.assertEqual(notes_api.post(self.svc, "/notes/facts/read", {})[1], {"waiting": 0})
        self.assertTrue(notes_api.get(self.svc, "/notes/facts", {})[1]["reading"])


class Prompt(unittest.TestCase):
    def setUp(self):
        self.svc, _ = flash_next(store())
        self.svc.notes.facts.put(add(self.svc.notes, "Orion listens on 7081"), [row()])
        self.on = {"instructions": "", "skills": [], "notes": True, "tools": {"facts": True}}
        self.svc.lora_library.alias_meta = lambda name: self.on
        self.ask = [{"role": "user", "content": "Which port does Orion use?"}]

    def text(self, messages, **kw):
        return flash_prompt(self.svc, messages, None, **kw).body

    def test_off_unless_the_alias_has_it(self):
        with_facts = self.text(self.ask)
        self.on = {**self.on, "tools": {}}
        without = self.text([{"role": "user", "content": "Which port does Orion use, please?"}])
        self.assertIn(facts.HEAD, with_facts)
        self.assertNotIn(facts.HEAD, without)
        self.assertEqual(self.svc.fact_stores(), [])

    def test_the_line_stands_behind_its_question_in_every_later_request(self):
        first = self.text(self.ask)
        self.assertLess(first.index("Which port does Orion use?"), first.index("- Orion (ops#1"))
        self.svc.notes.apply([{"op": "delete", "id": "ops#1", "why": "stale"}], source="dream", batch="d-1")
        later = self.text([*self.ask, {"role": "assistant", "content": "7081."}, {"role": "user", "content": "And the port of Orion again?"}])
        upto = first.index("listens on 7081") + len("listens on 7081")
        self.assertEqual(later[:upto], first[:upto])
        self.assertEqual(later.count(facts.HEAD), 1)

    def test_no_line_twice_and_none_for_another_subject(self):
        turn = [*self.ask, {"role": "assistant", "content": "7081."}]
        self.text(self.ask)
        self.assertEqual(self.text([*turn, {"role": "user", "content": "Orion, which port was it?"}]).count("- Orion (ops#1"), 1)
        self.assertNotIn(facts.HEAD, self.text([{"role": "user", "content": "Write a poem about Orion"}]))

    def test_without_the_notes_and_without_thinking_too(self):
        self.on = {**self.on, "notes": False}
        self.assertIn("- Orion (ops#1", self.text(self.ask))
        self.assertIn("- Orion (ops#1", self.text(self.ask, kwargs={"enable_thinking": False}))

    def test_none_in_a_bare_reply_and_a_preview_writes_nothing_down(self):
        self.svc.request_ctx.bare = True
        try:
            self.assertNotIn(facts.HEAD, self.text(self.ask))
        finally:
            self.svc.request_ctx.bare = False
        rows = lambda: self.svc.notes.notices([f"facts:{k}" for k in conversation_keys(self.ask)])
        self.assertTrue(self.svc._fact_lines(self.ask, record=False))
        self.assertEqual(rows(), {})
        self.assertTrue(self.svc._fact_lines(self.ask))
        self.assertEqual(len(rows()), 1)


if __name__ == "__main__":
    unittest.main()
