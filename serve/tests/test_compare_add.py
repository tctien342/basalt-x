"""One alias more for a comparison that is there (Center.extend): while it runs, waits or is over, after a restart, for every kind, and with a model in use that is not the one the others had."""
import threading
import time
import types
import unittest
from unittest import mock

from serve import background
from serve.api import comparisons as api
from serve.compare import center as centers
from serve.tests import test_compare
from serve.tests.test_compare import HTML, Scripted, variant

follow = test_compare.Watching.follow


class Posting(Scripted):
    def post(self, ident, **body):
        return api.post(types.SimpleNamespace(comparisons=self.center), f"/v1/comparisons/{ident}/aliases", body)


class Adding(Posting):
    def rest(self, got, n):
        """The first `n` answers, as they were."""
        return got["answers"][:n]

    def test_over_it_is_queued_again_and_only_the_new_one_is_asked(self):
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}, "filename": "a.png"}
        ident = self.add("a", "b", repeats=3, temperature=0.2, instruction="Short.", files=[picture])
        before = self.over(ident)
        asked = len(self.httpd.asked)
        self.center.pause(True)
        waits = self.add()
        status, got = self.post(ident, model="c", effort="high")
        self.assertEqual((status, got["state"], got["why"], got["place"], got["ended"], got["started"]), (200, "queued", "hand", 1, None, before["started"]))
        self.assertEqual([r["id"] for r in self.center.line()["waiting"]], [ident, waits])             # next in line, as `again` does
        self.center.pause(False)
        got = self.over(ident)
        self.assertEqual(self.rest(got, 6), before["answers"])
        self.assertEqual([(a["n"], a["column"], a["repeat"], a["state"], a["text"]) for a in got["answers"][6:]], [(6, 2, 1, "done", "answer of c"), (7, 2, 2, "done", "answer of c"), (8, 2, 3, "done", "answer of c")])
        self.assertEqual((got["columns"][:2], got["columns"][2]["effort"], got["columns"][2]["was"]["defaults"]["temperature"], got["asked"]["aliases"]),
                         (before["columns"], "high", 0.6, [{"model": "a", "effort": None}, {"model": "b", "effort": None}, {"model": "c", "effort": "high"}]))
        said = lambda b: b["messages"][0]["content"][-1]["text"]        # noqa: E731
        first, new = (sorted((b for b in some if b["model"] == m), key=said) for some, m in ((self.httpd.asked[:asked], "a"), (self.httpd.asked[asked:], "c")))
        self.assertEqual(len(new), 3)
        like = lambda b: {k: v for k, v in b.items() if k not in ("model", "reasoning_effort")}        # noqa: E731
        self.assertEqual(([like(b) for b in new], {b["reasoning_effort"] for b in new}), ([like(b) for b in first], {"high"}))
        self.assertEqual(len({said(b) for b in new}), 3)
        row = self.center.rows([ident])["comparisons"][0]
        self.assertEqual((row["counts"]["all"], row["counts"]["done"], [c["model"] for c in row["columns"]]), (9, 9, ["a", "b", "c"]))
        self.assertEqual([r["id"] for r in self.center.rows()["comparisons"]], [waits, ident])            # where it was in the history

    def test_while_it_runs_and_while_it_waits(self):
        self.httpd.gate.clear()
        runs, waits = self.add(order="one"), self.add()
        self.until(lambda: self.states(runs)[0] == "reading")
        for ident in (runs, waits):
            self.assertEqual(self.post(ident, model="c")[0], 200)
        self.assertEqual((self.states(runs), self.center.get(runs)["state"], self.center.get(waits)["place"], self.states(waits)), (["reading", "waiting", "waiting"], "running", 1, ["waiting"] * 3))
        self.httpd.gate.set()
        for ident in (runs, waits):
            self.assertEqual([a["text"] for a in self.over(ident)["answers"]], ["answer of a", "answer of b", "answer of c"])
        self.assertEqual(([b["model"] for b in self.httpd.asked[:3]], len(self.httpd.asked)), (["a", "b", "c"], 6))

    def test_over_a_restart_before_it_is_asked_in_its_middle_and_after_it(self):
        ident = self.add()
        before = self.over(ident)
        self.boot()                                             # one that was over before the server began
        self.center.pause(True)
        self.post(ident, model="c")
        self.boot()
        self.assertEqual((self.center.get(ident)["state"], self.states(ident)), ("queued", ["done", "done", "waiting"]))
        self.httpd.pace, self.httpd.say = 0.01, lambda body: ("", "word " * 40, "stop")
        self.center.pause(False)
        self.until(lambda: self.center.get(ident)["answers"][2]["text"])
        self.boot(start=False)
        self.assertEqual((self.states(ident), self.center.get(ident)["answers"][2]["anew"]["why"]), (["done", "done", "waiting"], "restart"))
        self.center.start()
        got = self.over(ident)
        self.assertEqual((self.rest(got, 2), got["answers"][2]["text"]), (before["answers"], "word " * 40))
        self.boot()
        again = self.center.get(ident)
        self.assertEqual({k: v for k, v in again.items() if k != "seq"}, {k: v for k, v in got.items() if k != "seq"})

    def test_what_is_refused_changes_nothing(self):
        self.names["d"] = variant("d", refused="its adapter is gone")
        ident = self.add("a", "a")                              # the same one twice is as good here as in a new one
        self.over(ident)
        for body, said in (({"model": "zz"}, "no such alias"), ({"model": "d"}, "its adapter is gone"), ({"model": "c", "effort": "much"}, "effort is one of"), ({}, "each as"), ({"model": "c", "seed": 1}, "each as")):
            status, got = self.post(ident, **body)
            self.assertEqual((status, list(got["error"]["fields"])), (400, ["aliases"]))
            self.assertIn(said, got["error"]["fields"]["aliases"])
        self.assertEqual(self.post("0" * 12, model="c")[0], 404)
        self.assertEqual((self.center.get(ident)["state"], len(self.states(ident))), ("done", 2))
        for _ in range(4):
            self.assertEqual(self.post(ident, model="a")[0], 200)
        status, got = self.post(ident, model="a")
        self.assertEqual((status, got["error"]["message"]), (409, "a comparison has at most 6 aliases"))
        self.assertEqual(self.states(self.over(ident)["id"]), ["done"] * 6)

    def test_a_full_disk_changes_nothing(self):
        ident = self.add()
        self.over(ident)
        with mock.patch.object(self.center.store, "_all", side_effect=OSError("full")):
            self.assertRaises(OSError, self.center.extend, ident, {"model": "c"})
        got = self.center.get(ident)
        self.assertEqual((got["state"], len(got["answers"]), len(got["columns"]), self.center.line()["waiting"]), ("done", 2, 2, []))

    def test_pages_and_drawings_are_checked_and_mended_as_the_others(self):
        svg = "```svg\n<svg>{}</svg>\n```"
        self.httpd.say = lambda body: ("", (HTML if "page" in str(body["messages"][0]) else svg).format("faulty" if len(body["messages"]) == 1 or body["model"] == "b" else "good"), "stop")
        for kind, prompt in (("html", "a page"), ("svg", "a drawing")):
            ident = self.center.add([{"prompt": prompt, "kind": kind, "retries": 1, "aliases": [{"model": "a"}, {"model": "b"}]}], True)[0]
            before = self.over(ident)
            self.post(ident, model="c")
            got = self.over(ident)
            self.assertEqual((self.rest(got, 2), [(a["state"], a["try"]) for a in got["answers"]]), (before["answers"], [("done", 2), ("failed", 2), ("done", 2)]))
            self.assertEqual({k: self.center.rows([ident])["comparisons"][0]["checked"][k] for k in ("mended", "faulty", "retries")}, {"mended": 2, "faulty": 1, "retries": 3})

    def test_who_watches_sees_it_come(self):
        self.httpd.pace = 0.003
        ident = self.add()
        self.over(ident)
        got, seen = [None] * 2, [[], []]
        done = lambda state: len(state["answers"]) == 3 and state["state"] == "done"         # noqa: E731

        def watch(i):
            got[i] = follow(self.center.events(ident), seen[i], done)
        threads = [threading.Thread(target=watch, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        self.until(lambda: all(seen))
        self.post(ident, model="c")
        for t in threads:
            t.join(15)
        whole = self.center.get(ident)
        for state, order in zip(got, seen):
            self.assertEqual({k: v for k, v in state.items() if k != "seq"}, {k: v for k, v in whole.items() if k != "seq"})
            self.assertEqual(([s for s, _ in order], [name for _, name in order].count("snapshot")), (sorted(s for s, _ in order), 2))

    def test_measured_it_waits_for_the_free_engine_and_has_a_speed_of_its_own(self):
        quiet = mock.patch.object(background, "QUIET_S", 0.05)
        quiet.start()
        self.addCleanup(quiet.stop)
        rates, said = {"a": 2000.0, "b": 4000.0, "c": 1000.0}, self.httpd.say

        def say(body):
            call = next(iter(self.center.running.runs.values())).call
            call.clean = True
            call.wrote({"generated": 100, "decode_ms": rates[body["model"]]})
            return said(body)
        self.httpd.say = say
        ident = self.add(order="measured", repeats=2)
        before = self.over(ident)
        self.hub.begin(self.svc)
        self.post(ident, model="c")
        self.until(lambda: self.center.get(ident)["why"] == "busy")
        self.assertEqual(len(self.httpd.asked), 4)
        self.hub.end()
        got = self.over(ident)
        self.assertEqual((self.rest(got, 4), [(a["column"], a["repeat"]) for a in got["answers"][4:]]), (before["answers"], [(2, 1), (2, 2)]))
        self.assertEqual(([c["speed"]["median"] for c in got["columns"]], got["measured_on"]["mixed"]), ([50.0, 25.0, 100.0], False))


class OtherModel(Posting):
    """The model in use is not the one that wrote the others."""

    def switch(self, model, names):
        self.center.close()
        self.svc.model, self.names = model, {n: variant(n) for n in names}
        self.boot()

    def test_each_alias_is_asked_when_its_model_is_in_use(self):
        ident = self.add(repeats=2)
        before = self.over(ident)
        self.center.pause(True)
        self.center.again(ident, 1)                             # b has to be asked once more, by flash
        self.switch("agnes", ("x", "b"))                        # an alias of the same name is another one here
        self.post(ident, model="x")
        other = self.add("x", "b")
        self.center.pause(False)
        self.over(other)
        got = self.until(lambda: (c := self.center.get(ident))["why"] == "model" and c)
        self.assertEqual((got["state"], got["waits_for"], got["base"], [a["state"] for a in got["answers"]]), ("queued", "flash", "flash", ["done", "waiting", "done", "done", "done", "done"]))
        self.assertEqual([c.get("base") for c in got["columns"]], [None, None, "agnes"])
        row = self.center.line()["waiting"][0]
        self.assertEqual((row["id"], row["waits_for"]), (ident, "flash"))
        self.switch("flash", ("a", "b", "c"))
        got = self.over(ident)
        self.assertEqual((got["waits_for"], got["answers"][0], got["answers"][1]["text"], [b["model"] for b in self.httpd.asked[-1:]]), (None, before["answers"][0], "answer of b", ["b"]))
        with self.assertRaisesRegex(centers.Conflict, "agnes wrote it"):
            self.center.mend(self.page_of_agnes(), 2, "broken")

    def page_of_agnes(self):
        self.httpd.say = lambda body: ("", HTML.format("good"), "stop")
        ident = self.add(kind="html")
        self.over(ident)
        self.switch("agnes", ("x",))
        self.post(ident, model="x")
        self.over(ident)
        self.switch("flash", ("a", "b"))
        return ident

    def test_a_running_one_that_was_only_not_closed_ends_after_a_restart(self):
        ident = self.add()
        self.over(ident)
        head, _ = self.center.store.get(ident)
        self.center.close()
        self.center.store.save({**head, "state": "running", "ended": None})
        self.center.store.places([ident])
        self.boot()
        self.over(ident)

    def test_another_pack_of_the_same_model_is_said(self):
        self.svc.benchmarks = types.SimpleNamespace(pack="IQ4_XS.gguf")
        ident = self.add()
        self.over(ident)
        self.post(ident, model="c")
        self.svc.benchmarks.pack = "DQ8.gguf"
        got = self.post(ident, model="c")[1]
        self.assertEqual([(c.get("base"), c.get("pack")) for c in got["columns"]], [(None, None)] * 3 + [(None, "DQ8.gguf")])
        self.over(ident)



if __name__ == "__main__":
    unittest.main()
