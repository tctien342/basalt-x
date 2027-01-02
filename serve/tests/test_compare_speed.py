"""The order "measured" of a comparison (serve/compare/center.py, Call.alone): alias by alias, alone at the engine, the speed from the engine's own figures of the clean stretches."""
import json
import threading
import time
import types
import unittest
from unittest import mock

from serve import background
from serve.compare.center import speeds
from serve.compare.store import Store
from serve.tests.test_background import LONG
from serve.tests.test_compare import HTML, Beside, Scripted

NONE = {"median": None, "low": None, "high": None, "of": 0}


class Figures(unittest.TestCase):
    def test_median_of_one_two_and_three(self):
        rows = lambda *rates: [{"speed": None if r is None else {"rate": r}} for r in rates]     # noqa: E731
        self.assertEqual([speeds(rows(*r)) for r in ((), (None,), (40.0,), (40.0, 41.5), (50.0, 40.0, 41.5), (50.0, None, 40.0))],
                         [NONE, NONE, {"median": 40.0, "low": 40.0, "high": 40.0, "of": 1}, {"median": 40.8, "low": 40.0, "high": 41.5, "of": 2},
                          {"median": 41.5, "low": 40.0, "high": 50.0, "of": 3}, {"median": 45.0, "low": 40.0, "high": 50.0, "of": 2}])
        self.assertEqual(speeds([{"speed": None}, {"speed": {"rate": None}}]), NONE)

    def test_only_clean_stretches_count(self):
        call = background.Call(None, threading.Event())
        for clean, n, ms in ((True, 30, 1000.0), (False, 500, 1.0), (True, 10, 1000.0), (True, 0, 5.0)):
            call.clean = clean
            call.wrote({"generated": n, "decode_ms": ms})
        call.wrote({"generated": 9, "decode_ms": 1.0})           # told twice
        call.clean = True
        call.wrote(None)
        self.assertEqual((call.tokens, call.ms), (40, 2000.0))

    def test_what_is_in_the_way(self):
        now, svc = [100.0], types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))
        hub = background.Background(lambda: now[0])
        self.assertTrue(hub.free())
        with hub.call(threading.Event()) as call:
            call.share, call.alone = False, True
            hub.of(call.id, svc)
            self.assertFalse(call.waits())                      # itself is not
            for what in (lambda: hub.call(threading.Event()), hub.using):
                with what():
                    self.assertTrue(call.waits())
                now[0] += background.QUIET_S - 0.1
                self.assertTrue(call.waits())
                now[0] += 0.2
                self.assertFalse(call.waits())
            hub.tenant = lambda: True
            self.assertTrue(call.waits())
            hub.tenant = lambda: False
            now[0] += background.QUIET_S
            hub.begin(svc)
            self.assertTrue(call.waits())
            hub.end()
            now[0] += background.QUIET_S
        self.assertTrue(hub.free())                             # one that was measured leaves no wait for the next


class Measured(Scripted):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(background, "QUIET_S", 0.05)
        patch.start()
        self.addCleanup(patch.stop)
        self.rates, self.most = {}, 0
        said = self.httpd.say

        def say(body):
            """The engine's figures too: `rates` holds the milliseconds of each alias's next answers."""
            call = self.center.running.runs and next(iter(self.center.running.runs.values())).call
            self.most = max(self.most, len(self.center.running.runs))
            if call and self.rates.get(body["model"]):
                call.clean = True
                call.wrote({"generated": 100, "decode_ms": self.rates[body["model"]].pop(0)})
            return said(body)
        self.httpd.say = say

    def measure(self, *aliases, **spec):
        return self.add(*aliases, order="measured", **spec)

    def test_alias_by_alias_one_at_a_time(self):
        self.rates = {"a": [2000.0, 2500.0, 1000.0], "b": [4000.0, 5000.0]}
        c = self.over(self.measure(repeats=3))
        self.assertEqual([(a["n"], a["column"], a["repeat"]) for a in c["answers"]], [(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 1, 1), (4, 1, 2), (5, 1, 3)])
        self.assertEqual(([b["model"] for b in self.httpd.asked], self.most), (["a"] * 3 + ["b"] * 3, 1))
        self.assertEqual([a["speed"]["rate"] for a in c["answers"]], [50.0, 40.0, 100.0, 25.0, 20.0, None])
        self.assertEqual([a["speed"]["why"] for a in c["answers"]], [None] * 5 + ["The engine gave no time for it"])
        self.assertTrue(all(a["speed"]["interrupted"] == 0 and a["speed"]["first_s"] >= 0 for a in c["answers"]))
        want = [{"median": 50.0, "low": 40.0, "high": 100.0, "of": 3}, {"median": 22.5, "low": 20.0, "high": 25.0, "of": 2}]
        row = self.center.rows()["comparisons"][0]
        self.assertEqual(([x["speed"] for x in c["columns"]], [x["speed"] for x in row["columns"]], row["order"]), (want, want, "measured"))
        self.boot()                                             # and from the disk
        self.assertEqual([x["speed"] for x in self.center.rows()["comparisons"][0]["columns"]], want)
        other = self.over(self.add())
        self.assertEqual((other["measured_on"], [x["speed"] for x in other["columns"]], [a["speed"] for a in other["answers"]]), (None, [None] * 2, [None] * 2))

    def test_it_waits_until_the_engine_is_free_and_holds_the_next(self):
        hub, stop = self.hub, threading.Event()
        hub.begin(self.svc)
        ident, after = self.measure(), self.add()
        c = self.until(lambda: (c := self.center.get(ident))["why"] == "busy" and c)
        self.assertEqual((c["state"], [(a["state"], a["why"]) for a in c["answers"]]), ("running", [("waiting", "busy"), ("waiting", None)]))
        self.assertEqual([self.center.get(after)[k] for k in ("state", "why", "place")], ["queued", "queue", 1])
        with hub.call(stop):
            hub.end()
            time.sleep(0.2)
            self.assertEqual((self.center.get(ident)["why"], self.httpd.asked), ("busy", []))
            hub.tenant = lambda: True                           # the trainer
        time.sleep(0.2)
        self.assertEqual((self.center.get(ident)["why"], self.httpd.asked), ("busy", []))
        self.center.pause(True)
        self.assertEqual([self.center.get(ident)[k] for k in ("state", "why")], ["paused", "hand"])
        self.assertEqual(self.center.get(ident)["answers"][0]["why"], None)
        self.center.pause(False)
        hub.tenant = lambda: False
        self.over(after)
        self.assertEqual(self.states(ident), ["done"] * 2)

    def test_a_request_in_the_middle(self):
        self.httpd.pace = 0.01
        ident = self.measure()
        self.until(lambda: self.center.get(ident)["answers"][0]["text"])
        self.hub.begin(self.svc)
        c = self.until(lambda: (c := self.center.get(ident))["why"] == "busy" and c)
        self.assertEqual((c["state"], c["answers"][0]["state"], c["answers"][0]["why"]), ("running", "paused", "busy"))
        self.center.set(ident, {"when_busy": "share"})           # taken, without effect, and the setting for all does not touch it
        self.center.set_all({"when_busy": "share"})
        time.sleep(0.05)
        self.assertEqual(self.center.get(ident)["answers"][0]["why"], "busy")
        self.hub.end()
        self.over(ident)

    def test_a_restart_measures_the_cut_answer_anew(self):
        self.rates = {"a": [1000.0, 9.0, 2000.0]}
        self.httpd.pace = 0.005
        ident = self.measure(repeats=2)
        self.until(lambda: self.center.get(ident)["answers"][1]["text"])
        self.boot()
        self.httpd.pace = 0.0
        c = self.over(ident)
        self.assertEqual([a["speed"]["rate"] for a in c["answers"][:2]], [100.0, 50.0])
        self.assertEqual((c["answers"][1]["anew"]["why"], c["columns"][0]["speed"]["of"]), ("restart", 2))

    def test_one_that_fails_does_not_count_and_keeps_its_turn(self):
        self.rates, said = {"a": [1000.0, 2000.0], "b": [4000.0]}, self.httpd.say
        turn = lambda body: next(r for r, w in ((1, "w1,"), (2, "w6,"), (3, "w11,")) if w in body["messages"][0]["content"])        # noqa: E731
        self.httpd.say = lambda body: 500 if body["model"] == "a" and turn(body) == 2 else said(body)
        c = self.over(self.measure(repeats=3))
        self.assertEqual(self.httpd.asked and [(b["model"], turn(b)) for b in self.httpd.asked], [("a", 1), ("a", 2), ("a", 2), ("a", 2), ("a", 3), ("b", 1), ("b", 2), ("b", 3)])
        self.assertEqual((c["answers"][1]["state"], c["answers"][1]["speed"]), ("failed", None))
        self.assertEqual([x["speed"] for x in c["columns"]], [{"median": 75.0, "low": 50.0, "high": 100.0, "of": 2}, {"median": 25.0, "low": 25.0, "high": 25.0, "of": 1}])

    def test_the_next_waits_for_the_check_and_a_retry_is_not_measured(self):
        self.rates, texts, asked = {"a": [1000.0, 10.0], "b": [2000.0]}, [HTML.format("faulty"), HTML.format("good"), HTML.format("good")], []
        said = self.httpd.say
        self.httpd.say = lambda body: (said(body), ("", texts.pop(0), "stop"))[1]
        check, go = self.check, threading.Event()

        def slow(*args):
            asked.append(len(self.httpd.asked))
            self.assertTrue(go.wait(10))
            return check(*args)
        self.center.check = slow
        ident = self.measure(kind="html")
        self.until(lambda: asked)
        time.sleep(0.1)
        self.assertEqual((len(self.httpd.asked), self.center.get(ident)["answers"][0]["speed"]["rate"]), (1, 100.0))      # there before the check is over
        go.set()
        c = self.over(ident)
        self.assertEqual((asked, [b["model"] for b in self.httpd.asked]), ([1, 2, 3], ["a", "a", "b"]))
        self.assertEqual([(a["try"], a["speed"]["rate"]) for a in c["answers"]], [(2, 100.0), (1, 50.0)])
        texts.append(HTML.format("better"))
        self.center.mend(ident, 0, "It is too dark.")           # by hand too: alone at the engine, and not measured
        self.assertEqual([(a["try"], a["speed"]["rate"]) for a in self.over(ident)["answers"]], [(3, 100.0), (1, 50.0)])
        self.center.again(ident, 0)
        self.assertIsNone(self.center.get(ident)["answers"][0]["speed"])

    def test_what_it_was_measured_on(self):
        self.router.shared = types.SimpleNamespace(telemetry=types.SimpleNamespace(static={"gpus": [{"name": "NVIDIA GeForce RTX 5080", "bus": "0:1"}, {"name": "NVIDIA RTX A2000", "bus": "0:2"}]}))
        self.router.build, self.svc.benchmarks = {"version": "1", "commit": "abc"}, types.SimpleNamespace(pack="Model-X.1-Q4.basalt")
        ident = self.measure(repeats=1)
        c = self.over(ident)
        want = {"cards": ["RTX 5080", "RTX A2000"], "pack": "Model-X.1-Q4", "release": "abc", "mixed": False}
        self.assertEqual(c["measured_on"], want)
        self.router.build = {"commit": "def"}
        self.center.again(ident, 1)
        self.assertEqual(self.over(ident)["measured_on"], {**want, "release": "def", "mixed": True})

    def test_rows_from_before(self):
        ident = self.add()
        self.over(ident)
        self.center.close()
        db = self.center.store.db
        self.center = None
        store = Store(self.tmp)
        for table, gone in (("comparisons", "measured_on"), ("answers", "speed")):
            for key, doc in store.db.execute(f"SELECT rowid, doc FROM {table}").fetchall():
                store.db.execute(f"UPDATE {table} SET doc = ? WHERE rowid = ?", (json.dumps({k: v for k, v in json.loads(doc).items() if k != gone}), key))
        store.close()
        db.close()
        self.boot()
        c, row = self.center.get(ident), self.center.rows()["comparisons"][0]
        self.assertEqual((c["measured_on"], c["answers"][0]["speed"], c["columns"][0]["speed"], row["columns"][0]["speed"], row["order"]), (None, None, None, None, "all"))


class Alone(Beside):
    """With the engine (see `load_tests`)."""

    def start(self, *args, **kw):
        patch = mock.patch.object(background, "QUIET_S", 0.4)
        patch.start()
        self.addCleanup(patch.stop)
        super().start(*args, **kw)
        self.words, send = [], self.engine._send

        def noted(text, **kw):
            if text.startswith(("BGEN", "BSTOP", "BHOLD", "BGO")):
                self.words.append(text.split()[0])
            return send(text, **kw)
        self.engine._send = noted

    def measure(self):
        return self.json("POST", "/v1/comparisons", {"prompt": "hello LONGREPLY", "aliases": [{"model": "basalt"}] * 2, "order": "measured"})[1]["id"]

    def disturbed(self, what):
        """The answers when `what` comes while the first one writes (each takes two passes: LONGREPLY ends while it thinks), and what the engine was told: every pass ends with a BSTOP, as in any reply."""
        self.words.clear()
        ident = self.measure()
        self.runs(1)
        time.sleep(0.2)
        what()
        answers = self.over(ident)
        self.assertEqual({a["text"] for a in answers}, {LONG})
        self.assertEqual([a["speed"]["interrupted"] for a in answers], [1, 0])
        self.assertEqual(answers[0]["figures"], answers[1]["figures"])          # every token once
        return answers, self.words

    def test_undisturbed(self):
        self.begin(2)
        answers = self.over(self.measure())
        self.assertEqual(self.words, ["BGEN", "BSTOP"] * 4)
        for a in answers:
            self.assertEqual((a["text"], a["speed"]["interrupted"], a["speed"]["why"], a["speed"]["read"] + a["speed"]["reused"]), (LONG, 0, None, a["figures"]["prompt_tokens"]))
            self.assertGreater(a["speed"]["rate"], 0)
            self.assertLess(a["speed"]["first_s"], 5)

    def test_a_request_ends_the_stretch_before_it_reaches_the_engine(self):
        self.begin(2)
        calls, wrote = [], background.Call.wrote

        def note(call, last):
            clean = call.clean
            wrote(call, last)
            if call.alone:
                calls.append((clean, last["generated"], last["decode_ms"]))
        with mock.patch.object(background.Call, "wrote", note):
            (first, second), words = self.disturbed(lambda: self.chat("hi"))
        self.assertEqual(words, ["BGEN", "BSTOP"] * 6)                                    # never held, out before the request came in; the request, the rest, the second pass
        self.assertEqual((len(calls), {c for c, _, _ in calls}, first["anew"]), (5, {True}, None))
        self.assertEqual(calls[0][1] + calls[1][1], calls[3][1])
        for a, mine in ((first, calls[:3]), (second, calls[3:])):
            self.assertEqual(a["speed"]["rate"], round(sum(n for _, n, _ in mine) / sum(ms for _, _, ms in mine) * 1000, 1))

    def test_so_do_vectors_and_work_of_the_servers_own(self):
        self.begin(2)

        def vectors():
            with self.hub.using():
                self.until(lambda: not any(b.in_slot for b in self.engine.backgrounds))
        self.assertEqual(self.disturbed(vectors)[1], ["BGEN", "BSTOP"] * 5)
        self.assertEqual(self.disturbed(lambda: self.ask("hi").join(20))[1], ["BGEN", "BSTOP"] * 6)

    def test_paused_by_hand(self):
        self.begin(2)

        def pause():
            self.center.pause(True)
            self.until(lambda: not any(self.engine.slot_busy))
            self.center.pause(False)
        self.assertEqual(self.disturbed(pause)[1], ["BGEN", "BSTOP"] * 5)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in (Figures, Measured))
    suite.addTests(Alone(name) for name in vars(Alone) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
