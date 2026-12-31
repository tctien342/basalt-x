"""The closeness test of an alias's speed settings (serve/alias_check.py, serve/api/alias_check.py)."""
import json
import math
import os
import tempfile
import threading
import unittest
from pathlib import Path

from serve import ROOT
from serve import alias_check as ac
from serve.api.logprobs import Token
from serve.engine import lora
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_train import until
from serve.util.text import ByteTokenizer

FAST = {"missed_q2": "all", "adaptive_k": 12}
COUNTS = {"missed": 0, "allowed": 0, "used": 0, "read_missed": 0, "read_used": 0}


class Engine:
    """Answers one-token requests. A slot (a session's) keeps what it read until another one reads more than a token (the engine's rule for conversations that are not to
    be kept), and the 2-bit copies are counted. `lose`: the requests, by number, before which the slot loses its text."""
    max_context, model_path, can_hold = 4096, "/m/pack.basalt", True

    def __init__(self):
        self.batch, self.info, self.last_, self.lock = 6, {"missed_q2": 1, "modes": 1}, threading.local(), threading.Lock()
        self.asked, self.held, self.counts, self.copies, self.apart, self.wait, self.console, self.lose = [], {}, dict(COUNTS), True, True, None, self, ()

    last = property(lambda self: getattr(self.last_, "v", {}))

    def alive(self):
        return True

    def expert_copies(self):
        with self.lock:
            return dict(self.counts)

    def generate(self, ids, max_new, sampling, cancel, session=None, pin_session=False, background=None):
        if self.wait is not None:
            while not self.wait.is_set() and not cancel.wait(0.01):
                pass
        if cancel.is_set():
            return
        fast, performance = sampling["missed_q2"] != "off", sampling["prompt_mode"] != "quality"
        with self.lock:
            if len(self.asked) in self.lose:
                self.held.clear()
            reused = max((min(len(os.path.commonprefix([h, ids])), len(ids) - 1) for s, h in self.held.items() if s == session or not self.apart), default=0)
            self.asked.append((session, len(ids), reused, dict(sampling), max_new, pin_session))
            if self.apart and reused < len(ids) - 1:
                self.held.clear()
            self.held[session if self.apart else (session, len(self.asked))] = list(ids)
            self.counts["missed"] += 3
            self.counts["used"] += fast and self.copies
            self.counts["read_used"] += performance and self.copies and reused < len(ids) - 1
        self.last_.v = {"reused": reused}
        p = {i: (0.5 if i == 65 else 0.4 / 40) for i in range(40, 90)}
        if fast:
            p[65], p[66] = 0.4, 0.11
        if performance:
            p[65], p[66] = p[65] - 0.05, p[66] + 0.05
        named = sampling.get("_lpids") or sorted(p, key=p.get, reverse=True)[:20]
        pick = Token(65)
        pick.lp = (math.log(p[65]), [(i, math.log(p.get(i, 1e-6))) for i in named])
        yield pick


class Figures(unittest.TestCase):
    def test_the_distance_is_a_lower_bound(self):
        p, q = [0.5, 0.2, 0.2, 0.1], [0.4, 0.3, 0.1, 0.2]
        log = lambda x, ids: {i: math.log(x[i]) for i in ids}                                   # noqa: E731
        whole = sum(a * math.log(a / b) for a, b in zip(p, q))
        self.assertAlmostEqual(ac.kl(log(p, range(4)), log(q, range(4))), whole, places=6)
        self.assertTrue(0 < ac.kl(log(p, (0, 1)), log(q, (0, 1))) < whole)
        self.assertEqual(ac.kl(log(p, (0, 1)), log(p, (0, 1))), 0.0)

    def test_noise_and_loss_stand_beside_the_distance(self):
        row = lambda a, pick=1: (pick, {1: math.log(a), 2: math.log(0.9 - a)})                   # noqa: E731
        texts = [{"kind": k, "target": [1, 1], "original": [row(0.6)] * 2, "again": [row(0.6)] * 2, "alias": [row(0.4), row(0.4, 2)]} for k in ("vi", "en")]
        got = ac.compare(texts, "alias")
        self.assertEqual((got["noise"]["mean"], got["noise_same"]["mean"], got["same"]["mean"], got["tokens"]), (0.0, 1.0, 0.5, 4))
        self.assertAlmostEqual(got["nll"]["mean"], math.log(0.6 / 0.4))                         # above 0: the alias expects the text less
        self.assertAlmostEqual(got["covered"], 0.9)
        self.assertAlmostEqual(got["above"]["mean"], got["kld"]["mean"])
        self.assertEqual(list(got["kinds"]), ["vi", "en"])
        texts[0]["alias"][1] = row(0.01)
        self.assertAlmostEqual(ac.compare(texts, "alias")["worst"], ac.kl(row(0.6)[1], row(0.01)[1]))       # one bad token is seen beside the mean

    def test_the_verdict(self):
        said = lambda above, se, lost=0.0: ac.verdict({"above": {"mean": above, "se": se}, "same": {"mean": 0.98 - lost}, "noise_same": {"mean": 0.98}})     # noqa: E731
        self.assertEqual([said(0.001, 0.001), said(0.005, 0.001), said(0.03, 0.004), said(0.01, 0.002, 0.06), said(0.001, 0.02), said(0.03, 0.03)], ["noise", "small", "large", "large", "unclear", "unclear"])

    def test_copies_must_have_been_at_work_and_only_where_they_are_on(self):
        read, write = {**ac.ORIGINAL, "prompt_mode": "performance"}, {**ac.ORIGINAL, "missed_q2": "all"}
        both, used = {**read, "missed_q2": "all"}, {**COUNTS, "used": 5, "read_used": 5}
        self.assertIsNone(ac.unproven({**ac.ORIGINAL, "adaptive_k": 12}, None, True))
        self.assertIsNone(ac.unproven(both, used, False))
        self.assertIsNone(ac.unproven(read, {**used, "used": 0}, False))
        self.assertIsNone(ac.unproven(write, {**used, "read_used": 0}, False))
        for settings, counts, shared, why in ((both, None, False, "no counts"), (both, used, True, "other requests"), (both, {**used, "used": 0}, False, "while writing"), (both, {**used, "read_used": 0}, False, "while reading"),
                                              (read, used, False, "not apart"), (write, used, False, "not apart")):
            self.assertIn(why, ac.unproven(settings, counts, shared))

    def test_the_paths(self):
        o = ac.ORIGINAL
        self.assertEqual(ac.paths_of({**o, "missed_q2": "all"}), {"writing": {**o, "missed_q2": "all"}})
        self.assertEqual(ac.paths_of({**o, "prompt_mode": "performance"}), {"reading": {**o, "prompt_mode": "performance"}})
        listed = {**o, "expert_mode": "code", "expert_reads": "list"}              # the list reads the prompt only as the alias
        self.assertEqual(ac.paths_of(listed), {"writing": {**listed, "expert_reads": "full"}, "alias": listed})
        self.assertEqual(ac.paths_of(o), {})


class Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.engine, tok = Path(tmp.name), Engine(), ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja"))
        self.svc.lora_plan = lora.parse_plan({}, {"q": [], "q-fast": {"adapters": [], "defaults": FAST}})
        self.svc.background.clock = lambda: 100.0       # no request of the owner before the test counts
        (self.tmp / "guards").mkdir()
        for name in ac.KINDS.values():
            rows = [{"messages": [{"role": "user", "content": f"{name} {i}"}, {"role": "assistant", "content": f"{name} answer {i} " + "word " * 20}]} for i in range(5)]
            (self.tmp / "guards" / f"{name}.held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.check = self.svc.alias_check = self.made()
        router = Router([self.svc])
        httpd = serve(router, port=0)
        self.addCleanup(lambda: (router.stop(), httpd.shutdown(), httpd.server_close()))
        self.port = httpd.server_address[1]

    def made(self):
        return ac.AliasCheck(self.svc, str(self.tmp / "alias-checks.json"), str(self.tmp / "guards"))

    def request(self, method, path, body=None, headers=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def run_it(self, settings=FAST, **more):
        status, said = self.request("POST", ac.PATH, {"alias": "q-fast", "settings": settings, **more})
        self.assertEqual(status, 200, said)
        return until(lambda: (s := self.check.state())["running"] is None and s, "the test")

    def test_a_whole_test(self):
        got = self.run_it()
        self.assertIsNone(got["failed"])
        kept = got["results"]["q-fast"]
        self.assertEqual(list(kept["paths"]), ["writing", "alias"])
        r = kept["paths"]["alias"]
        texts = ac.PER_KIND * len(ac.KINDS)
        self.assertEqual((r["verdict"], r["why"], r["noise"]["mean"], r["texts"], r["tokens"]), ("large", None, 0.0, texts, texts * ac.SCORED))
        self.assertGreater(r["kld"]["mean"], 0.0)
        self.assertEqual((kept["asked"], kept["outdated"], kept["upper"], r["copies"]["used"]), (FAST, False, False, texts * ac.SCORED))
        asked = self.engine.asked
        self.assertEqual(len(asked), texts * ac.SCORED * 4)              # writing is all it does, so it ran once
        self.assertTrue(all(new == 1 and pin and s["_keep"] == 0 and s["_turn"] == 0 and "_wread" not in s for *_, s, new, pin in asked))
        self.assertEqual({s for s, *_ in asked}, {"closeness"})
        self.assertEqual(sum(reused < size - 1 for _, size, reused, *_ in asked), texts * 4)      # a text is read once a pass, whatever else its read drops
        self.assertEqual(r["reread"], 0)
        fast = [ProcessEngine.sampling_keys(s) for *_, s, _, _ in asked if s["missed_q2"] != "off"]
        whole = [ProcessEngine.sampling_keys(s) for *_, s, _, _ in asked if s["missed_q2"] == "off"]
        self.assertEqual((len(fast), len(whole)), (texts * ac.SCORED, 3 * texts * ac.SCORED))
        self.assertTrue(all(" q2miss=2 q2alone=1" in w and " adaptk=12" in w for w in fast))
        self.assertTrue(all(" qmode=0" in w and not any(k in w for k in ("q2miss", "adaptk", "pmode", "experts", "expkeep")) for w in whole))
        self.assertEqual((self.svc.live_reqs, list(self.svc.history), self.svc.background.calls), ({}, [], {}))
        self.svc.alias_check = self.made()                      # after a restart
        self.assertEqual(self.request("GET", ac.PATH)[1]["results"]["q-fast"]["paths"], kept["paths"])
        file = self.tmp / "alias-checks.json"
        old = json.loads(file.read_text())
        del old["q-fast"]["paths"]["alias"]["reread"]           # as the first version wrote it, with texts read again before most tokens
        file.write_text(json.dumps(old))
        self.assertEqual(self.made().results, {})
        self.svc.engine_settings.stored["q2-score"] = 0.9
        self.assertTrue(self.request("GET", ac.PATH)[1]["results"]["q-fast"]["outdated"])

    def test_drafts_are_measured_as_all(self):
        r = self.run_it({"missed_q2": "drafts"})["results"]["q-fast"]
        self.assertEqual((r["upper"], r["settings"]["missed_q2"], r["paths"]["writing"]["copies"]["used"] > 0), (True, "drafts", True))

    def test_reading_writing_and_both(self):
        paths = self.run_it({"missed_q2": "all", "prompt_mode": "performance"})["results"]["q-fast"]["paths"]
        self.assertEqual(list(paths), ["reading", "writing", "alias"])
        self.assertEqual({k: (p["copies"]["read_used"] > 0, p["copies"]["used"] > 0, p["why"]) for k, p in paths.items()}, {"reading": (True, False, None), "writing": (False, True, None), "alias": (True, True, None)})
        self.assertTrue(0 < paths["reading"]["kld"]["mean"] < paths["writing"]["kld"]["mean"])
        texts = ac.PER_KIND * len(ac.KINDS)
        self.assertEqual(paths["reading"]["copies"]["read_used"], texts)        # once a text: the later requests of it read nothing
        wires = [ProcessEngine.sampling_keys(s) for *_, s, _, _ in self.engine.asked]
        self.assertEqual([sum((" pmode=1" in w) == r and (" q2miss=2" in w) == q for w in wires) for r, q in ((True, False), (False, True), (True, True), (False, False))], [texts * ac.SCORED * n for n in (1, 1, 1, 3)])

    def test_the_places_where_the_choice_changes(self):
        row = lambda pick, a: (pick, {65: math.log(a), 66: math.log(0.9 - a)})                   # noqa: E731
        t = {"kind": "en", "ids": list(b"0123456789abcdefghijKL"), "first": 20, "original": [row(65, 0.6), row(65, 0.6)], "alias": [row(65, 0.5), row(67, 0.2)]}
        got = ac.examples([t], "alias", ByteTokenizer().decode)
        self.assertEqual((got["changed"], got["tokens"], len(got["shown"])), (1, 2, 1))
        e = got["shown"][0]
        self.assertEqual((e["before"], e["original"]["text"], e["path"], e["again"]), ("456789abcdefghijK", "A", {"text": "C", "p": None}, None))
        self.assertAlmostEqual(e["original"]["p"], 0.6)
        t["again"] = [row(65, 0.6), row(66, 0.4)]
        self.assertTrue(ac.examples([t], "alias", ByteTokenizer().decode)["shown"][0]["again"])     # the original changes its mind there too

    def test_a_quick_test_stands_on_the_kept_original(self):
        both, texts = {"missed_q2": "all", "prompt_mode": "performance"}, ac.PER_KIND * len(ac.KINDS)
        first = self.run_it(both, quick=True)["results"]["q-fast"]              # nothing kept yet: the original is measured first
        self.assertEqual(len(self.engine.asked), texts * (3 * ac.SCORED + ac.QUICK))
        self.assertEqual({s["missed_q2"] for _, _, _, s, *_ in self.engine.asked[-texts * ac.SCORED:]}, {"off"})        # the second original comes last
        self.assertEqual((first["quick"], list(first["paths"]), first["paths"]["alias"]["tokens"], first["paths"]["alias"]["why"]), (True, ["alias"], texts * ac.QUICK, None))
        self.svc.alias_check = self.check = self.made()                         # after a restart too
        self.engine.asked.clear()
        again = self.run_it(both, quick=True)["results"]["q-fast"]
        self.assertEqual(len(self.engine.asked), texts * ac.QUICK)
        self.assertTrue(all(s["missed_q2"] == "all" for _, _, _, s, *_ in self.engine.asked))
        self.assertEqual((again["paths"], again["original_at"]), (first["paths"], first["original_at"]))
        whole = self.run_it(both)["results"]["q-fast"]                          # the engine's answers do not change here, so both tests say the same
        self.assertEqual((whole["quick"], len(whole["paths"])), (False, 3))
        self.assertAlmostEqual(whole["paths"]["alias"]["kld"]["mean"], again["paths"]["alias"]["kld"]["mean"])
        self.engine.asked.clear()
        self.engine.info["commit"] = "another"                                  # another engine: its original is not this one's
        self.run_it(both, quick=True)
        self.assertEqual(len(self.engine.asked), texts * (3 * ac.SCORED + ac.QUICK))
        self.check.kept.write_text("{")
        self.engine.asked.clear()
        self.run_it(both, quick=True)
        self.assertEqual(len(self.engine.asked), texts * (3 * ac.SCORED + ac.QUICK))
        self.assertEqual(self.request("POST", ac.PATH, {"alias": "q-fast", "settings": both, "quick": 1})[0], 400)

    def test_no_verdict_without_copies_or_beside_others(self):
        self.engine.copies = False
        r = self.run_it()["results"]["q-fast"]["paths"]["alias"]
        self.assertEqual((r["verdict"], "no 2-bit copy was used" in r["why"]), (None, True))
        self.engine.copies = True
        self.svc.background.ended = 100.0                       # a request of the owner in the alias's pass
        r = self.run_it()["results"]["q-fast"]["paths"]["alias"]
        self.assertEqual((r["verdict"], "other requests" in r["why"]), (None, True))

    def test_no_verdict_when_a_text_was_read_again(self):
        a_pass = ac.PER_KIND * len(ac.KINDS) * ac.SCORED
        self.engine.lose = (5, 2 * a_pass + 5, 2 * a_pass + 9)          # in the scout's pass, where it changes nothing, and twice in the alias's
        r = self.run_it()["results"]["q-fast"]["paths"]["alias"]
        self.assertEqual((r["verdict"], r["reread"], "read again before 2 of" in r["why"], r["kld"]["mean"] > 0), (None, 2, True, True))

    def test_passes_that_are_not_apart_end_it(self):
        self.engine.apart = False
        got = self.run_it()
        self.assertIn("already read by another pass", got["failed"]["message"])
        self.assertEqual(got["results"], {})

    def test_one_at_a_time_and_cancelled(self):
        self.engine.wait = threading.Event()
        body = {"alias": "q-fast", "settings": FAST}
        self.assertEqual(self.request("POST", ac.PATH, body)[1]["running"]["alias"], "q-fast")
        self.assertEqual(self.request("POST", ac.PATH, body)[0], 409)
        self.assertEqual(self.request("POST", ac.PATH + "/cancel", {})[0], 200)
        until(lambda: self.check.state()["running"] is None, "the end")
        self.assertEqual((self.check.state()["failed"], self.check.state()["results"]), (None, {}))

    def test_what_is_refused(self):
        for alias, settings in (("nobody", FAST), ("q-fast", {}), ("q-fast", {"missed_q2": "off", "quality_mode": "quality"}), ("q-fast", {"missed_q2": "some"}), ("q-fast", {"top_p": 1}), ("q-fast", None)):
            self.assertEqual(self.request("POST", ac.PATH, {"alias": alias, "settings": settings})[0], 400, (alias, settings))
        self.engine.info["missed_q2"] = 0                       # without the copies the alias runs as the original
        self.assertEqual(self.request("POST", ac.PATH, {"alias": "q-fast", "settings": {"missed_q2": "all"}})[0], 400)
        self.assertEqual(self.request("POST", ac.PATH, {"alias": "q-fast", "settings": FAST}, {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.svc.alias_check = None
        self.assertEqual((self.request("GET", ac.PATH)[1]["available"], self.request("POST", ac.PATH, {})[0]), (False, 404))
        self.assertEqual(self.engine.asked, [])


if __name__ == "__main__":
    unittest.main()
