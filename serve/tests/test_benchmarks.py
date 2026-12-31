"""The past runs of the console's benchmark (serve/benchmarks.py, serve/api/benchmarks.py)."""
import json
import os
from unittest import mock

from serve import benchmarks
from serve.api import benchmarks as api
from serve.tests.test_train import Base

ROW = {"tps": 61.5, "n": 900, "est": False, "acc": 70.1, "len": 2.4}
RUN = {"model": "code-lead", "gpu": "2 x RTX 5060 Ti", "cpu": "E5", "build": "v1", "setup": ["LoRA ucen"], "rows": {**{k: ROW for k in ("conv", "struct", "prose")}, "prefill": {"tps": 1800, "n": 17000, "est": False}}}


class Runs(Base):
    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.tmp, "benchmarks.sqlite")

    def test_kept_listed_deleted(self):
        self.assertEqual(self.request("GET", "/v1/benchmarks"), (200, {"available": False, "runs": []}))
        self.assertEqual(self.request("POST", "/v1/benchmarks", RUN)[0], 404)
        self.svc.benchmarks = benchmarks.Benchmarks(self.path, clock=lambda: 100.0)
        status, first = self.request("POST", "/v1/benchmarks", RUN)
        self.assertEqual((status, first), (200, {**RUN, "shared": False, "parallel": 1, "base": "", "pack": "", "id": 1, "at": 100.0}))
        self.request("POST", "/v1/benchmarks", {**RUN, "model": "assistant", "shared": True, "parallel": 4, "rows": {**RUN["rows"], "conv": {**ROW, "each": 20.5}}})
        self.svc.benchmarks = benchmarks.Benchmarks(self.path)              # after a restart
        self.assertEqual([(r["id"], r["model"], r["shared"]) for r in self.request("GET", "/v1/benchmarks")[1]["runs"]], [(2, "assistant", True), (1, "code-lead", False)])
        self.assertEqual([self.request("POST", "/v1/benchmarks/1/delete", {})[0] for _ in range(2)], [200, 404])
        self.assertEqual([r["id"] for r in self.request("GET", "/v1/benchmarks")[1]["runs"]], [2])

    def test_the_list_is_the_models_in_use_with_the_pack_of_each_run(self):
        with_ = lambda base, pack, first: benchmarks.Benchmarks(self.path, base=base, pack=pack, first=first)        # noqa: E731
        with_("flash", "iq4", True).save(RUN)
        with_("flash", "dq8", True).save(RUN)
        with_("nemo", "n", False).save(RUN)
        with with_("", "", True)._db() as db, db:
            db.execute("INSERT INTO runs (at, doc) VALUES (1, ?)", (json.dumps(RUN),))                               # of before 2026-12-28
        self.assertEqual([r.get("pack") for r in with_("flash", "dq8", True).list()["runs"]], [None, "dq8", "iq4"])
        self.assertEqual([r.get("pack") for r in with_("nemo", "n", False).list()["runs"]], ["n"])

    def test_the_speedups_and_the_size_of_the_pack(self):
        kept = benchmarks.Benchmarks(self.path, pack="dq8", size=132)
        self.assertEqual({k: v for k, v in kept.save({**RUN, "speedups": ["MTP drafting"]}).items() if k in ("speedups", "size")}, {"speedups": ["MTP drafting"], "size": 132})
        self.assertNotIn("speedups", benchmarks.Benchmarks(self.path, pack="iq4").save(RUN))                          # an older page
        self.assertEqual([r.get("size") for r in benchmarks.Benchmarks(self.path, pack="iq4", size=90).list()["runs"]], [90, 132])      # its own is known now, the other's was kept

    def test_what_is_refused(self):
        self.svc.benchmarks = benchmarks.Benchmarks(self.path)
        bad = [{"model": " "}, {"parallel": 3}, {"parallel": True}, {"rows": {**RUN["rows"], "conv": {**ROW, "each": "x"}}}, {"gpu": 1}, {"setup": "x"}, {"setup": ["x" * 200]}, {"speedups": "x"}, {"speedups": ["x"] * 13}, {"rows": {}}, {"rows": {**RUN["rows"], "conv": {**ROW, "tps": -1}}}, {"rows": {**RUN["rows"], "conv": {**ROW, "est": 1}}}, {"shared": 1}, {"more": 1}]
        for change in bad:
            self.assertEqual(self.request("POST", "/v1/benchmarks", {**RUN, **change})[0], 400, change)
        self.assertEqual(self.request("POST", "/v1/benchmarks", RUN, {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual([self.request("GET", "/v1/benchmarks/1")[0], self.request("POST", "/v1/benchmarks/x/delete", {})[0], api.owns("/v1/benchmarksx")], [404, 404, False])
        self.assertEqual(self.request("GET", "/v1/benchmarks")[1]["runs"], [])

    def test_the_oldest_go(self):
        with mock.patch.object(benchmarks, "KEPT", 2):
            kept = benchmarks.Benchmarks(self.path)
            for _ in range(4):
                kept.save(RUN)
            self.assertEqual([r["id"] for r in kept.list()["runs"]], [4, 3])


del Base
