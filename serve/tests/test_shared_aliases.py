"""One alias for several models (serve/engine/lora_shared.py): the aliases of every model in one answer, edits that go to the registry an alias lives in,
what a model lacks kept and not served, and registries that the release before this can still start from. No GPU, no engine process."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import expert_modes, model_choice
from serve.api import lora as lora_api
from serve.engine import lora, lora_library as ll, lora_shared
from serve.service_core import ServiceCore

BEFORE = "4090c76e4"                # the bridge of release 20270102d, which knows nothing of `elsewhere`
BIG = {"size": 1048576, "rope": 4}
FULL = {"modes": 1, "missed_q2": 1, "rope_context_profiles": 2, "loop": 3, "loop_min": 2}       # what the engine of "flash" says of itself
SMALL = {"modes": 1, "runs": 3}                                                                 # and that of "agnes"


def adapter(ident, **kw):
    return {"status": "live", "kind": "lora", "load": "lazy", "path": f"/m/{ident}", "strength": 1.0, "rank": 16, "targets": "q_proj×10",
            "source": {"type": "hf", "repo": "o/r"}, **kw}


def registries() -> dict:
    def al(ads=(), **kw):
        return {"status": "live", "adapters": list(ads), "hidden": False, "routing_mode": "explicit", "about": "A", **kw}
    return {"flash": {"version": 1, "adapters": {"style": adapter("style"), "both": adapter("both"), "heads": adapter("heads", targets="lm_head×1")},
                      "ple_packs": {"facts": {"digest": "f" * 16, "versions": []}},
                      "aliases": {"flash": al(routing_mode="fallback"), "flash-uncen": al(), "twin": al(about="flash's"),
                                  "coder": al(["style", "both"], weights={"style": 0.5}, looped=3, instructions="Be short.", packs=[{"id": "facts", "on": True}],
                                              defaults={"temperature": 0.3, "context": BIG, "missed_q2": "all", "reasoning_effort": "high"})}},
            "agnes": {"version": 1, "adapters": {"ink": adapter("ink"), "both": adapter("both"), "crown": adapter("crown", targets="lm_head×1")},
                      "aliases": {"agnes": al(routing_mode="fallback"), "twin": al(about="agnes's")}},
            "nemo": {"version": 1, "adapters": {}, "aliases": {"nemo": al(routing_mode="fallback")}}}


class Models(unittest.TestCase):
    """The live server's shape: two packs of "flash" on one registry, "agnes" and "nemo"."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, reg in registries().items():
            (self.tmp / name).mkdir()
            ll.save_registry(self.path(name), reg)
        self.run_model("agnes")

    def path(self, model):
        return str(self.tmp / model / "registry.json")

    def file(self, model):
        return json.loads(Path(self.path(model)).read_text())

    def bytes(self):
        return {m: Path(self.path(m)).read_bytes() for m in registries()}

    def run_model(self, model):
        """A start of the server with `model`: what serve/server.py does with the choice and its library."""
        (self.tmp / "c.model.json").write_text(json.dumps({"model": {"flash": "Flash-Next IQ4"}.get(model, model)}))
        rows = [("flash", "Flash-Next IQ4", "flash"), ("nemo", None, "nemo"), ("agnes", None, "agnes"), ("flash", "Flash-Next DQ8", "flash")]
        settings = [(SimpleNamespace(alias=a, entry_name=n, model=f"/x/{i}.basalt", source=None, lora_registry=self.path(r),
                                     lora_plan=lora.parse_plan(*ll.expand_registry(ll.load_registry(self.path(r))))), [], ["--lora-r-cap", "64"], []) for i, (a, n, r) in enumerate(rows)]
        self.choice = model_choice.ModelChoice(str(self.tmp / "c.json"), settings)
        a = self.choice.pick(settings)[0][0]
        self.engine = SimpleNamespace(info=dict(FULL if model == "flash" else SMALL), max_context=1048576 if model == "flash" else 262144)
        self.svc = SimpleNamespace(lora_plan=a.lora_plan, lora_kv={}, engine=self.engine, model=model, lora_seats=True, loop_depth=2, engine_settings=SimpleNamespace(loop_passes=lambda n: n))
        self.installed = []

        def replan(plan, kv):
            self.svc.lora_plan = plan
            self.installed.append(plan)
        self.lib = self.svc.lora_library = ll.LoraLibrary(self.path(model), self.engine, replan=replan, plan=lambda: self.svc.lora_plan, engine_args=["--lora-r-cap", "64"])
        self.choice.share(self.lib)

    def post(self, path, **body):
        return lora_api.post(self.svc, "/v1/lora/aliases/" + path, body)

    def good(self, path, **body):
        code, out = self.post(path, **body)
        self.assertEqual(code, 200, out)
        return out

    def shown(self):
        code, out = lora_api.get(self.svc, "/v1/lora/aliases", {})
        self.assertEqual(code, 200)
        return out

    def row(self, name, of=None):
        out = self.shown()
        return next(r for r in (out["aliases"] if of is None else next(o for o in out["others"] if o["id"] == of)["aliases"]) if r["name"] == name)

    def served(self, name):
        return ServiceCore.variants(self.svc).get(name)


class Lists(Models):
    def test_every_model_once(self):
        out = self.shown()
        self.assertEqual(([r["name"] for r in out["aliases"]], out["model"]), (["agnes", "twin"], {"id": "agnes", "title": "agnes"}))
        self.assertEqual([(o["id"], o["title"], [r["name"] for r in o["aliases"]]) for o in out["others"]],
                         [("flash", "Flash-Next", ["flash", "flash-uncen", "twin", "coder"]), ("nemo", "nemo", ["nemo"])])
        rows = {r["name"]: r for r in out["others"][0]["aliases"]}
        self.assertFalse(any(r["served"] for r in rows.values()))
        self.assertEqual((rows["flash"]["protected"], rows["coder"]["protected"], rows["coder"]["defaults"]["context"]), ("the model's base alias", None, BIG))

    def test_a_server_without_a_choice_says_nothing_new(self):
        lib = ll.LoraLibrary(self.path("flash"), None)
        self.assertFalse({"model", "others"} & set(lib.aliases()))
        self.assertFalse({"home", "models", "kept", "lacks"} & set(lib.aliases()["aliases"][3]))

    def test_the_adapters_of_another_model(self):
        get = lambda q: lora_api.get(self.svc, "/v1/lora", q)          # noqa: E731
        self.assertEqual([a["id"] for a in get({"model": ["flash"]})[1]["adapters"]], ["style", "both", "heads"])
        self.assertEqual(([a["id"] for a in get({})[1]["adapters"]], get({"model": ["gpt"]})[0]), (["ink", "both", "crown"], 404))

    def test_a_registry_that_cannot_be_read_is_named_and_stops_nothing(self):
        Path(self.path("flash")).write_text("{")
        out = self.shown()
        self.assertEqual(([r["name"] for r in out["aliases"]], out["others"][0]["aliases"], "error" in out["others"][0]), (["agnes", "twin"], [], True))


class EditsOfAnotherModel(Models):
    def test_it_goes_to_its_registry_and_nothing_running_moves(self):
        before, plan = self.bytes(), self.svc.lora_plan
        row = self.good("coder", model="flash", about="new", adapters=["both", "heads"], weights={"heads": 2}, defaults={**registries()["flash"]["aliases"]["coder"]["defaults"], "temperature": 0.9, "reasoning_effort": "low"})["alias"]
        al = self.file("flash")["aliases"]["coder"]
        self.assertEqual((al["about"], al["adapters"], al["weights"], al["defaults"]), ("new", ["both", "heads"], {"heads": 2.0}, {"temperature": 0.9, "context": BIG, "missed_q2": "all", "reasoning_effort": "low"}))
        self.assertEqual((al["looped"], al["packs"], "elsewhere" in al, row["about"]), (3, [{"id": "facts", "on": True}], False, "new"))
        self.assertEqual((self.bytes()["agnes"], self.svc.lora_plan is plan, self.installed), (before["agnes"], True, []))
        self.assertEqual(len(list((self.tmp / "flash").glob("registry.json.*"))), 1)          # the backup

    def test_the_engine_is_not_woken(self):
        self.engine.asleep, self.svc.load = True, mock.Mock()
        self.good("coder", model="flash", about="x")
        self.svc.load.assert_not_called()

    def test_what_only_its_engine_can_say_stays(self):
        for spec, word in (({"defaults": {"context": {"size": 65536}}}, "defaults.context"), ({"defaults": {"expert_mode": "code"}}, "defaults.expert_mode"), ({"looped": 2}, "looped")):
            code, out = self.post("coder", model="flash", **spec)
            self.assertEqual(code, 400)
            self.assertIn(f"{word}: can be changed while Flash-Next is in use only", out["error"]["message"])
        self.good("coder", model="flash", looped=False, defaults={})              # back to the model's own is always right
        self.assertEqual([self.file("flash")["aliases"]["coder"][k] for k in ("looped", "defaults")], [False, {}])

    def test_the_rules_of_that_model(self):
        self.assertEqual(self.post("coder", model="flash", adapters=["ink"])[0], 400)          # an adapter of the model in use
        self.assertEqual(self.post("flash-uncen", model="flash", about="x")[0], 400)           # protected
        self.assertEqual(self.post("flash-uncen/delete", model="flash")[0], 400)
        self.assertEqual(self.post("coder", model="gpt", about="x")[0], 400)
        out = self.good("validate", model="flash", name="coder", creating=False, adapters=["style"])
        self.assertEqual((out["ok"], out["r_cap"]), (True, 64))

    def test_one_name_on_two_models(self):
        self.good("twin", model="flash", about="changed")
        self.assertEqual([self.file(m)["aliases"]["twin"]["about"] for m in ("flash", "agnes")], ["changed", "agnes's"])
        self.good("twin/delete", model="flash")
        self.assertEqual(["twin" in self.file(m)["aliases"] for m in ("flash", "agnes")], [False, True])

    def test_the_model_changed_while_the_form_was_open(self):
        self.run_model("flash")                       # the form was opened when agnes was in use, for the twin of agnes
        self.good("twin", model="agnes", about="late")
        self.assertEqual([self.file(m)["aliases"]["twin"]["about"] for m in ("flash", "agnes")], ["flash's", "late"])
        code, out = lora_api.post(self.svc, "/v1/lora/aliases", {"model": "agnes", "name": "fresh"})
        self.assertEqual((code, "Flash-Next is" in out["error"]["message"]), (409, True))


class Active(Models):
    def setUp(self):
        super().setUp()
        self.good("coder/activate", model="flash")

    def test_it_is_served_without_what_the_model_lacks(self):
        v = self.served("coder")
        self.assertEqual((v.adapters, v.lweights, v.packs, v.refused, v.rope), (("both",), (), "", None, 0))
        self.assertEqual(dict(v.defaults), {"temperature": 0.3, "reasoning_effort": "high"})
        self.assertIsNone(self.served("coder:looped"))
        self.assertEqual(self.lib.alias_meta("coder")["instructions"], "Be short.")
        row = self.row("coder")
        self.assertEqual((row["served"], row["home"], row["models"], row["adapters"], row["kept"], row["lacks"], row["looped"]),
                         (True, "flash", ["flash", "agnes"], ["both"], {"order": ["style", "both"], "adapters": ["style"], "weights": {"style": 0.5}, "packs": ["facts"]}, ["context", "missed_q2"], 3))
        self.assertNotIn("coder", [r["name"] for r in self.shown()["others"][0]["aliases"]])
        self.assertNotIn("coder", self.file("agnes")["aliases"])

    def test_it_is_there_again_after_a_start(self):
        self.run_model("agnes")
        self.assertEqual((self.served("coder").adapters, self.choice.owner_of("flash")), (("both",), "Flash-Next IQ4"))
        self.run_model("nemo")
        self.assertIsNone(self.served("coder"))

    def test_an_engine_that_has_said_nothing_yet(self):
        self.engine.info, self.engine.max_context = {}, 0
        self.assertIsNone(self.served("coder").refused)

    def test_a_list_of_experts_that_is_not_here(self):
        self.run_model("flash")
        with mock.patch.object(expert_modes, "known", lambda m: m in ("full", "code")):
            self.good("coder", model="flash", defaults={"expert_mode": "code", "expert_reads": "full"})
        self.run_model("agnes")
        self.assertEqual(dict(self.served("coder").defaults), {})

    def test_an_edit_here_changes_the_one_definition(self):
        was = self.file("flash")["aliases"]["coder"]
        self.good("coder", model="flash", about="from agnes", adapters=["both", "style", "ink"], weights={"style": 0.5, "ink": 2}, defaults={**was["defaults"], "temperature": 1}, looped=3)
        al = self.file("flash")["aliases"]["coder"]
        self.assertEqual({k: al[k] for k in ("about", "adapters", "weights", "packs", "looped", "defaults")},
                         {"about": "from agnes", "adapters": ["both", "style"], "weights": {"style": 0.5}, "packs": was["packs"], "looped": 3, "defaults": {**was["defaults"], "temperature": 1}})
        self.assertEqual(al["elsewhere"], {"models": ["agnes"], "adapters": ["ink"], "weights": {"ink": 2.0}})
        self.assertEqual((self.served("coder").adapters, self.row("coder")["kept"]["adapters"]), (("both", "ink"), ["style"]))
        self.assertEqual(self.file("agnes"), registries()["agnes"])
        self.run_model("flash")
        self.assertEqual((self.served("coder").adapters, self.row("coder")["kept"]), (("both", "style"), {"order": ["both", "style", "ink"], "adapters": ["ink"], "weights": {"ink": 2.0}, "packs": []}))

    def test_a_strength_that_is_the_default_here_stays_for_the_other(self):
        reg = self.file("flash")
        reg["adapters"]["both"]["strength"] = 0.7
        ll.save_registry(self.path("flash"), reg)
        self.good("coder", model="flash", weights={"both": 1, "style": 0.5})
        self.assertEqual(self.file("flash")["aliases"]["coder"]["weights"], {"both": 1.0, "style": 0.5})

    def test_an_edit_that_says_little_keeps_the_rest(self):
        was = self.file("flash")["aliases"]["coder"]
        self.good("coder", model="flash", about="x")
        now = self.file("flash")["aliases"]["coder"]
        self.assertEqual({k: now.get(k) for k in was if k != "about"}, {k: was[k] for k in was if k != "about"})

    def test_an_engine_setting_of_this_model_waits_beside_the_others(self):
        was = self.file("flash")["aliases"]["coder"]["defaults"]
        self.good("coder", model="flash", defaults={**was, "context": {"size": 65536}, "layer_runs": 2})
        al = self.file("flash")["aliases"]["coder"]
        self.assertEqual((al["elsewhere"]["defaults"], "context" in al["defaults"], al["defaults"]["missed_q2"]), ({"context": {"size": 65536}, "layer_runs": 2}, False, "all"))
        self.assertEqual(dict(self.served("coder").defaults)["layer_runs"], 2)
        self.run_model("flash")                       # its home's engine has the one and lacks the other
        v = dict(self.served("coder").defaults)
        self.assertEqual((v["context"], "layer_runs" in v, self.row("coder")["lacks"]), ({"size": 65536}, False, ["layer_runs"]))
        self.good("coder", model="flash", defaults={**self.row("coder")["defaults"], "context": {"size": 131072}})
        al = self.file("flash")["aliases"]["coder"]
        self.assertEqual((al["defaults"]["context"], al["elsewhere"]["defaults"]), ({"size": 131072}, {"layer_runs": 2}))

    def test_a_setting_this_engine_cannot_have_is_refused_when_it_is_new(self):
        code, out = self.post("coder", model="flash", defaults={"context": {"size": 524288}})
        self.assertEqual((code, "defaults.context" in out["error"]["message"]), (400, True))

    def test_the_rules_of_its_home_hold_too(self):
        before = self.bytes()
        for spec in ({"adapters": ["style", "gone"]}, {"instructions": 3}):
            self.assertEqual(self.post("coder", model="flash", **spec)[0], 400)
        self.assertEqual(self.bytes(), before)

    def test_off_again(self):
        self.good("coder", model="flash", adapters=["both", "style", "ink"])
        self.good("coder/deactivate", model="flash")
        self.assertEqual((self.served("coder"), self.row("coder", "flash")["served"]), (None, False))
        self.assertEqual(self.file("flash")["aliases"]["coder"]["elsewhere"], {"adapters": ["ink"]})
        self.good("coder/activate", model="flash")
        self.assertEqual(self.served("coder").adapters, ("both", "ink"))

    def test_nothing_is_left_of_an_activation_that_was_taken_back(self):
        self.good("coder/deactivate", model="flash")
        self.assertEqual(self.file("flash"), registries()["flash"])

    def test_deleted_for_all(self):
        self.good("coder/delete", model="flash")
        self.assertEqual((self.served("coder"), "coder" in self.file("flash")["aliases"]), (None, False))

    def test_a_name_that_is_taken_and_one_that_stays(self):
        code, out = self.post("twin/activate", model="flash")
        self.assertEqual((code, out["error"]["message"]), (409, "agnes has an alias 'twin' of its own"))
        self.assertEqual([self.post(n + "/activate", model="flash")[0] for n in ("flash", "flash-uncen", "nobody")], [400, 400, 400])
        code, out = lora_api.post(self.svc, "/v1/lora/aliases", {"name": "coder", "model": "agnes"})
        self.assertEqual((code, "already exists" in out["error"]["message"]), (400, True))

    def test_an_own_alias_of_the_name_wins(self):
        reg = self.file("agnes")
        reg["aliases"]["coder"] = {"status": "live", "adapters": ["ink"]}
        ll.save_registry(self.path("agnes"), reg)
        self.run_model("agnes")
        self.assertEqual((self.served("coder").adapters, self.row("coder", "flash")["served"]), (("ink",), False))

    def test_an_adapter_of_this_model_goes_and_the_alias_stays(self):
        self.good("coder", model="flash", adapters=["both", "style", "ink"])
        self.lib.remove("ink")
        self.lib.wait()
        self.assertEqual(self.lib.operation["error"], None)
        self.assertEqual((self.served("coder").adapters, self.row("coder")["kept"]["adapters"]), (("both",), ["style", "ink"]))

    def test_a_write_of_this_model_takes_nothing_of_the_other(self):
        self.lib.create_alias({"name": "own", "adapters": ["ink"]})
        self.assertEqual(list(self.file("agnes")["aliases"]), ["agnes", "twin", "own"])
        self.assertFalse(any("home" in a for m in registries() for a in self.file(m)["aliases"].values()))

    def test_a_failed_change_of_the_table_is_taken_back(self):
        before = self.file("flash")
        with mock.patch.object(self.lib, "_install", side_effect=[RuntimeError("no"), None]):
            self.assertEqual(self.post("coder", model="flash", about="x")[0], 502)
        self.assertEqual(self.file("flash"), before)

    def test_the_night_check_of_the_adapters_writes_only_its_own(self):
        before = self.bytes()["flash"]
        self.lib._http = lambda url: {"sha": "a" * 40}
        self.lib.check()
        self.assertEqual((self.bytes()["flash"], list(self.file("agnes")["aliases"])), (before, ["agnes", "twin"]))


OLD = """
import json, sys
from serve.engine import lora, lora_library as ll
path, aliases = sys.argv[1], sys.argv[2:]
held = {}
plan = lora.parse_plan(*ll.expand_registry(ll.load_registry(path)))
lib = ll.LoraLibrary(path, None, replan=lambda p, kv: held.update(plan=p), plan=lambda: held.get("plan", plan))
rows = {r["name"]: r for r in lib.aliases()["aliases"]}
served = lora.variants(plan, {"loop": 3, "loop_min": 2, "rope_context_profiles": 2}, {}, False, 2, on_demand=True, cells=(1048576,) * 3)
for name in aliases:
    lib.update_alias(name, {"about": "by the old release"})
print(json.dumps({"rows": {n: [r["adapters"], r["defaults"], r["looped"], r["served"]] for n, r in rows.items()},
                  "served": {n: [list(v.adapters), dict(v.defaults), v.refused] for n, v in served.items()}, "has": hasattr(ll, "Shared")}))
"""


class Rollback(Models):
    """Release 20270102d on registries that this one wrote."""

    def old(self, model, *aliases):
        root = Path(__file__).parents[2]
        where = self.tmp / "old"
        if not where.exists():
            where.mkdir()
            tar = subprocess.run(["git", "-C", str(root), "archive", BEFORE, "serve", "tools"], capture_output=True)
            if tar.returncode:
                self.skipTest(f"commit {BEFORE} is not in this checkout")
            subprocess.run(["tar", "-x", "-C", str(where)], input=tar.stdout, check=True)
        out = subprocess.run([sys.executable, "-c", OLD, self.path(model), *aliases], cwd=where, env={**os.environ, "PYTHONPATH": str(where)}, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-1500:])
        got = json.loads(out.stdout.splitlines()[-1])
        self.assertFalse(got["has"])                                    # it is the old code that ran
        return got

    def test_it_starts_serves_and_keeps_what_it_does_not_know(self):
        self.good("coder/activate", model="flash")
        was = self.file("flash")["aliases"]["coder"]["defaults"]
        self.good("coder", model="flash", adapters=["both", "style", "ink"], weights={"ink": 2}, looped=2, defaults={**was, "context": {"size": 65536}, "layer_runs": 2, "expert_reads": "full"})
        got = self.old("flash", "coder")
        rest = {"temperature": 0.3, "missed_q2": "all", "reasoning_effort": "high"}
        self.assertEqual((got["rows"]["coder"], got["served"]["coder"]), ([["both", "style"], rest, False, True], [["both", "style"], rest, None]))
        for model in ("agnes", "nemo"):
            self.assertEqual(set(self.old(model)["rows"]), set(registries()[model]["aliases"]))
        al = self.file("flash")["aliases"]["coder"]
        self.assertEqual((al["about"], al["elsewhere"]), ("by the old release", {"models": ["agnes"], "adapters": ["ink"], "weights": {"ink": 2.0}, "looped": 2,
                                                                                "defaults": {"context": {"size": 65536}, "layer_runs": 2, "expert_reads": "full"}}))
        self.run_model("agnes")                                         # and forward again
        v = self.served("coder")
        self.assertEqual((v.adapters, dict(v.defaults)["context"]), (("both", "ink"), {"size": 65536}))


class Shape(unittest.TestCase):
    def test_turned_round_and_back(self):
        regs = registries()
        al = {**regs["flash"]["aliases"]["coder"], "elsewhere": {"models": ["agnes"], "adapters": ["ink"], "weights": {"ink": 2}, "packs": [{"id": "lore", "on": True}]}}
        there = lora_shared.seen_by(copy.deepcopy(al), regs["agnes"])
        self.assertEqual((there["adapters"], there["weights"], "packs" in there), (["both", "ink"], {"ink": 2}, False))
        back = lora_shared.seen_by(there, regs["flash"])
        self.assertEqual(lora_shared.tidy(back), al)

    def test_an_alias_of_one_model_is_written_as_it_was(self):
        al = registries()["flash"]["aliases"]["coder"]
        self.assertEqual(lora_shared.tidy(al), al)


if __name__ == "__main__":
    unittest.main()
