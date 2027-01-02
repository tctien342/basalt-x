"""The Aliases page's backend (serve.engine.lora_library + serve.api.lora): registry alias create / update / delete,
live alias-table updates on a mock, validation (name, adapters, lm_head, routed experts, packed rank, arena, looped),
the test-prompt helper, and the HTTP routes. No GPU, no engine process."""
import copy
import json
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

from serve.api import lora as lora_api
from serve.engine import lora, lora_library as ll
from serve.helper import Helper


def registry() -> dict:
    def ad(ident, status="live", kind="lora", rank=32, targets="q_proj×10, o_proj×10", engine_bytes=1048576, **kw):
        return {"status": status, "kind": kind, "load": "lazy", "path": f"/m/{ident}", "strength": 1.0,
                "source": {"type": "hf", "repo": "o/r", "revision": "a" * 8, "subfolder": "", "format": "peft"},
                "update": {"latest": None, "available": False}, "rank": rank, "targets": targets,
                "engine_bytes": engine_bytes, "about": f"about {ident}", **kw}
    def al(status, ads, **kw):
        return {"status": status, "adapters": ads, "hidden": False, "display": "D", "purpose": "P", "about": "A",
                "auto_eligible": "no", "routing_mode": "explicit", **kw}
    return {"version": 1, "base": {"repo": "b/b"}, "adapters": {
        "ucen": {"status": "live", "kind": "ucen", "load": "lazy", "source": {"type": "local", "format": "pack"}},
        "multi": ad("multi", rank=64),
        "pi-agent": ad("pi-agent", rank=32, targets="q_proj×10, shared_expert.down_proj×40"),
        "lm-a": ad("lm-a", rank=32, targets="lm_head×1"),
        "lm-b": ad("lm-b", rank=32, targets="lm_head×1"),
        "film-a": ad("film-a", rank=16, targets="experts.down_proj×40, q_proj×10"),
        "film-b": ad("film-b", rank=16, targets="experts.gate_up_proj×40, q_proj×10"),
        "heavy-a": ad("heavy-a", rank=800, targets="q_proj×10"),
        "heavy-b": ad("heavy-b", rank=900, targets="q_proj×10"),
        "test": ad("test", status="testing", rank=8),
        "plan": ad("plan", status="planned", rank=8),
        "gone": ad("gone", status="removed", rank=8),
    }, "aliases": {
        "fam-base": al("live", [], routing_mode="fallback", auto_eligible="yes"),
        "fam-multi": al("live", ["multi"], routing_mode="specialist"),
        "fam-hidden": al("live", ["multi"], hidden=True, routing_mode="internal"),
        "fam-test": al("testing", ["test"], hidden=True),
        "fam-old": al("removed", ["gone"]),
    }}


class MockEngine:
    def __init__(self, reg, arena=None):
        self.reg, self.arena, self.calls = reg, arena, []
        self.info = {"loop": 3}

    def lora_command(self, text, timeout=0):
        self.calls.append(text)
        if text != "LORA":
            raise ValueError("unexpected command")
        rows = []
        for i, (ident, e) in enumerate((k, v) for k, v in self.reg["adapters"].items() if v.get("status") in ll.SERVED):
            name = ll.engine_name(e, ident)
            bytes_ = 1000000 if ident != "heavy-b" else 900 * 1024 * 1024
            rows.append({"name": name, "bit": i, "state": "unloaded", "pinned": False, "hidden": False, "runnable": True,
                         "bytes": bytes_, "idle_s": 1.0, "loads": 0, "last_load_ms": 0.0, "wait_ms": 0.0,
                         "modules": 1, "devices": f"0:0/{bytes_}", "kinds": "q"})
        out = {"lazy": True, "idle_s": 600, "graph_drops": 0, "adapters": rows}
        if self.arena is not None:
            out["arena"] = self.arena
        return [json.dumps(out)]


class Holder:
    def __init__(self, reg):
        a, al = ll.expand_registry(reg)
        self.plan, self.kv, self.history = lora.parse_plan(a, al), {}, []

    def replan(self, plan, kv):
        self.plan, self.kv = plan, kv
        self.history.append(sorted(plan.aliases))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reg = registry()
        self.path = str(self.tmp / "registry.json")
        ll.save_registry(self.path, self.reg)
        self.engine = MockEngine(self.reg)
        self.holder = Holder(self.reg)
        self.asked = []
        self.answer = json.dumps(["Prompt one?", "Prompt two?", "Prompt three?"])
        self.lib = self.make()

    def make(self, arena=None, engine_args=None, answer=None, info=None):
        eng = self.engine
        if arena is not None:
            eng.arena = arena
        if info is not None:
            eng.info = info
        def ask(model, prompt, max_tokens=64):
            self.asked.append((model, prompt, max_tokens))
            return self.answer if answer is None else answer
        lib = ll.LoraLibrary(self.path, eng, replan=self.holder.replan, plan=lambda: self.holder.plan,
                             kv=lambda: self.holder.kv, ask=ask, engine_args=engine_args if engine_args is not None else ["--lora-r-cap", "1536"])
        self.lib = lib
        return lib


class AliasList(Base):
    def test_list_marks_served_and_protected(self):
        d = self.lib.aliases()
        rows = {r["name"]: r for r in d["aliases"]}
        self.assertEqual(list(rows), list(self.reg["aliases"]))
        self.assertEqual(d["r_cap"], 1536)
        self.assertEqual(d["base"], "fam-base")
        self.assertEqual(d["arena"], [])
        self.assertTrue(rows["fam-base"]["protected"])
        self.assertTrue(rows["fam-hidden"]["protected"])
        self.assertEqual(rows["fam-hidden"]["protected"], "a hidden alias")
        self.assertTrue(rows["fam-old"]["protected"])
        self.assertIsNone(rows["fam-multi"]["protected"])
        self.assertTrue(rows["fam-multi"]["served"])
        self.assertEqual(rows["fam-multi"]["adapters"], ["multi"])
        self.assertTrue(rows["fam-test"]["hidden"])
        self.assertTrue(rows["fam-test"]["served"])
        # a draft phase: the plan still has no owner-created alias
        self.assertNotIn("new-alias", rows)

    def test_r_cap_from_engine_info_and_engine_args(self):
        self.assertEqual(self.lib.r_cap(), 1536)
        self.lib._engine_args = ["--lora-r-cap=777"]
        self.assertEqual(self.lib.r_cap(), 777)
        self.engine.info = {"lora_r_cap": 640}
        self.assertEqual(self.lib.r_cap(), 640)

    def test_r_cap_from_engine_spawn_when_no_engine_args(self):
        eng = self.engine
        eng.spawn = ("basalt", ["--serve", "--lora-r-cap", "1536", "--lora-arena-mib", "320,160"], None, None, None)
        lib = ll.LoraLibrary(self.path, eng)
        self.assertEqual(lib.r_cap(), 1536)
        eng.spawn = None
        self.assertEqual(ll.LoraLibrary(self.path, eng).r_cap(), ll.DEFAULT_R_CAP)


class Validation(Base):
    def val(self, **over):
        spec = {"name": "new-alias", "adapters": ["multi"], "display": "New", "purpose": "test", "about": "", "status": "live", "looped": False}
        spec.update(over)
        return self.lib.validate_alias(spec)

    def test_ok(self):
        v = self.val()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["errors"], [])
        self.assertEqual(v["packed_rank"], {"q_proj": 64, "o_proj": 64})
        self.assertEqual((v["status"], v["hidden"], v["looped"]), ("live", False, False))

    def test_name_rules(self):
        for bad in ("", "has space", "a/b", "colon:x", None, 3):
            with self.subTest(name=bad):
                self.assertFalse(self.val(name=bad)["ok"])
        for reserved in ("qwen4", "qwen4-35b-base", "qwen4-35b-uncen", "qwen4-ucen", "fam-base", "canary-tmp"):
            with self.subTest(name=reserved):
                r = self.val(name=reserved)
                self.assertFalse(r["ok"])
                self.assertTrue(any("reserved" in e or "already exists" in e for e in r["errors"]), r["errors"])
        self.assertFalse(self.val(name="fam-multi")["ok"])                    # unique

    def test_adapters_must_exist_and_be_served(self):
        for ads, why in ((["nope"], "does not exist"), (["plan"], "not served"), (["gone"], "not served"), (["multi", "multi"], "listed twice")):
            with self.subTest(ads=ads):
                r = self.val(adapters=ads)
                self.assertFalse(r["ok"])
                self.assertTrue(any(why in e for e in r["errors"]), r["errors"])
        self.assertFalse(self.val(adapters="multi")["ok"])

    def test_one_lm_head_and_one_routed_expert(self):
        r = self.val(adapters=["lm-a", "lm-b"])
        self.assertFalse(r["ok"])
        self.assertTrue(any("lm_head" in e for e in r["errors"]), r["errors"])
        self.assertTrue(self.val(adapters=["lm-a", "multi"])["ok"])
        r = self.val(adapters=["film-a", "film-b"])
        self.assertFalse(r["ok"])
        self.assertTrue(any("routed-expert" in e for e in r["errors"]), r["errors"])
        self.assertTrue(self.val(adapters=["film-a", "multi"])["ok"])

    def test_packed_rank_per_module(self):
        r = self.val(adapters=["heavy-a", "heavy-b"])                        # 800 + 900 on q_proj, cap 1536
        self.assertTrue(any("packed rank for q_proj is 1700" in e and "1536" in e for e in r["errors"]), r["errors"])
        r2 = self.val(adapters=["heavy-a"])                                  # 800 only, both modules? targets q_proj
        self.assertTrue(r2["ok"], r2)
        # adapters on different modules do not add up
        self.reg["adapters"]["only-o"] = dict(self.reg["adapters"]["multi"], targets="o_proj×10", rank=900)
        ll.save_registry(self.path, self.reg)
        self.assertTrue(self.val(adapters=["heavy-a", "only-o"])["ok"])

    def test_arena_fit_when_known_and_warning_when_not(self):
        self.engine.arena = [{"dev": 0, "total_mib": 1, "free_mib": 1}]
        r = self.val(adapters=["multi", "pi-agent"])                          # 1 MB + 1 MB = 2 MB over 1 MiB
        self.assertFalse(r["ok"])
        self.assertTrue(any("need" in e and "CUDA0" in e and "arena holds 1 MiB" in e for e in r["errors"]), r["errors"])
        self.engine.arena = [{"dev": 0, "total_mib": 10, "free_mib": 5}]
        self.assertTrue(self.val(adapters=["multi", "pi-agent"])["ok"])
        self.engine.arena = None
        r = self.val(adapters=["multi", "pi-agent"])                          # no arena reported: warning only
        self.assertTrue(r["ok"])
        self.assertTrue(any("no LoRA arena" in w for w in r["warnings"]), r["warnings"])

    def test_looped_opt_in(self):
        self.assertFalse(self.val(adapters=["multi"], looped=True, status="testing")["ok"])
        self.engine.info = {"loop": 1}
        self.assertFalse(self.val(adapters=["multi"], looped=True)["ok"])
        self.engine.info = {"loop": 3}
        self.assertTrue(self.val(adapters=["multi"], looped=True)["ok"])
        self.assertFalse(self.val(adapters=["multi"], looped="yes")["ok"])

    def test_looped_takes_passes_as_far_as_the_loop_file_has_them(self):
        for value in (True, False, 2, 3):
            v = self.val(adapters=["multi"], looped=value)
            self.assertEqual((v["ok"], v["looped"], type(v["looped"])), (True, value, type(value)), v)
        for bad in (0, 1, 4, 2.0, "2"):
            self.assertIn("looped: false, true or a number of passes from 2 to 3", self.val(adapters=["multi"], looped=bad)["errors"], bad)
        self.engine.loop_most = 2                                            # the loop file has no third pass
        self.assertTrue(self.val(adapters=["multi"], looped=2)["ok"])
        self.assertEqual(self.val(adapters=["multi"], looped=3)["errors"], ["looped: the loop file of this model has no 3 passes; 2 is the most"])

    def test_passes_the_running_engine_does_not_run_are_said(self):
        said = lambda value: [w for w in self.val(adapters=["multi"], looped=value)["warnings"] if w.startswith("looped: ")]
        self.engine.info = {"loop": 2, "loop_min": 2}
        self.assertEqual(said(3), ["looped: the engine runs 2 passes, so the replies of :looped run 2, not 3; 3 counts from the engine's next start"])
        self.assertEqual((said(2), said(True)), ([], []))
        self.engine.info = {"loop": 3}                                       # runs 3 only
        self.assertEqual(said(2), ["looped: the engine runs 3 passes, so the replies of :looped run 3, not 2"])
        self.engine.info = {"loop": 3, "loop_min": 2}
        self.assertEqual((said(2), said(3)), ([], []))
        self.engine.info, self.lib.loop_choices = {"loop": 2, "loop_min": 2}, lambda: {"default": 3}    # true, and the setting says 3
        self.assertEqual(said(True), ["looped: the engine runs 2 passes, so the replies of :looped run 2, not 3; 3 counts from the engine's next start"])

    def test_unknown_fields_and_status_values(self):
        self.assertFalse(self.val(evil=1)["ok"])
        self.assertFalse(self.val(status="planned")["ok"])
        self.assertFalse(self.val(status="removed")["ok"])
        self.assertFalse(self.val(display=3)["ok"])


class Changes(Base):
    def test_create_writes_registry_and_live_table(self):
        row = self.lib.create_alias({"name": "qwen4-35b-mymix", "adapters": ["ucen", "multi", "pi-agent"],
                                     "display": "My Mix", "purpose": "testing stack", "about": "my about", "status": "live", "looped": True})
        self.assertEqual(row["name"], "qwen4-35b-mymix")
        self.assertEqual(row["adapters"], ["ucen", "multi", "pi-agent"])
        self.assertFalse(row["hidden"])
        self.assertTrue(row["looped"])
        self.assertTrue(row["served"])
        reg = self.lib.registry()
        al = reg["aliases"]["qwen4-35b-mymix"]
        self.assertEqual((al["status"], al["hidden"], al["routing_mode"], al["auto_eligible"], al["prefill"], al["looped"]),
                         ("live", False, "explicit", "no", "ucen", True))
        self.assertEqual((al["display"], al["purpose"], al["about"]), ("My Mix", "testing stack", "my about"))
        self.assertEqual(self.holder.plan.aliases["qwen4-35b-mymix"].adapters, ("ucen", "multi", "pi-agent"))
        self.assertEqual(self.holder.plan.aliases["qwen4-35b-mymix"].looped, True)
        v = lora.variants(self.holder.plan, {"loop": 3, "lora": "multi:r,pi-agent:r", "ucen": 1}, self.holder.kv, True, 3)
        self.assertIn("qwen4-35b-mymix", v)
        self.assertIn("qwen4-35b-mymix:looped", v)
        self.assertEqual(v["qwen4-35b-mymix"].lora, (1 << 0) | (1 << 1))
        backups = sorted(self.tmp.glob("registry.json.2*"))
        self.assertEqual(len(backups), 1)
        self.assertNotIn("qwen4-35b-mymix", backups[0].read_text())             # the backup is the pre-change file
        self.lib.update_alias("qwen4-35b-mymix", {"display": "Renamed"})
        backups = sorted(self.tmp.glob("registry.json.2*"))
        self.assertTrue(len(backups) >= 2 and any("qwen4-35b-mymix" in b.read_text() for b in backups))

    def test_a_stored_true_stays_true_and_a_number_stays_a_number(self):
        self.engine.info = {"loop": 2, "loop_min": 2}
        stored = lambda: self.lib.registry()["aliases"]["fam-multi"]["looped"]
        self.lib.update_alias("fam-multi", {"looped": True})
        before = Path(self.path).read_bytes()
        self.lib.aliases()                                                   # reading writes nothing
        self.assertEqual(Path(self.path).read_bytes(), before)
        row = self.lib.update_alias("fam-multi", {"display": "Renamed"})    # a change without the field
        self.assertIs(stored(), True)
        self.assertIs(row["looped"], True)
        self.assertNotIn("loop_runs", row)
        row = self.lib.update_alias("fam-multi", {"looped": 3})             # saving works on an engine that runs 2
        self.assertEqual((row["looped"], row["loop_runs"], stored(), self.holder.plan.aliases["fam-multi"].looped), (3, 2, 3, 3))
        v = lora.variants(self.holder.plan, self.engine.info, {}, True, 2)
        self.assertEqual(v["fam-multi:looped"].loop, 2)
        self.assertEqual(self.lib.update_alias("fam-multi", {"display": "Again"})["looped"], 3)
        self.assertEqual({a["id"]: a["looped"] for a in self.lib.describe()["adapters"]}["multi"], ["fam-multi"])

    def test_the_list_carries_the_loop_choices_of_a_model_with_a_loop_file(self):
        self.assertNotIn("loop", self.lib.aliases())
        self.lib.loop_choices = lambda: {"min": 2, "most": 3, "runs": 2, "default": 2}
        self.assertEqual(self.lib.aliases()["loop"], {"min": 2, "most": 3, "runs": 2, "default": 2})

    def test_create_testing_is_hidden_and_editable(self):
        row = self.lib.create_alias({"name": "qwen4-35b-trial", "adapters": ["multi"], "status": "testing"})
        self.assertTrue(row["hidden"])
        self.assertEqual(row["status"], "testing")
        self.assertTrue(row["served"])
        self.assertIsNone(row["protected"])
        al = self.lib.registry()["aliases"]["qwen4-35b-trial"]
        self.assertTrue(al["hidden"])
        self.assertTrue(self.holder.plan.aliases["qwen4-35b-trial"].hidden)
        # editing the testing alias to live hides nothing and keeps it served
        row = self.lib.update_alias("qwen4-35b-trial", {"adapters": ["multi", "ucen"], "status": "live", "looped": True})
        self.assertFalse(row["hidden"])
        self.assertTrue(row["looped"])
        al = self.lib.registry()["aliases"]["qwen4-35b-trial"]
        self.assertEqual((al["status"], al["hidden"], al["prefill"], al["looped"]), ("live", False, "ucen", True))
        self.assertFalse(self.holder.plan.aliases["qwen4-35b-trial"].hidden)

    def test_update_preserves_unknown_metadata_and_rejects_protected(self):
        reg = self.lib.registry()
        reg["aliases"]["fam-multi"]["defaults"] = {"temperature": 0.2}
        reg["aliases"]["fam-multi"]["guard"] = "keep me"
        ll.save_registry(self.path, reg)
        row = self.lib.update_alias("fam-multi", {"adapters": ["pi-agent"], "display": "New D", "about": "New A"})
        self.assertEqual(row["adapters"], ["pi-agent"])
        al = self.lib.registry()["aliases"]["fam-multi"]
        self.assertEqual((al["routing_mode"], al["auto_eligible"], al["defaults"], al["guard"], al["display"], al["about"]),
                         ("specialist", "no", {"temperature": 0.2}, "keep me", "New D", "New A"))
        self.assertEqual(self.holder.plan.aliases["fam-multi"].adapters, ("pi-agent",))
        for name in ("fam-base", "fam-hidden", "fam-old"):
            with self.subTest(name=name), self.assertRaises(ll.Refused):
                self.lib.update_alias(name, {"adapters": ["multi"]})
            with self.subTest(name=name), self.assertRaises(ll.Refused):
                self.lib.delete_alias(name)
        self.assertEqual(self.lib.registry()["aliases"]["fam-hidden"]["adapters"], ["multi"])

    def test_update_validation_and_rename_refused(self):
        with self.assertRaises(ll.Refused):
            self.lib.update_alias("fam-multi", {"name": "fam-renamed", "adapters": ["multi"]})
        with self.assertRaises(ll.Refused):
            self.lib.update_alias("fam-multi", {"adapters": ["lm-a", "lm-b"]})
        self.assertNotIn("fam-renamed", self.lib.registry()["aliases"])
        self.assertEqual(self.lib.registry()["aliases"]["fam-multi"]["adapters"], ["multi"])
        with self.assertRaises(ll.Refused):
            self.lib.update_alias("no-such", {"adapters": ["multi"]})

    def test_delete_writes_registry_and_live_table(self):
        res = self.lib.delete_alias("fam-multi")
        self.assertEqual(res, {"name": "fam-multi", "deleted": True})
        self.assertNotIn("fam-multi", self.lib.registry()["aliases"])
        self.assertNotIn("fam-multi", self.holder.plan.aliases)
        self.assertEqual(self.lib.aliases()["base"], "fam-base")
        with self.assertRaises(ll.Refused):
            self.lib.delete_alias("fam-multi")

    def test_one_operation_at_a_time(self):
        gate = threading.Event()
        self.lib.start("update", "multi", lambda step: gate.wait(5))
        for fn in (lambda: self.lib.create_alias({"name": "qwen4-35b-x", "adapters": ["multi"]}),
                   lambda: self.lib.update_alias("fam-multi", {"adapters": ["multi"]}),
                   lambda: self.lib.delete_alias("fam-multi")):
            with self.assertRaises(ll.Busy):
                fn()
        gate.set()
        self.lib.wait()
        self.lib.create_alias({"name": "qwen4-35b-x", "adapters": ["multi"]})
        self.assertIn("qwen4-35b-x", self.lib.registry()["aliases"])

    def test_failed_live_install_rolls_registry_back(self):
        before = self.lib.registry()
        calls = []
        def boom(plan, kv):
            calls.append(sorted(plan.aliases))
            if len(calls) == 1:
                raise RuntimeError("replan failed")
        self.lib._replan = boom
        with self.assertRaisesRegex(RuntimeError, "replan failed"):
            self.lib.create_alias({"name": "qwen4-35b-bad", "adapters": ["multi"]})
        self.assertNotIn("qwen4-35b-bad", self.lib.registry()["aliases"])
        self.assertEqual(self.lib.registry(), before)
        self.assertEqual(len(calls), 2)                                        # rollback plan re-installed
        self.assertNotIn("qwen4-35b-bad", calls[1])


class AliasExtras(Base):
    def test_instructions_roundtrip_and_validation(self):
        row = self.lib.create_alias({"name": "qwen4-35b-terse", "adapters": ["multi"], "instructions": "  Be brief.  "})
        self.assertEqual(row["instructions"], "Be brief.")
        self.assertEqual(self.lib.registry()["aliases"]["qwen4-35b-terse"]["instructions"], "Be brief.")
        self.assertNotIn("instructions", self.lib.registry()["aliases"]["qwen4-35b-mymix"] if "qwen4-35b-mymix" in self.lib.registry()["aliases"] else {})
        v = self.lib.validate_alias({"name": "qwen4-35b-terse", "adapters": ["multi"], "instructions": "x" * 8001}, creating=False)
        self.assertFalse(v["ok"])
        self.assertTrue(any("over the 8000" in e for e in v["errors"]), v["errors"])
        self.assertFalse(self.lib.validate_alias({"name": "x2", "adapters": ["multi"], "instructions": 5})["ok"])
        row = self.lib.update_alias("qwen4-35b-terse", {"instructions": ""})
        self.assertEqual(row["instructions"], "")
        self.assertNotIn("instructions", self.lib.registry()["aliases"]["qwen4-35b-terse"])
        # no extras: the row still carries the empty defaults
        row = self.lib.aliases()["aliases"][0]
        self.assertEqual((row["instructions"], row["skills"]), ("", []))

    def test_an_avatar_is_kept_checked_and_listed(self):
        def stored():
            return self.lib.registry()["aliases"]["fam-multi"].get("avatar")
        self.assertEqual(self.lib.update_alias("fam-multi", {"avatar": "watering-can/teal"})["avatar"], "watering-can/teal")
        self.lib.update_alias("fam-multi", {"purpose": "a form that does not know it leaves it"})
        self.assertEqual((stored(), self.lib.avatars()), ("watering-can/teal", {"fam-multi": "watering-can/teal"}))
        for bad in ("mug", "mug/", "/teal", "Mug/teal", "mug/teal/x", "mug/teal\n", "<svg/onload>", "a" * 25 + "/teal", "mug/" + "a" * 25, 3, 0, False, None, [], {"shape": "mug"}):
            with self.subTest(bad=bad):
                self.assertIn("avatar: ", " ".join(self.lib.validate_alias({"name": "fam-multi", "avatar": bad}, creating=False)["errors"]))
                with self.assertRaises(ll.Refused):
                    self.lib.update_alias("fam-multi", {"avatar": bad})
        self.assertEqual(self.lib.create_alias({"name": "fam-new", "adapters": [], "avatar": "dragon/plaid"})["avatar"], "dragon/plaid")      # which ones there are the page knows
        self.assertEqual(self.lib.update_alias("fam-multi", {"avatar": ""})["avatar"], "")
        self.assertIsNone(stored())

    def test_the_model_list_has_the_avatar_that_was_picked(self):
        from serve.router import Router
        from serve.tests.test_thinking_modes import service
        svc, _ = service({}, **{"m-a": {}, "m-a:looped": {}, "m-b": {}})
        plain = Router([svc]).api_models()
        svc.lora_library = self.lib
        self.assertEqual(Router([svc]).api_models(), plain)
        with unittest.mock.patch.object(self.lib, "avatars", return_value={"m-a": "mug/teal"}):
            rows = Router([svc]).api_models()
        self.assertEqual({r["id"]: r.pop("avatar", None) for r in rows}, {svc.model: None, "m": None, "m-a": "mug/teal", "m-a:looped": "mug/teal", "m-b": None})
        self.assertEqual(rows, plain)

    def test_the_model_list_says_which_alias_edits_and_gives_files(self):
        from serve import workspace
        from serve.router import Router
        from serve.system_tools import Tools
        from serve.tests.test_thinking_modes import service
        svc, _ = service({}, **{"m-a": {}, "m-a:looped": {}, "m-b": {}})
        listed = lambda key="working_folder": {r["id"]: r[key] for r in Router([svc]).api_models()}
        self.assertEqual(set(listed().values()), {False})
        svc.system_tools, svc.lora_library, svc.mini_tools_helper = Tools(), self.lib, True
        svc.system_tools.why_no = lambda name, sandbox: None
        with unittest.mock.patch.object(self.lib, "alias_meta", side_effect=lambda name: {"tools": {workspace.SWITCH: True}} if name.startswith("m-a") else {}):
            self.assertEqual(listed(), {svc.model: False, "m": False, "m-a": True, "m-a:looped": True, "m-b": False})
            self.assertEqual(set(listed("working_folder_on_request").values()), {True})
            svc.mini_tools_helper = False
            self.assertEqual(set(listed().values()), {False})

    def test_skills_requires_known_ids(self):
        from serve import skills as skills_mod
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.lib.skills = skills_mod.SkillsLibrary(d)
            v = self.lib.validate_alias({"name": "x-sk", "adapters": ["multi"], "skills": ["missing"]})
            self.assertFalse(v["ok"])
            self.assertTrue(any("not in the skills library" in e for e in v["errors"]), v["errors"])
            self.assertFalse(self.lib.validate_alias({"name": "x-sk", "adapters": ["multi"], "skills": "x"})["ok"])


class Prompts(Base):
    def test_prompts_ask_base_with_adapter_and_alias_text(self):
        self.reg["adapters"]["multi"]["about"] = "multilingual fix about"
        self.reg["aliases"]["fam-multi"]["about"] = "writer alias about"
        self.reg["aliases"]["fam-multi"]["trigger"] = "prose tests"
        ll.save_registry(self.path, self.reg)
        r = self.lib.test_prompts({"name": "fam-multi"}, 2)
        self.assertEqual(r["base"], "fam-base")
        self.assertEqual(r["prompts"], ["Prompt one?", "Prompt two?"])
        model, prompt, max_tokens = self.asked[0]
        self.assertEqual(model, "fam-base")
        self.assertIn("fam-multi", prompt)
        self.assertIn("writer alias about", prompt)
        self.assertIn("prose tests", prompt)
        self.assertIn("multilingual fix about", prompt)
        self.assertGreaterEqual(max_tokens, 256)

    def test_prompts_by_the_alias_chosen_for_them(self):
        said, helper = [], Helper()
        self.lib._ask = lambda model, prompt, max_tokens, own: said.append((model, own(model, {"temperature": 0, "max_tokens": max_tokens, "effort": "none"}))) or '["One?", "Two?"]'
        self.lib.tests_by = helper.job("lora-tests", lambda: "fam-base")
        for who, model, says in ((None, "fam-base", {"temperature": 0, "max_tokens": 256, "effort": "none"}), ("fam-multi", "fam-multi", dict.fromkeys(("temperature", "max_tokens", "effort")))):
            helper.saved = {"jobs": {"lora-tests": who}}
            helper.services = [SimpleNamespace(variants=lambda: {"fam-multi": SimpleNamespace(refused=None)}, decision_aliases=dict)]
            self.assertEqual(self.lib.test_prompts({"name": "fam-multi"}, 2)["prompts"], ["One?", "Two?"])
            self.assertEqual(said[-1], (model, says))                       # all of the chosen alias holds

    def test_prompts_draft_adapters_and_line_fallback(self):
        self.answer = "```\n1. First prompt?\n2. Second prompt?\n- Third prompt?\n```"
        r = self.lib.test_prompts({"name": "draft", "adapters": ["multi", "ucen"], "about": "draft about"}, 3)
        self.assertEqual(r["prompts"], ["First prompt?", "Second prompt?", "Third prompt?"])
        self.assertIn("draft about", self.asked[0][1])

    def test_prompts_validation(self):
        for bad in ({"name": "nope"}, {"name": "x", "adapters": ["plan"]}, {"name": "x", "adapters": "multi"}):
            with self.subTest(bad=bad), self.assertRaises(ll.Refused):
                self.lib.test_prompts(bad, 5)
        for n in (0, 21, True, "5"):
            with self.subTest(n=n), self.assertRaises(ll.Refused):
                self.lib.test_prompts({"name": "fam-multi"}, n)
        self.answer = "[]"
        with self.assertRaisesRegex(RuntimeError, "no test prompts"):
            self.lib.test_prompts({"name": "fam-multi"}, 5)


class Api(Base):
    def test_routes(self):
        svc = type("S", (), {"lora_library": self.lib})()
        code, body = lora_api.get(svc, "/v1/lora/aliases", {})
        self.assertEqual(code, 200)
        self.assertEqual(body["base"], "fam-base")
        self.assertEqual(lora_api.get(svc, "/v1/lora/aliases/x", {})[0], 404)
        self.assertEqual(lora_api.get(type("S", (), {})(), "/v1/lora/aliases", {})[0], 404)
        code, body = lora_api.post(svc, "/v1/lora/aliases", {"name": "qwen4-35b-api", "adapters": ["multi"], "status": "testing"})
        self.assertEqual(code, 200)
        self.assertIn("qwen4-35b-api", self.lib.registry()["aliases"])
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/validate", {"name": "qwen4-35b-api", "adapters": ["multi"], "creating": True})[1]["ok"], False)
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/validate", {"name": "qwen4-35b-new", "adapters": ["lm-a", "lm-b"], "creating": True})[1]["ok"], False)
        code, body = lora_api.post(svc, "/v1/lora/aliases/qwen4-35b-api", {"adapters": ["multi", "pi-agent"], "status": "live"})
        self.assertEqual(code, 200)
        self.assertEqual(body["alias"]["adapters"], ["multi", "pi-agent"])
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/nope", {"adapters": ["multi"]})[0], 404)
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/fam-base/delete", {})[0], 400)
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/qwen4-35b-api/delete", {})[0], 200)
        self.assertNotIn("qwen4-35b-api", self.lib.registry()["aliases"])
        code, body = lora_api.post(svc, "/v1/lora/aliases/test-prompts", {"name": "fam-multi", "n": 3})
        self.assertEqual((code, body["prompts"]), (200, ["Prompt one?", "Prompt two?", "Prompt three?"]))
        self.assertEqual(lora_api.post(svc, "/v1/lora/aliases/test-prompts", {"name": "fam-multi", "n": 0})[0], 400)

    def test_busy_is_409(self):
        svc = type("S", (), {"lora_library": self.lib})()
        gate = threading.Event()
        self.lib.start("update", "multi", lambda step: gate.wait(5))
        code, body = lora_api.post(svc, "/v1/lora/aliases", {"name": "qwen4-35b-busy", "adapters": ["multi"]})
        self.assertEqual(code, 409)
        self.assertIn("another operation", body["error"]["message"])
        gate.set()
        self.lib.wait()

    def test_owns_aliases(self):
        self.assertTrue(lora_api.owns("/v1/lora/aliases") and lora_api.owns("/v1/lora/aliases/x/delete") and lora_api.owns("/v1/lora/aliases/test-prompts"))


class PoolParsing(unittest.TestCase):
    def test_parse_pool_arena(self):
        line = json.dumps({"lazy": True, "adapters": [], "arena": [
            {"dev": 0, "total_mib": 320, "free_mib": 100.5, "owners": []},
            {"dev": 1, "total_mib": 160, "free_mib": 50},
            {"dev": "x", "total_mib": 5}, {"dev": 0, "total_mib": True}]})
        st, arena = ll.parse_pool([line])
        self.assertEqual(st, {})
        self.assertEqual(arena, [{"dev": 0, "total_mib": 320, "free_mib": 100.5}, {"dev": 1, "total_mib": 160, "free_mib": 50}])
        self.assertEqual(ll.parse_status([line]), {})
        self.assertEqual(ll.device_bytes("0:0/18874368,1:0/12582912"), {0: 18874368, 1: 12582912})

class Weights(Base):
    def val(self, **over):
        spec = {"name": "weighted-draft", "adapters": ["multi", "pi-agent"], "status": "live", "weights": {"multi": 1.5, "pi-agent": 0.5}}
        spec.update(over)
        return self.lib.validate_alias(spec)

    def test_validate_weights_round_trip_and_ranges(self):
        v = self.val()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["weights"], {"multi": 1.5, "pi-agent": 0.5})
        self.assertFalse(any("degrade" in w for w in v["warnings"]))
        v = self.val(weights={"multi": 1.75})
        self.assertTrue(v["ok"], v)
        self.assertTrue(any("may degrade output" in w and "multi" in w for w in v["warnings"]), v["warnings"])
        v = self.val(weights={"multi": 0})
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["weights"], {"multi": 0.0})
        self.assertTrue(any("weight 0" in w and "off" in w for w in v["warnings"]), v["warnings"])
        self.assertTrue(self.val(weights={"multi": 4})["ok"])
        self.assertTrue(self.val(weights={"multi": 1.0})["ok"])
        self.assertEqual(self.val(weights={"multi": 1.0})["weights"], {})

    def test_settings_that_an_alias_cannot_follow_are_said(self):
        from serve.engine.lora_library import _left_out
        fast = {"adaptive_k": "faster", "expert_prior": "light", "quality_mode": "performance", "missed_q2": "all", "prompt_mode": "performance"}
        self.assertEqual(_left_out(fast, False, []), [])                        # an adapter that leaves the experts alone runs with all of it
        self.assertEqual(_left_out({"missed_q2": "off", "quality_mode": "quality", "adaptive_k": 0}, True, ["x"]), [])
        self.assertEqual(_left_out({"adaptive_k": 16, "quality_mode": "performance"}, False, []), [])
        looped, routed = _left_out(fast, True, ["x"])
        self.assertTrue(looped.startswith("looped: ") and "experts for each word" in looped and "on a card" in looped and "2-bit" in looped)
        self.assertTrue(routed.startswith("adapter 'x'") and "short prompts" in routed)

    def test_the_loop_guard_of_an_alias_is_checked_kept_and_shown_beside_the_engines(self):
        self.assertNotIn("loop_guard", self.lib.aliases())                      # nobody said what the engine's is
        self.lib.loop_guard = lambda: "observe"
        self.assertEqual(self.lib.aliases()["loop_guard"], "observe")
        row = self.lib.create_alias({"name": "qwen4-35b-calm", "adapters": ["multi"], "defaults": {"loop_guard": "off", "temperature": 0.5}})
        self.assertEqual(row["defaults"], {"loop_guard": "off", "temperature": 0.5})
        self.assertEqual(dict(self.holder.plan.aliases["qwen4-35b-calm"].defaults)["loop_guard"], "off")
        v = self.val(defaults={"loop_guard": "full"})
        self.assertEqual((v["ok"], v["errors"]), (False, ["defaults.loop_guard: observe or off; left out it is as the engine"]))

    def test_a_context_size_the_engine_cannot_follow_is_refused_and_said(self):
        self.assertEqual(self.lib.aliases()["context_choices"], {"max": 0, "rope": [0], "infinity": False})       # nothing known: nothing refused
        far = {"size": 1048576, "rope": 4}
        self.engine.max_context, self.engine.info = 1048576, {"rope_context_profiles": 2, "rope_ctx": "1048576,524288,1048576"}
        self.assertEqual(self.lib.aliases()["context_choices"], {"max": 1048576, "rope": [0, 2, 4], "infinity": False})      # this server folds nothing
        self.lib.folds = True
        self.assertEqual(self.lib.aliases()["context_choices"], {"max": 1048576, "rope": [0, 2, 4], "infinity": True})
        row = self.lib.create_alias({"name": "qwen4-35b-far", "adapters": ["multi"], "defaults": {"context": far, "temperature": 0.5}})
        self.assertEqual((row["defaults"]["context"], row["served"], "refused" in row), (far, True, False))
        self.assertEqual(dict(self.holder.plan.aliases["qwen4-35b-far"].defaults)["context"], far)
        v = self.val(defaults={"context": {"size": 65536, "rope": 2}})
        self.assertEqual((v["ok"], v["errors"]), (False, ["defaults.context.rope: only 0 with 65536 tokens"]))
        self.engine.max_context, self.engine.info = 524288, {"engine": "1"}         # started again without the profiles
        listed = {r["name"]: r for r in self.lib.aliases()["aliases"]}
        self.assertFalse(listed["qwen4-35b-far"]["served"])
        self.assertIn("defaults.context.rope: the engine runs without the stretched RoPE x4", listed["qwen4-35b-far"]["refused"])
        self.assertNotIn("refused", listed["fam-base"])
        with self.assertRaisesRegex(ValueError, "do not fit the engine's context of 524288"):
            self.lib.create_alias({"name": "qwen4-35b-wide", "adapters": [], "defaults": {"context": {"size": 1048576}}})
        self.assertEqual(self.lib.create_alias({"name": "qwen4-35b-near", "adapters": [], "defaults": {"context": {"size": 65536}}})["defaults"], {"context": {"size": 65536}})

    def test_validate_weights_refusals(self):
        for bad in ("x", [], None, 3):
            with self.subTest(weights=bad):
                v = self.val(weights=bad)
                self.assertFalse(v["ok"])
                self.assertTrue(any("weights: an object" in e for e in v["errors"]), v["errors"])
        v = self.val(weights={"nope": 1.2})
        self.assertFalse(v["ok"])
        self.assertTrue(any("not one of the alias's adapters" in e and "nope" in e for e in v["errors"]), v["errors"])
        v = self.val(adapters=["ucen", "multi"], weights={"ucen": 1.2, "multi": 1.5})
        self.assertFalse(v["ok"])
        self.assertTrue(any("weights.ucen" in e and "ucen adapter has no weight" in e for e in v["errors"]), v["errors"])
        for bad in (True, False, "1.2", None, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                v = self.val(weights={"multi": bad})
                self.assertFalse(v["ok"])
                self.assertTrue(any("weights.multi" in e for e in v["errors"]), v["errors"])
        for bad in (-0.01, 4.01, -1, 5):
            with self.subTest(value=bad):
                v = self.val(weights={"multi": bad})
                self.assertFalse(v["ok"])
                self.assertTrue(any("weights.multi" in e and "[0, 4]" in e for e in v["errors"]), v["errors"])

    def test_create_update_round_trip_registry_plan_and_list(self):
        row = self.lib.create_alias({"name": "qwen4-35b-weighted", "adapters": ["multi", "pi-agent"],
                                     "weights": {"multi": 1.5, "pi-agent": 0.5}})
        self.assertEqual(row["weights"], {"multi": 1.5, "pi-agent": 0.5})
        al = self.lib.registry()["aliases"]["qwen4-35b-weighted"]
        self.assertEqual(al["weights"], {"multi": 1.5, "pi-agent": 0.5})
        listed = {r["name"]: r for r in self.lib.aliases()["aliases"]}
        self.assertEqual(listed["qwen4-35b-weighted"]["weights"], {"multi": 1.5, "pi-agent": 0.5})
        self.assertEqual(listed["fam-base"]["weights"], {})
        plan_alias = self.holder.plan.aliases["qwen4-35b-weighted"]
        self.assertEqual(plan_alias.weights, (("multi", 1.5), ("pi-agent", 0.5)))
        v = lora.variants(self.holder.plan, {"lora": "multi:r,pi-agent:r"}, {}, False, 0)
        self.assertEqual(v["qwen4-35b-weighted"].lweights, ((0, 1.5), (1, 0.5)))
        # an update without weights keeps them; changing adapters drops removed ids
        row = self.lib.update_alias("qwen4-35b-weighted", {"display": "Kept"})
        self.assertEqual(row["weights"], {"multi": 1.5, "pi-agent": 0.5})
        row = self.lib.update_alias("qwen4-35b-weighted", {"adapters": ["pi-agent"]})
        self.assertEqual(row["weights"], {"pi-agent": 0.5})
        self.assertEqual(self.lib.registry()["aliases"]["qwen4-35b-weighted"]["weights"], {"pi-agent": 0.5})
        # explicit all-1.0 clears the key from the registry
        row = self.lib.update_alias("qwen4-35b-weighted", {"weights": {"pi-agent": 1.0}})
        self.assertEqual(row["weights"], {})
        self.assertNotIn("weights", self.lib.registry()["aliases"]["qwen4-35b-weighted"])
        self.assertEqual(self.holder.plan.aliases["qwen4-35b-weighted"].weights, ())
        # explicit {} clears too
        self.lib.update_alias("qwen4-35b-weighted", {"weights": {"pi-agent": 2.0}})
        self.assertEqual(self.lib.registry()["aliases"]["qwen4-35b-weighted"]["weights"], {"pi-agent": 2.0})
        row = self.lib.update_alias("qwen4-35b-weighted", {"weights": {}})
        self.assertEqual(row["weights"], {})
        self.assertNotIn("weights", self.lib.registry()["aliases"]["qwen4-35b-weighted"])

    def test_all_ones_omitted_and_expanded_with_engine_names(self):
        row = self.lib.create_alias({"name": "qwen4-35b-plain", "adapters": ["multi"], "weights": {"multi": 1.0}})
        self.assertEqual(row["weights"], {})
        self.assertNotIn("weights", self.lib.registry()["aliases"]["qwen4-35b-plain"])
        adapters, aliases = ll.expand_registry(self.lib.registry())
        self.assertNotIn("weights", aliases["qwen4-35b-plain"])
        self.assertEqual(lora.parse_plan(adapters, aliases).aliases["qwen4-35b-plain"].weights, ())
        self.reg["adapters"]["multi"]["engine_name"] = "multi.bbbbbbbb"
        self.reg["aliases"]["fam-multi"]["weights"] = {"multi": 1.25}
        ll.save_registry(self.path, self.reg)
        adapters, aliases = ll.expand_registry(self.reg)
        self.assertEqual(aliases["fam-multi"]["weights"], {"multi.bbbbbbbb": 1.25})
        self.assertEqual(lora.parse_plan(adapters, aliases).aliases["fam-multi"].weights, (("multi.bbbbbbbb", 1.25),))

    def test_api_accepts_weights_and_refuses_ucen(self):
        svc = type("S", (), {"lora_library": self.lib})()
        code, body = lora_api.post(svc, "/v1/lora/aliases/validate", {"name": "api-weighted", "adapters": ["multi"], "weights": {"multi": 1.75}})
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"], body)
        self.assertEqual(body["weights"], {"multi": 1.75})
        self.assertTrue(any("may degrade output" in w for w in body["warnings"]))
        code, body = lora_api.post(svc, "/v1/lora/aliases", {"name": "api-weighted", "adapters": ["multi", "pi-agent"], "weights": {"multi": 1.5},
                                                            "status": "testing"})
        self.assertEqual(code, 200)
        self.assertEqual(body["alias"]["weights"], {"multi": 1.5})
        code, body = lora_api.post(svc, "/v1/lora/aliases/api-weighted", {"weights": {"pi-agent": 0.25}})
        self.assertEqual(code, 200)
        self.assertEqual(body["alias"]["weights"], {"pi-agent": 0.25})
        code, body = lora_api.post(svc, "/v1/lora/aliases", {"name": "api-ucen", "adapters": ["ucen"], "weights": {"ucen": 1.2}})
        self.assertEqual(code, 400)
        self.assertIn("ucen", body["error"]["message"])
        self.assertNotIn("api-ucen", self.lib.registry()["aliases"])


if __name__ == "__main__":
    unittest.main()
