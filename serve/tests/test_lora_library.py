"""The LoRA library (serve/engine/lora_library.py): registry expansion, the engine's bits and status, the registry file, the
update / add flows and their failure paths on a mock engine, the canary judge, and the HTTP API's routes."""
import json
import tempfile
import hashlib
import threading
import time
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from serve.api import lora as lora_api
from serve.engine import lora, lora_library as ll


def registry() -> dict:
    ad = lambda status, **kw: {"status": status, "kind": "lora", "load": "lazy", "path": "/m/x", "strength": 1.0,
                               "source": {"type": "hf", "repo": "o/r", "revision": "a" * 8, "subfolder": "", "format": "peft"},
                               "update": {"latest": None, "available": False}, **kw}
    al = lambda status, ads, **kw: {"status": status, "adapters": ads, "hidden": False, "about": "about " + status,
                                    "auto_eligible": "no", "routing_mode": "explicit", **kw}
    return {"version": 1, "base": {"repo": "b/b"}, "idle_s": 300, "adapters": {
        "ucen": {"status": "live", "kind": "ucen", "load": "pinned", "source": {"type": "local"}},
        "multi": ad("live", path="/m/multi"), "pi-agent": ad("live", path="/m/pi", load="pinned"),
        "plan": ad("planned", path="/m/plan"), "gone": ad("removed", path="/m/gone"), "test": ad("testing", path="/m/test")},
        "aliases": {
            "fam-base": al("live", [], auto_eligible="yes", routing_mode="fallback"),
            "fam-multi": al("live", ["multi"], auto_eligible="yes", routing_mode="specialist"),
            "fam-pi": al("live", ["pi-agent"], auto_eligible="candidate"),
            "fam-uncen": al("live", ["ucen"]),
            "fam-auto": al("live", [], auto_eligible="yes", routing_mode="auto"),
            "fam-dec": al("live", ["multi"], hidden=True, auto_eligible="yes", routing_mode="internal"),
            "fam-test": al("testing", ["test"]), "fam-plan": al("planned", ["plan"]), "fam-old": al("removed", ["gone"])}}


class Expansion(unittest.TestCase):
    def test_served_set(self):
        adapters, aliases = ll.expand_registry(registry())
        self.assertEqual(list(adapters), ["ucen", "multi", "pi-agent", "test"])           # live and testing, registry order
        self.assertEqual(adapters["multi"], {"kind": "lora", "path": "/m/multi", "strength": 1.0})
        self.assertEqual(adapters["ucen"], {"kind": "ucen"})
        self.assertEqual(aliases["fam-multi"], {"adapters": ["multi"], "looped": False})   # a listed alias says `looped` outright
        self.assertEqual(aliases["fam-test"], {"adapters": ["test"], "hidden": True})      # testing: hidden
        self.assertEqual(aliases["fam-dec"], {"adapters": ["multi"], "hidden": True})
        for name in ("fam-plan", "fam-old"):
            self.assertNotIn(name, aliases)
        plan = lora.parse_plan(adapters, aliases)                                         # what parse_plan takes
        self.assertEqual([a.name for a in plan.loras], ["multi", "pi-agent", "test"])

    def test_engine_name_after_update(self):
        reg = registry()
        reg["adapters"]["multi"]["engine_name"] = "multi.bbbbbbbb"
        adapters, aliases = ll.expand_registry(reg)
        self.assertIn("multi.bbbbbbbb", adapters)
        self.assertEqual(aliases["fam-multi"]["adapters"], ["multi.bbbbbbbb"])

    def test_alias_weights_pass_through_expand_registry(self):
        reg = registry()
        reg["aliases"]["fam-multi"]["weights"] = {"multi": 1.5}
        adapters, aliases = ll.expand_registry(reg)
        self.assertEqual(aliases["fam-multi"]["weights"], {"multi": 1.5})
        self.assertNotIn("weights", aliases["fam-base"])
        reg["adapters"]["multi"]["engine_name"] = "multi.bbbbbbbb"
        adapters, aliases = ll.expand_registry(reg)
        self.assertEqual(aliases["fam-multi"]["weights"], {"multi.bbbbbbbb": 1.5})
        plan = lora.parse_plan(adapters, aliases)
        self.assertEqual(plan.aliases["fam-multi"].weights, (("multi.bbbbbbbb", 1.5),))

    def test_ucen_artifact_path_reaches_the_plan(self):
        reg = registry()                                    # Qwen4's direction is in the pack: no path
        self.assertEqual(ll.expand_registry(reg)[0]["ucen"], {"kind": "ucen"})
        reg["adapters"]["ucen"]["path"] = "/m/ucen.f32le"   # Flash-Next's is a separate file
        self.assertEqual(lora.parse_plan(*ll.expand_registry(reg)).ucen.path, "/m/ucen.f32le")

    def test_uncen_alias_of_the_base_is_protected(self):
        reg = registry()                                    # base fam-base: fam-uncen is reserved
        self.assertEqual(ll.alias_protection(reg, "fam-uncen"), "a protected base alias")
        self.assertIsNone(ll.alias_protection(reg, "fam-multi"))
        fn = {"aliases": {"qwen3.8-flash-next": {"status": "live", "adapters": []},
                          "qwen3.8-flash-next-uncen": {"status": "live", "adapters": ["ucen"]}}}
        self.assertEqual(ll.alias_protection(fn, "qwen3.8-flash-next"), "the model's base alias")
        self.assertEqual(ll.alias_protection(fn, "qwen3.8-flash-next-uncen"), "a protected base alias")
        fn["aliases"]["plain"] = {"status": "live", "adapters": [], "instructions": "Be brief."}
        self.assertIsNone(ll.alias_protection(fn, "plain"))         # the page can make one without adapters: it stays the owner's

    def test_live_alias_of_unserved_adapter_refused(self):
        reg = registry()
        reg["aliases"]["fam-multi"]["adapters"] = ["plan"]
        with self.assertRaisesRegex(lora.AdapterError, "fam-multi.*plan"):
            ll.expand_registry(reg)

    def test_more_adapters_than_bits(self):
        reg = registry()
        for i in range(40):
            reg["adapters"][f"x{i}"] = {**reg["adapters"]["multi"]}
        plan = lora.parse_plan(*ll.expand_registry(reg))       # the engine seats them on demand (lora_seats)
        self.assertEqual(len(plan.loras), 43)

    def test_launch_words(self):
        self.assertEqual(ll.launch_words(registry()), ["--lora-lazy", "--lora-pin", "pi-agent", "--lora-idle-s", "300"])
        reg = registry()
        del reg["idle_s"]
        reg["adapters"]["pi-agent"]["load"] = "lazy"
        self.assertEqual(ll.launch_words(reg), ["--lora-lazy"])

    def test_auto_choices(self):
        # live + auto_eligible yes; no auto or internal alias, no hidden one, no candidate
        self.assertEqual(ll.registry_auto_choices(registry()), [("fam-base", "about live"), ("fam-multi", "about live")])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "r.json")
            p.write_text(json.dumps(registry()))
            self.assertEqual(len(ll.registry_auto_choices(str(p))), 2)

    def test_config_entry(self):
        from serve.config import build_parser, load_config_file
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "r.json").write_text(json.dumps(registry()))
            cfg = Path(tmp, "serve.json")
            cfg.write_text(json.dumps({"version": 2, "models": [{
                "model": "m.basalt", "alias": "fam-base", "lora_registry": "r.json",
                "aliases": {"fam-extra": ["multi"]}}]}))
            entry = load_config_file(str(cfg), build_parser()).models[0]
            self.assertEqual(entry.lora_registry, str(Path(tmp).resolve() / "r.json"))
            self.assertEqual([a.name for a in entry.lora.loras], ["multi", "pi-agent", "test"])
            self.assertIn("fam-extra", entry.lora.aliases)                                # inline aliases still add
            self.assertTrue(entry.lora.aliases["fam-test"].hidden)
            self.assertNotIn("--lora-registry", entry.own_words + entry.shared_words)
            cfg.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", "lora_registry": "missing.json"}]}))
            with self.assertRaisesRegex(ValueError, "lora_registry"):
                load_config_file(str(cfg), build_parser())

    def test_pi_rename(self):
        """The draft registry the tools make: the renamed aliases exist, the old names do not, hidden aliases stay."""
        path = Path("/root/Strata/q4n/lora/registry.draft.json")
        if not path.exists():
            self.skipTest("no draft registry on this machine")
        reg = json.loads(path.read_text())
        for new in ("qwen4-35b-pi", "qwen4-35b-pi-uncen"):
            self.assertEqual(reg["aliases"][new]["status"], "live")
        for old in ("qwen4-35b-agent", "qwen4-35b-agent-uncen"):
            self.assertNotIn(old, reg["aliases"])
        for hidden in ("qwen4", "qwen4-ucen", "qwen4-decision-system1", "qwen4-decision-system15"):
            self.assertTrue(reg["aliases"][hidden]["hidden"])
        adapters, aliases = ll.expand_registry(reg)
        self.assertIn("qwen4-35b-pi", aliases)
        for name in ("qwen4-35b-opencode", "qwen4-35b-auto"):                              # planned: not served
            self.assertNotIn(name, aliases)
        lora.parse_plan(adapters, aliases)


def load_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("lora_registry_tool", Path(__file__).resolve().parents[2] / "tools" / "lora_registry.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


class Tool(unittest.TestCase):
    def test_merge_audit(self):
        tool = load_tool()
        reg = registry()
        merged = tool.merge_audit(reg, {"plan": {"status": "testing", "source": {"revision": "c" * 40, "files": {"a": {"sha256": "1", "size": 2}}},
                                                  "license": "mit"}, "newone": {"status": "rejected", "reason": "merged model"}})
        self.assertEqual(merged["adapters"]["plan"]["status"], "testing")
        self.assertEqual(merged["adapters"]["plan"]["source"]["repo"], "o/r")               # one level deep: the repo stays
        self.assertEqual(merged["adapters"]["plan"]["source"]["revision"], "c" * 40)
        self.assertEqual(merged["adapters"]["newone"]["status"], "rejected")
        self.assertEqual(merged["aliases"]["fam-multi"], reg["aliases"]["fam-multi"])       # the aliases of unchanged adapters stay
        self.assertEqual(merged["aliases"]["fam-plan"]["status"], "testing")                # its adapter passed the audit
        self.assertEqual(reg["adapters"]["plan"]["status"], "planned")                      # the input is not changed
        self.assertEqual(tool.words("a " * 30).count("a"), 25)


    def test_aliases_follow_their_adapters(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("lora_registry_tool", Path(__file__).resolve().parents[2] / "tools" / "lora_registry.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        reg = registry()
        reg["adapters"]["rej"] = {"status": "rejected", "kind": "lora", "reason": "rank 512 is above the engine cap"}
        reg["aliases"]["fam-plan"].update(status="planned", about="one two " * 20)
        reg["aliases"]["fam-rej"] = {"status": "planned", "adapters": ["rej"], "hidden": False, "about": "x"}
        merged = tool.merge_audit(reg, {"plan": {"status": "testing", "about": "English about"}})
        al = merged["aliases"]
        self.assertEqual((al["fam-plan"]["status"], al["fam-plan"]["hidden"], al["fam-plan"]["about"]), ("testing", True, "English about"))
        self.assertEqual((al["fam-rej"]["status"], "rank 512" in al["fam-rej"]["reason"]), ("blocked", True))
        self.assertEqual(al["fam-multi"]["status"], "live")
        self.assertTrue(all(len(a["about"].split()) <= 25 for a in al.values()))
        # owner decisions survive a merge: a removed adapter removes its aliases, allow_same stays on multilingual
        reg2 = registry()
        reg2["adapters"]["alembic"] = {"status": "planned", "kind": "lora"}
        reg2["adapters"]["multilingual"] = {"status": "live", "kind": "lora", "path": "/x"}
        reg2["aliases"]["fam-gone"] = {"status": "planned", "adapters": ["alembic"], "hidden": False, "about": "x"}
        m2 = tool.merge_audit(reg2, {"alembic": {"status": "rejected", "reason": "hyper"}})
        self.assertEqual((m2["adapters"]["alembic"]["status"], m2["aliases"]["fam-gone"]["status"]), ("removed", "removed"))
        self.assertIn("hyper-connection", m2["aliases"]["fam-gone"]["reason"])
        self.assertTrue(m2["adapters"]["multilingual"]["canary"]["allow_same"])
        self.assertNotIn("fam-gone", ll.expand_registry(m2)[1])
        ads, aliases = ll.expand_registry(merged)                                            # blocked is never served
        self.assertNotIn("fam-rej", aliases)
        self.assertIn("fam-plan", aliases)

    def test_promote_by_canary(self):
        tool = load_tool()
        reg = {"adapters": {"a": {"status": "testing", "kind": "lora"}, "b": {"status": "testing", "kind": "lora"},
                            "c": {"status": "testing", "kind": "lora"}, "r": {"status": "rejected", "kind": "lora"}},
               "aliases": {"qwen4-35b-a": {"status": "testing", "hidden": True, "adapters": ["a"], "auto_eligible": "candidate"},
                           "qwen4-35b-uncen-a": {"status": "testing", "hidden": True, "adapters": ["a"], "auto_eligible": "manual"},
                           "qwen4-35b-b": {"status": "testing", "hidden": True, "adapters": ["b"]},
                           "qwen4-35b-c": {"status": "testing", "hidden": True, "adapters": ["c"]},
                           "qwen4-35b-r": {"status": "blocked", "adapters": ["r"]}}}
        canary = ("ROW\tcanary_a\tPASS\tok\nROW\tcanary_uncen-a\tPASS\tok\nROW\tcanary_b\tFAIL\tsame text\n"
                  "ROW\tcanary_r\tPASS\tx\nROW\tcanary_total\tINFO\t3 PASS, 1 FAIL\n")
        won = tool.promote(reg, canary, "res/x/canary.out")
        self.assertEqual(sorted(won), ["qwen4-35b-a", "qwen4-35b-uncen-a"])
        al, ad = reg["aliases"], reg["adapters"]
        self.assertEqual((al["qwen4-35b-a"]["status"], al["qwen4-35b-a"]["hidden"], al["qwen4-35b-a"]["auto_eligible"]), ("live", False, "candidate"))
        self.assertEqual(al["qwen4-35b-uncen-a"]["auto_eligible"], "manual")
        self.assertEqual((ad["a"]["status"], ad["b"]["status"], ad["c"]["status"], ad["r"]["status"]), ("live", "testing", "testing", "rejected"))
        self.assertEqual((al["qwen4-35b-b"]["status"], al["qwen4-35b-c"]["status"], al["qwen4-35b-r"]["status"]), ("testing", "testing", "blocked"))
        self.assertIn("res/x/canary.out", ad["a"]["reason"])
        # an adapter shared with a failing alias stays testing; merge_audit(canary=) promotes after the owner decisions
        reg["adapters"]["d"] = {"status": "testing", "kind": "lora"}
        reg["aliases"]["qwen4-35b-d1"] = {"status": "testing", "hidden": True, "adapters": ["d"]}
        reg["aliases"]["qwen4-35b-d2"] = {"status": "testing", "hidden": True, "adapters": ["d"]}
        tool.promote(reg, "ROW\tcanary_d1\tPASS\t\nROW\tcanary_d2\tFAIL\t\n")
        self.assertEqual((reg["adapters"]["d"]["status"], reg["aliases"]["qwen4-35b-d1"]["status"]), ("testing", "live"))


class LoopedOptIn(unittest.TestCase):
    """The registry's alias field `looped` (default false): only an opted-in listed alias has a `NAME:looped` variant."""
    def opted(self, **by_alias):
        reg = registry()
        for name, value in by_alias.items():
            reg["aliases"][name.replace("_", "-")]["looped"] = value
        return reg

    def test_expansion_says_looped_for_every_listed_alias(self):
        _, aliases = ll.expand_registry(self.opted(fam_base=True, fam_uncen=True, fam_pi=False))
        self.assertEqual({n: a["looped"] for n, a in aliases.items() if "looped" in a},
                         {"fam-base": True, "fam-multi": False, "fam-pi": False, "fam-uncen": True, "fam-auto": False})
        self.assertNotIn("looped", aliases["fam-dec"])                  # hidden: no looped variant either way
        self.assertNotIn("looped", aliases["fam-test"])
        _, aliases = ll.expand_registry(self.opted(fam_dec=True))
        self.assertNotIn("looped", aliases["fam-dec"])

    def test_only_the_opted_in_aliases_have_a_looped_variant(self):
        adapters, aliases = ll.expand_registry(self.opted(fam_base=True, fam_uncen=True))
        plan = lora.parse_plan(adapters, aliases)
        v = lora.variants(plan, {}, {"multi": False, "pi-agent": False, "test": False}, True, 3)
        self.assertEqual({n for n in v if n.endswith(":looped")}, {"fam-base:looped", "fam-uncen:looped"})
        self.assertEqual(v["fam-uncen:looped"].loop, 3)
        self.assertEqual(v["fam-uncen:looped"].adapters, v["fam-uncen"].adapters)

    def test_default_is_no_looped_variant_and_512k_twins_follow_the_opt_in(self):
        adapters, aliases = ll.expand_registry(registry())
        kv = {"multi": False, "pi-agent": False, "test": False}
        v = lora.variants(lora.parse_plan(adapters, aliases), {}, kv, True, 3)
        self.assertEqual({n for n in v if "looped" in n}, set())
        adapters, aliases = ll.expand_registry(self.opted(fam_base=True, fam_uncen=True))
        v = lora.variants(lora.parse_plan(adapters, aliases), {}, kv, True, 3, rope_given=True)
        self.assertEqual({n for n in v if "looped" in n}, {"fam-base:looped", "fam-uncen:looped"})   # never a -512k:looped
        self.assertIn("fam-base-512k", v)
        self.assertIn("fam-multi-512k", v)

    def test_aliases_without_the_field_keep_the_every_listed_rule(self):
        plan = lora.parse_plan({"m": {"kind": "lora", "path": "m"}}, {"a": [], "b": ["m"], "c": {"adapters": ["m"], "looped": True},
                                                                    "d": {"adapters": [], "looped": False}})
        self.assertEqual([plan.aliases[n].looped for n in "abcd"], [None, None, True, False])
        v = lora.variants(plan, {}, {"m": False}, True, 3, rope_given=True)
        self.assertEqual({n for n in v if "looped" in n}, {"a:looped", "b:looped", "c:looped", "a-512k:looped", "b-512k:looped"})

    def test_looped_must_be_a_boolean(self):
        for bad in ("yes", 1, None):
            with self.assertRaises(ll.AdapterError):
                lora.parse_plan({}, {"a": {"adapters": [], "looped": bad}})

    def test_registry_tool_keeps_the_field(self):
        tool = load_tool()
        reg = self.opted(fam_base=True)
        merged = tool.merge_audit(reg, {"multi": {"status": "live", "reason": "audit"}})
        self.assertEqual([merged["aliases"][n].get("looped") for n in ("fam-base", "fam-multi")], [True, None])   # (no field stays no field; expand_registry reads it as false)
        self.assertEqual(ll.expand_registry(merged)[1]["fam-base"]["looped"], True)

    def test_import_xlsx_keeps_the_opt_ins_of_the_file_it_replaces(self):
        tool = load_tool()
        lora_head = ["ID adapter", "Nguồn (HF repo hoặc local)", "Revision / commit", "Đường dẫn trên server", "Tốn VRAM khi nạp (MiB)",
                     "Trạng thái", "Loại", "Nạp", "Strength", "Base model train", "Module đích", "Rank r", "Alpha", "Mục đích / mô tả",
                     "Ghi chú", "File / định dạng upstream", "Ưu tiên / tương thích", "Ngày kiểm tra repo"]
        alias_head = ["Alias (model id)", "Adapters (theo thứ tự, cách nhau dấu phẩy)", "Ẩn", "Mô tả hiển thị", "Mục đích", "Trạng thái",
                      "Kiểm tra adapter", "Routing mode", "Auto eligibility", "Routing trigger (intent / client)", "Routing guard (điều kiện)"]
        sheets = {"LoRA": [lora_head, ["multi", "o/r", "", "/m/multi", None, "live", "lora", "lazy", 1, "", "", 8, 16, "x", "", "", "", ""],
                           ["ucen", "", "", "", None, "live", "ucen", "lazy", 1, "", "", None, None, "", "", "", "", ""]],
                  "Alias": [alias_head, ["qwen4-35b-base", "", "no", "", "", "live", "", "", "no", "", ""],
                            ["qwen4-35b-multi", "multi", "no", "", "", "live", "", "", "no", "", ""],
                            ["qwen4-35b-new", "", "no", "", "", "live", "", "", "no", "", ""]]}

        class Sheet:
            def __init__(self, rows): self.rows = rows
            def iter_rows(self, values_only=True): return iter(self.rows)

        class Book:
            def __getitem__(self, name): return Sheet(sheets[name])
        fake = ModuleType("openpyxl")
        fake.load_workbook = lambda path, data_only=True: Book()
        old = {"aliases": {"qwen4-35b-base": {"looped": True}, "qwen4-35b-multi": {"looped": False}, "gone": {"looped": True}}}
        with patch.dict(sys.modules, {"openpyxl": fake}):
            fresh = tool.import_xlsx("x.xlsx")
            kept = tool.import_xlsx("x.xlsx", old)
        self.assertEqual({n: a["looped"] for n, a in fresh["aliases"].items() if n.startswith("qwen4-35b-")},
                         {"qwen4-35b-base": False, "qwen4-35b-multi": False, "qwen4-35b-new": False})
        self.assertEqual({n: a["looped"] for n, a in kept["aliases"].items() if n.startswith("qwen4-35b-")},
                         {"qwen4-35b-base": True, "qwen4-35b-multi": False, "qwen4-35b-new": False})
        self.assertNotIn("gone", kept["aliases"])


class Bits(unittest.TestCase):
    def test_info_order_is_the_bit(self):
        info = {"lora": "loop-pass1:r,multi:r,old:x,pi:r"}
        self.assertEqual(lora.lora_bits(info), {"loop-pass1": 0, "multi": 1, "old": 2, "pi": 3})
        self.assertEqual(lora.lora_info(info), {"loop-pass1": True, "multi": True, "old": False, "pi": True})

    def test_variants_use_the_engine_bits(self):
        plan = lora.parse_plan({"a": {"kind": "lora", "path": "/a"}, "b": {"kind": "lora", "path": "/b"}},
                               {"base": [], "ab": ["a", "b"], "b-only": ["b"], "gone": ["a"]})
        v = lora.variants(plan, {"lora": "x:r,b:r,a:r"}, {}, False)                      # the engine lists b first (after x)
        self.assertEqual(v["b-only"].lora, 1 << 1)
        self.assertEqual(v["ab"].lora, (1 << 1) | (1 << 2))
        v = lora.variants(plan, {"lora": "b:r,a:x"}, {}, False)                           # a retired
        self.assertIn("not run", v["gone"].refused)
        v = lora.variants(plan, {}, {}, False)                                            # before INFO: the plan's order
        self.assertEqual(v["ab"].lora, 3)

    def test_status_parsing(self):
        # the engine's reply as src/models/qwen4exp/serve/README.md ("The LoRA adapter pool") words it: one JSON line
        line = ('{"lazy":true,"idle_s":600,"graph_drops":2,"adapters":[{"name":"multi","bit":1,"state":"loaded","pinned":false,"hidden":false,'
                '"runnable":true,"bytes":1048576,"idle_s":12.0,"loads":2,"last_load_ms":40.5,"wait_ms":3.0,"modules":40,"devices":"0:1048576/1048576",'
                '"kinds":"qkvo"},{"name":"pi","bit":3,"state":"unloaded","pinned":true,"hidden":false,"runnable":true,"bytes":0,"idle_s":1.0,'
                '"loads":0,"last_load_ms":0.0,"wait_ms":0.0,"modules":40,"devices":"","kinds":"qkvo"},{"name":"old","bit":4,"state":"retiring",'
                '"pinned":false,"hidden":false,"runnable":false,"bytes":5,"idle_s":9.0,"loads":1,"last_load_ms":1.0,"wait_ms":0.0,"modules":1,'
                '"devices":"","kinds":"h"}]}')
        st = ll.parse_status([line])
        self.assertEqual(st["multi"], {"bit": 1, "state": "loaded", "pinned": False, "hidden": False, "runnable": True, "bytes": 1048576,
                                       "devices": "0:1048576/1048576", "mapped": 1048576, "idle_s": 12.0, "loads": 2, "load_ms": 40.5, "wait_ms": 3.0})
        self.assertIsNone(st["pi"]["mapped"])                                              # no devices reported
        self.assertEqual(ll.mapped_bytes("0:0/23068672,1:100/200"), 100)                  # an unloaded adapter: tables sized, nothing mapped
        self.assertTrue(st["pi"]["pinned"])
        self.assertEqual(ll.info_lora(st), "_:x,multi:r,_:x,pi:r,old:x")                  # free bits keep their place
        for bad in ([], ["END"], ["name=a bit=0 state=loaded"], ['{"adapters":[{"name":"a"}]}'], ["[]"]):
            with self.assertRaises(ValueError):
                ll.parse_status(bad)


class RegistryFile(unittest.TestCase):
    def test_atomic_with_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp, "registry.json"))
            self.assertIsNone(ll.save_registry(p, registry()))
            b = ll.save_registry(p, {**registry(), "idle_s": 1})
            self.assertTrue(Path(b).exists() and Path(b).name.startswith("registry.json.2"))
            self.assertEqual(json.loads(Path(b).read_text())["idle_s"], 300)               # the backup is the old file
            self.assertEqual(ll.load_registry(p)["idle_s"], 1)
            self.assertEqual([x.name for x in Path(tmp).glob("*.tmp")], [])
            b2 = ll.save_registry(p, registry())                                           # a second write in the same second
            self.assertNotEqual(b, b2)

    def test_failed_write_keeps_the_old_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp, "registry.json"))
            ll.save_registry(p, registry())
            with self.assertRaises(TypeError):
                ll.save_registry(p, {"version": 1, "adapters": {}, "aliases": {}, "x": object()})
            self.assertEqual(ll.load_registry(p)["idle_s"], 300)

    def test_bad_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "r.json")
            p.write_text('{"version": 2}')
            with self.assertRaises(lora.AdapterError):
                ll.load_registry(str(p))


class Canary(unittest.TestCase):
    def test_judge(self):
        ok = "The sea is wide and blue. Waves roll in slowly. One two three four five."
        self.assertIsNone(ll.judge_canary("base text", ok))
        self.assertIn("empty", ll.judge_canary("x", "  "))
        self.assertIn("garbage", ll.judge_canary("x", "ab\ufffd\ufffd cd"))
        self.assertIn("garbage", ll.judge_canary("x", "a\x00\x01\x02\x03\x04 b"))
        self.assertIn("repetition", ll.judge_canary("x", "the sea " * 30))
        self.assertIn("repetition", ll.judge_canary("x", "海" * 200))
        self.assertIn("equals the base", ll.judge_canary(ok, ok + "\n"))
        self.assertIsNone(ll.judge_canary(ok, ok, allow_same=True))

    def test_canary_asks_more_while_the_answer_is_the_base_one(self):
        def run(answers):               # (alias's answer, base's answer) per prompt
            asked = []
            def ask(alias, prompt):
                asked.append((alias, prompt))
                return answers[len({p for _, p in asked}) - 1][alias == "base"]
            lib = ll.LoraLibrary.__new__(ll.LoraLibrary)
            lib._ask = ask
            lib._canary("a", "base", False, lambda text: None)
            return len({p for _, p in asked})
        same = ("The sea is calm.", "The sea is calm.")
        self.assertEqual(run([("The sea is wide.", "The sea is calm.")]), 1)
        self.assertEqual(run([same, ("Trời se lạnh.", "Trời trong xanh.")]), 2)
        with self.assertRaisesRegex(RuntimeError, "equals the base"):
            run([same] * 3)
        with self.assertRaisesRegex(RuntimeError, "empty"):
            run([("", "The sea is calm."), ("x", "y")])


class MockEngine:
    """Speaks the LORA commands: bits in ADD order, INFO lora= kept as the real engine prints it."""
    def __init__(self, names):
        self.items, self.calls, self.fail_add = [[n, "loaded"] for n in names], [], False
        self.info = {}
        self.sync()

    def sync(self):
        self.info["lora"] = ",".join("_:x" if s == "retired" else f"{n}:r" for n, s in self.items)      # a retired adapter's bit is free

    def lora_command(self, text, timeout=0):
        self.calls.append(text)
        w = text.split()
        if text == "LORA":
            return [json.dumps({"lazy": True, "idle_s": 600, "graph_drops": 0, "adapters": [
                {"name": n, "bit": i, "state": s, "pinned": False, "hidden": False, "runnable": True, "bytes": 1048576, "idle_s": 5.0, "loads": 1,
                 "last_load_ms": 10.0, "wait_ms": 0.0, "modules": 40, "devices": "0:%d/1048576" % (1048576 if s == "loaded" else 0), "kinds": "qkvo"}
                for i, (n, s) in enumerate(self.items) if s != "retired"]})]
        if w[1] == "ADD":
            if self.fail_add:
                raise ValueError("no free bit")
            self.items.append([w[2], "loaded"])
            self.sync()
            return [f"OK added {w[2]} bit {len(self.items) - 1} bytes 1048576"]
        for item in self.items:
            if item[0] == w[2]:
                item[1] = {"RETIRE": "retired", "LOAD": "loaded", "UNLOAD": "unloaded"}[w[1]]
        self.sync()
        return ["OK"]


class Holder:
    """The service's alias table, as replan_lora sets it."""
    def __init__(self, reg):
        a, al = ll.expand_registry(reg)
        self.plan, self.kv, self.history = lora.parse_plan(a, al), {}, []

    def replan(self, plan, kv):
        self.plan, self.kv = plan, kv
        self.history.append(sorted(plan.aliases))


class Flows(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reg = registry()
        reg["adapters"]["multi"]["path"] = str(self.tmp / "multi-aaaaaaaa")
        (self.tmp / "multi-aaaaaaaa").mkdir()
        self.path = str(self.tmp / "registry.json")
        ll.save_registry(self.path, reg)
        self.engine = MockEngine(["multi", "pi-agent", "test"])
        self.holder = Holder(reg)
        self.texts = {}             # alias -> canary text
        self.verdict, self.fetched, self.audited, self.steps = True, [], [], []
        self.lib = self.library()

    def library(self, http=None):
        def fetch(repo, sha, files, dest):
            self.fetched.append((repo, sha, files))
            Path(dest).mkdir()
            out = {}
            for f in files:
                body = b"data " + f.encode()
                (Path(dest) / Path(f).name).write_bytes(body)
                out[f] = {"file": Path(f).name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest(), "verified": "lfs-sha256"}
            return out

        def audit(d, **kw):
            self.audited.append(d)
            return self.verdict

        def ask(model, prompt):
            return self.texts.get(model, "The sea is wide and blue. Waves roll in slowly. One two three four five." if model == "fam-base"
                                  else "A wide blue sea. The waves are slow. One, two, three, four, five.")
        return ll.LoraLibrary(
            self.path, self.engine, replan=self.holder.replan, plan=lambda: self.holder.plan, kv=lambda: self.holder.kv, ask=ask,
            geometry=lambda: None, cache=self.tmp / "cache", fetch=fetch, audit=audit, gguf=None,
            http=http or (lambda url: {"sha": "b" * 40}),
            convert=self.convert)

    def convert(self, ad, geometry, cache):
        out = self.tmp / f"{ad.name}.bsltlora"
        out.write_bytes(b"BSLTLORA")
        return out, True

    def run_op(self, op):
        self.lib.wait()
        self.assertIsNotNone(op)
        return self.lib.operation

    def test_check_marks_updates(self):
        errs = self.lib.check()
        self.assertEqual(errs, {})
        reg = self.lib.registry()
        self.assertTrue(reg["adapters"]["multi"]["update"]["available"])
        self.assertEqual(reg["adapters"]["multi"]["update"]["latest"], "b" * 40)
        self.assertIsNotNone(self.lib.checked_at)
        # the pinned revision is the head: nothing to update
        self.lib._http = lambda url: {"sha": "a" * 8 + "c" * 32}
        self.lib.check()
        self.assertFalse(self.lib.registry()["adapters"]["multi"]["update"]["available"])

    def test_check_records_failures(self):
        def boom(url):
            raise OSError("offline")
        self.lib._http = boom
        self.assertIn("multi", self.lib.check())
        self.assertIn("check failed", self.lib.registry()["adapters"]["multi"]["update"]["error"])

    def test_update_success(self):
        self.lib.check()
        self.lib.update("multi")
        op = self.run_op(True)
        self.assertEqual((op["state"], op["error"]), ("done", None), op)
        self.assertEqual(self.fetched[0][2], ["adapter_config.json", "adapter_model.safetensors"])
        e = self.lib.registry()["adapters"]["multi"]
        new = "multi." + "b" * 8
        self.assertEqual((e["engine_name"], e["source"]["revision"], e["update"]["available"]), (new, "b" * 40, False))
        self.assertTrue(e["path"].endswith("multi-bbbbbbbb"))
        self.assertEqual(e["previous"]["engine_name"], "multi")
        self.assertIn("adapter_config.json", e["source"]["files"])
        # the alias table points at the new engine name; the canary alias is gone; the old one is retired
        self.assertEqual(self.holder.plan.aliases["fam-multi"].adapters, (new,))
        self.assertNotIn("canary-multi-bbbbbbbb", self.holder.plan.aliases)
        self.assertEqual(self.engine.items[0], ["multi", "retired"])
        self.assertTrue(self.holder.kv[new])
        self.assertTrue(any(c.startswith(f"LORA ADD {new} ") for c in self.engine.calls))
        # the mask of the alias is the new bit (INFO order)
        v = lora.variants(self.holder.plan, self.engine.info, self.holder.kv, False)
        self.assertEqual(v["fam-multi"].lora, 1 << 3)
        self.assertEqual(len(list(self.tmp.glob("registry.json.2*"))) >= 2, True)           # a backup per write

    def test_update_canary_failure_keeps_old(self):
        self.lib.check()
        before = self.lib.registry()
        self.texts["canary-multi-bbbbbbbb"] = "the sea " * 40
        self.lib.update("multi")
        op = self.run_op(True)
        self.assertEqual(op["state"], "failed")
        self.assertIn("canary failed", op["error"])
        reg = self.lib.registry()
        e = reg["adapters"]["multi"]
        self.assertEqual((e["engine_name"] if "engine_name" in e else None, e["source"]["revision"], e["path"]),
                         (None, "a" * 8, before["adapters"]["multi"]["path"]))
        self.assertIn("update failed", e["update"]["error"])
        self.assertEqual(self.holder.plan.aliases["fam-multi"].adapters, ("multi",))        # the old bit again
        self.assertEqual(self.engine.items[-1], ["multi." + "b" * 8, "retired"])             # the new one retired
        self.assertEqual(self.engine.items[0], ["multi", "loaded"])
        self.assertFalse((self.tmp / ("multi-" + "b" * 8)).exists())                         # the fetched dir is removed

    def test_update_audit_failure_and_add_failure(self):
        self.lib.check()
        self.verdict = {"ok": False, "reason": "norm ratio 9x"}
        self.lib.update("multi")
        op = self.run_op(True)
        self.assertEqual(op["state"], "failed")
        self.assertIn("norm ratio", op["error"])
        self.assertFalse(any("ADD" in c for c in self.engine.calls))                        # nothing reached the engine
        self.assertEqual(self.holder.plan.aliases["fam-multi"].adapters, ("multi",))
        self.verdict = True
        self.engine.fail_add = True
        self.lib.update("multi")
        op = self.run_op(True)
        self.assertEqual(op["state"], "failed")
        self.assertIn("no free bit", op["error"])
        self.assertEqual(self.holder.plan.aliases["fam-multi"].adapters, ("multi",))
        self.assertEqual(self.lib.registry()["adapters"]["multi"]["source"]["revision"], "a" * 8)

    def test_update_refused_without_available(self):
        with self.assertRaises(ll.Refused):
            self.lib.update("multi")
        with self.assertRaises(ll.Refused):
            self.lib.update("ucen")

    def test_one_operation_at_a_time(self):
        gate = threading.Event()
        self.lib.start("update", "multi", lambda step: gate.wait(5))
        for kind in ("check", "update", "add"):
            with self.assertRaises(ll.Busy):
                self.lib.start(kind, "x", lambda step: None)
        gate.set()
        self.lib.wait()
        self.lib.start("check", "*", lambda step: None)
        self.lib.wait()

    def staged(self, ident="multi", sha="b" * 40, file="", sub="", lib=None):
        return (lib or self.lib)._stage(ident, "o/r", sha, sub, file, lambda text: self.steps.append(text))

    def test_stage_fresh_then_clean(self):
        self.steps = []
        peft, files = self.staged()
        self.assertEqual(peft, self.tmp / "multi-bbbbbbbb")
        self.assertEqual(sorted(p.name for p in peft.iterdir()), ["adapter_config.json", "adapter_model.safetensors"])
        self.assertIn("/.staging/multi-bbbbbbbb-", self.audited[-1])                      # audited where it was staged, before the move
        self.assertFalse((self.tmp / ".staging").exists())                                # nothing left behind
        self.assertEqual(sorted(files), ["adapter_config.json", "adapter_model.safetensors"])

    def test_stage_reuses_an_existing_dir_whose_files_match(self):
        self.staged()
        final = self.tmp / "multi-bbbbbbbb"
        marker = final / "marker.txt"
        marker.write_text("the dir that was already there")                               # an extra file does not matter, the expected ones do
        self.steps = []
        peft, _ = self.staged()
        self.assertEqual(peft, final)
        self.assertTrue(marker.exists())
        self.assertTrue(any("reusing multi-bbbbbbbb" in t for t in self.steps), self.steps)
        self.assertFalse((self.tmp / ".stale").exists() or (self.tmp / ".staging").exists())

    def test_stage_moves_a_bad_leftover_aside(self):
        final = self.tmp / "multi-bbbbbbbb"
        final.mkdir()
        (final / "adapter_config.json").write_text("half of an earlier download")
        self.steps = []
        peft, _ = self.staged()
        self.assertEqual((final / "adapter_config.json").read_bytes(), b"data adapter_config.json")      # the fetched one
        stale = list((self.tmp / ".stale").iterdir())
        self.assertEqual(len(stale), 1)
        self.assertTrue(stale[0].name.startswith("multi-bbbbbbbb-"))
        self.assertEqual((stale[0] / "adapter_config.json").read_text(), "half of an earlier download")  # moved, not deleted
        self.assertFalse((self.tmp / ".staging").exists())

    def test_stage_failure_cleans_up_and_touches_nothing(self):
        final = self.tmp / "multi-bbbbbbbb"
        final.mkdir()
        (final / "x").write_text("leftover")
        self.verdict = {"ok": False, "errors": ["norm ratio 9x"]}
        with self.assertRaisesRegex(RuntimeError, "audit refused"):
            self.staged()
        self.assertEqual((final / "x").read_text(), "leftover")                          # the leftover is as it was
        self.assertFalse((self.tmp / ".staging").exists() or (self.tmp / ".stale").exists())
        self.verdict = True

        def boom(repo, sha, files, dest):
            Path(dest).mkdir()
            raise OSError("network down")
        self.lib._fetch = boom
        with self.assertRaisesRegex(OSError, "network down"):
            self.staged(sha="c" * 40)
        self.assertFalse((self.tmp / ".staging").exists())
        self.assertFalse((self.tmp / "multi-cccccccc").exists())

    def test_stage_never_moves_what_the_registry_references(self):
        final = self.tmp / "multi-bbbbbbbb"
        final.mkdir()
        (final / "adapter_config.json").write_text("junk")
        reg = self.lib.registry()
        reg["adapters"]["multi"]["path"] = str(final)
        ll.save_registry(self.path, reg)
        with self.assertRaisesRegex(RuntimeError, "referenced by the registry"):
            self.staged()
        self.assertEqual((final / "adapter_config.json").read_text(), "junk")
        self.assertFalse((self.tmp / ".staging").exists())

    def test_stage_gguf_converts_in_staging_and_replaces_an_old_peft(self):
        def gguf(file, dest, geometry, rslora):
            Path(dest).mkdir()
            (Path(dest) / "adapter_model.safetensors").write_text("converted from " + Path(file).name)
        self.lib._gguf = gguf
        old = self.tmp / "g-cccccccc-peft"
        old.mkdir()
        (old / "adapter_model.safetensors").write_text("an earlier conversion")
        peft, files = self.staged("g", "c" * 40, file="x.gguf")
        self.assertEqual(peft, old)
        self.assertEqual((peft / "adapter_model.safetensors").read_text(), "converted from x.gguf")
        self.assertEqual(sorted(files), ["x.gguf"])
        self.assertTrue((self.tmp / "g-cccccccc" / "x.gguf").exists())
        self.assertEqual(len(list((self.tmp / ".stale").iterdir())), 1)
        self.assertFalse((self.tmp / ".staging").exists())

    def test_update_is_not_blocked_by_a_leftover_dir(self):
        """window 3: an earlier update's dir (multi-bbbbbbbb, still on disk) made the next update fail at its start."""
        (self.tmp / "multi-bbbbbbbb").mkdir()
        (self.tmp / "multi-bbbbbbbb" / "adapter_config.json").write_text("left by an earlier run")
        self.lib.check()
        self.lib.update("multi")
        op = self.run_op(True)
        self.assertEqual((op["state"], op["error"]), ("done", None), op)
        self.assertEqual(self.lib.registry()["adapters"]["multi"]["engine_name"], "multi.bbbbbbbb")
        self.assertEqual(len(list((self.tmp / ".stale").iterdir())), 1)

    def test_update_and_add_wait_for_a_running_check(self):
        gate, started = threading.Event(), threading.Event()
        self.lib.start("check", "*", lambda step: (started.set(), gate.wait(10)))
        started.wait(5)
        again = self.lib.start("check", "*", lambda step: None)                           # a check during a check is that check
        self.assertEqual((again["kind"], again["state"]), ("check", "running"))
        got = {}

        def update():
            try:
                got["op"] = self.lib.start("update", "multi", lambda step: step("ran"))
            except ll.Busy as e:
                got["busy"] = str(e)
        t = threading.Thread(target=update)
        t.start()
        time.sleep(0.3)
        self.assertTrue(t.is_alive())                                                      # waiting, not a 409
        gate.set()
        t.join(10)
        self.lib.wait()
        self.assertEqual((got.get("busy"), got["op"]["kind"], got["op"]["state"]), (None, "update", "done"))
        # a check that does not end in time: Busy, naming it
        self.lib.check_wait_s = 0.2
        self.lib.start("check", "*", lambda step: (started.clear(), started.set(), time.sleep(1.5)))
        started.wait(5)
        with self.assertRaisesRegex(ll.Busy, "check .*still running after 0.2 s"):
            self.lib.start("add", "x", lambda step: None)
        self.lib.wait(5)
        # an update during an update is still a 409
        gate.clear()
        self.lib.start("update", "multi", lambda step: gate.wait(5))
        with self.assertRaisesRegex(ll.Busy, "update multi"):
            self.lib.start("add", "x", lambda step: None)
        gate.set()
        self.lib.wait()

    def test_add_success_and_failure(self):
        spec = {"repo": "o/newone", "id": "newone", "subfolder": "run4"}
        self.lib.add(spec)
        op = self.run_op(True)
        self.assertEqual(op["state"], "done", op)
        self.assertEqual(self.fetched[0][2], ["run4/adapter_config.json", "run4/adapter_model.safetensors"])
        reg = self.lib.registry()
        self.assertEqual(reg["adapters"]["newone"]["status"], "testing")
        self.assertEqual(reg["adapters"]["newone"]["source"]["revision"], "b" * 40)
        al = reg["aliases"]["fam-newone"]                                                   # the model's base alias minus -base
        self.assertEqual((al["status"], al["hidden"], al["adapters"]), ("testing", True, ["newone"]))
        self.assertTrue(self.holder.plan.aliases["fam-newone"].hidden)
        with self.assertRaises(ll.Refused):
            self.lib.add(spec)                                                              # already there
        # a failing canary adds nothing
        self.texts["fam-bad"] = ""
        self.lib.add({"repo": "o/bad", "id": "bad", "revision": "c" * 40})
        op = self.run_op(True)
        self.assertEqual(op["state"], "failed")
        reg = self.lib.registry()
        self.assertNotIn("bad", reg["adapters"])
        self.assertNotIn("fam-bad", self.holder.plan.aliases)
        self.assertEqual(self.engine.items[-1], ["bad", "retired"])

    def test_add_validation(self):
        for spec in ({"id": "x", "repo": "nope"}, {"id": "a b", "repo": "o/r"}, {"id": "x", "repo": "o/r", "revision": "abc"},
                     {"id": "x", "repo": "o/r", "subfolder": "../x"}, {"id": "x", "repo": "o/r", "file": "w.bin"},
                     {"id": "multi", "repo": "o/r"}, {"id": "x", "repo": "o/r", "alias": "fam-multi"}):
            with self.subTest(spec=spec), self.assertRaises(ll.Refused):
                self.lib.add(spec)

    def test_describe_and_load(self):
        d = self.lib.describe()
        rows = {r["id"]: r for r in d["adapters"]}
        self.assertEqual(d["base_repo"], "b/b")                  # what the console searches adapters of
        self.assertTrue(d["engine_up"])
        self.assertEqual(rows["multi"]["engine"]["state"], "loaded")
        self.assertEqual(rows["multi"]["engine"]["vram_bytes"], 1048576)
        self.assertEqual(rows["multi"]["aliases"], ["fam-multi", "fam-dec"])
        self.assertEqual(rows["multi"]["looped"], [])
        self.assertEqual(rows["plan"]["engine"]["state"], "not served")
        self.assertEqual(rows["pi-agent"]["engine"]["state"], "loaded")
        self.assertEqual(self.lib.unload("multi"), ["OK"])
        self.assertEqual(self.engine.calls[-1], "LORA UNLOAD multi")
        self.assertEqual(self.lib.describe()["adapters"][1]["engine"]["state"], "unloaded")
        self.lib.load("multi")
        self.assertEqual(self.engine.calls[-1], "LORA LOAD multi")
        with self.assertRaises(ll.Refused):
            self.lib.load("plan")

    def test_describe_looped(self):                                                         # the LoRA page's looped chip
        reg = ll.load_registry(self.path)
        reg["aliases"]["fam-multi"]["looped"] = True
        ll.save_registry(self.path, reg)
        rows = {r["id"]: r for r in self.lib.describe()["adapters"]}
        self.assertEqual(rows["multi"]["looped"], ["fam-multi"])

    def test_the_replies_that_repeated_themselves(self):
        for name, looped in (("fam-multi", False), ("fam-multi:looped", True), ("fam-base", True), ("gone", True)):
            self.lib.replied(name, looped)
        loops = lambda: {r["id"]: r["loops"] for r in self.lib.describe()["adapters"] if r["loops"]}
        self.assertEqual(loops()["multi"], [{"alias": "fam-multi", "replies": 2, "loops": 1}])
        reg = ll.load_registry(self.path)
        reg["adapters"]["multi"]["strength"] = 0.5                                          # weaker now: what it did before says nothing
        ll.save_registry(self.path, reg)
        self.assertNotIn("multi", loops())
        self.lib.replied("fam-multi", False)
        self.assertNotIn("multi", loops())

    def test_engine_down(self):
        self.lib.engine = object()                                                          # no lora_command
        d = self.lib.describe()
        self.assertFalse(d["engine_up"])
        self.assertEqual(d["adapters"][1]["engine"]["state"], "absent")


class Api(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reg = registry()
        self.path = str(self.tmp / "registry.json")
        ll.save_registry(self.path, reg)
        self.engine = MockEngine(["multi", "pi-agent", "test"])
        self.lib = ll.LoraLibrary(self.path, self.engine)
        self.svc = type("S", (), {"lora_library": self.lib})()

    def test_routes(self):
        self.assertTrue(lora_api.owns("/v1/lora") and lora_api.owns("/v1/lora/multi/update") and not lora_api.owns("/v1/models"))
        code, body = lora_api.get(self.svc, "/v1/lora", {})
        self.assertEqual(code, 200)
        self.assertEqual({r["id"] for r in body["adapters"]}, set(registry()["adapters"]))
        self.assertEqual(lora_api.get(type("S", (), {})(), "/v1/lora", {})[0], 404)
        self.assertEqual(lora_api.get(self.svc, "/v1/lora/x", {})[0], 404)
        self.assertEqual(lora_api.post(self.svc, "/v1/lora/multi/update", {})[0], 400)    # nothing to update
        self.assertEqual(lora_api.post(self.svc, "/v1/lora/nope/load", {})[0], 404)
        code, body = lora_api.post(self.svc, "/v1/lora/multi/unload", {})
        self.assertEqual((code, body["reply"]), (200, ["OK"]))
        self.assertEqual(lora_api.post(self.svc, "/v1/lora/add", {"id": "x"})[0], 400)
        self.assertEqual(lora_api.post(self.svc, "/v1/lora/add", {"id": "x", "repo": "o/r", "evil": 1})[0], 400)

    def test_busy_is_409(self):
        gate = threading.Event()
        self.lib.start("update", "multi", lambda step: gate.wait(5))
        code, body = lora_api.post(self.svc, "/v1/lora/check", {})
        self.assertEqual(code, 409)
        self.assertIn("another operation", body["error"]["message"])
        self.assertEqual(lora_api.get(self.svc, "/v1/lora", {})[1]["operation"]["state"], "running")
        gate.set()
        self.lib.wait()

    def test_engine_refusal_is_409(self):
        def refuse(text, timeout=0):
            raise ValueError("pinned adapters stay loaded")
        self.engine.lora_command = refuse
        code, body = lora_api.post(self.svc, "/v1/lora/pi-agent/unload", {})
        self.assertEqual((code, body["error"]["message"]), (409, "pinned adapters stay loaded"))


class Wire(unittest.TestCase):
    """The real handler: /v1/lora needs the API key, is the console's (own page, JSON), and reaches the library."""

    def test_http(self):
        import urllib.error
        import urllib.request
        from unittest.mock import patch
        from serve.engine.mock import MockEngine as Fake
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ll.save_registry(str(tmp / "registry.json"), registry())
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        tok = ByteTokenizer()
        svc = Service(Fake(tok, ["hi"]), tok, template, model_name="fam-base")
        svc.lora_library = ll.LoraLibrary(str(tmp / "registry.json"), MockEngine(["multi"]))
        svc.api_key = "k"
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/lora"

        def call(path="", body=None, key="k", headers=None):
            req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {}),
                                                  **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.load(e)
        self.assertEqual(call(key=None)[0], 401)
        code, body = call()
        self.assertEqual(code, 200)
        self.assertEqual(body["adapters"][1]["id"], "multi")
        self.assertEqual(call("/multi/unload", {}, key=None)[0], 401)
        self.assertEqual(call("/multi/unload", {}, headers={"Origin": "http://evil.example"})[0], 403)   # a foreign page
        self.assertEqual(call("/multi/unload", {})[0], 200)
        self.assertEqual(call("/nope/load", {})[0], 404)


if __name__ == "__main__":
    unittest.main()
