"""The alias registry of a model that takes no LoRA adapters: aliases only, and no LoRA word for its engine."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.engine import lora, lora_library as ll

ALIASES = {"glimmer": {"adapters": [], "status": "live"}, "poet": {"adapters": [], "status": "live", "instructions": "Write in verse."}}


class PlainRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.tmp / "registry.json")
        self.enterContext(mock.patch.object(server, "model_geometry", side_effect=lora.AdapterError("no sizes")))

    def start(self, adapters=None):
        reg = {"version": 1, "base": {"repo": "x/y"}, "adapters": adapters or {}, "aliases": ALIASES}
        ll.save_registry(self.path, reg)
        plan = lora.parse_plan(*ll.expand_registry(reg), self.tmp)
        a = SimpleNamespace(lora_plan=plan, lora_registry=self.path, mock_engine=False, model=str(self.tmp / "m.basalt"))
        cfg = {"model_name": "glimmer", "args": [], "log": str(self.tmp / "engine.log")}
        server.lora_words(a, cfg, [])
        return cfg

    def test_aliases_without_engine_words(self):
        cfg = self.start()
        self.assertEqual(cfg["args"], [])
        self.assertEqual(cfg["lora_registry"], self.path)
        self.assertEqual(set(cfg["lora_plan"].aliases), set(ALIASES))

    def test_an_adapter_is_refused(self):
        with self.assertRaisesRegex(server.ModelError, "takes no adapters"):
            self.start({"x": {"kind": "lora", "status": "live", "path": str(self.tmp), "strength": 1.0}})

    def test_alias_made_without_an_engine(self):
        cfg = self.start()
        held = {}
        lib = ll.LoraLibrary(self.path, None, replan=lambda plan, kv: held.update(plan=plan), plan=lambda: held.get("plan", cfg["lora_plan"]))
        lib.create_alias({"name": "tutor", "display": "Tutor", "status": "live", "adapters": [], "instructions": "Explain."})
        self.assertIn("tutor", held["plan"].aliases)
        self.assertIn("tutor", ll.load_registry(self.path)["aliases"])
        self.assertEqual(lib.status(), {})


if __name__ == "__main__":
    unittest.main()
