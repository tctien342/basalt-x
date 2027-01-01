"""One chosen model out of several (serve/model_choice.py): the kept choice, the trial of a new one, and the change in a real server process."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import model_choice
from serve.engine.errors import ServerStarting
from serve.router import Router
from serve.startup import Registry
from serve.tests.support import free_port

ROOT = Path(__file__).resolve().parents[2]


class Svc:
    def __init__(self, loading=False):
        self.background, self.booting, self.loading, self.model = mock.Mock(), False, loading, "A"


class Pack(Svc):
    """A service whose engine is one of two packs: which loads, and what is done to it, in order."""
    def __init__(self, broken=()):
        super().__init__()
        self.broken, self.pack, self.did = broken, "P", []

    def kept(self):
        return self.keep.read_text() if self.keep.exists() else ""

    def unload(self):
        self.did.append(f"unload {self.pack}, kept {self.kept()}")
        return "unloaded"

    def load(self):
        self.did.append(f"load {self.pack}, kept {self.kept()}")
        self.keep.write_text(self.pack)                 # as the engine: it fills the file while it loads, also when it fails later
        if self.pack in self.broken:
            raise RuntimeError("no memory")


class Kept(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for n in "ab":
            (self.dir / f"{n}.basalt").write_bytes(b"x" * 10)
        self.keep = self.dir / "experts"
        self.state = self.dir / "c.model.json"

    def choice(self, keep=("a",)):
        settings = [(SimpleNamespace(alias=n.upper(), model=str(self.dir / f"{n}.basalt"), entry_name=None, source=None, lora_plan=None), [],
                     ["--resident-keep", str(self.keep)] if n in keep else [], []) for n in "ab"]
        return model_choice.ModelChoice(str(self.dir / "c.json"), settings)

    def kept(self):
        return json.loads(self.state.read_text())

    def registry(self, **svc):
        r = Registry([("X", "x")])
        r.slots[0].svc = SimpleNamespace(**{"boot_error": None, "loading": False, "loaded": lambda: True, **svc})
        return r

    def test_the_first_entry_without_a_kept_choice_or_with_one_that_is_gone(self):
        self.assertEqual(self.choice().name, "A")
        self.state.write_text('{"model": "gone"}')
        self.assertEqual(self.choice().name, "A")
        self.state.write_text("not json")
        self.assertEqual(self.choice().name, "A")

    def test_a_trial_that_loads_is_the_choice(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        c = self.choice()
        self.assertEqual((c.name, c.index, c.trial), ("B", 1, True))
        self.assertFalse(c.look(self.registry(loading=True)))
        self.assertTrue(c.trial)
        c.look(self.registry())
        self.assertEqual((c.trial, self.kept()), (False, {"model": "B"}))
        self.assertFalse(c.after(1))                    # a later end is no reason to go back

    def test_a_trial_that_fails_goes_back_and_says_why(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        c = self.choice()
        c.look(self.registry(boot_error=RuntimeError("no memory"), loaded=lambda: False))
        self.assertTrue(c.after(1))
        after = self.choice()
        self.assertEqual((after.name, after.trial), ("A", False))
        failed = after.get()["failed"]
        self.assertEqual((failed["model"], failed["why"]), ("B", "no memory"))
        self.assertFalse(after.after(1))                # the model before fails too: the server ends, no loop

    def test_a_trial_that_was_killed_goes_back_at_the_next_start_and_a_stopped_one_goes_on(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        self.assertFalse(self.choice().after(0))        # the owner stopped it
        self.assertEqual(self.choice().name, "B")       # this one is killed
        self.assertEqual(self.choice().name, "A")

    def leave(self, c, to="B"):
        c.router = Router([Svc()])
        status, _ = c.begin(to)
        self.assertEqual(status, 200)
        self.assertTrue(c.leaving.wait(5))

    def test_a_change_gives_the_experts_ram_back_unless_the_same_file_is_used(self):
        self.keep.write_bytes(b"e")
        c = self.choice()
        self.leave(c)
        self.assertTrue(self.keep.exists())             # not before the engine has ended
        self.assertTrue(c.after(0))
        self.assertFalse(self.keep.exists())
        self.assertEqual(self.kept(), {"model": "B", "before": "A"})

    def test_a_term_during_the_change_stops_the_server(self):
        c = self.choice()
        self.leave(c)
        with mock.patch.object(signal, "getsignal", return_value=signal.SIG_IGN):
            self.assertFalse(c.after(0))

    def test_a_change_waits_for_the_running_request_takes_no_new_one_and_can_be_taken_back(self):
        c = self.choice()
        svc = Svc()
        c.router = router = Router([svc])
        turn = router.join(svc)
        self.assertEqual(c.begin("B")[1]["switching"]["requests"], 1)
        self.assertEqual(c.begin("B")[0], 409)
        until = time.time() + 5
        while not router.held and time.time() < until:
            time.sleep(0.01)
        with self.assertRaises(ServerStarting):
            router.wait(router.join(svc), 0)
        self.assertFalse(c.leaving.is_set())
        self.assertIsNone(c.begin("A")[1]["switching"])
        while router.held and time.time() < until:
            time.sleep(0.01)
        self.assertTrue(router.wait(router.join(svc), 0))
        router.leave(turn)
        self.assertFalse(c.leaving.is_set())

    def test_what_cannot_be_chosen(self):
        c = self.choice()
        svc = Svc(loading=True)
        c.router = Router([svc])
        self.assertEqual(c.begin("C")[0], 404)
        self.assertEqual(c.begin("B")[0], 409)          # still loading
        svc.loading = False
        (self.dir / "b.basalt").unlink()
        self.assertEqual(c.begin("B")[0], 409)


class Beside(unittest.TestCase):
    """Two packs of one model: the router and the choice over a stand-in service."""

    def start(self, broken=(), cold=False, **more):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = d = Path(tmp.name)
        for n in "pq":
            (d / n).write_bytes(b"x")
        self.keep = d / "experts"
        self.keep.write_text("P")
        options = {"P": {}, "Q": more}
        settings = [(SimpleNamespace(**{"alias": "m", "model": str(d / n.lower()), "entry_name": n, "source": None, "lora_plan": None, "about": n + "!", "vision": "auto", **o}), [], ["--resident-keep", str(self.keep)], [])
                    for n, o in options.items()]
        self.svc = svc = Pack(broken)
        svc.keep = self.keep
        self.c = c = model_choice.ModelChoice(str(d / "c.json"), settings)
        c.router = self.router = Router([svc])
        c.packs = (lambda name: None if cold else name, lambda pack: setattr(svc, "pack", pack))
        return c

    def settle(self):
        end = time.time() + 5
        while (self.c.to or self.router.changing) and time.time() < end:
            time.sleep(0.01)
        self.assertIsNone(self.c.to)

    def kept(self):
        return json.loads((self.dir / "c.model.json").read_text())

    def until(self, what):
        end = time.time() + 5
        while not what() and time.time() < end:
            time.sleep(0.01)
        self.assertTrue(what())

    def test_a_request_waits_through_the_change_and_the_server_goes_on(self):
        c, router, svc = self.start(), self.router, self.svc
        self.assertEqual([(m["name"], m["about"], m["waits"], m["took"]) for m in c.get()["models"]], [("P", "P!", False, None), ("Q", "Q!", True, None)])
        running = router.join(svc)
        self.assertEqual(c.begin("Q")[0], 200)
        self.until(lambda: router.changing)
        waits = router.join(svc)
        self.assertFalse(router.wait(waits, 0.05))
        self.assertTrue(router.wait(router.join(svc, inside=True), 0))      # what a running answer waits for goes at once
        router.leave(running)
        with self.assertRaises(ServerStarting):
            router.wait(router.join(svc, own=True), 0)
        self.assertEqual(svc.did, [])                                       # (the inner one still runs)
        self.assertEqual(router.unload(svc), "busy")
        router.running = 0
        with router.cv:
            router.cv.notify_all()
        self.assertTrue(router.wait(waits, 5))
        self.settle()
        self.assertEqual((svc.did, c.name, c.index, c.trial, self.keep.exists()), (["unload P, kept P", "load Q, kept "], "Q", 1, False, True))
        self.assertEqual((self.kept()["model"], list(self.kept()["took"]), c.leaving.is_set()), ("Q", ["Q"], False))
        self.assertIsInstance(c.get()["models"][1]["took"], float)

    def test_a_pack_that_does_not_load_goes_back_by_itself(self):
        c = self.start(broken=("Q",))
        c.begin("Q")
        self.settle()
        self.assertEqual((self.svc.did, c.name), (["unload P, kept P", "load Q, kept ", "unload Q, kept Q", "load P, kept "], "P"))
        self.assertEqual((self.kept()["model"], c.get()["failed"]["why"], "before" in self.kept()), ("P", "no memory", False))
        self.assertTrue(self.router.wait(self.router.join(self.svc), 1))

    def test_a_change_taken_back_touches_nothing(self):
        c, router = self.start(), self.router
        turn = router.join(self.svc)
        c.begin("Q")
        self.until(lambda: router.changing)
        waits = router.join(self.svc)
        self.assertIsNone(c.begin("P")[1]["switching"])
        self.assertTrue(router.wait(waits, 5))
        self.settle()
        self.assertEqual((self.svc.did, c.name), ([], "P"))
        router.leave(turn)

    def test_a_pack_that_fails_its_checks_leaves_the_engine_alone(self):
        c = self.start()
        c.packs = (mock.Mock(side_effect=ValueError("not a model file")), None)
        c.begin("Q")
        self.settle()
        self.assertEqual((self.svc.did, c.name, c.get()["failed"]["why"]), ([], "P", "not a model file"))

    def test_an_adapter_changed_while_it_waits_is_in_the_start_line(self):
        c, router, asked = self.start(), self.router, []
        registry = self.dir / "registry.json"
        registry.write_text("1")
        self.svc.lora_library = SimpleNamespace(path=str(registry))
        prepare, put = c.packs
        c.packs = (lambda name: asked.append(registry.read_text()) or prepare(name), put)
        turn = router.join(self.svc)
        c.begin("Q")
        self.until(lambda: router.changing)
        registry.write_text("2")
        router.leave(turn)
        self.settle()
        self.assertEqual((asked, c.name), (["1", "1", "2", "2"], "Q"))

    def test_what_needs_a_new_start_gets_one(self):
        for more in ({"vision": "off"}, {"gpu_mode": "pool"}):
            self.assertFalse(self.start(**more).get()["models"][1]["waits"])
        c = self.start(cold=True)                       # only the check of the file says so
        c.begin("Q")
        self.assertTrue(c.leaving.wait(5))
        self.assertEqual((self.svc.did, self.kept()["before"], c.get()["switching"]["phase"]), ([], "P", "stopping"))

    def test_a_stop_in_the_middle_is_no_verdict_and_a_kill_goes_back(self):
        c = self.start()
        c.packs = (c.packs[0], lambda pack: setattr(self.router, "stopping", True))
        c.begin("Q")
        self.settle()
        self.assertEqual(self.kept(), {"model": "Q", "before": "P"})
        (self.dir / "c.model.json").write_text('{"model": "Q", "before": "P", "started": true}')
        settings = [(SimpleNamespace(alias="m", model=str(self.dir / n), entry_name=n.upper(), source=None, lora_plan=None), [], ["--resident-keep", str(self.keep)], []) for n in "pq"]
        self.assertEqual(model_choice.ModelChoice(str(self.dir / "c.json"), settings).name, "P")
        self.assertFalse(self.keep.exists())

    def test_a_release_that_ships_with_a_trial_drops_what_the_one_before_kept(self):
        c = self.start()
        (self.dir / "c.model.json").write_text('{"model": "Q", "before": "P"}')
        settings = [(SimpleNamespace(alias="m", model=e["file"], entry_name=e["name"], source=None, lora_plan=None), [], ["--resident-keep", str(self.keep)], []) for e in c.entries]
        self.assertTrue(model_choice.ModelChoice(str(self.dir / "c.json"), settings).trial)
        self.assertFalse(self.keep.exists())


class Names(unittest.TestCase):
    """Three models as the live server has them, and a second pack of the first."""

    def choice(self, state=None, **more):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if state:
            (Path(tmp.name) / "c.model.json").write_text(json.dumps({"model": state}))
        plan = lambda *names: SimpleNamespace(aliases=dict.fromkeys(names))         # noqa: E731
        fn = plan("flash", "flash-uncen", "coder")
        rows = [("flash", None, "iq4.basalt", fn), ("glimmer", None, "g.basalt", plan("glimmer", "poet")), ("nemo", None, "n.basalt", plan("nemo", "coder")),
                ("flash", "flash NVFP4", "dq8.basalt", fn)]
        flags = more.get("flags", {})
        return model_choice.ModelChoice(tmp.name + "/c.json", [(SimpleNamespace(alias=a, entry_name=n, model="/x/" + f, source=None, lora_plan=p), [], flags.get(f, []), []) for a, n, f, p in rows])

    def test_whose_name_it_is(self):
        first = self.choice()
        self.assertEqual({n: first.owner_of(n) for n in ("flash", "coder", "flash-uncen:looped", "poet", "poet:looped", "nemo", "n.basalt", "gpt-9", "", None, "dq8.basalt")},
                         {"flash": None, "coder": None, "flash-uncen:looped": None, "poet": "glimmer", "poet:looped": "glimmer", "nemo": "nemo", "n.basalt": "nemo", "gpt-9": None, "": None, None: None, "dq8.basalt": None})
        for state in ("glimmer", "nemo"):
            c = self.choice(state)
            self.assertEqual((c.owner_of(state), c.owner_of("flash"), c.owner_of("flash-uncen")), (None, "flash", "flash"))
        self.assertEqual((self.choice("glimmer").owner_of("coder"), self.choice("nemo").owner_of("coder")), ("flash", None))
        other = self.choice("flash NVFP4")
        self.assertEqual((other.owner_of("flash"), other.owner_of("coder"), other.owner_of("poet")), (None, None, "glimmer"))

    def test_a_model_of_an_architecture_can_lack_more_than_the_others(self):
        from tools.model_file import ModelWriter
        rows, tmp = {}, tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for layers in (48, 56):
            path = Path(tmp.name) / f"{layers}.basalt"
            w = ModelWriter(str(path))
            w.add_bytes("meta", json.dumps({"gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.block_count": layers}}).encode())
            w.close()
            rows[layers] = model_choice.ModelChoice._row(SimpleNamespace(_beside=lambda n: False, took={}), {"name": "x", "alias": "x", "about": "", "file": str(path), "source": None})["lacks"]
        self.assertEqual((rows[48], "Looped model" in rows[56], "2-bit copies of experts" in rows[56]), ([], True, True))

    def test_two_packs_of_one_model_share_its_settings_and_no_file_they_write(self):
        self.assertEqual([(c.alias, c.plain) for c in map(self.choice, (None, "flash NVFP4", "nemo"))], [("flash", True), ("flash", True), ("nemo", False)])
        with self.assertRaisesRegex(ValueError, "same expert-profile-save"):
            self.choice(flags={f: ["--expert-profile-save", "/s/prof"] for f in ("iq4.basalt", "dq8.basalt")})
        settings = [(SimpleNamespace(alias="flash", entry_name=None, model=f, source=None), [], [], []) for f in "ab"]
        with self.assertRaisesRegex(ValueError, "names two models"):
            model_choice.check(settings)


# the server, but the model "Broken" does not pass its checks, and what is fetched comes from a file beside the config
BREAKS = """import sys, urllib.request
from pathlib import Path
from serve import hf, model_choice, model_fetch, server
model_fetch.url_of = lambda source: (Path(__file__).parent / source["file"]).as_uri()
model_fetch.hf.urlopen = lambda url, **k: urllib.request.urlopen(url)
model_fetch.RESERVE = 0
real = server.build_model
def build(a, *rest):
    if a.alias == "Broken":
        raise server.ModelError("a broken model")
    return real(a, *rest)
server.build_model = build
sys.exit(model_choice.run(server.main))
"""


@unittest.skipIf(os.name == "nt", "exec in place")
class InAProcess(unittest.TestCase):
    """The whole change with stand-in engines: one process id from the first model to the last."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for n in ("a", "b", "broken"):
            (d / f"{n}.basalt").write_bytes(b"")
        self.keep = d / "experts"
        self.keep.write_bytes(b"e")
        conf = d / "c.json"
        conf.write_text(json.dumps({"version": 2, "server": {"model-choice": True}, "models": [
            {"model": "a.basalt", "alias": "A", "resident-keep": str(self.keep)}, {"model": "b.basalt", "alias": "B"},
            {"model": "broken.basalt", "alias": "Broken"},
            {"model": "new/a2.basalt", "alias": "A", "name": "A, small", "source": {"repo": "o/r", "revision": "0" * 40, "file": "hub.bin", "bytes": 5,
                                                                                    "sha256": hashlib.sha256(b"small").hexdigest(), "arch": "mistral5"}}]}))
        (d / "hub.bin").write_bytes(b"small")
        self.dir = d
        run = d / "run.py"
        run.write_text(BREAKS)
        self.port = free_port()
        self.p = subprocess.Popen([sys.executable, str(run), "--mock-engine", "--config", str(conf), "--port", str(self.port)],
                                  cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.p.stdout.close)
        self.addCleanup(self.p.wait)
        self.addCleanup(self.p.kill)
        self.log = []
        threading.Thread(target=lambda: self.log.extend(self.p.stdout), daemon=True).start()

    def ask(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def until(self, what):
        end = time.time() + 20
        while time.time() < end and self.p.poll() is None:
            try:
                got = self.ask("/v1/model-choice")
                if what(got):
                    return got
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        self.fail("".join(self.log)[-3000:])

    def change(self, name, **more):
        end = time.time() + 20
        while True:
            try:
                return self.ask("/v1/model-choice", {"model": name, **more})
            except urllib.error.HTTPError as e:         # 409: the start's checks are not over
                if e.code != 409 or time.time() > end:
                    raise
                time.sleep(0.1)

    def test_there_and_back_and_a_model_that_does_not_start(self):
        first = self.until(lambda g: g["model"] == "A" and not g["trial"])
        self.assertEqual([m["name"] for m in first["models"]], ["A", "B", "Broken", "A, small"])
        chat = {"model": "A", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        self.assertEqual(self.ask("/v1/chat/completions", chat)["model"], "A")
        self.change("B")
        self.until(lambda g: g["model"] == "B" and not g["trial"])
        self.assertFalse(self.keep.exists())
        self.assertEqual([m["id"] for m in self.ask("/v1/models")["data"]], ["B"])
        self.assertEqual(self.ask("/v1/chat/completions", {**chat, "model": "whoever"})["model"], "B")      # no request changes the model
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"):
            code, said = self.refused(path, {**chat, "input": "hi", "prompt": "hi"})
            self.assertEqual((code, "'A' is not in use on this server now; B is" in said), (404, True), said)
        self.assertEqual(self.refused("/v1/models/A")[0], 404)
        self.change("Broken")
        back = self.until(lambda g: g["model"] == "B" and g["failed"])
        self.assertEqual((back["failed"]["model"], back["failed"]["why"]), ("Broken", "a broken model"))
        self.assertIsNone(self.p.poll())
        self.p.send_signal(signal.SIGTERM)
        self.assertEqual(self.p.wait(20), 0)

    def refused(self, path, body=None):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.ask(path, body)
        with e.exception as r:
            return r.code, r.read().decode()

    def test_another_pack_of_the_model_is_fetched_and_goes_on_under_its_name(self):
        first = self.until(lambda g: g["model"] == "A" and not g["trial"])
        row = first["models"][3]
        self.assertEqual((row["alias"], row["bytes"], row["source"]["repo"], row["source"]["missing"], "Training" in row["lacks"]), ("A", None, "o/r", 5, True))
        self.until(lambda g: "is not on the disk" in self.refused("/v1/model-choice", {"model": "A, small"})[1])
        self.assertFalse((self.dir / "new").exists())
        self.change("A, small", fetch=True)
        got = self.until(lambda g: g["model"] == "A, small" and not g["trial"])
        self.assertEqual((got["fetch"], got["models"][3]["source"], (self.dir / "new/a2.basalt").read_bytes()), (None, None, b"small"))
        chat = {"model": "A", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        self.assertEqual((self.ask("/v1/chat/completions", chat)["model"], [m["id"] for m in self.ask("/v1/models")["data"]]), ("A", ["A"]))


if __name__ == "__main__":
    unittest.main()
