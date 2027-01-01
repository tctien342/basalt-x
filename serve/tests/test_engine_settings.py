"""GET|POST /v1/engine/settings (serve/engine_settings.py) over the mock engine, and ProcessEngine.set_command: the SET
answers ride their own queue, so the lines of a request in flight are never disturbed by them."""
import contextlib
import datetime as dt
import io
import json
import queue
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun
from serve.api.systemone import parse_decisions
from serve.engine.lora import parse_plan
from serve.engine_settings import LOOP, START_KEYS, EngineSettings, settings_path_of
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
WORDS = ["--model", "/m/fn.basalt", "--spec", "8", "--api-key", "s3cret", "--exp", "window_rows=8", "--exp", "dual_peer=1",
         "--expert-profile", "/a/b.prof", "--vision", "auto", "--adapt-every", "16", "--serve", "--prefault"]


def dream():
    return SimpleNamespace(tz="Asia/Ho_Chi_Minh", begin=dt.time(1), until=dt.time(6), window="01:00-06:00", idle_min=20)


class Route(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = str(Path(self.dir.name) / "serve.settings.json")
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok")
        self.engine.spawn, self.engine.info = ("basalt", WORDS), {"settings": 1}
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.engine_settings = EngineSettings(self.path)
        self.svc.dream = dream()
        self.httpd = serve(self.svc, port=0)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/engine/settings"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def call(self, body=None, headers=None):
        req = urllib.request.Request(self.url, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"} if headers is None else headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def rows(self):
        status, body = self.call()
        self.assertEqual(status, 200)
        self.assertEqual(body["overrides_path"], self.path)
        return {r["key"]: r for r in body["settings"]}

    def stored(self):
        return json.loads(Path(self.path).read_text())

    def test_the_listing(self):
        rows = self.rows()
        self.assertEqual((rows["adapt-every"]["source"], rows["adapt-every"]["hot"], rows["adapt-every"]["changed"]),
                         ("engine", True, False))
        self.assertEqual((rows["notes-dream-start"]["value"], rows["notes-dream-end"]["value"],
                          rows["notes-dream-idle-min"]["source"]), (1, 6, "bridge"))
        self.assertEqual((rows["spec"]["value"], rows["spec"]["hot"], rows["spec"]["group"]), (8, False, "draft"))
        self.assertEqual(rows["exp"]["value"], "window_rows=8,dual_peer=1")
        self.assertIs(rows["prefault"]["value"], True)
        # no path, no secret, and a start word with a hot row is that row only
        for key in ("model", "expert-profile", "api-key", "serve"):
            self.assertNotIn(key, rows)
        self.assertTrue(rows["adapt-every"]["hot"])
        self.assertNotIn("s3cret", json.dumps(rows))

    def test_apply_keep_and_reset(self):
        status, body = self.call({"set": {"adapt-every": 8, "light-expert-cpu": 0.5, "notes-dream-end": 7.5}})
        self.assertEqual(status, 200)
        self.assertEqual(body["applied"][0], {"key": "adapt-every", "from": 16, "to": 8})
        self.assertIn("SET adapt-every 8", self.engine.set_lines)
        self.assertIn("SET light-expert-cpu 0.5", self.engine.set_lines)
        self.assertEqual(self.svc.dream.window, "01:00-07:30")
        self.assertEqual(self.stored(), {"adapt-every": 8, "light-expert-cpu": 0.5, "notes-dream-end": 7.5})
        self.assertTrue({r["key"]: r for r in body["settings"]}["adapt-every"]["changed"])
        status, body = self.call({"set": {"adapt-every": None, "notes-dream-end": None}})
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.settings[1]["value"], 16)
        self.assertEqual(self.svc.dream.until, dt.time(6))
        self.assertEqual(self.stored(), {"light-expert-cpu": 0.5})

    def test_who_decides_is_a_name_that_is_kept(self):
        self.assertNotIn("decision-alias", self.rows())             # a model without decisions
        self.svc.lora_plan = parse_plan({}, {"m": [], "judge": [], "hid": {"adapters": [], "hidden": True}})
        self.svc.decisions = parse_decisions("t", {"arms": {"base": {"alias": "m"}, "other": {"alias": "m"}}}, {"m"})
        row = self.rows()["decision-alias"]
        self.assertEqual((row["value"], row["default"], row["changed"], row["hot"]), ("built-in", "built-in", False, True))
        self.assertEqual(row["choices"], ["built-in", "other", "m", "judge"])
        for bad in ("nobody", 3, True, ["judge"], "hid"):
            self.assertEqual(self.call({"set": {"decision-alias": bad}})[0], 400, bad)
        status, body = self.call({"set": {"decision-alias": "judge"}})
        self.assertEqual((status, body["applied"]), (200, [{"key": "decision-alias", "from": "built-in", "to": "judge"}]))
        self.assertEqual(self.stored(), {"decision-alias": "judge"})
        self.assertFalse(any("decision-alias" in line for line in self.engine.set_lines))          # the engine knows nothing of it
        self.svc.engine_settings = EngineSettings(self.path)        # the server starts again
        self.svc.engine_settings.attach(self.svc)
        self.svc.engine_settings.apply_stored(self.engine)
        self.assertEqual((self.rows()["decision-alias"]["value"], self.svc.engine_settings.refused), ("judge", {}))
        del self.svc.lora_plan.aliases["judge"]
        row = self.rows()["decision-alias"]
        self.assertEqual((row["value"], row["changed"]), ("judge", True))
        self.assertIn("judge cannot decide now", row["note"])
        self.assertEqual(self.call({"set": {"decision-alias": None}})[0], 200)
        self.assertEqual((self.stored(), self.rows()["decision-alias"]["note"]), ({}, ""))

    def test_the_loop_guard_is_changed_at_once_and_kept(self):
        row = self.rows()["loop-guard-mode"]
        self.assertEqual((row["value"], row["default"], row["changed"], row["hot"], row["group"], row["choices"]), ("full", "full", False, True, "loop-guard", ["full", "observe", "off"]))
        self.assertEqual(row["did"], {"thinking": 0, "answers": 0, "calls": 0})
        for bad in ("loud", 0, True, ["off"], ""):
            self.assertEqual(self.call({"set": {"loop-guard-mode": bad}})[0], 400, bad)
        self.assertEqual(self.svc.guard_mode(), "full")
        status, body = self.call({"set": {"loop-guard-mode": "off"}})
        self.assertEqual((status, body["applied"]), (200, [{"key": "loop-guard-mode", "from": "full", "to": "off"}]))
        self.assertEqual((self.svc.guard_mode(), self.stored()), ("off", {"loop-guard-mode": "off"}))
        self.assertFalse(any("loop-guard" in line for line in self.engine.set_lines))              # the engine knows nothing of it
        self.svc.engine_settings.guard_did("answers")
        self.assertEqual(self.rows()["loop-guard-mode"]["did"]["answers"], 1)
        self.svc.engine_settings = EngineSettings(self.path)        # the server starts again
        self.svc.engine_settings.attach(self.svc)
        self.svc.engine_settings.apply_stored(self.engine)
        row = self.rows()["loop-guard-mode"]
        self.assertEqual((self.svc.guard_mode(), row["value"], row["changed"], row["note"], row["did"]["answers"]), ("off", "off", True, "", 0))
        self.svc.loop_guard_mode = "observe"                        # the config's is the default, and what the page can go back to
        self.assertEqual(self.rows()["loop-guard-mode"]["default"], "observe")
        self.assertEqual(self.call({"set": {"loop-guard-mode": None}})[0], 200)
        self.assertEqual((self.svc.guard_mode(), self.stored()), ("observe", {}))
        for broken in ('{"loop-guard-mode": "loud"}', '{"loop-guard-mode": 7}', "{no"):
            Path(self.path).write_text(broken)
            self.svc.engine_settings = EngineSettings(self.path)
            self.svc.engine_settings.attach(self.svc)
            self.assertEqual((self.svc.guard_mode(), self.rows()["loop-guard-mode"]["value"]), ("observe", "observe"), broken)

    def test_all_are_checked_before_any_is_applied(self):
        status, body = self.call({"set": {"adapt-every": 8, "light-expert-cpu": 2, "spec": 4, "nope": 1}})
        self.assertEqual(status, 400)
        self.assertEqual(body["errors"], {"light-expert-cpu": "expects 0..1", "spec": "needs a restart",
                                          "nope": "no such setting"})
        self.assertEqual([x for x in self.engine.set_lines if x != "SET"], [])
        for bad in (True, "8", 1.5):
            self.assertEqual(self.call({"set": {"adapt-every": bad}})[0], 400)
        status, body = self.call({"set": {"notes-dream-start": 6}})
        self.assertEqual((status, list(body["errors"])), (400, ["notes-dream-start"]))
        self.assertFalse(Path(self.path).exists())

    def test_an_engine_refusal_takes_the_applied_ones_back(self):
        real = self.engine.set_command

        def refusing(command, timeout=0):
            if command.startswith("SET light-expert-cpu 0.5"):
                raise ValueError("light-expert-cpu: not now")
            return real(command)
        self.engine.set_command = refusing
        status, body = self.call({"set": {"adapt-every": 8, "light-expert-cpu": 0.5}})
        self.assertEqual((status, body["errors"]), (400, {"light-expert-cpu": "light-expert-cpu: not now"}))
        self.assertEqual(self.engine.settings[1]["value"], 16)
        self.assertFalse(Path(self.path).exists())

    def test_stored_values_return_after_a_start_and_a_refused_one_is_noted(self):
        Path(self.path).write_text('{"adapt-every": 8, "gone": 3, "bad": "x\\nSTOP", "notes-dream-idle-min": 45}')
        settings = EngineSettings(self.path)
        self.assertNotIn("bad", settings.stored)
        settings.attach(self.svc)
        self.assertEqual(self.svc.dream.idle_min, 45)
        self.svc.engine_settings = settings
        settings.apply_stored(self.engine)
        self.assertEqual(self.engine.settings[1]["value"], 8)
        self.assertIn("gone", settings.refused)
        rows = self.rows()
        self.assertEqual((rows["notes-dream-idle-min"]["default"], rows["notes-dream-idle-min"]["changed"]), (20, True))

    def test_the_engine_starts_with_the_stored_cache_limits(self):
        config = ["--conversation-cache-mib", "32768", "--conversation-cache-slots", "8", "--conversation-cache-disk-mib", "8192",
                  "--conversation-idle-seconds", "0", "--mtp-max-t", "8"]
        self.engine.spawn = ("basalt", list(config), None, "log", {})
        settings = self.svc.engine_settings
        def start(**stored):
            settings.stored = {k.replace("_", "-"): v for k, v in stored.items()}
            settings.into_start(self.engine)
            words = self.engine.spawn[1]
            return {k: v for k, v in zip(words[::2], words[1::2]) if v != dict(zip(config[::2], config[1::2]))[k]}
        self.assertEqual(start(), {})
        self.assertEqual(start(conversation_cache_disk_mib=102400, conversation_cache_slots=48.0, mtp_max_t=4),
                         {"--conversation-cache-disk-mib": "102400", "--conversation-cache-slots": "48"})
        self.assertEqual((self.engine.spawn[0], self.engine.spawn[2:]), ("basalt", (None, "log", {})))
        # out of the limits, no whole number, more than the RAM: the config's value
        self.assertEqual(start(conversation_cache_disk_mib=100, conversation_cache_slots=2.5, conversation_cache_mib=1 << 40, conversation_idle_seconds=-1), {})
        self.assertEqual(start(conversation_idle_seconds=600), {"--conversation-idle-seconds": "600"})
        # the 2-bit copies: their size too, also up from the config's 0
        self.engine.spawn[1].extend(["--q2-cache-gib", "0"])
        config.extend(["--q2-cache-gib", "0"])
        self.assertEqual(start(q2_cache_gib=30), {"--q2-cache-gib": "30"})
        self.assertEqual(start(), {})
        # the page: the engine names what it started with, the default is the config's; back to it leaves the start line too
        start(conversation_cache_disk_mib=102400)
        self.engine.settings.append({**self.engine.settings[1], "key": "conversation-cache-disk-mib", "min": 512, "max": 1 << 22, "value": 102400, "default": 102400})
        row = self.rows()["conversation-cache-disk-mib"]
        self.assertEqual((row["value"], row["default"], row["changed"]), (102400, 8192, True))
        self.assertEqual(self.call({"set": {"conversation-cache-disk-mib": None}})[0], 200)
        self.assertEqual((self.engine.settings[-1]["value"], settings.stored, start(**settings.stored)), (8192, {}, {}))
        # a cache the config switches off stays off
        self.engine.spawn, settings.defaults = ("basalt", ["--conversation-cache-disk-mib", "0"]), {}
        settings.stored = {"conversation-cache-disk-mib": 102400}
        settings.into_start(self.engine)
        self.assertEqual(self.engine.spawn[1][1], "0")

    def test_the_loop_goes_into_the_next_start(self):
        self.assertNotIn("loop-depth", {k for k, r in self.rows().items() if r["source"] == "bridge"})     # a model without a loop file
        config = ["--model", "m", "--loop", "/two", "--loop-depth", "2", "--loop-lora", "pass1=/p1", "--loop-lora", "coda=/c", "--spec", "8"]
        words = lambda n: [] if n < 2 else ["--loop", f"/t{n}", "--loop-depth", str(n), "--loop-lora", f"pass{n - 1}=/p"]
        self.engine.spawn, self.engine.loop_of = ("basalt", list(config), None, "log", {}), (2, words)
        settings = self.svc.engine_settings
        rows = self.rows()
        self.assertEqual([(k, rows[k]["value"], rows[k]["hot"], rows[k]["note"]) for k in LOOP], [("loop-from", 1, True, ""), ("loop-auto", 0, True, ""), ("loop-depth", 2, True, ""), ("loop-seats", 0, True, "")])
        settings.into_start(self.engine)
        self.assertEqual(self.engine.spawn[1], config)              # nothing changed: the same line, an early start of it is taken
        for key, bad in (("loop-depth", 4), ("loop-seats", 5), ("loop-auto", 1), ("loop-from", 1.5)):
            self.assertEqual(self.call({"set": {key: bad}})[0], 400, key)
        self.assertEqual(self.call({"set": {"loop-depth": 3, "loop-seats": 2, "loop-auto": 3}})[0], 200)
        self.assertEqual(self.engine.spawn[1], config)
        rows = self.rows()
        self.assertEqual((rows["loop-depth"]["note"], rows["loop-seats"]["note"], rows["loop-auto"]["note"]),
                         ("The engine runs with 2 until it starts again", "The engine runs with its own choice until it starts again", ""))
        self.assertEqual(settings.loop_passes(2), 3)
        settings.into_start(self.engine)
        self.assertEqual(self.engine.spawn[1], ["--model", "m", "--spec", "8", *words(3), "--loop-seats", "2"])
        rows = self.rows()
        self.assertEqual((rows["loop-depth"]["note"], rows["loop-depth"]["default"], rows["loop-seats"]["default"]), ("", 2, 0))
        settings.stored = {"loop-depth": 1}
        settings.into_start(self.engine)
        self.assertEqual((self.engine.spawn[1], settings.loop_passes(2)), (["--model", "m", "--spec", "8"], 0))
        # passes that the file cannot give: the start goes on as it was, and the row says why
        def none(n):
            raise RuntimeError("not made for 3")
        self.engine.spawn, self.engine.loop_of = ("basalt", list(config), None, "log", {}), (2, none)
        settings.stored = {"loop-depth": 3}
        settings.into_start(self.engine)
        self.assertEqual(self.engine.spawn[1], config)
        self.assertIn("not made for 3", self.rows()["loop-depth"]["note"])

    def test_the_start_offers_the_most_passes_that_the_setting_or_an_alias_asks(self):
        config = ["--model", "m", "--loop", "/two", "--loop-depth", "2", "--spec", "8"]
        words = lambda n: [] if n < 2 else ["--loop", f"/t{n}", "--loop-depth", str(n)]
        self.engine.spawn, self.engine.loop_of = ("basalt", list(config), None, "log", {}), (2, words)
        settings = self.svc.engine_settings
        for asked in (0, 2):                                                    # no alias asks for 3: the config's 2
            settings.into_start(self.engine, asked)
            self.assertEqual(self.engine.spawn[1], config, asked)
        settings.into_start(self.engine, 3)
        self.assertEqual(self.engine.spawn[1], ["--model", "m", "--spec", "8", *words(3)])
        self.engine.info = {"settings": 1, "loop": 3, "loop_min": 2}
        self.assertEqual(self.rows()["loop-depth"]["note"], "")                 # 2 lies inside 2..3: it counts at once
        self.engine.info = {"settings": 1, "loop": 3}
        self.assertEqual(self.rows()["loop-depth"]["note"], "The engine runs with 3 until it starts again")     # M is D
        settings.into_start(self.engine)                                        # the alias is gone
        self.assertEqual(self.engine.spawn[1], ["--model", "m", "--spec", "8", *words(2)])
        settings.stored = {"loop-depth": 1}                                     # off for everybody
        settings.into_start(self.engine, 3)
        self.assertEqual(self.engine.spawn[1], ["--model", "m", "--spec", "8"])
        def two(n):                                                             # a file without a third pass: the setting's
            if n == 3:
                raise RuntimeError("not made for 3")
            return words(n)
        settings.stored = {}
        self.engine.spawn, self.engine.loop_of = ("basalt", list(config), None, "log", {}), (2, two)
        settings.into_start(self.engine, 3)
        self.assertEqual((self.engine.spawn[1], settings.refused), (config, {}))

    def test_a_load_hands_the_aliases_passes_to_the_start_line(self):
        plan = parse_plan({}, {"m": {"adapters": [], "looped": True}, "three": {"adapters": [], "looped": 3},
                               "off": {"adapters": [], "hidden": True}})
        self.assertEqual((self.svc.asked_passes(), parse_plan({}, {"m": []}).aliases["m"].looped), (0, None))
        self.svc.lora_plan = plan
        self.assertEqual(self.svc.asked_passes(), 3)
        with patch.object(self.svc.engine_settings, "into_start") as into, patch.object(Service, "loaded", lambda s: False), \
                patch.object(self.svc.engine, "restart", side_effect=EngineStartError("no", "/log"), create=True), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(EngineDied):
            self.svc.ensure_loaded()
        into.assert_called_once_with(self.svc.engine, 3)

    def test_a_reply_takes_a_loop_session_for_each_pass_after_the_first(self):
        self.svc.lora_plan = parse_plan({}, {"two": {"adapters": [], "looped": 2}, "three": {"adapters": [], "looped": 3}})
        self.engine.info, self.engine.loop_depth = {"settings": 1, "loop": 3, "loop_min": 2}, 3
        self.engine.spawn = ("basalt", ["--loop-depth", "3", "--loop-seats", "2"])           # 2 * (3 - 1) = 4 sessions
        self.svc.engine_settings.stored = {"loop-auto": 2}
        def ask(name, *running):
            self.svc.request_ctx.model = name
            self.svc.live_reqs = {i: ({"loop": n}, []) for i, n in enumerate(running)}
            return self.svc.loop_reply(self.svc.request_adapter(), True, "max").get("loop")
        self.assertEqual((ask("two:looped"), ask("three:looped")), (2, 3))
        self.assertEqual((ask("three"), ask("three", 3), ask("three", 3, 2), ask("two", 3, 2), ask("two", 3, 3)),
                         (3, 3, None, 2, None))
        self.assertEqual(ask("two", None, None, None, None, None), 2)                       # plain replies take none

    def test_which_replies_loop(self):
        self.svc.lora_plan = parse_plan({}, {"m": [], "off": {"adapters": [], "looped": False}})
        self.engine.info, self.engine.loop_depth = {"settings": 1, "loop": 2}, 2
        self.engine.spawn = ("basalt", ["--loop-depth", "2"])
        def ask(name, stored, *how, **more):
            self.svc.engine_settings.stored = stored
            self.svc.request_ctx.model = name
            return "loop" in self.svc.loop_reply(self.svc.request_adapter(), *how, **more)
        self.assertEqual([ask("m:looped", {}, *how) for how in ((False, "off"), (True, "low"), (True, None), (True, "max"))], [False, True, True, True])
        self.assertEqual([ask("m:looped", {"loop-from": 3}, True, e) for e in ("medium", "high", None, "xhigh", "max")], [False, False, False, True, True])
        self.assertTrue(ask("m:looped", {"loop-from": 0}, False, "off"))
        self.assertFalse(ask("m", {}, True, "max"))
        self.assertEqual([ask("m", {"loop-auto": 3}, True, e) for e in ("high", "xhigh", "max")], [False, True, True])
        self.assertFalse(ask("m", {"loop-auto": 2}, False, "max"))
        self.assertFalse(ask("off", {"loop-auto": 2}, True, "max"))                            # its looped form is turned off
        self.assertFalse(ask("m", {"loop-auto": 2}, True, "max", background="dream"))
        self.svc.live_reqs = {1: ({"loop": 2}, [])}                                             # the only seat is taken
        self.assertFalse(ask("m", {"loop-auto": 2}, True, "max"))
        self.engine.spawn[1].extend(["--loop-seats", "2"])
        self.assertTrue(ask("m", {"loop-auto": 2}, True, "max"))
        self.engine.loop_depth = 0
        self.assertFalse(ask("m", {"loop-auto": 2}, True, "max"))

    def test_the_limits_are_the_engines(self):
        table = (ROOT / "src/program/serve/settings.cpp").read_text()
        self.assertRegex((ROOT / "src/models/qwen4exp/serve/settings.cpp").read_text(), r'(?s)"q2-cache-gib".{1,700}?\.unit = "GiB", \.min = 0, \.max = std::ceil\(e\.q2_\.most_gib\(\)\)')
        for key, (least, most) in START_KEYS.items():
            if key == "q2-cache-gib":     # the model's row: its limit is what all its experts take
                continue
            got = re.search(rf'\.key = "{key}".*?\.min = (\d+), \.max = ([^,]+),', table, re.S)
            self.assertEqual((int(got[1]), got[2] if most is None else eval(got[2])), (least, "ram_cache_most_mib(o.conversation_cache_mib" if most is None else most), key)

    def test_an_engine_with_q2_score_takes_missed_q2(self):
        def noted():
            EngineSettings.note_missed_q2(self.engine)
            return self.engine.info["missed_q2"]
        self.assertEqual(noted(), 0)
        self.engine.settings.append({**self.engine.settings[0], "key": "q2-score"})
        self.assertEqual(noted(), 1)
        self.engine.set_command = lambda command: (_ for _ in ()).throw(TimeoutError("late"))
        self.assertEqual(noted(), 0)

    def test_an_older_engine_is_never_sent_a_set_line(self):
        self.engine.info = {}
        settings = EngineSettings()
        settings.note_missed_q2(self.engine)
        settings.stored = {"adapt-every": 8}
        settings.apply_stored(self.engine)
        self.assertNotIn("adapt-every", [r for r in self.rows()])
        self.assertEqual(self.engine.set_lines, [])
        self.assertIn("adapt-every", settings.refused)

    def test_the_route_is_the_own_pages(self):
        status, _ = self.call({"set": {"adapt-every": 8}}, headers={"Content-Type": "text/plain"})
        self.assertIn(status, (400, 403, 415))
        self.assertEqual(self.engine.set_lines, [])


class Matrix(unittest.TestCase):
    """GET /v1/engine/experts: the engine's EXPERTS answer, cached about a second; 404 without one."""

    setUp = Route.setUp

    def experts(self):
        try:
            with urllib.request.urlopen(self.url.replace("settings", "experts"), timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_the_matrix_is_cached_and_a_model_or_engine_without_one_is_404(self):
        self.assertEqual(self.experts()[0], 404)                     # INFO has no matrix=1: nothing is sent
        self.assertEqual(self.engine.set_lines, [])
        self.engine.info = {"matrix": 1}
        status, body = self.experts()
        self.assertEqual((status, body["layers"], body["experts"], body["counts"]["cpu_cached"]), (200, 2, 2, 1))
        self.assertEqual(self.experts()[1], body)
        self.assertEqual(self.engine.set_lines, ["EXPERTS"])
        self.svc.engine_settings.matrix._of.clear()
        self.engine.set_command = lambda command, timeout=0: '{"layers":0}'
        self.assertEqual(self.experts()[0], 404)
        self.engine.asleep = True
        self.assertEqual(self.experts()[0], 503)


class Profile(unittest.TestCase):
    """GET|POST /v1/engine/profile: the engine's PROFILE answer, the last whole measurement kept until the next is whole."""

    setUp = Route.setUp

    def ask(self, windows=None):
        body = None if windows is None else json.dumps({"windows": windows}).encode()
        request = urllib.request.Request(self.url.replace("settings", "profile"), data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_a_measurement_runs_and_stays_until_the_next_is_whole(self):
        self.assertEqual(self.ask()[0], 404)                         # INFO has no profile=1: nothing is sent
        self.assertEqual(self.engine.set_lines, [])
        self.engine.info = {"profile": 1}
        self.addCleanup(lambda: self.svc.engine_settings.windows._watch(self.svc, False))
        self.assertEqual([self.ask(n)[0] for n in (-1, 257, True, "8")], [400] * 4)
        self.svc.slot_table = lambda: ([{"state": "decoding", "held": False, "model": "m"}], [])
        status, body = self.ask(8)
        self.assertEqual((status, body["state"], body["want"], body["result"]), (200, "waiting", 8, None))
        self.assertEqual((self.ask()[1]["state"], self.ask()[1]["state"]), ("running", "off"))
        body = self.ask()[1]
        self.assertEqual((body["done"], body["result"]["ms"], body["result"]["lanes"][2]["name"]), (8, 20.0, "CPU"))
        self.assertEqual(self.ask(4)[1]["result"], body["result"])   # a new one runs: the last whole one stays
        self.engine.asleep = True
        self.assertEqual(self.ask()[0], 503)

    def test_a_reply_that_ends_early_or_a_stop_gives_what_was_measured(self):
        self.engine.info = {"profile": 1}
        windows, now = self.svc.engine_settings.windows, {"on": False, "want": 0, "done": 0}
        self.addCleanup(lambda: windows._watch(self.svc, False))
        rows = [{"state": "decoding", "held": False, "model": "m"}]
        self.svc.slot_table = lambda: (rows, [])

        def command(line, timeout=0):
            words = line.split()
            if len(words) > 1:
                n = int(words[1])
                now.update({"on": True, "want": n, "done": 0} if n else {"on": False, "want": 0})
            result = {"windows": now["done"], "ms": 20.0, "lanes": []} if now["done"] else None
            return json.dumps({"layers": 2, **now, "result": result})
        self.engine.set_command = command
        self.ask(64)
        now["done"] = 35
        self.assertEqual([self.ask()[1][k] for k in ("state", "result")], ["running", None])
        rows.clear()                                                 # the reply is over
        body = self.ask()[1]
        self.assertEqual((body["state"], body["result"]["windows"], body["result"]["model"]), ("off", 35, "m"))
        self.ask(64)
        self.assertEqual(self.ask()[1]["state"], "waiting")          # nothing measured yet: it waits for a reply
        self.assertEqual(self.ask(0)[1]["result"]["windows"], 35)    # stopped before the first window: the last result stays
        self.ask(64)
        now["done"] = 12
        self.assertEqual(self.ask(0)[1]["result"]["windows"], 12)


class Command(unittest.TestCase):
    """ProcessEngine.set_command over its queue."""

    def engine(self, *answers):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.sleep_lock, engine.asleep = threading.RLock(), False
        engine._run = EngineRun(ended=False)
        engine.set_q.put("OK stale 1\n")
        engine.sent = []
        engine.alive = lambda: True

        def send(line):
            engine.sent.append(line)
            for answer in answers:
                engine.set_q.put(answer)
        engine._send = send
        return engine

    def test_the_answer_and_the_refusals(self):
        engine = self.engine("OK adapt-every 8\n")
        self.assertEqual(engine.set_command("SET adapt-every 8"), "OK adapt-every 8")
        self.assertEqual(engine.sent, ["SET adapt-every 8"])
        with self.assertRaisesRegex(ValueError, "expects 1..64"):
            self.engine("ERR SET: adapt-every: expects 1..64\n").set_command("SET adapt-every 0")
        with self.assertRaises(EngineDied):
            self.engine(None).set_command("SET")
        with self.assertRaises(TimeoutError):
            self.engine().set_command("SET", timeout=0.05)
        engine = self.engine("PEER state=lent card=GPU-1 vram_free_mib=15440\n")
        self.assertEqual((engine.peer("LEND"), engine.sent), ({"state": "lent", "card": "GPU-1", "vram_free_mib": "15440"}, ["PEER LEND"]))
        with self.assertRaisesRegex(ValueError, "^not while a request runs$"):
            self.engine("ERR PEER: not while a request runs\n").peer("LEND")
        engine = self.engine("OK x 1\n")
        engine.asleep = True
        with self.assertRaisesRegex(ValueError, "asleep"):
            engine.set_command("SET x 1")
        self.assertEqual(engine.sent, [])

    def test_several_are_under_way_and_a_late_answer_is_not_the_next_ones(self):
        engine, got = self.engine(), {}
        with self.assertRaises(TimeoutError):
            engine.set_command("EXPERTS", timeout=0.05)             # its answer is still to come
        asks = [threading.Thread(target=lambda line=line: got.update({line: engine.set_command(line, timeout=10)})) for line in ("SET", "SET x 1")]
        for n, ask in enumerate(asks):
            ask.start()
            while len(engine.sent) < n + 2:                         # the second is sent while the first waits
                ask.join(0.01)
        for line in ('{"layers":0}\n', '{"settings":[]}\n', "OK x 1\n"):
            engine.set_q.put(line)
        for ask in asks:
            ask.join(10)
        self.assertEqual(got, {"SET": '{"settings":[]}', "SET x 1": "OK x 1"})
        engine._send = lambda line: (_ for _ in ()).throw(EngineDied("gone"))
        self.assertRaises(EngineDied, engine.set_command, "SET")
        engine._send = lambda line: engine.set_q.put("OK y 2\n")
        self.assertEqual(engine.set_command("SET y 2", timeout=1), "OK y 2")      # the line that was not sent has no answer to come
        engine.set_q.put(None)
        self.assertRaises(EngineDied, engine.set_command, "SET", 1)

    def test_the_overrides_file_is_beside_the_config(self):
        self.assertEqual(settings_path_of("/r/serve.json"), "/r/serve.settings.json")
        self.assertEqual(settings_path_of("/r/serve.json", "Qwen 3.8"), "/r/serve.settings.qwen3.8.json")
        self.assertIsNone(settings_path_of(None))


if __name__ == "__main__":
    unittest.main()
