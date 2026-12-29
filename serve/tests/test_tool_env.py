"""The owner's environment variables (serve/tool_env.py): the store, the routes, what a run sees and what is taken out of what it says. The jail's part needs root and the
installed jail."""
import json
import os
import stat
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import scratch, skill_run, workspace
from serve.api import tools as api
from serve.sandbox import NetSandbox, Sandbox
from serve.system_tools import Tools
from serve.tool_env import Hider
from serve.tool_prompt import ToolSet
from serve.tool_runner import HostRunner
from serve.train.store import Invalid

KEY = "sk/live+12\"34 öß"
READY = Sandbox().problem() is None and NetSandbox().problem() is None


class Env(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory(dir="/var/tmp")
        os.chmod(home.name, 0o711)
        self.addCleanup(home.cleanup)
        self.home, self.path = home.name, home.name + "/serve.tools.sqlite"
        self.tools = Tools(self.path, system=HostRunner(prefix=["env"], home=home.name), net=NetSandbox())
        self.svc = SimpleNamespace(system_tools=self.tools, variants=lambda: [])

    def put(self, **spec):
        return api.change(self.svc, "PUT", "/v1/tools/env", spec)

    def test_routes_and_the_file(self):
        code, got = self.put(name="API_KEY", value=KEY, about="pictures")
        self.assertEqual(code, 200)
        self.assertNotIn("value", got["entries"][0])                                    # a list never holds a hidden value
        self.put(name="REGION", value="eu", hidden=False)
        self.assertEqual([e.get("value") for e in api.get(self.svc, "/v1/tools/env", {})[1]["entries"]], [None, "eu"])
        self.put(name="API_KEY", about="for pictures")                                  # what is not said stays
        self.assertEqual(api.get(self.svc, "/v1/tools/env", {"name": ["API_KEY"]})[1]["value"], KEY)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        self.assertEqual({n: e["value"] for n, e in Tools(self.path).env.items()}, {"API_KEY": KEY, "REGION": "eu"})
        self.assertEqual(api.change(self.svc, "DELETE", "/v1/tools/env", {"name": "API_KEY"})[0], 200)
        self.assertEqual(api.change(self.svc, "DELETE", "/v1/tools/env", {"name": "API_KEY"})[0], 404)
        self.assertEqual(api.get(self.svc, "/v1/tools/env", {"name": ["API_KEY"]})[0], 404)
        self.assertEqual(self.tools.hide(KEY), KEY)

    def test_what_is_refused(self):
        for spec in ({"name": "1A", "value": KEY}, {"name": "LD_PRELOAD", "value": KEY}, {"name": "PATH", "value": KEY}, {"name": "A"}, {"name": "A", "value": "short"},
                     {"name": "A", "value": "a\0bcdefghijk"}, {"name": "A", "value": "x" * 17000}, {"name": "A", "value": KEY, "hidden": 1}, {"name": "A", "value": KEY, "x": 1}, {"value": KEY}, {"name": ["A"], "value": KEY}):
            code, got = self.put(**spec)
            self.assertEqual(code, 400, spec)
            self.assertNotIn(KEY, json.dumps(got, ensure_ascii=False))
        self.put(name="REGION", value="eu", hidden=False)
        with self.assertRaises(Invalid):
            self.tools.set_variable({"name": "REGION", "hidden": True})

    def test_every_usual_form_is_taken_out(self):
        hide = Hider({"K": {"value": KEY, "hidden": True}, "LONG": {"value": KEY + "-more", "hidden": True}, "OPEN": {"value": "eu-west-1", "hidden": False}})
        from urllib.parse import quote, urlencode
        for text in (KEY, json.dumps(KEY), json.dumps(KEY, ensure_ascii=False), quote(KEY), quote(KEY, safe=""), urlencode({"key": KEY})):
            self.assertIn("[K hidden]", hide(f"a {text} b"), text)
            self.assertNotIn("live", hide(text))
        self.assertEqual(hide({KEY: [KEY + "-more", 1, None, "eu-west-1"]}), {"[K hidden]": ["[LONG hidden]", 1, None, "eu-west-1"]})

    def test_a_system_tool_has_them_and_its_answer_does_not(self):
        self.put(name="API_KEY", value=KEY)
        got = self.tools.try_it({"kind": "system", "env": ["API_KEY"], "code": "import os\ndef run():\n    print('log', os.environ['API_KEY'])\n    return {'same': os.environ['API_KEY'] == %r, 'sh': sh('printf %%s \"$API_KEY\"').out}" % KEY}, None)
        self.assertEqual((got["result"], got["stdout"]), ({"same": True, "sh": "[API_KEY hidden]"}, "log [API_KEY hidden]"))
        got = self.tools.try_it({"kind": "system", "env": ["API_KEY"], "code": "import os\ndef run():\n    raise ValueError(os.environ['API_KEY'])"}, None)
        self.assertNotIn("live", json.dumps(got))

    def test_only_what_is_picked_and_who_picks(self):
        self.put(name="API_KEY", value=KEY)
        self.put(name="OTHER", value="another-value")
        code = "import os\ndef run():\n    return sorted(set(os.environ) & {'API_KEY', 'OTHER'})"
        self.assertEqual(self.tools.try_it({"kind": "system", "code": code}, None)["result"], [])
        self.assertEqual(self.tools.try_it({"kind": "system", "code": code, "env": ["OTHER"]}, None)["result"], ["OTHER"])
        got = self.tools.try_it({"kind": "system", "env": ["GONE"], "code": "import os\ndef run():\n    return os.environ['GONE']"}, None)
        self.assertIn("GONE: not set, the user has to add it under Environment", got["error"])
        for env in (["PATH"], ["A", "A"], "API_KEY", [1], ["a b"]):
            with self.assertRaises(Invalid):
                self.tools.try_it({"kind": "system", "code": code, "env": env}, None)
        spec = {"label": "Pictures", "kind": "system", "description": "Makes one.", "code": code, "params": [], "env": ["API_KEY"]}
        self.tools.save("internal_pic", spec)
        self.assertEqual(api.change(self.svc, "PUT", "/v1/tools/workspace", {"env": ["OTHER"]})[1]["tool"]["env"], ["OTHER"])
        self.svc.skills = SimpleNamespace(entries=lambda: [{"id": "pic", "name": "pic", "env": ["API_KEY"]}, {"id": "old"}])
        used = {e["name"]: [(u["kind"], u["id"]) for u in e["used_by"]] for e in api.get(self.svc, "/v1/tools/env", {})[1]["entries"]}
        self.assertEqual(used, {"API_KEY": [("tool", "internal_pic"), ("skill", "pic")], "OTHER": [("folder", "workspace")]})
        again = Tools(self.path)
        self.assertEqual((again.own["internal_pic"]["env"], again.settings["work_env"]), (["API_KEY"], ["OTHER"]))

    @unittest.skipUnless(READY, "needs root and the installed jail")
    def test_python_node_and_bash_of_a_skill_and_the_working_folder(self):
        self.put(name="API_KEY", value=KEY)
        self.put(name="REGION", value="eu", hidden=False)
        files = {"a.py": "import os\nprint(len(os.environ['API_KEY']), os.environ['API_KEY'], os.environ['REGION'])", "a.mjs": "console.log(process.env.API_KEY.length, process.env.API_KEY, process.env.REGION)"}
        box, want = Sandbox(), f"{len(KEY)} [API_KEY hidden] eu\n"
        for kind, command, out in (("sandbox", "python a.py", want), ("net", "python a.py && node a.mjs", want * 2)):
            got = skill_run.execute(self.tools, box, {"id": "s", "run": kind, "timeout_s": 60, "env": ["API_KEY", "REGION"]}, files, command)
            self.assertEqual((got["output"], got["error"]), (out, None))
        seen = []                                                                       # while it runs nothing in the list of processes shows the value

        def look(stop):
            while not stop.wait(0.05):
                for p in Path("/proc").glob("[0-9]*/cmdline"):
                    try:
                        data = p.read_bytes()
                    except OSError:
                        continue
                    seen.append(b"sk/live" in data)
        stop = threading.Event()
        t = threading.Thread(target=look, args=(stop,))
        t.start()
        skill_run.execute(self.tools, box, {"id": "s", "run": "sandbox", "timeout_s": 60, "env": ["API_KEY"]}, {}, "sleep 1")
        stop.set()
        t.join()
        self.assertTrue(seen)
        self.assertFalse(any(seen))

    @unittest.skipUnless(READY, "needs root and the installed jail")
    def test_a_file_with_a_key_is_read_and_given_without_it(self):
        self.put(name="API_KEY", value=KEY)
        root = self.home + "/work"
        os.mkdir(root)
        Path(root, "c.env").write_text("KEY=" + KEY + "\n")
        given = {}
        row, text = workspace.send(root, "c.env", given, self.tools.hide)
        self.assertIn("KEY=[API_KEY hidden]", text)
        (told,), _ = workspace.seen([{"role": "assistant", "content": text}], given)
        self.assertIn("/tmp/c.env", told[workspace.AFTER][0])


if __name__ == "__main__":
    unittest.main()
