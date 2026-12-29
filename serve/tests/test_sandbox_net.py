"""The sandbox with network (serve/sandbox.py NetSandbox): what its command line gives and hides, and that own tools and skills reach it. The runs need root and the installed jail."""
import http.server
import os
import tempfile
import threading
import unittest

from serve import skill_run
from serve.sandbox import KIT, NetSandbox, Sandbox
from serve.system_tools import KEEPS, LIMITS, Tools

READY = NetSandbox().problem() is None
TOOL = {**KEEPS, **dict.fromkeys(LIMITS)}


class NetSandboxTest(unittest.TestCase):
    def test_only_this_jail_shares_the_network_also_with_limits_of_its_own(self):
        self.assertNotIn("--share-net", Sandbox()._argv(3, None))
        box = NetSandbox().limited(256, 1)
        self.assertIsInstance(box, NetSandbox)
        self.assertIn("--share-net", box._argv(3, None))
        self.assertEqual((box.mem_mib, box.tmp_mib), (256, 512))

    def test_a_server_without_it_says_so(self):
        self.assertIn("network", Tools().why_not("net", None))
        self.assertFalse(Tools().run(None, {**TOOL, "kind": "net", "code": "def run(): return 1"}, {}, None)["ok"])

    @unittest.skipUnless(READY, "needs root and the jail")
    def test_a_tool_and_a_skill_reach_a_server_and_no_file(self):
        class Hello(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"hello")

            def log_message(self, *_):
                pass
        site = http.server.HTTPServer(("127.0.0.1", 0), Hello)
        threading.Thread(target=site.serve_forever, daemon=True).start()
        self.addCleanup(site.server_close)
        self.addCleanup(site.shutdown)
        tools, address = Tools(net=NetSandbox()), f"http://127.0.0.1:{site.server_port}"
        with tempfile.NamedTemporaryFile(dir="/var/tmp") as secret:
            os.chmod(secret.name, 0o644)
            code = "import os, urllib.request\ndef run(url, path): return [urllib.request.urlopen(url, timeout=5).read().decode(), os.path.exists(path), sh('echo $((1+1))').out.strip()]"
            got = tools.run(None, {**TOOL, "kind": "net", "code": code}, {"url": address, "path": secret.name}, None)
        self.assertEqual((got["error"], got["result"]), (None, ["hello", False, "2"]))
        ran = skill_run.execute(tools, None, {"run": "net"}, {"go.py": "import sys, urllib.request\nprint(urllib.request.urlopen(sys.argv[1], timeout=5).read().decode())"}, f"python go.py {address}")
        self.assertEqual((ran["error"], ran["output"]), (None, "hello\n"))

    @unittest.skipUnless(READY and os.path.exists(KIT), "needs root, the jail and the kit")
    def test_its_programs_start(self):
        got = Tools(net=NetSandbox()).run(None, {**TOOL, "kind": "net", "memory_mib": 1024, "code": "def run():\n    import numpy, requests\n    return [sh(c + ' --version').code for c in ('node', 'npx', 'bun', 'uv', 'curl', 'git')]"}, {}, None)
        self.assertEqual((got["error"], got["result"]), (None, [0] * 6), got["stdout"])


if __name__ == "__main__":
    unittest.main()
