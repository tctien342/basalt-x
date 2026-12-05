"""HTTP-to-pipe Gate 5 contract; the fake worker is not a native cache test."""
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer


# Extend the stock pipe fixture with the proposed launch acknowledgement and a profile-aware PMATCH.
WORKER = FAKE_BATCH.replace('print(f"READY {ready} stop", flush=True)', '''
if "--ucen-artifact" in args and "--old-worker" not in args:
    print("INFO ucen=1", flush=True)
print(f"READY {ready} stop", flush=True)
''').replace('held_slot = {}', 'profiles = {}\nheld_slot = {}').replace(
    '        pairs = " ".join(f"{match(b, pids)}:{len(held_slot.get(b, []))}" for b in range(fit))', '''
        ucen = "ucen=1" in line.split()[2:]
        matches = [match(b, pids) if profiles.get(b) == ucen else 0 for b in range(fit)]
        log.write(f"MATCH {int(ucen)} {max(matches)}\\n"); log.flush()
        pairs = " ".join(f"{m}:{len(held_slot.get(b, []))}" for b, m in enumerate(matches))''').replace(
    '        max_new = int(f[2] if slot is not None else f[1])', '''
        ucen = "ucen=1" in f[1:-1]
        max_new = int(f[2] if slot is not None else f[1])''').replace(
    '        toks = reply(ids)', '''
        log.write(f"WIRE {f[0]} {slot} {int(ucen)} {len(active)}\\n"); log.flush()
        if slot is not None:
            profiles[slot] = ucen
        toks = reply(ids)
        if ucen:
            toks[0] = ord("U")''')


class UcenBridge(unittest.TestCase):
    def worker(self, *extra):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        script = Path(tmp) / "worker.py"
        script.write_text(f"#!{sys.executable}\n" + WORKER, encoding="utf-8")
        script.chmod(0o700)
        self.log = Path(tmp) / "wire.log"
        self.artifact = str(Path(tmp) / "immutable.ucen")
        return ProcessEngine(str(script), ["--max-running", "2", "--log", str(self.log), *extra,
                                           "--ucen-artifact", self.artifact])

    def test_refuses_worker_that_would_silently_ignore_the_key(self):
        with self.assertRaisesRegex(EngineStartError, "INFO ucen=1"):
            self.worker("--old-worker")

    def test_mixed_routes_share_one_pipe_but_not_prefix_affinity(self):
        engine = self.worker("--continuous", "--share-head", "--multi", "1")
        self.addCleanup(engine.unload)
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(engine, ByteTokenizer(), template, model_name="qwen4")
        # Avoid telemetry in this CPU-only test.
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
        pid = engine.proc.pid

        def complete(name, prompt, *, chat=False):
            # Same client session and prompt; a body field cannot override the model's selector.
            body = {"model": name, "max_tokens": 64, "ucen": int(name == "qwen4")}
            path = "/chat/completions" if chat else "/completions"
            if chat:
                body.update(messages=[{"role": "user", "content": prompt}], reasoning_effort="none")
            else:
                body["prompt"] = prompt
            req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "X-Session-ID": "same"})
            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.load(response)
            self.assertEqual(result["model"], name)
            choice = result["choices"][0]
            return choice["message"]["content"] if chat else choice["text"]

        def events():
            return [line.split() for line in self.log.read_text().splitlines()]

        with urllib.request.urlopen(url + "/models", timeout=10) as response:
            self.assertEqual({row["id"] for row in json.load(response)["data"]}, {"qwen4", "qwen4-ucen"})
        with self.assertRaises(urllib.error.HTTPError) as failure:
            complete("typo-ucen", "same prompt")
        self.assertEqual(failure.exception.code, 404)
        failure.exception.close()

        prefix = "same LONGREPLY prompt"
        self.assertTrue(complete("qwen4", prefix).startswith("ok,"))
        self.assertTrue(complete("qwen4-ucen", prefix + " plus").startswith("Uk,"))
        self.assertIn(["MATCH", "1", "0"], events())   # a base prefix existed, but adapter could not use it
        self.assertTrue(complete("qwen4-ucen", prefix + " plus" + " tail" * 20).startswith("Uk,"))
        self.assertTrue(any(row[:2] == ["MATCH", "1"] and int(row[2]) > 0 for row in events()))
        self.assertTrue(complete("qwen4", prefix + " plus" + " tail" * 20 + " again").startswith("ok,"))

        before = len(events())
        start = threading.Barrier(2)

        def concurrent(name):
            start.wait(timeout=5)
            return complete(name, prefix + " overlap", chat=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            base, adapted = pool.map(concurrent, ("qwen4", "qwen4-ucen"))
        self.assertTrue(base.startswith("ok,"))
        self.assertTrue(adapted.startswith("Uk,"))
        mixed = [row[2:] for row in events()[before:] if row[:2] == ["WIRE", "BGEN"]]
        self.assertEqual({row[1] for row in mixed}, {"0", "1"})
        self.assertEqual(len({row[0] for row in mixed}), 2)
        self.assertTrue(any(row[2] == "1" for row in mixed), mixed)  # other slot active at admission
        self.assertEqual(engine.proc.pid, pid)
