"""A change between two packs of one model over the real server, its real start checks and a scripted engine (serve/model_choice.py, serve/server.py put_pack)."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import ROOT
from serve.tests._fake_batch import FAKE_BATCH, SPECIALS_OF
from serve.tests.support import free_port

sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelWriter  # noqa: E402

# what the server asks a binary before it starts it, then the batch engine; it answers with its pack's name, and fills the kept experts as it loads
ENGINE = f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1]
if args == ["--list-flags"]:
    print("--model --max-running --resident-keep --gpu --gpu-mode --gpu-share --conversation-cache-dir --grammar --lora-lazy --gap-warnings --spec"); sys.exit()
if args == ["--version"]:
    print("v0.0.1"); sys.exit()
if "--gpu-plan" in args:
    print(json.dumps({{"devices": "0", "cards": [{{"smi": -1}}], "mode": "single", "kv": ["int8"]}})); sys.exit()
pack, keep = os.path.basename(flag("--model")).split(".")[0], flag("--resident-keep")
open(os.environ["STARTS"], "a").write(json.dumps([pack, os.path.exists(keep) and open(keep).read(), args]) + "\\n")
open(keep, "w").write(pack)
if os.path.exists(os.environ["STARTS"] + ".broken-" + pack):
    print("basalt: error: no memory for " + pack, file=sys.stderr, flush=True); sys.exit(1)
print("the engine of " + pack, file=sys.stderr, flush=True)
"""
STEP = "STEP = 0.02"


def byte_vocab() -> dict[str, int]:
    """GPT-2's spelling of the 256 bytes, each its own token, then the control tokens: the ids of the scripted engine."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = iter(range(256, 512))
    return {chr(b if b in plain else next(rest)): b for b in range(256)} | {s: 256 + i for i, s in enumerate(SPECIALS_OF)}


@unittest.skipUnless(sys.platform.startswith("linux"), "the scripted engine is a program with a #! line")
class PackChange(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = d = Path(tmp.name)
        vocab = byte_vocab()
        vocab["ĀĀ"] = len(vocab)                # the one merge a vocabulary needs: two zero bytes
        for name, temp in (("one", 0.5), ("two", 0.25)):
            w = ModelWriter(str(d / f"{name}.basalt"))
            w.add_bytes("meta", json.dumps({"name": name, "gguf_kv": {"general.sampling.temp": temp}}).encode())
            for file, data in {"vocab.json": json.dumps(vocab).encode(), "merges.txt": "Ā Ā".encode(),
                               "token_type.json": json.dumps([1] * 256 + [3] * len(SPECIALS_OF) + [1]).encode()}.items():
                w.add_bytes("tokenizer/" + file, data)
            w.close()
        self.assertIn(STEP, FAKE_BATCH)
        (d / "basalt").write_text(ENGINE + FAKE_BATCH.replace(STEP, "STEP = 0.05").replace('b"done."', "pack.encode()").replace('b"ok, done."', 'b"ok, " + pack.encode()'))
        (d / "basalt").chmod(0o755)
        self.keep, self.port = d / "experts", free_port()
        (d / "c.json").write_text(json.dumps({"version": 2, "server": {"model-choice": True, "totals-file": str(d / "totals.json")}, "models": [
            {"model": f"{n}.basalt", "alias": "M", "name": n.title(), "about": f"the pack {n}", "vision": "off", "max-running": 2, "resident-keep": str(self.keep)} for n in ("one", "two")]}))
        self.p = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine-bin", str(d / "basalt"), "--config", str(d / "c.json"), "--port", str(self.port)], cwd=ROOT,
                                  env={**os.environ, "PYTHONPATH": str(ROOT), "HOME": str(d), "XDG_CACHE_HOME": str(d / "cache"), "STARTS": str(d / "starts")},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.p.stdout.close)
        self.addCleanup(self.p.wait)
        self.addCleanup(self.p.terminate)
        self.log = []
        threading.Thread(target=lambda: self.log.extend(self.p.stdout), daemon=True).start()
        self.until(lambda: self.ask("/health")["loaded"])

    def open(self, path, body=None):
        return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(),
                                                             {"Content-Type": "application/json"}), timeout=30)

    def ask(self, path, body=None):
        try:
            with self.open(path, body) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise OSError(f"{e.code} {e.read().decode()}") from None

    def until(self, what):
        end = time.time() + 25
        while time.time() < end and self.p.poll() is None:
            try:
                if got := what():
                    return got
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        self.fail("".join(self.log)[-4000:])

    def chat(self, text="hi", **more):
        return {"model": "M", "messages": [{"role": "user", "content": text}], "max_tokens": 90, "reasoning_effort": "none", **more}

    def said(self, text="hi"):
        return self.ask("/v1/chat/completions", self.chat(text))["choices"][0]["message"]["content"]

    def starts(self):
        return [json.loads(x) for x in (self.dir / "starts").read_text().splitlines()]

    def settled(self, model):
        return self.until(lambda: (g := self.ask("/v1/model-choice"))["model"] == model and not g["switching"] and self.ask("/health")["loaded"] and g)

    def test_a_stream_ends_a_request_waits_and_the_server_is_the_same(self):
        self.assertEqual(self.said(), "ok, one")
        stream = self.open("/v1/chat/completions", self.chat("LONGREPLY", stream=True))
        first = stream.readline()
        self.assertTrue(first.startswith(b"data"))
        self.ask("/v1/model-choice", {"model": "Two"})
        self.until(lambda: self.ask("/v1/model-choice")["switching"]["phase"] == "waiting")
        waited = []
        t = threading.Thread(target=lambda: waited.append(self.said()))
        t.start()
        rest = stream.read().decode()                       # the running answer ends as if nothing was
        self.assertIn("[DONE]", rest)
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in map(json.loads, [x[6:] for x in (first.decode() + rest).splitlines() if x.startswith("data: {")]) if c["choices"])
        self.assertEqual(text, "ok, " + "la " * 15 + "one")
        t.join(30)
        self.assertEqual(waited, ["ok, two"])
        got = self.settled("Two")
        self.assertIsNone(got["failed"])
        self.assertGreater(got["models"][1]["took"], 0)
        self.assertEqual([(m["about"], m["waits"]) for m in got["models"]], [("the pack one", True), ("the pack two", False)])
        one, two = self.starts()
        self.assertEqual((one[:2], two[:2]), (["one", False], ["two", False]))      # the first pack's experts were gone before the second engine started
        self.assertEqual((self.keep.read_text(), self.p.poll()), ("two", None))
        self.until(lambda: "the engine of two" in json.dumps(self.ask("/api/logs")))        # the new pack's log is followed
        self.ask("/v1/model-choice", {"model": "One"})
        self.settled("One")
        self.assertEqual((self.said(), [s[0] for s in self.starts()], self.keep.read_text()), ("ok, one", ["one", "two", "one"], "one"))

    def test_a_pack_that_does_not_start_leaves_the_requests_to_the_one_before(self):
        (self.dir / "starts.broken-two").touch()
        self.ask("/v1/model-choice", {"model": "Two"})
        self.assertEqual(self.said(), "ok, one")
        got = self.settled("One")
        self.assertIn("no memory for two", got["failed"]["why"])
        self.assertEqual([s[:2] for s in self.starts() if s[0] == "one"], [["one", False]] * 2)
        self.assertIsNone(self.p.poll())


if __name__ == "__main__":
    unittest.main()
