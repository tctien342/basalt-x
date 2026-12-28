"""The file of a model fetched before the change to it (serve/model_fetch.py), from a server on this machine in place of huggingface.co."""
import errno
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import model_fetch
from serve.model_fetch import Fetch, parse_source

DATA = os.urandom(3 << 20)
SOURCE = {"repo": "o/r", "revision": "a" * 40, "file": "m.basalt", "bytes": len(DATA), "sha256": hashlib.sha256(DATA).hexdigest()}


class Hub:
    """Gives DATA from the byte that is asked for. `cut`: the bytes each connection gives before it breaks, `status`: refuse, `gate`: wait in the middle of the file."""

    def __init__(self, test):
        self.data, self.cut, self.status, self.asked, self.gate = DATA, None, None, [], None
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                hub.asked.append(self.headers.get("Range"))
                if hub.status:
                    return self.send_error(hub.status)
                at = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                self.send_response(206 if at else 200)
                if at:
                    self.send_header("Content-Range", f"bytes {at}-{len(hub.data) - 1}/{len(hub.data)}")
                self.send_header("Content-Length", str(len(hub.data) - at))
                self.end_headers()
                rest = hub.data[at:] if hub.cut is None else hub.data[at:at + hub.cut]
                half = len(rest) // 2 if hub.gate else len(rest)
                try:
                    self.wfile.write(rest[:half])
                    if hub.gate:
                        hub.gate.wait(10)
                        self.wfile.write(rest[half:])
                except OSError:
                    pass
                self.close_connection = True
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{server.server_address[1]}/file"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        test.addCleanup(server.server_close)
        test.addCleanup(server.shutdown)


def until(what, seconds=10):
    end = time.monotonic() + seconds
    while not what():
        if time.monotonic() > end:
            raise AssertionError("it did not come")
        time.sleep(0.01)


class Fetching(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir, self.hub, self.came = Path(tmp.name), Hub(self), []
        self.file, self.part, self.kept = self.dir / "new" / "m.basalt", self.dir / "new" / "m.basalt.part", self.dir / "c.fetch.json"
        for name, value in (("url_of", lambda source: self.hub.url), ("WAIT_S", 0.01), ("TRIES", 3), ("RESERVE", 0)):
            p = mock.patch.object(model_fetch, name, value)
            p.start()
            self.addCleanup(p.stop)

    def fetch(self, **source):
        return Fetch(str(self.kept), {"M": (str(self.file), {**SOURCE, **source}), "Here": (str(self.dir / "here"), None)}, self.came.append)

    def run_one(self, f):
        self.assertIsNone(f.start("M"))
        until(lambda: f.name is None)
        return f.get()

    def test_a_whole_file_gets_its_name_and_nothing_is_left(self):
        f = self.fetch()
        self.assertEqual((f.get(), self.hub.asked), (None, []))             # nothing before it is chosen
        self.assertIsNone(self.run_one(f))
        until(lambda: self.came)
        self.assertEqual((self.file.read_bytes(), self.came, self.part.exists(), self.kept.exists()), (DATA, ["M"], False, False))

    def test_a_connection_that_breaks_goes_on_where_it_was(self):
        self.hub.cut = 1 << 20
        self.assertIsNone(self.run_one(self.fetch()))
        self.assertEqual(self.file.read_bytes(), DATA)
        self.assertEqual(self.hub.asked, [None, f"bytes={1 << 20}-", f"bytes={2 << 20}-"])

    def test_a_restart_in_the_middle_goes_on_by_itself(self):
        self.part.parent.mkdir()
        self.part.write_bytes(DATA[:1_234_567])
        self.kept.write_text('{"model": "M"}')
        f = self.fetch()
        f.resume()
        until(lambda: self.came)
        self.assertEqual((self.file.read_bytes(), self.hub.asked), (DATA, ["bytes=1234567-"]))

    def test_a_bad_sum_leaves_nothing_and_says_so(self):
        got = self.run_one(self.fetch(sha256="0" * 64))
        self.assertEqual((got["phase"], got["have"], self.part.exists(), self.file.exists(), self.came), ("failed", 0, False, False, []))
        self.assertIn("sha256", got["why"])

    def test_a_part_that_was_damaged_is_found_by_the_sum(self):
        self.part.parent.mkdir()
        self.part.write_bytes(b"x" * 1000)
        self.assertIn("sha256", self.run_one(self.fetch())["why"])
        self.assertFalse(self.part.exists())

    def test_no_network_is_given_up_with_what_is_there_and_can_go_on(self):
        self.hub.cut = 1 << 20
        f = self.fetch()
        real, calls = model_fetch.hf.urlopen, []

        def once(*a, **k):
            calls.append(1)
            if len(calls) > 1:
                raise ConnectionResetError("gone")
            return real(*a, **k)
        with mock.patch.object(model_fetch.hf, "urlopen", once):
            got = self.run_one(f)
        self.assertEqual((got["phase"], got["have"], len(calls)), ("failed", 1 << 20, 4))
        self.assertIn("could not be reached", got["why"])
        self.assertEqual(self.fetch().get(), got)                           # a restart does not forget it, nor begin by itself
        again = self.fetch()
        again.resume()
        self.assertIsNone(again.name)
        self.assertIsNone(self.run_one(f))
        self.assertEqual(self.file.read_bytes(), DATA)

    def test_a_refusal_is_said_at_once(self):
        self.hub.status = 403
        self.assertIn("terms", self.run_one(self.fetch())["why"])
        self.assertEqual(len(self.hub.asked), 1)

    def test_a_file_of_another_size_is_not_fetched(self):
        self.assertIn("the config file says", self.run_one(self.fetch(bytes=len(DATA) + 1))["why"])

    def test_no_room(self):
        f = self.fetch()
        with mock.patch.object(model_fetch.shutil, "disk_usage", return_value=SimpleNamespace(free=len(DATA) - 1)):
            self.assertIn("not enough room", f.start("M"))
        self.assertEqual((f.get(), self.hub.asked, self.kept.exists()), (None, [], False))
        with mock.patch.object(model_fetch, "SYNC", 1 << 20), mock.patch.object(Fetch, "free", side_effect=[len(DATA), -1]):      # it filled up meanwhile
            got = self.run_one(f)
        self.assertIn("nearly full", got["why"])
        self.assertGreater(got["have"], 0)

    def test_a_disk_that_is_full_is_said_and_the_part_can_be_deleted(self):
        f = self.fetch()
        with mock.patch.object(model_fetch.os, "fsync", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            got = self.run_one(f)
        self.assertEqual((got["phase"], got["have"], got["why"]), ("failed", len(DATA), "the file could not be written: No space left on device"))
        f.discard()
        self.assertEqual((f.get(), self.part.exists(), self.kept.exists()), (None, False, False))

    def test_a_cancel_ends_it_and_deletes_the_part(self):
        self.hub.gate = threading.Event()
        self.addCleanup(self.hub.gate.set)
        f = self.fetch()
        self.assertIsNone(f.start("M"))
        until(lambda: f.have)
        self.assertEqual((f.get()["phase"], f.start("M")), ("fetching", None))
        f.stop.set()
        self.assertEqual(f.get()["phase"], "stopping")
        self.hub.gate.set()
        f.discard()
        until(lambda: f.name is None)
        self.assertEqual((f.get(), self.part.exists(), self.kept.exists(), self.file.exists(), self.came), (None, False, False, False, []))

    def test_two_servers_do_not_write_one_file(self):
        import fcntl
        self.part.parent.mkdir()
        with open(self.part, "ab") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            f = self.fetch()
            self.assertIn("another server", self.run_one(f)["why"])
            f.discard()
            self.assertEqual((f.get(), self.part.exists()), (None, True))

    def test_the_rate_is_kept(self):
        with mock.patch.object(model_fetch, "RATE", 6 << 20):
            began = time.monotonic()
            self.assertIsNone(self.run_one(self.fetch()))
        self.assertGreater(time.monotonic() - began, 0.4)


class Sources(unittest.TestCase):
    def test_only_a_fixed_file_on_the_hub(self):
        self.assertEqual(parse_source("m", SOURCE), SOURCE)
        self.assertEqual(model_fetch.url_of(SOURCE), f"https://huggingface.co/o/r/resolve/{'a' * 40}/m.basalt")
        for wrong in ({"repo": "https://x/y"}, {"revision": "main"}, {"file": "../m"}, {"file": "a/../m"}, {"sha256": "A" * 64}, {"bytes": "1"}, {"bytes": 0}, {"url": "x"}, {"arch": 1}):
            with self.assertRaises(ValueError, msg=json.dumps(wrong)):
                parse_source("m", {**SOURCE, **wrong})
        with self.assertRaises(ValueError):
            parse_source("m", {k: v for k, v in SOURCE.items() if k != "sha256"})


if __name__ == "__main__":
    unittest.main()
