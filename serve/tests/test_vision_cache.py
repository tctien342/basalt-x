"""The encoded-image cache on the sidecar and `--vision dynamic` paths."""
import hashlib
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import vision
from serve.engine.errors import EngineDied
from serve.engine.vision import AdaptiveVision, EngineVision, Vision

SVE = b"sve"
BUDGET = 64 * len(SVE)


class Eng:
    def encode_images(self, jobs):
        for _, out in jobs:
            out.write_bytes(SVE)
        return ["OK 7 2 2 5"] * len(jobs)


class RecordingEng(Eng):
    """The engine path's fake, keeping the names of the scratch files it is handed."""

    def __init__(self, seen: list):
        self.seen = seen

    def encode_images(self, jobs):
        self.seen.extend(img.name for img, _ in jobs)
        return super().encode_images(jobs)


def sidecar():
    v = Vision({"vision_bin": "unused", "model": "unused"}, start=False)

    def enc(img, out):
        out.write_bytes(SVE)
        return "OK 7 2 2 5"
    v._enc = enc
    return v


def dynamic():
    v = EngineVision({})
    v.attach(Eng())
    return v


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()[:32]


def blobs(names):
    return [n.encode() for n in names]


PATHS = {"sidecar": sidecar, "dynamic": dynamic}


class VisionCache(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(vision, "VISION_CACHE_BYTES", BUDGET)
        p.start()
        self.addCleanup(p.stop)

    def each_path(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                try:
                    yield v
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def readable(self, v, names):
        combined, counts = v.encode(blobs(names))
        return combined.read_bytes() == SVE * len(names) and counts == [7] * len(names)

    def test_a_scratch_file_the_encoder_still_holds_does_not_fail_the_request(self):
        # Windows refuses the unlink while the encoder has the image open (WinError 32): the file is scratch, so the
        # request carries on instead of dying as a dropped connection
        real_unlink = Path.unlink

        def held(self, missing_ok=False):
            if self.suffix == ".img":
                raise PermissionError(13, "the file is in use", str(self))
            return real_unlink(self, missing_ok=missing_ok)

        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                try:
                    with mock.patch.object(Path, "unlink", held):
                        self.assertTrue(self.readable(v, ["a"]))
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_each_attempt_writes_scratch_files_of_its_own(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                seen = []
                if isinstance(v, EngineVision):
                    v.engine = RecordingEng(seen)
                else:
                    def enc(img, out, seen=seen):
                        seen.append(img.name)
                        out.write_bytes(SVE)
                        return "OK 7 2 2 5"
                    v._enc = enc
                try:
                    self.assertTrue(self.readable(v, ["a"]))
                    v.cache.clear()
                    v.cache_bytes = 0                    # the same image encoded again: a second attempt
                    self.assertTrue(self.readable(v, ["a"]))
                    self.assertEqual(len(set(seen)), 2, seen)
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_a_video_scratch_file_the_encoder_still_holds_does_not_fail_the_request(self):
        # the same on the video path, which also encodes into a name of its own and publishes the result whole
        seen = []

        def encv(video, out, words):
            seen.append((video.name, out.name))
            out.write_bytes(SVE)
            return "OK 3 3 2 12 0.3,1.5,2.4"

        real_unlink = Path.unlink

        def held(self, missing_ok=False):
            if self.suffix == ".vid":
                raise PermissionError(13, "the file is in use", str(self))
            return real_unlink(self, missing_ok=missing_ok)

        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                v._encv = encv
                try:
                    with mock.patch.object(Path, "unlink", held):
                        combined, rows = v.encode_media([("video", b"clip", {})])
                    self.assertEqual(combined.read_bytes(), SVE)
                    self.assertTrue(seen[-1][0].endswith(".vid") and seen[-1][1].endswith(".part"), seen)
                    self.assertFalse(list(v.dir.glob("*.part")))
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_a_request_with_more_images_than_fit(self):
        for v in self.each_path():
            images = [f"a{i}" for i in range(80)]
            for _ in range(3):
                self.assertTrue(self.readable(v, images))
            self.assertLessEqual(len(v.cache), 64)

    def test_one_chat_past_the_old_cap(self):
        for v in self.each_path():
            history = []
            for turn in range(1, 67):
                history.append(f"c{turn}")
                self.assertTrue(self.readable(v, history), f"turn {turn}")

    def test_one_chat_does_not_break_another(self):
        for v in self.each_path():
            chats = {c: [] for c in range(8)}
            for c, history in chats.items():
                for n in range(8):
                    history.append(f"chat{c}-{n}")
                    self.assertTrue(self.readable(v, history))
            chats[0].append("chat0-new")
            self.assertTrue(self.readable(v, chats[0]))
            self.assertTrue(self.readable(v, chats[1]))

    def test_least_recently_used_goes_first(self):
        for v in self.each_path():
            for images in ([f"i{n}" for n in range(64)], ["i0"], ["new"]):
                v.encode(blobs(images))
            self.assertIn(key("i0"), v.cache)
            self.assertNotIn(key("i1"), v.cache)
            self.assertFalse((v.dir / f"{key('i1')}.sve").exists())

    def test_the_budget_is_bytes(self):
        for v in self.each_path():
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 10 * len(SVE)):
                v.encode(blobs(f"i{n}" for n in range(30)))
                self.assertEqual(len(v.cache), 10)
                self.assertEqual(sum(path.stat().st_size for path, _, _ in v.cache.values()), 10 * len(SVE))
                self.assertEqual(v.cache_bytes, 10 * len(SVE))
                self.assertEqual(len([p for p in v.dir.glob("*.sve") if not p.name.startswith("req-")]), 10)

    def test_concurrent_requests_with_overlapping_images(self):
        # A pauses between encoding its images and copying them while B, sharing some, fills the cache twice over
        for v in self.each_path():
            a_images = [f"a{i}" for i in range(10)]
            b_images = a_images[5:] + [f"b{i}" for i in range(128)]
            done = {}
            holding, b_done = threading.Event(), threading.Event()
            encode_pinned = v._encode_pinned

            def pausing(sources, pins):
                encoded = encode_pinned(sources, pins)
                if sources[0] == b"a0":                 # request A's images
                    holding.set()
                    b_done.wait(30)
                return encoded
            v._encode_pinned = pausing

            def request_a():
                done["a"] = self.readable(v, a_images)

            def request_b():
                holding.wait(30)
                done["b"] = self.readable(v, b_images)
                b_done.set()

            threads = [threading.Thread(target=request_a), threading.Thread(target=request_b)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            self.assertEqual(done, {"a": True, "b": True})
            self.assertEqual(v.pinned, {})
            self.assertLessEqual(len(v.cache), 64)


    def test_a_failed_write_leaves_no_combined_file(self):
        for v in self.each_path():
            encode_pinned = v._encode_pinned

            def vanishing(sources, pins):
                encoded = encode_pinned(sources, pins)
                encoded[-1][0].unlink()                 # a cached file gone before the copy
                return encoded
            v._encode_pinned = vanishing
            with self.assertRaises(FileNotFoundError):
                v.encode(blobs(["a", "b"]))
            self.assertEqual(list(v.dir.glob("req-*.sve")), [])
            self.assertEqual(v.pinned, {})



class WorkDirectory(unittest.TestCase):
    def test_idle_unload_keeps_embeddings_and_close_removes_only_owned_directory(self):
        with tempfile.TemporaryDirectory() as persistent:
            persistent = Path(persistent)
            (persistent / "cache.sve").write_bytes(SVE)
            for worker in (Vision, AdaptiveVision, EngineVision):
                with self.subTest(worker=worker):
                    cfg = {"vision_bin": "unused", "model": "unused"}
                    v = worker(cfg) if worker is EngineVision else worker(cfg, start=False)
                    work = v.dir
                    self.addCleanup(shutil.rmtree, work, ignore_errors=True)
                    (work / "local.sve").write_bytes(SVE)
                    v.unload()
                    self.assertEqual((work / "local.sve").read_bytes(), SVE)
                    v.dir = persistent
                    v.close()
                    v.close()
                    self.assertFalse(work.exists())
                    self.assertEqual((persistent / "cache.sve").read_bytes(), SVE)

    def test_close_keeps_encoded_files_until_assembly_releases_them(self):
        v = dynamic()
        work = v.dir
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        encoded = threading.Event()
        resume = threading.Event()
        completed = []
        original = v._encode_pinned

        def pause(images, pins):
            rows = original(images, pins)
            encoded.set()
            if not resume.wait(5):
                raise RuntimeError("fixture assembly did not resume")
            self.assertTrue(rows[0][0].is_file())
            return rows

        v._encode_pinned = pause
        def consume():
            try:
                v.encode([b"image"])
            except EngineDied as error:
                completed.append(str(error))

        producer = threading.Thread(target=consume, daemon=True)
        closer = threading.Thread(target=v.close, daemon=True)
        producer.start()
        try:
            self.assertTrue(encoded.wait(5))
            closer.start()
            with v._work_cv:
                self.assertTrue(v._work_cv.wait_for(lambda: v._closing, timeout=5))
                self.assertTrue(work.exists())
            self.assertTrue(closer.is_alive())
        finally:
            resume.set()
            producer.join(5)
            if closer.ident is not None:
                closer.join(5)
        self.assertEqual(completed, ["the server is stopping"])
        self.assertFalse(work.exists())

    def test_a_failed_sidecar_start_releases_the_owned_directory(self):
        with tempfile.TemporaryDirectory() as parent:
            work = Path(parent) / "sidecar"
            work.mkdir()
            with mock.patch.object(vision.tempfile, "mkdtemp", return_value=str(work)), \
                 mock.patch.object(Vision, "_start", side_effect=RuntimeError("startup failed")):
                with self.assertRaisesRegex(RuntimeError, "startup failed"):
                    Vision({"vision_bin": "unused", "model": "unused"})
            self.assertFalse(work.exists())


if __name__ == "__main__":
    unittest.main()
