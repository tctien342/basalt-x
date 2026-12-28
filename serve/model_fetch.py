"""The file of a model that is offered but not on the disk, fetched from Hugging Face when the owner chooses it (serve/model_choice.py).

An entry of `models` says where its file comes from: "source": {"repo", "revision": a commit, "file", "bytes", "sha256", "arch"?}. Nothing is asked of the network
before the owner chooses such a model. Then the file grows as `<model>.part` beside its place while the present model goes on serving; it gets its name once its
size and its sha256 are right, so a file with the name is a whole one.

- The disk is the engine's first: RATE bytes a second at most, and what was written leaves the page cache at once (else 100 GB of it would push out what the
  engine has there).
- `RESERVE` bytes of the disk stay free, looked at before and during the fetch.
- The sum is taken of the bytes as they arrive. What an earlier process left is read again for it first, at the same rate.
- The wish is kept in `<config>.fetch.json`, so a restart of the server goes on by itself. Every end but a bad sum leaves the part, and `get` says its size until
  the owner goes on or throws it away (`discard`). Stdlib only."""
from __future__ import annotations

import collections
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
from pathlib import Path

from serve import hf

RATE = 120_000_000              # bytes a second
RESERVE = 20 * 1024 ** 3        # the conversation caches, the logs and the training jobs write there too
CHUNK, SYNC = 1 << 20, 64 << 20
TRIES, WAIT_S = 20, 10.0        # connections in a row that brought nothing before the fetch is given up; between two
PACE_S = 30.0                   # behind the speed that is shown
FIELDS = {"repo": r"[\w.-]{1,96}/[\w.-]{1,96}", "revision": r"[0-9a-f]{40}", "file": r"[\w.-]+(?:/[\w.-]+)*", "sha256": r"[0-9a-f]{64}"}


class Failed(Exception):
    """Why the fetch has ended, for the page."""


def parse_source(where: str, value) -> dict:
    """An entry's `source`; ValueError."""
    if not isinstance(value, dict) or not {*FIELDS, "bytes"} <= set(value) <= {*FIELDS, "bytes", "arch"}:
        raise ValueError(f'{where}: expected {{"repo", "revision", "file", "bytes", "sha256"}} of a file on huggingface.co, and "arch" if you like')
    for key, form in FIELDS.items():
        if not isinstance(value[key], str) or not re.fullmatch(form, value[key]) or ".." in value[key].split("/"):
            raise ValueError(f"{where}.{key}: " + {"revision": "the 40 hex digits of a commit", "sha256": "64 hex digits, lower case"}.get(key, f"not a {key} on huggingface.co"))
    if type(value["bytes"]) is not int or value["bytes"] < 1:
        raise ValueError(f"{where}.bytes: the file's size")
    if not isinstance(value.get("arch", ""), str):
        raise ValueError(f"{where}.arch: the model's architecture")
    return dict(value)


def url_of(source: dict) -> str:
    return f"https://{hf.HOST}/{source['repo']}/resolve/{source['revision']}/{source['file']}"


def size_text(n: float) -> str:
    return f"{n / 1024 ** 3:.1f} GiB"


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


class Fetch:
    """One file at a time. `entries`: {name: (the file's place, its source or None)}; `done(name)` is called once the file is there."""

    def __init__(self, path: str, entries: dict[str, tuple[str, dict | None]], done=lambda name: None):
        self.path, self.entries, self.done = Path(path), entries, done
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread: threading.Thread | None = None
        self.name = self.phase = None                   # what is fetched now; "reading" (what an earlier process left) | "fetching" | "waiting" (for the network)
        self.have, self.why = 0, ""
        self.pace: collections.deque = collections.deque()              # (when, bytes had) of the last PACE_S
        self.kept = self._read()                        # {"model", "failed"?}: the wish, also when it has failed

    def _read(self) -> dict | None:
        try:
            kept = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return kept if isinstance(kept, dict) and self.source(kept.get("model")) else None

    def _keep(self, kept: dict | None) -> None:
        self.kept = kept
        if kept is None:
            self.path.unlink(missing_ok=True)
            return
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(kept), encoding="utf-8")
        os.replace(new, self.path)

    def source(self, name) -> dict | None:
        return self.entries[name][1] if isinstance(name, str) and name in self.entries else None

    def part(self, name: str) -> str:
        return self.entries[name][0] + ".part"

    def missing(self, name: str) -> int:
        """Bytes that are still to come."""
        return max(0, self.source(name)["bytes"] - _size(self.part(name)))

    @staticmethod
    def free(place: str) -> int:
        """What may be written beside `place`: the disk's free room less RESERVE."""
        folder = Path(place).parent
        while not folder.exists():
            folder = folder.parent
        return shutil.disk_usage(folder).free - RESERVE

    # -- what the choice of a model calls --
    def resume(self) -> None:
        """At the start of the server: a fetch that its end cut off goes on."""
        if self.kept and "failed" not in self.kept and not os.path.isfile(self.entries[self.kept["model"]][0]):
            if why := self.start(self.kept["model"]):
                self.kept = {**self.kept, "failed": why}

    def start(self, name: str) -> str | None:
        """Begin or go on; why not, None when it is under way."""
        with self.lock:
            if self.name:
                return None if self.name == name else f"{self.name} is being fetched; cancel that first"
            if self.kept and self.kept["model"] != name and _size(self.part(self.kept["model"])):
                return f"{size_text(_size(self.part(self.kept['model'])))} of {self.kept['model']} are still on the disk; go on with it or delete them first"
            if (need := self.missing(name)) > (free := self.free(self.entries[name][0])):
                return f"not enough room on the disk: {size_text(need)} are needed and {size_text(max(0, free))} can be used, as {size_text(RESERVE)} stay free"
            try:
                self._keep({"model": name})
            except OSError as e:
                return f"nothing can be written beside the config file: {e.strerror or e}"
            self.stop.clear()
            self.pace.clear()
            self.name, self.phase, self.have, self.why = name, "fetching", 0, ""
            self.thread = threading.Thread(target=self._work, args=(name,), name="model-fetch", daemon=True)
            self.thread.start()
        return None

    def discard(self) -> None:
        """The owner's cancel: the fetch ends and what there is of the file goes. One that waits for the network does so when that answers or times out."""
        with self.lock:
            thread = self.thread if self.name else None
            if thread is not None:
                self.stop.set()
            elif self.kept:
                self._drop(self.kept["model"])
        if thread is not None:
            thread.join(3)

    def _drop(self, name: str) -> None:
        with contextlib.suppress(FileNotFoundError), open(self.part(name), "rb+") as f:
            with contextlib.suppress(BlockingIOError):      # another server fetches it: its own
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.unlink(f.name)
        self._keep(None)

    def get(self) -> dict | None:
        """{"model", "phase", "have", "bytes", "per_s", "why"} of the one under way; "phase" "failed" with what is on the disk of one that was given up; None."""
        name, kept, pace = self.name, self.kept, list(self.pace)
        if name:
            per_s = (pace[-1][1] - pace[0][1]) / (pace[-1][0] - pace[0][0]) if len(pace) > 1 and pace[-1][0] > pace[0][0] else None
            return {"model": name, "phase": "stopping" if self.stop.is_set() else self.phase, "have": self.have, "bytes": self.source(name)["bytes"], "per_s": per_s, "why": self.why}
        if kept and "failed" in kept:
            return {"model": kept["model"], "phase": "failed", "have": _size(self.part(kept["model"])), "bytes": self.source(kept["model"])["bytes"], "per_s": None, "why": kept["failed"]}
        return None

    # -- the work --
    def _work(self, name: str) -> None:
        place, source, why = self.entries[name][0], self.source(name), None
        print(f"[server] fetching {name}: {size_text(self.missing(name))} from {hf.HOST}/{source['repo']}", flush=True)
        try:
            os.makedirs(os.path.dirname(place) or ".", exist_ok=True)
            with open(self.part(name), "ab+") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise Failed("another server is fetching the same file") from None
                self._fill(f, place, source)
                if self.stop.is_set():
                    return
                os.replace(f.name, place)
        except Failed as e:
            why = str(e)
        except OSError as e:
            why = f"the file could not be written: {e.strerror or e}"
        finally:
            with self.lock:
                try:
                    if self.stop.is_set():
                        self._drop(name)
                    else:
                        self._keep({"model": name, "failed": why} if why else None)
                except OSError as e:
                    print(f"[server] warning: model: {self.path} was not written ({e})", flush=True)
                self.name = self.phase = None
        if why:
            print(f"[server] error: {name} was not fetched: {why}", flush=True)
        elif not self.stop.is_set():
            print(f"[server] {name} is on the disk, its sha256 is right", flush=True)
            self.done(name)

    def _fill(self, f, place: str, source: dict) -> None:
        """Bring the part `f` to the whole file; returns early when `stop` is set."""
        total = source["bytes"]
        if os.fstat(f.fileno()).st_size > total:
            f.truncate(0)
        sha = hashlib.sha256()
        self.phase = "reading"
        f.seek(0)
        began, at = time.monotonic(), 0
        while piece := f.read(CHUNK):
            sha.update(piece)
            at += len(piece)
            self._had(at)
            os.posix_fadvise(f.fileno(), 0, at, os.POSIX_FADV_DONTNEED)
            if self.stop.wait(max(0.0, began + at / RATE - time.monotonic())):
                return
        self.pace.clear()                               # reading says nothing of the network
        tries = 0
        while at < total:
            self.phase = "fetching"
            before = at
            try:
                at = self._stream(f, place, source, sha, at)
                why = "the connection ended early"
            except urllib.error.HTTPError as e:
                why = {401: "Hugging Face wants a token for it (Settings, Tokens)", 403: "Hugging Face refuses it: accept the model's terms there, or check the token",
                       404: "the file is no longer on Hugging Face"}.get(e.code, f"Hugging Face answered HTTP {e.code}")
                if e.code in (401, 403, 404):
                    raise Failed(why) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError, http.client.HTTPException) as e:
                why = f"Hugging Face could not be reached: {str(getattr(e, 'reason', e))[:120]}"
            at = os.fstat(f.fileno()).st_size
            if self.stop.is_set():
                return
            if at < total:
                tries = 0 if at > before else tries + 1
                if tries >= TRIES:
                    raise Failed(why)
                self.phase, self.why = "waiting", why
                if self.stop.wait(WAIT_S):
                    return
        os.fsync(f.fileno())
        if sha.hexdigest() != source["sha256"]:
            os.unlink(f.name)
            raise Failed("its sha256 is not the one in the config file, so what was fetched has been deleted")

    def _stream(self, f, place: str, source: dict, sha, at: int) -> int:
        """One connection's worth from byte `at` on, written and summed; the new length."""
        with hf.urlopen(url_of(source), headers={"Range": f"bytes={at}-"} if at else None, timeout=60) as r:
            if at and (r.status != 206 or not (r.headers.get("Content-Range") or "").startswith(f"bytes {at}-")):
                raise Failed("Hugging Face does not go on in the middle of the file; delete what is there and begin again")
            if (more := r.headers.get("Content-Length")) and more.isdigit() and at + int(more) != source["bytes"]:
                raise Failed(f"the file on Hugging Face has {at + int(more)} bytes, the config file says {source['bytes']}")
            began, first, synced = time.monotonic(), at, at
            self.why = ""
            while at < source["bytes"] and (piece := r.read1(CHUNK)):
                piece = piece[:source["bytes"] - at]
                f.write(piece)
                f.flush()
                sha.update(piece)
                at += len(piece)
                self._had(at)
                if at - synced >= SYNC:
                    synced = at
                    os.fdatasync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, at, os.POSIX_FADV_DONTNEED)
                    if self.free(place) < 0:
                        raise Failed(f"the disk is nearly full: {size_text(RESERVE)} stay free for the server")
                if self.stop.wait(max(0.0, began + (at - first) / RATE - time.monotonic())):
                    break
        return at

    def _had(self, at: int) -> None:
        now = time.monotonic()
        self.have = at
        if not self.pace or now - self.pace[-1][0] >= 0.5:
            self.pace.append((now, at))
            while now - self.pace[0][0] > PACE_S:
                self.pace.popleft()
