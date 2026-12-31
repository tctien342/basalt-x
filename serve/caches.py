"""The Cache view of the console's Engine page (`GET /v1/caches`, `POST /v1/caches/reset`, serve/api/caches.py): what the server keeps to be faster, and emptying one of
these. The engine names its own (its `CACHE` lines, src/program/serve/caches.hpp); the rest is the bridge's: the documents and pictures it has read, the
search vectors of the knowledge sources, the driver's compiled GPU programs.

A row: {key, place: vram|ram|ssd, bytes, room (0: no limit), entries?, most?, hits?, asked?, oldest_s?, filling_s?, note?, reset, why?: why not now}. Only what
is made again by itself is a cache here: notes, sources, chats, adapters, packs, expert lists and settings are the owner's and never in it."""
from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from serve.api import documents
from serve.engine.errors import EngineDied
from serve.engine.flags import flag_value
from serve.util.ram import meminfo_mib

LOOK_S = 1.0            # the engine is asked at most this often, for all viewers
ANSWER_S = 30.0         # the engine answers between two windows
KERNELS = "CUDA_CACHE_PATH"


class Refused(ValueError):
    """Not now, or not by this engine: nothing has changed."""


def _error(status: int, message: str) -> tuple[int, dict]:
    return status, {"error": {"type": "server_error" if status >= 500 else "invalid_request_error", "message": message}}


def _up(svc) -> bool:
    return svc.loaded() and getattr(svc.engine, "asleep", False) is not True


def _files(folder: str) -> tuple[int, int]:
    """The bytes and number of the files below a folder; what goes meanwhile counts nothing."""
    size = n = 0
    for top, _, names in os.walk(folder):
        for name in names:
            try:
                size += os.lstat(os.path.join(top, name)).st_size
                n += 1
            except OSError:
                pass
    return size, n


class Caches:
    def __init__(self, svc):
        self.svc = svc
        self.lock = threading.Lock()                            # one look or reset at a time
        self.seen: tuple[float, dict] | None = None             # the last listing: (when, it)

    # -- the bridge's own --
    def _own(self) -> list[dict]:
        svc, rows = self.svc, []
        entries, size = documents.kept()
        rows.append({"key": "documents", "place": "ram", "bytes": size, "room": 0, "entries": entries, "most": documents.CACHE_ENTRIES, "reset": True})
        if hasattr(svc.vision, "kept"):
            entries, size, room = svc.vision.kept()
            rows.append({"key": "picture-files", "place": "ssd", "bytes": size, "room": room, "entries": entries, "reset": True})
        if (index := self._index()) is not None:
            entries, size = index.vectors_kept()
            rows.append({"key": "knowledge-vectors", "place": "ssd", "bytes": size, "room": 0, "entries": entries, "reset": True})
        if (folder := os.environ.get(KERNELS)) and os.path.isdir(folder):
            size, n = _files(folder)
            rows.append({"key": "gpu-programs", "place": "ssd", "bytes": size, "room": 0, "entries": n, **self._programs_free()})
        return rows

    def _index(self):
        return getattr(getattr(self.svc, "knowledge", None), "index", None)

    def _programs_free(self) -> dict:
        train = getattr(self.svc, "train", None)
        if self.svc.loaded():
            return {"reset": False, "why": "The running engine uses them. Unload the model first."}
        if train is not None and train.runner.proc is not None:
            return {"reset": False, "why": "A training job uses them."}
        return {"reset": True}

    def _reset_own(self, key: str) -> None:
        if key == "documents":
            documents.forget()
        elif key == "picture-files":
            self.svc.vision.forget_all()
        elif key == "knowledge-vectors":
            self._index().drop_vectors()
        elif key == "gpu-programs":
            if not (now := self._programs_free())["reset"]:
                raise Refused(now["why"])
            for entry in Path(os.environ[KERNELS]).iterdir():   # what is in it: the folder itself is the service's
                shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() and not entry.is_symlink() else entry.unlink(missing_ok=True)

    # -- all of them --
    def _places(self) -> dict:
        """What the cards, the RAM and the drive of the kept conversations hold in all, in bytes."""
        tel = self.svc.telemetry.snapshot() if getattr(self.svc, "telemetry", None) else {"now": {}}
        gpus = [g for g in tel["now"].get("gpus") or [] if g.get("mem_total")]
        out = {"vram": {"total": sum(int(g["mem_total"]) for g in gpus), "used": sum(int(g.get("mem_used") or 0) for g in gpus)}} if gpus else {}
        if total := meminfo_mib("MemTotal"):
            out["ram"] = {"total": total << 20, "used": (total - (meminfo_mib("MemAvailable") or 0)) << 20}
        folder = flag_value(self.svc.engine.spawn[1], "--conversation-cache-dir") if hasattr(self.svc.engine, "spawn") else None
        try:
            disk = shutil.disk_usage(folder or os.environ.get(KERNELS) or "/")
            out["ssd"] = {"total": disk.total, "used": disk.used}
        except OSError:
            pass
        return out

    def _engine(self) -> tuple[list[dict], str]:
        """The engine's rows and its state; rows of an engine that does not answer now are left out, and the state says so."""
        if not _up(self.svc):
            return [], "asleep" if self.svc.loaded() else "unloaded"
        if not (getattr(self.svc.engine, "info", None) or {}).get("caches"):
            return [], "unknown"
        try:
            rows = self.svc.engine.caches(timeout=ANSWER_S)
            if not getattr(self.svc.vision, "media_cache", False):      # (--media-cache is off: the engine is given no picture to keep)
                rows = [r for r in rows if r["key"] != "pictures" or r.get("entries")]
            return rows, "up"
        except TimeoutError:
            return [], "busy"
        except (EngineDied, ValueError):
            return [], "unloaded"

    def listing(self) -> dict:
        with self.lock:
            if self.seen is None or time.monotonic() - self.seen[0] >= LOOK_S:
                rows, state = self._engine()
                self.seen = (time.monotonic(), {"engine": state, "caches": rows + self._own(), "places": self._places()})
            return self.seen[1]

    def reset(self, key: str) -> dict:
        """Empties one: {"key", "freed": bytes}. Refused with the reason, when nothing has changed."""
        with self.lock:
            self.seen = None
            own = {r["key"]: r for r in self._own()}
            if key in own:
                self._reset_own(key)
                return {"key": key, "freed": own[key]["bytes"]}
            if not _up(self.svc):
                raise Refused("the model is asleep: wake it first" if self.svc.loaded() else "the model is not loaded")
            if not (getattr(self.svc.engine, "info", None) or {}).get("caches"):
                raise Refused("this engine cannot empty its caches one by one")
            freed = self.svc.engine.reset_cache(key)
            if key == "prompt-starts" and self.svc.warm is not None:
                self.svc.warm.cleared()                         # they are read again, while nothing else goes on
            print(f"[server] cache {key} emptied: {freed / 2 ** 20:.0f} MiB", flush=True)
            return {"key": key, "freed": freed}

    # -- over HTTP --
    def get(self) -> tuple[int, dict]:
        return 200, self.listing()

    def post(self, req: dict, replicas) -> tuple[int, dict]:
        key = req.get("key")
        if not isinstance(key, str) or not key or set(req) != {"key"}:
            return _error(400, 'send {"key": the cache to empty}')
        try:
            done = [r.caches.reset(key) for r in replicas]
        except Refused as exc:
            return _error(409, str(exc))
        except TimeoutError:
            return _error(504, "the engine has not answered yet: it empties the cache once the running request ends")
        except EngineDied as exc:
            return _error(503, str(exc))
        except ValueError as exc:                               # the engine's reason
            return _error(409, str(exc))
        return 200, {"key": key, "freed": sum(d["freed"] for d in done)}
