"""The LoRA library's HTTP API (serve/engine/lora_library.py; the console's LoRA page uses it). `get` and `post` take the shown
Service and return (status, JSON); the handler authorizes, checks the origin (the admin routes of the console: own page and JSON
only) and reads the body.

    GET  /v1/lora                         the library: each adapter's id, source, pinned revision, status, engine state (loaded,
                                          unloaded, retired, absent), VRAM, last used, aliases, update, and the running operation
    POST /v1/lora/check                   ask the HF API for each adapter's repo head (background; 202 and the operation)
    POST /v1/lora/<id>/update             update to the checked latest commit (background, 202)
    POST /v1/lora/add                     {repo, id, revision?, subfolder?, file?, alias?}: fetch, audit, add and canary (background, 202)
    POST /v1/lora/<id>/load | /unload     `LORA LOAD|UNLOAD` now (200 and the engine's reply)

404: the model has no library (its entry has no "lora_registry") or no such adapter; 400: bad input; 409: another operation is running
or the engine refused; 503: the engine is not up.
"""
from __future__ import annotations

import json
import re

from serve.engine.errors import EngineDied
from serve.engine.lora_library import Busy, Refused

PREFIX = "/v1/lora"
OWN_WHAT = "the LoRA adapters can be added, updated, loaded and unloaded"
ADAPTER = re.compile(r"/v1/lora/([A-Za-z0-9_-]+)/(update|load|unload)")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def _error(code: int, message: str) -> tuple[int, dict]:
    return code, {"error": {"message": message}}


def _library(svc):
    return getattr(svc, "lora_library", None)


def _op(op: dict | None) -> dict | None:
    return None if op is None else json.loads(json.dumps(op))


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    lib = _library(svc)
    if path != PREFIX:
        return _error(404, "not found")
    if lib is None:
        return _error(404, 'this model has no LoRA library (its entry needs "lora_registry")')
    try:
        return 200, _op_free(lib.describe())
    except (OSError, ValueError) as exc:
        return _error(503, f"the registry cannot be read: {exc}")


def _op_free(d: dict) -> dict:
    return {**d, "operation": _op(d.get("operation"))}


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    lib = _library(svc)
    if lib is None:
        return _error(404, 'this model has no LoRA library (its entry needs "lora_registry")')
    try:
        if path == PREFIX + "/check":
            return 202, {"operation": _op(lib.start("check", "*", lambda step: (step("asking the HF API"), lib.check())))}
        if path == PREFIX + "/add":
            if set(req) - {"repo", "id", "revision", "subfolder", "file", "alias"}:
                raise Refused("send repo, id and optionally revision, subfolder, file, alias")
            return 202, {"operation": _op(lib.add(req))}
        m = ADAPTER.fullmatch(path)
        if m is None:
            return _error(404, "not found")
        ident, action = m.groups()
        if ident not in lib.registry()["adapters"]:
            return _error(404, f"no adapter {ident!r}")
        if action == "update":
            return 202, {"operation": _op(lib.update(ident))}
        reply = lib.load(ident) if action == "load" else lib.unload(ident)
        return 200, {"adapter": ident, "reply": reply}
    except Busy as exc:
        return _error(409, str(exc))
    except Refused as exc:
        return _error(400, str(exc))
    except EngineDied as exc:
        return _error(503, str(exc))
    except (ValueError, TimeoutError) as exc:      # the engine's refusal (a pinned adapter, a slot using it, no room) or its silence
        return _error(409, str(exc))
    except OSError as exc:
        return _error(503, f"the registry cannot be read: {exc}")
