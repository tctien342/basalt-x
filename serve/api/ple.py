"""The knowledge packs' HTTP API (serve/engine/ple_packs.py). `get` and `post` take the shown Service and return (status, JSON);
the handler authorizes, checks the origin and reads the body, as for /v1/lora.

    GET  /v1/ple/packs                    {table, packs: {id: entry with state, hit, read, used_by}, aliases: {alias: [{id, on,
                                          strength}]}, operation}; `table`: the identity a pack must have been made for;
                                          `hit`: rows of the pack used / rows read, null without samples
    GET  /v1/ple/shared?alias=NAME        or ?packs=ID:STRENGTH,...: {rows, shared, pairs: [{a, b, rows, stronger}]}
    POST /v1/ple/packs/import             {link} or {repo, file, revision?}, and id?, name?, about?: from Hugging Face (background,
                                          202 and the operation)
    POST /v1/ple/packs/edit               {id, name?, about?, strength?, status?} -> {pack}
    POST /v1/ple/packs/version            {id, version}: the version the aliases read from now on -> {pack}
    POST /v1/ple/packs/remove             {id}: 409 and `aliases` while one has it on
    POST /v1/ple/aliases/set              {alias, packs: [{id, on, strength?}]} -> {alias, packs}; answers once the engine has the new
                                          set; a request that runs keeps the one it began with

404: the model has no packs (its entry has no "lora_registry", or it has no n-gram table); 400: bad input; 409: another operation is
running, or the registry forbids it; 503: the engine is not up or could not make the set.
"""
from __future__ import annotations

import json

from serve.engine.errors import EngineDied, EngineError, EngineStarting, GpuBusy
from serve.engine.lora_library import Busy, Conflict, Refused

PREFIX = "/v1/ple"
OWN_WHAT = "the knowledge packs can be changed"
NONE = "this model has no knowledge packs"


def owns(path: str) -> bool:
    return path.startswith(PREFIX + "/")


def _error(code: int, message: str) -> tuple[int, dict]:
    return code, {"error": {"message": message}}


def _packs(svc):
    return getattr(getattr(svc, "lora_library", None), "packs", None)


def _uses(text: str) -> list[tuple[str, float]]:
    out = []
    for item in filter(None, text.split(",")):
        ident, _, strength = item.partition(":")
        try:
            out.append((ident, float(strength or 1.0)))
        except ValueError:
            raise Refused(f"packs: {item!r} is not ID:STRENGTH") from None
    return out


def _answer(fn) -> tuple[int, dict]:
    try:
        return fn()
    except Busy as exc:
        return _error(409, str(exc))
    except Conflict as exc:
        code, body = _error(409, str(exc))
        return code, body if exc.aliases is None else {**body, "aliases": exc.aliases}
    except Refused as exc:
        return _error(400, str(exc))
    except (EngineDied, EngineError, EngineStarting, GpuBusy, TimeoutError, ValueError) as exc:
        return _error(503, str(exc))
    except OSError as exc:
        return _error(503, f"the packs cannot be read: {exc}")


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    packs = _packs(svc)
    if path not in (PREFIX + "/packs", PREFIX + "/shared"):
        return _error(404, "not found")
    if packs is None:
        return _error(404, NONE)
    if path == PREFIX + "/packs":
        return _answer(lambda: (200, json.loads(json.dumps(packs.describe()))))
    alias = (query.get("alias") or [None])[0]
    return _answer(lambda: (200, packs.shared(packs.alias_uses(alias) if alias else _uses((query.get("packs") or [""])[0]))))


def _only(req: dict, *keys: str) -> dict:
    if set(req) - set(keys):
        raise Refused("send only " + ", ".join(keys))
    return req


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    packs = _packs(svc)
    if packs is None:
        return _error(404, NONE)

    def run():
        what = path[len(PREFIX):]
        if what not in ("/packs/import", "/packs/edit", "/packs/version", "/packs/remove", "/aliases/set"):
            return _error(404, "not found")
        if getattr(svc.engine, "asleep", False) is True:
            svc.load()                          # the change is a command to the engine
        if what == "/packs/import":
            return 202, {"operation": json.loads(json.dumps(packs.import_hf(req)))}
        if what == "/aliases/set":
            _only(req, "alias", "packs")
            return 200, {"alias": req.get("alias"), "packs": packs.set_alias(req.get("alias"), req.get("packs"))}
        if what == "/packs/version":
            _only(req, "id", "version")
            return 200, {"pack": packs.set_version(req.get("id"), req.get("version"))}
        if what == "/packs/remove":
            return 200, packs.remove(_only(req, "id").get("id"))
        facts = {k: v for k, v in _only(req, "id", "name", "about", "strength", "status").items() if k != "id"}
        return 200, {"pack": packs.edit(req.get("id"), **facts)}
    return _answer(run)
