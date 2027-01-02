"""The LoRA library's HTTP API (serve/engine/lora_library.py; the console's LoRA page uses it). `get` and `post` take the shown
Service and return (status, JSON); the handler authorizes, checks the origin (the admin routes of the console: own page and JSON
only) and reads the body.

Of several models that one is chosen from (serve/model_choice.py) each has its own aliases. `"model"` in the body of the alias routes below names the
model an alias belongs to, its home, as `model.id` and `others[].id` of GET /v1/lora/aliases do: what is changed is then the alias of that model, whichever is in
use when the request comes. Without it: the model in use.

    GET  /v1/lora                         the library: each adapter's id, source, pinned revision, status, engine state (loaded,
                                          unloaded, retired, absent), VRAM, last used, aliases, update, and the running operation
    GET  /v1/lora?model=ID                the same of another model, from its registry alone
    POST /v1/lora/check                   ask the HF API for each adapter's repo head (background; 202 and the operation)
    POST /v1/lora/<id>/update             update to the checked latest commit (background, 202)
    POST /v1/lora/add                     {repo, id, revision?, subfolder?, file?, alias?, strength?, about?, bits?}: fetch, audit, add
                                          and canary (background, 202)
    POST /v1/lora/<id>/set                {strength?, about?, status?, bits?}: the default strength (0..4), about text and
                                          status ("testing" or "live"), now (200 and {id, strength, about, status, aliases:
                                          [whose effective weight changed]}); `bits` 16 or 8
                                          other than the adapter's: converted from its files on disk (background, 202, kind "convert";
                                          strength, about and status still apply now), 409 for ucen and routed-expert adapters
    POST /v1/lora/describe                {id?}: the base model writes the about text of one adapter from its model card
                                          (again), or of every served one that has none (background; 202 {describing: [ids]};
                                          GET /v1/lora shows `describing` and `describe_errors`)
    GET  /v1/lora/auto                    {job}: the running or last "Auto generate" (null: none)
    POST /v1/lora/auto                    {description}: the base model makes a testing alias from it (background, 202 {job};
                                          409 while one runs)
    POST /v1/lora/auto/dismiss            forget the finished job (the alias stays)
    POST /v1/lora/<id>/remove             {aliases?: [names]}: retire, drop from the registry, move the files to .removed/ (background,
                                          202); 409 and `aliases` unless the body names exactly the aliases that use it
    POST /v1/lora/<id>/load | /unload     `LORA LOAD|UNLOAD` now (200 and the engine's reply)
    GET  /v1/lora/aliases/<name>/prompt   what a new chat of the alias reads before the first message: {blocks: [{name, text, tokens}]}
                                          (Service.prompt_blocks)
    GET  /v1/lora/aliases                 the registry's aliases with their stacks, weights, metadata, protected flag, served state, r_cap and arena;
                                          `looped` as stored (false, true, 2 or 3), `loop_runs` on a row whose number the engine does not run,
                                          and with a loop file `loop`: {min, most, runs, default} (Service.loop_choices); with other models `model`:
                                          {id, title} and `others`: [{id, title, base, aliases}], without those that are active here. An alias
                                          of several models has `home`, `models` (ids), `kept` {adapters, weights, packs, order}: what the model in use does
                                          not have, in the order of all its adapters, and `lacks`: the keys of `defaults` that its engine does not have
    POST /v1/lora/aliases/validate        {name, adapters, weights?, display?, purpose?, about?, trigger?, status?, looped?: false|true|2|3} -> {ok, errors, warnings, packed_rank, ...}
    POST /v1/lora/aliases                 create an alias (same body; 200 and {alias})
    POST /v1/lora/aliases/<name>          update an alias (same body; 200 and {alias})
    POST /v1/lora/aliases/<name>/delete   delete an alias (200 and {name, deleted: true}), for all its models
    POST /v1/lora/aliases/<name>/activate | /deactivate     {model}: the alias of another model is served by the one in use too, or no longer
                                          (200 and {name, active})
    POST /v1/lora/aliases/test-prompts    {name} or {name?, adapters, about?, purpose?, trigger?, display?, n?} -> {alias, base, prompts}

404: the model has no library (its entry has no "lora_registry") or no such adapter; 400: bad input; 409: another operation is running,
or the registry or the engine refused; 503: the engine is not up, or no seat can be freed.
"""
from __future__ import annotations

import json
import re
from urllib.parse import unquote

from serve.engine.errors import EngineDied, EngineStarting, GpuBusy
from serve.engine.lora_library import Busy, Conflict, Refused

PREFIX = "/v1/lora"
OWN_WHAT = "the LoRA adapters and model aliases can be changed"
NO_WRITER = "this server writes no descriptions or aliases"
ADAPTER = re.compile(r"/v1/lora/([A-Za-z0-9_-]+)/(update|load|unload|set|remove)")
ALIAS = re.compile(r"/v1/lora/aliases/([A-Za-z0-9._-]+)(?:/(delete|activate|deactivate))?")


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
    alias = path[len(PREFIX + "/aliases/"):-len("/prompt")] if path.startswith(PREFIX + "/aliases/") and path.endswith("/prompt") else None
    if alias is None and path not in (PREFIX, PREFIX + "/aliases", PREFIX + "/auto"):
        return _error(404, "not found")
    if lib is None:
        return _error(404, 'this model has no LoRA library (its entry needs "lora_registry")')
    try:
        if path == PREFIX + "/auto":
            return (200, {"job": lib.writer.job()}) if lib.writer else _error(404, NO_WRITER)
        if alias is not None:
            if unquote(alias) not in svc.variants():
                return _error(404, "the engine does not serve this alias")
            return 200, {"blocks": svc.prompt_blocks(unquote(alias))}
        if path == PREFIX + "/aliases":
            return 200, lib.aliases()
        return 200, _op_free(lib.of((query.get("model") or [None])[0]).describe())
    except Refused as exc:
        return _error(404, str(exc))
    except (OSError, ValueError) as exc:
        return _error(503, f"the registry cannot be read: {exc}")


def _op_free(d: dict) -> dict:
    return {**d, "operation": _op(d.get("operation"))}


def _writer_post(writer, path: str, req: dict) -> tuple[int, dict]:
    if writer is None:
        return _error(404, NO_WRITER)
    if path == PREFIX + "/describe":
        ident = req.get("id")
        if set(req) - {"id"} or not isinstance(ident, (str, type(None))):
            raise Refused("send nothing, or the id of one adapter")
        return 202, {"describing": writer.describe(ident)}
    if path == PREFIX + "/auto":
        if set(req) - {"description"}:
            raise Refused("send only description")
        return 202, {"job": writer.generate(req.get("description"))}
    writer.dismiss()
    return 200, {"job": None}


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    lib = _library(svc)
    if lib is None:
        return _error(404, 'this model has no LoRA library (its entry needs "lora_registry")')
    try:
        whose = lib
        if path.startswith(PREFIX + "/aliases") and "model" in req:
            m, model, req = ALIAS.fullmatch(path), req["model"], {k: v for k, v in req.items() if k != "model"}
            if m is not None and m[2] in ("activate", "deactivate"):
                return 200, lib.activate(model, m[1], m[2] == "activate")
            whose = lib.of(model, req.get("name") if m is None or path.endswith("/validate") else m[1])
        if whose is lib and path != PREFIX + "/check" and not path.endswith("/validate") and getattr(getattr(svc, "engine", None), "asleep", False) is True:
            svc.load()                        # the change is a command to the engine (a training job pauses)
        if path == PREFIX + "/check":
            return 202, {"operation": _op(lib.start("check", "*", lambda step: (step("asking the HF API"), lib.check())))}
        if path == PREFIX + "/add":
            if set(req) - {"repo", "id", "revision", "subfolder", "file", "alias", "strength", "about", "bits"}:
                raise Refused("send repo, id and optionally revision, subfolder, file, alias, strength, about, bits")
            return 202, {"operation": _op(lib.add(req))}
        if path in (PREFIX + "/describe", PREFIX + "/auto", PREFIX + "/auto/dismiss"):
            return _writer_post(lib.writer, path, req)
        if path == PREFIX + "/aliases":
            if whose is not lib:
                raise Conflict(f"{whose.title} is not in use now, {lib.title} is: a new alias is made for the model in use")
            return 200, {"alias": lib.create_alias(req)}
        if path == PREFIX + "/aliases/validate":
            creating = req.get("creating") if isinstance(req.get("creating"), bool) else None
            spec = {k: v for k, v in req.items() if k != "creating"}
            return 200, whose.validate_alias(spec, creating=creating)
        if path == PREFIX + "/aliases/test-prompts":
            n = req.get("n", 5)
            spec = {k: v for k, v in req.items() if k != "n"}
            return 200, lib.test_prompts(spec, n)
        m = ALIAS.fullmatch(path)
        if m is not None:
            name, action = m.groups()
            if name not in whose.registry()["aliases"]:
                return _error(404, f"no alias {name!r}")
            if action in ("activate", "deactivate"):
                raise Refused("model: the one that the alias belongs to")
            if action == "delete":
                return 200, whose.delete_alias(name)
            return 200, {"alias": whose.update_alias(name, req)}
        m = ADAPTER.fullmatch(path)
        if m is None:
            return _error(404, "not found")
        ident, action = m.groups()
        if ident not in lib.registry()["adapters"]:
            return _error(404, f"no adapter {ident!r}")
        if action == "update":
            return 202, {"operation": _op(lib.update(ident))}
        if action == "set":
            done = lib.set(ident, req)
            return (202, {"operation": _op(done["operation"])}) if "operation" in done else (200, done)
        if action == "remove":
            if set(req) - {"aliases"}:
                raise Refused("send only aliases")
            return 202, {"operation": _op(lib.remove(ident, req.get("aliases")))}
        reply = lib.load(ident) if action == "load" else lib.unload(ident)
        return 200, {"adapter": ident, "reply": reply}
    except Busy as exc:
        return _error(409, str(exc))
    except Conflict as exc:
        code, body = _error(409, str(exc))
        return code, body if exc.aliases is None else {**body, "aliases": exc.aliases}
    except Refused as exc:
        return _error(400, str(exc))
    except (EngineDied, EngineStarting, GpuBusy) as exc:    # (EngineStarting: no seat, serve.engine.errors.AdapterNoRoom)
        return _error(503, str(exc))
    except RuntimeError as exc:                    # the test-prompt helper's base call failed
        return _error(502, str(exc))
    except (ValueError, TimeoutError) as exc:      # the engine's refusal (a pinned adapter, a slot using it, no room) or its silence
        return _error(409, str(exc))
    except OSError as exc:
        return _error(503, f"the registry cannot be read: {exc}")
