"""The server's own `internal_*` tools over HTTP (serve/system_tools.py; the console's Tools page), guarded like /v1/train. `get` and `change` take the shown
Service and return (status, JSON).

    GET    /v1/tools                  {available, tools: [entry], shared: {keys, bytes}, limits, system: {ready, why, user}}: the built-in ones first
    PUT    /v1/tools/<name>           a built-in one: {enabled?, default?}; one made here: its whole entry, new without `rev`, else `rev` is that of the entry it
                                      was made from -> {tool: entry}
    DELETE /v1/tools/<name>           {deleted, rev: the version to bring back}
    GET    /v1/tools/<name>/history   {versions: [{rev, at, deleted, label, about, kind, description, params, code, timeout_s, memory_mib, cpus, shared, state_mib}]}, the newest first
    POST   /v1/tools/<name>/restore   {rev}: that version again, as a new one, also of a deleted tool -> {tool: entry}
    GET    /v1/tools/<name>/state     {entries: [{key, bytes, at, value; over 16 KiB cut: true in place of value}], bytes, max_bytes}; ?key= one of them whole. The name
                                      `shared`: the state that all tools share
    PUT    /v1/tools/<name>/state     {set?: {key: value}, remove?: [key], clear?} -> as GET
    POST   /v1/tools/try              {kind, code, params?, args?, timeout_s?, memory_mib?, cpus?, name?, shared?, state_mib?} -> {ok, result, stdout, error, line, ms,
                                      state, shared}: runs code that is not saved, on a copy of the state of the tool `name`; the last two: what it would have kept
    GET    /v1/tools/env              {entries: [{name, hidden, about, updated, used_by: [{kind: tool | skill | folder | storage, id, label}], value (not of a hidden one)}], limits}: the
                                      owner's variables; a tool or skill names in `env` those it gets, `workspace` those of its commands; ?name= one of them with its value, also a hidden one (serve/tool_env.py)
    PUT    /v1/tools/env              {name, value?, hidden?, about?}: a new one needs a value, of a known one what is not said stays -> as GET
    DELETE /v1/tools/env              {name} -> as GET
    GET    /v1/tools/storage          {storage: null or {endpoint, public, bucket, region, prefix, days, access, secret (names of variables), tested, missing}, limits}
    POST   /v1/tools/storage          the same fields -> as GET with tried: {link: the user's address works from here, why, deleted}; {endpoint: null} forgets it
    POST   /v1/tools/storage/test     {}: the same test again (serve/file_store.py)
    POST   /v1/tools/storage/file     {link}: the bytes of a file that the storage gave out this link for, and of nothing else (`stored`, sent by the handler); 404 for any other address
    POST   /v1/tools/storage/page     {link, page} -> {pages, image: a data: address}: a page of a stored PDF (serve/file_view.py)
    POST   /v1/tools/storage/text     {link} -> {text, cut}: of a stored Word, Excel or PowerPoint file
    GET    /v1/tools/runs?name=&limit=   {runs: [{at, name, alias, args, ok, ms, result, error}]}, the newest first, heads only, since the start

An entry: {name, label, about, kind: builtin | sandbox | system, available, why, enabled, default, aliases, leaves} and, made here, {description, params, code,
timeout_s, memory_mib, cpus (null: no limit), shared: none | read | write, state_mib, state: {keys, bytes}, rev, updated, last}. Which alias has a tool: `tools` of /v1/lora/aliases.

400: bad input ({"errors": {field: reason}}); 404: no such tool or version; 409: the tool was changed or deleted since ({"tool": the entry now, or null})."""
from __future__ import annotations

import re
import sqlite3

from serve import file_view
from serve.api.train import _call, _error
from serve.system_tools import RUNS_SHOWN, Newer

PREFIX = "/v1/tools"
OWN_WHAT = "the server's own tools can be changed"
BODY_MAX = 512 << 10
FILE = PREFIX + "/storage/file"
ONE = re.compile(r"/v1/tools/([a-z0-9_]+)(?:/(history|restore|state))?")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def _skills(svc) -> list[dict]:
    lib = getattr(svc, "skills", None)
    return lib.entries() if lib is not None else []


def _answer(svc, name: str | None, act) -> tuple[int, dict]:
    """What `act` returns, or else the entry of `name` after it."""
    try:
        return _call(lambda: (200, act() or {"tool": svc.system_tools.entry(name, svc)}))
    except Newer as exc:
        return 409, {"error": {"message": str(exc)}, "tool": svc.system_tools.entry(name, svc)}
    except sqlite3.Error as exc:
        return _error(503, f"the file of the tools failed: {exc}")


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    tools = svc.system_tools
    if path == PREFIX:
        return _answer(svc, None, lambda: tools.shown(svc))
    if path == PREFIX + "/runs":
        limit = (query.get("limit") or ["50"])[0]
        if not re.fullmatch(r"\d{1,4}", limit) or not 1 <= int(limit) <= RUNS_SHOWN:
            return _error(400, f"limit is a whole number of 1-{RUNS_SHOWN}")
        return 200, tools.runs((query.get("name") or [None])[0], int(limit))
    if path == PREFIX + "/env":
        return _answer(svc, None, lambda: tools.variables((query.get("name") or [None])[0], _skills(svc)))
    if path == PREFIX + "/storage":
        return _answer(svc, None, tools.files.state)
    m = ONE.fullmatch(path)
    if m and m[2] == "state":
        return _answer(svc, None, lambda: tools.state(m[1], (query.get("key") or [None])[0]))
    return _answer(svc, None, lambda: tools.history(m[1])) if m and m[2] == "history" else _error(404, "not found")


def stored(send) -> tuple[int, dict | None]:
    """What `send` returns, or why the file of a link cannot be sent."""
    return _call(send)


def change(svc, method: str, path: str, req: dict, left=None) -> tuple[int, dict]:
    """`left()`: the event that is set when the client leaves; a trial run ends with it."""
    tools, m = svc.system_tools, ONE.fullmatch(path)
    if method == "POST" and path == PREFIX + "/try":
        return _answer(svc, None, lambda: tools.try_it(req, svc.mini_sandbox, left and left()))
    if path == PREFIX + "/env" and method in ("PUT", "DELETE"):
        return _answer(svc, None, lambda: (tools.set_variable if method == "PUT" else tools.drop_variable)(req) or tools.variables(None, _skills(svc)))
    if method == "POST" and path in (PREFIX + "/storage", PREFIX + "/storage/test"):
        return _answer(svc, None, lambda: (tools.files.test if path.endswith("/test") else tools.files.save)(req))
    if method == "POST" and path == PREFIX + "/storage/page":
        return _answer(svc, None, lambda: file_view.page(tools.files, req.get("link"), req.get("page")))
    if method == "POST" and path == PREFIX + "/storage/text":
        return _answer(svc, None, lambda: file_view.text(tools.files, req.get("link")))
    act = {("PUT", None): lambda: tools.save(m[1], req), ("DELETE", None): lambda: tools.delete(m[1]),
           ("PUT", "state"): lambda: tools.set_state(m[1], req), ("POST", "restore"): lambda: tools.restore(m[1], req)}.get((method, m[2])) if m else None
    return _answer(svc, m[1], act) if act else _error(404, "not found")
