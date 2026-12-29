"""The skills library's HTTP API (serve/skills.py): the console's Aliases tab and the chat tools use it.

    GET  /v1/skills                    the library: {root, skills: [entry + users + update]}
    GET  /v1/skills/search?q=&limit=   proxy skills.sh search: {skills: [{id, source, skill, name, installs, url, supported, added}]}
    GET  /v1/skills/<id>               metadata + SKILL.md body (and a short preview)
    POST /v1/skills                    {source, skill?, pick?}: add one skill ({"added": [...]}), or a pack with pick; a repo
                                       with several skills and no pick answers 200 {"choices": [{name, description, path}]}
    POST /v1/skills/<id>/update        {"pack": true}?: re-fetch the skill (or its whole pack) at the repo head
    POST /v1/skills/<id>/delete        remove it (refused while an alias uses it, naming the aliases)

The owner's own skills, made on the page (serve/skills.py); guarded like the rest and like /v1/tools:
    POST /v1/skills/own                {name, description, body, files: {path: text}, run: none|sandbox|system, timeout_s, memory_mib, cpus} -> {"skill": entry}
    POST /v1/skills/<id>/save          the same and {rev}: all of it at once -> {"skill": entry}; 409 {"skill": the entry now} when `rev` is not its own
    POST /v1/skills/<id>/copy          a fetched skill as an own one, which can be changed; its scripts do not run -> {"skill": entry}
    POST /v1/skills/try                {command, body, files, name?, description?, run, limits}: runs the command with the files as they are sent, nothing is
                                       saved -> {ok, exit, output, errors, error, ms, cut}
    POST /v1/skills/tokens             {name, description, body} -> {body, line}: the tokens of SKILL.md and of its line in the list of skills
The list also says `kinds` (why a kind cannot run here, or null) and `user`, whom "system" runs as. An own entry read alone has `body` and `texts`: what is edited.
400 with "errors": {field: why} for an own skill that is not right.

404: no skill library / unknown skill; 400: bad input, unknown pick or skill, cap exceeded, skill in use; 502: GitHub or
skills.sh could not be read; 503: library.json unreadable.
"""
from __future__ import annotations

from serve import skill_run
from serve.skills import Changed, FetchError, Refused, checked_files, short_description, skill_md
from serve.tool_runner import USER
from serve.train.store import Invalid

PREFIX = "/v1/skills"
BODY_MAX = 5 << 20                          # an own skill: 2 MiB of text, and what JSON makes of it
_TOKENS: dict[tuple, int] = {}             # (library, skill, commit) -> the tokens of its SKILL.md: the page asks every 10 s
OWN_WHAT = "the skills library can be changed"


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def _error(code: int, message: str, limit: dict | None = None) -> tuple[int, dict]:
    """`limit`: of github.Limited, for the page to say when it goes on."""
    return code, {"error": {"message": message, **({"limit": limit} if limit else {})}}


def _lib(svc):
    return getattr(svc, "skills", None)


def _users(svc, ident: str) -> list[str]:
    """Aliases whose `skills` name `ident`."""
    lib = getattr(svc, "lora_library", None)
    if lib is None:
        return []
    try:
        reg = lib.registry()
    except (OSError, ValueError):
        return []
    out = []
    for name, al in (reg.get("aliases") or {}).items():
        for item in al.get("skills") or ():
            sid = item if isinstance(item, str) else (item.get("id") if isinstance(item, dict) else None)
            if sid == ident:
                out.append(name)
                break
    return out


def _entry(lib, svc, e: dict) -> dict:
    """An entry with the aliases that use it and `tokens`: what an alias that has it always in the prompt reads each time."""
    md = next((f.get("sha256") for f in e.get("files") or () if f.get("path") == "SKILL.md"), None)
    key = (str(lib.root), e.get("id"), (e.get("source") or {}).get("commit"), md)
    if key not in _TOKENS:
        try:
            _TOKENS[key] = len(svc.tok.encode(lib.force_text(e["id"])))
        except (OSError, Refused):
            return {**e, "users": _users(svc, e.get("id")), "tokens": None}
    return {**e, "users": _users(svc, e.get("id")), "tokens": _TOKENS[key]}


def _kinds(svc) -> dict:
    tools = getattr(svc, "system_tools", None)
    if tools is None:
        return dict.fromkeys(skill_run.KINDS, "this server runs no scripts")
    return {kind: tools.why_not(kind, getattr(svc, "mini_sandbox", None)) for kind in skill_run.KINDS}


def _one(lib, svc, ident: str) -> dict:
    return _entry(lib, svc, lib.detail(ident))


def _try(svc, req: dict, stop) -> dict:
    """A command with the files of the page, which need not be saved."""
    errors = {k: "unknown field" for k in set(req) - {"command", "name", "description", "body", "files", "run", "env", "async", *skill_run.LIMITS}}
    files, wrong = checked_files(req.get("body", ""), req.get("files", {}))
    errors.update(wrong)
    errors.update(skill_run.setting_errors(req))
    if "run" not in errors and req.get("run") == "none":
        errors["run"] = "choose where the scripts run first"
    if why := skill_run.command_error(req.get("command")):
        errors["command"] = why
    if errors:
        raise Invalid(errors)
    name, description = (" ".join(str(req.get(k) or "").split()) for k in ("name", "description"))
    files["SKILL.md"] = skill_md(name, description, req.get("body", ""))
    return skill_run.execute(svc.system_tools, svc.mini_sandbox, req, files, req["command"], stop)


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    lib = _lib(svc)
    if lib is None:
        return _error(404, "this model has no skills library")
    try:
        if path == PREFIX:
            return 200, {"root": str(lib.root), "skills": [_entry(lib, svc, e) for e in lib.entries()], "kinds": _kinds(svc), "user": USER}
        if path == PREFIX + "/search":
            q = (query.get("q") or [""])[0]
            limit = (query.get("limit") or [10])[0]
            return 200, lib.search(q, limit)
        if path.startswith(PREFIX + "/") and path.count("/") == 3:
            ident = path[len(PREFIX) + 1:]
            e = lib.get(ident)
            if e is None:
                return _error(404, f"no skill {ident!r}")
            return 200, _one(lib, svc, ident)
        return _error(404, "not found")
    except Invalid as exc:
        return 400, {"errors": exc.errors, "error": {"message": str(exc)}}
    except Refused as exc:
        return _error(400, str(exc))
    except FetchError as exc:
        return _error(502, str(exc), getattr(exc, "limit", None))
    except OSError as exc:
        return _error(503, f"the skills library cannot be read: {exc}")


def post(svc, path: str, req: dict, left=None) -> tuple[int, dict]:
    """`left()`: the event that is set when the client leaves; a try ends with it."""
    lib = _lib(svc)
    if lib is None:
        return _error(404, "this model has no skills library")
    try:
        if path == PREFIX:
            extra = set(req) - {"source", "skill", "pick"}
            if extra:
                raise Refused("send source, and optionally skill or pick")
            if not isinstance(req.get("source"), str):
                raise Refused("source: a skills.sh URL, a GitHub URL or an npx skills add command")
            return 200, lib.add(req["source"], req.get("skill"), req.get("pick"))
        if not path.startswith(PREFIX + "/"):
            return _error(404, "not found")
        rest = path[len(PREFIX) + 1:]
        parts = rest.split("/")
        if rest == "own":
            return 200, {"skill": _one(lib, svc, lib.make(req)["id"])}
        if rest == "try":
            return 200, _try(svc, req, left and left())
        if rest == "tokens":
            name, description, body = (str(req.get(k) or "") for k in ("name", "description", "body"))
            if len(name) + len(description) + len(body) > 1 << 20:
                raise Refused("too long to count")
            line = f"- {name}: {short_description(description)}"
            return 200, {"body": len(svc.tok.encode(body)), "line": len(svc.tok.encode(line))}
        if len(parts) == 2 and parts[1] in ("update", "delete", "save", "copy"):
            ident, action = parts
            if lib.get(ident) is None:
                return _error(404, f"no skill {ident!r}")
            if action == "update":
                pack = req.get("pack")
                if pack is not None and not isinstance(pack, bool):
                    raise Refused("pack: true or false")
                return 200, lib.update(ident, bool(pack))
            if action == "copy":
                return 200, {"skill": _one(lib, svc, lib.copy(ident)["id"])}
            if action == "save":
                try:
                    lib.save(ident, req)
                except Changed as exc:
                    return 409, {"error": {"message": str(exc)}, "skill": _one(lib, svc, ident)}
                return 200, {"skill": _one(lib, svc, ident)}
            return 200, lib.delete(ident, _users(svc, ident))
        return _error(404, "not found")
    except Invalid as exc:
        return 400, {"errors": exc.errors, "error": {"message": str(exc)}}
    except Refused as exc:
        return _error(400, str(exc))
    except FetchError as exc:
        return _error(502, str(exc), getattr(exc, "limit", None))
    except OSError as exc:
        return _error(503, f"the skills library cannot be read: {exc}")
