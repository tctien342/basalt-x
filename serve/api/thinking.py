"""The thinking templates over HTTP (serve/thinking_templates.py; the console's Thinking studio), guarded like /v1/tools. `get` and
`change` take the shown Service and return (status, JSON).

    GET    /v1/thinking/templates         {templates: [template + updated, used_by, stats], broken: [{file, why}], handover, supported}
    PUT    /v1/thinking/templates/<name>  the template without its name -> the template; 400 {"error": {message, field}}
    DELETE /v1/thinking/templates/<name>  {deleted: true}; 404; 409 with `used_by` while an alias has it as its default or in its list
    POST   /v1/thinking/pick              {message | messages, templates: [names] | modes: [names] | alias}: what would be picked, without a reply ->
                                          {name, p, probabilities, ms, model, why, sure}, and for modes `mode`: the same of the thinking mode
                                          (serve/thinking_pick.py); 503 while the engine is not loaded

`stats` counts the replies since the server started. `supported`: this model's thinking can be led."""
from __future__ import annotations

import re

from serve import thinking_modes, thinking_pick, thinking_templates
from serve.api.train import _error
from serve.frontend import effort_kwargs

PREFIX = "/v1/thinking"
OWN_WHAT = "the thinking templates can be changed"
ONE = re.compile(r"/v1/thinking/templates/([^/]+)")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def used_by(svc) -> dict[str, list[str]]:
    """{template: the aliases that have it as their default or in their list}."""
    library = getattr(svc, "lora_library", None)
    said = {n: a.get("defaults") or {} for n, a in library.registry()["aliases"].items()} if library is not None \
        else {n: dict(v.defaults) for n, v in svc.variants().items() if not n.endswith(":looped")}
    out: dict[str, list[str]] = {}
    for alias, defaults in said.items():
        value = defaults.get("thinking_template")
        for name in value if isinstance(value, list) else [value] if value else ():
            out.setdefault(name, []).append(alias)
    return out


def get(svc, path: str) -> tuple[int, dict]:
    library = thinking_templates.LIBRARY
    if path != PREFIX + "/templates":
        return _error(404, "not found")
    templates, broken = library.rows(used_by(svc)) if library is not None else ([], [])
    return 200, {"templates": templates, "broken": broken, "handover": thinking_templates.HANDOVER,
                 "supported": library is not None and bool(svc.dialect.gen_prompt)}


def pick(svc, req: dict) -> tuple[int, dict]:
    messages, names, modes = req.get("messages"), req.get("templates"), req.get("modes")
    if messages is None and isinstance(req.get("message"), str):
        messages = [{"role": "user", "content": req["message"]}]
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return _error(400, "message: text, or messages: a list as a chat request has them")
    if names is None and modes is None and req.get("alias") is not None:
        variant = svc.variants().get(req["alias"]) if isinstance(req["alias"], str) else None
        if variant is None:
            return _error(400, f"alias: no alias {req['alias']!r} on this server")
        own = dict(variant.defaults)
        names = own.get("thinking_template") if isinstance(own.get("thinking_template"), list) else None
        modes = own.get("thinking_modes") if (own.get("auto_thinking") or {}).get("by") == "decision" else None
        if names is None and modes is None:
            return _error(400, f"alias: {req['alias']} has no list of thinking templates to pick from, and no auto thinking by decision")
    if modes is not None:
        have = svc.thinking_levels()
        if not isinstance(modes, list) or not all(isinstance(m, str) and m in thinking_modes.MODES for m in modes):
            return _error(400, f"modes: a list of {', '.join(thinking_modes.MODES)}")
        named = {svc.level_name(effort_kwargs(m)) for m in modes}
        modes = [m for m in have if m in named]
        if len(modes) < 2:
            return _error(400, f"modes: name at least two that this model has: {', '.join(have)}")
    if names is not None and not isinstance(names, list) or names is None and modes is None:
        return _error(400, "templates: a list of names, modes: a list of thinking modes, or alias: one that has such a list")
    try:
        templates = thinking_templates.resolve(names) if names is not None else ()
    except ValueError as e:
        return _error(400, str(e))
    if not svc.loaded():
        return _error(503, "the engine is not loaded; send a message first")
    talk = thinking_pick.talk_of(messages)
    if not talk:
        return _error(400, "message: the user says nothing in it")
    choice = thinking_pick.Choice(talk, templates, modes or ())
    choice.begin(svc)
    choice.settled.wait()                               # it always comes: thinking_pick.WAIT_S
    return 200, {**choice.row(), "sure": thinking_pick.SURE, **({"mode": {**choice.level_row(), "sure": thinking_pick.LEVEL_SURE}} if modes else {})}


def change(svc, method: str, path: str, req: dict) -> tuple[int, dict]:
    if method == "POST" and path == PREFIX + "/pick":
        return pick(svc, req)
    library, m = thinking_templates.LIBRARY, ONE.fullmatch(path)
    if m is None or library is None or method not in ("PUT", "DELETE"):
        return _error(404, "not found")
    try:
        if method == "PUT":
            return 200, library.row(library.save(m[1], req), used_by(svc))
        if not library.delete(m[1], used_by(svc).get(m[1], [])):
            return _error(404, f"no template {m[1]!r}")
        return 200, {"deleted": True}
    except thinking_templates.InUse as e:
        return 409, {"error": {"message": f"{m[1]}: {e}"}, "used_by": e.used_by}
    except thinking_templates.TemplateError as e:
        return 400, {"error": {"message": str(e), "field": e.field}}
    except OSError as e:
        return _error(503, f"the folder of the templates failed: {e}")
