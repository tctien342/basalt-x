"""The thinking templates over HTTP (serve/thinking_templates.py; the console's Thinking studio), guarded like /v1/tools. `get` and
`change` take the shown Service and return (status, JSON).

    GET    /v1/thinking/templates         {templates: [template + updated, used_by, stats], broken: [{file, why}], handover, supported}
    PUT    /v1/thinking/templates/<name>  the template without its name -> the template; 400 {"error": {message, field}}
    DELETE /v1/thinking/templates/<name>  {deleted: true}; 404; 409 with `used_by` while an alias has it as its default

`stats` counts the replies since the server started. `supported`: this model's thinking can be led."""
from __future__ import annotations

import re

from serve import thinking_templates
from serve.api.train import _error

PREFIX = "/v1/thinking"
OWN_WHAT = "the thinking templates can be changed"
ONE = re.compile(r"/v1/thinking/templates/([^/]+)")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def used_by(svc) -> dict[str, list[str]]:
    """{template: the aliases that have it as their default}."""
    library = getattr(svc, "lora_library", None)
    said = {n: a.get("defaults") or {} for n, a in library.registry()["aliases"].items()} if library is not None \
        else {n: dict(v.defaults) for n, v in svc.variants().items() if not n.endswith(":looped")}
    out: dict[str, list[str]] = {}
    for alias, defaults in said.items():
        if name := defaults.get("thinking_template"):
            out.setdefault(name, []).append(alias)
    return out


def get(svc, path: str) -> tuple[int, dict]:
    library = thinking_templates.LIBRARY
    if path != PREFIX + "/templates":
        return _error(404, "not found")
    templates, broken = library.rows(used_by(svc)) if library is not None else ([], [])
    return 200, {"templates": templates, "broken": broken, "handover": thinking_templates.HANDOVER,
                 "supported": library is not None and bool(svc.dialect.gen_prompt)}


def change(svc, method: str, path: str, req: dict) -> tuple[int, dict]:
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
