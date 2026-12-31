"""The chat templates over HTTP (serve/chat_templates.py; the console's Chat templates page), guarded like /v1/tools. `get` and `change` take the shown Service and
return (status, JSON); an error is {"error": {message, ...}}.

    GET    /v1/chat-templates                   {family, supported, original: {source, sha, lines}, templates: [Row], broken: [{id, error}]}
    GET    /v1/chat-templates/<id>              Row + {source, versions: [{rev, at, sha, note}]}
    GET    /v1/chat-templates/<id>/versions/<n> {rev, at, sha, note, source}
    PUT    /v1/chat-templates/<id>              {name, about, source, note, rev: the one that was read, null for a new one} -> {template: Row}; 409 {error, template} when it was
                                                changed meanwhile, {error, checks} when an alias uses it and a check stops it
    DELETE /v1/chat-templates/<id>              {deleted: true}; 404; 409 with `used_by`
    POST   /v1/chat-templates/check             {source} -> {ok, error, checks, hints}  (serve/template_check.py)
    POST   /v1/chat-templates/render            {source | id, sample | request, settings, server_parts, alias} -> serve/template_view.py; 400 {error: {message, line, column}}
    GET    /v1/chat-templates/words | samples | docs

Row: {id, name, about, sha, rev, updated, family, base_sha, status: ok | warn | stop | unchecked, used_by, fits}."""
import re

from serve import ROOT, chat_templates, template_samples, template_view, template_words
from serve.api.train import _error
from serve.template_box import Fault

PREFIX = "/v1/chat-templates"
OWN_WHAT = "the chat templates are changed"
BODY_MAX = 8 << 20
DOCS = ROOT / "docs" / "chat-templates.md"
VERSION = re.compile(r"([^/]+)/versions/(\d{1,9})")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def row(svc, t, used: dict | None = None) -> dict:
    used = chat_templates.used_by(svc) if used is None else used
    return {"id": t.id, "name": t.name, "about": t.about, "sha": t.sha, "rev": t.rev, "updated": t.updated, "family": t.family, "base_sha": t.base_sha,
            "status": svc.chat_templates.status(t), "used_by": used.get(t.id, []), "fits": svc.chat_templates.fits(t)}


def _library(svc):
    if chat_templates.LIBRARY is None:
        chat_templates.LIBRARY = chat_templates.Library(None)
    return chat_templates.LIBRARY


def get(svc, path: str) -> tuple[int, dict]:
    if svc is None:
        return _error(503, "no model is there yet")
    what, templates, library = path[len(PREFIX) + 1:], svc.chat_templates, _library(svc)
    if not what:
        found, broken = library.all()
        used = chat_templates.used_by(svc)
        templates.look_over()
        source = svc.template.source if templates.supported() else ""
        return 200, {"family": templates.family, "supported": templates.supported(), "original": {"source": source, "sha": chat_templates.sha_of(source), "lines": len(source.splitlines())},
                     "templates": [row(svc, t, used) for t in found], "broken": [{"id": i, "error": e} for i, e in broken.items()]}
    if what == "samples":
        return 200, list(template_samples.SAMPLES)
    if what == "docs":
        return 200, {"markdown": DOCS.read_text(encoding="utf-8") if DOCS.is_file() else ""}
    if what == "words":
        return 200, template_words.words(svc) if templates.supported() else {k: [] for k in template_words.KINDS}
    version = VERSION.fullmatch(what)
    t = library.get(version[1] if version else what)
    if t is None:
        return _error(404, f"no template {version[1] if version else what!r}")
    if version:
        found = next((v for v in t.versions if v["rev"] == int(version[2])), None)
        return (200, found) if found else _error(404, f"{t.id} has no version {version[2]}")
    return 200, {**row(svc, t), "source": t.source, "versions": [{k: v[k] for k in ("rev", "at", "sha", "note")} for v in t.versions]}


def change(svc, method: str, path: str, req: dict) -> tuple[int, dict]:
    if svc is None:
        return _error(503, "no model is there yet")
    what, library = path[len(PREFIX) + 1:], _library(svc)
    try:
        if method == "POST" and what in ("check", "render"):
            if not svc.chat_templates.supported():
                return _error(400, "this model's prompt is not made by a template")
            return 200, (check if what == "check" else render)(svc, req, library)
        if method == "PUT" and what and "/" not in what:
            return put(svc, what, req, library)
        if method == "DELETE" and what and "/" not in what:
            if used := chat_templates.used_by(svc).get(what):
                return 409, {"error": {"message": f"{what} is used by {', '.join(used)}"}, "used_by": used}
            return (200, {"deleted": True}) if library.delete(what) else _error(404, f"no template {what!r}")
        return _error(404, "not found")
    except Fault as e:
        return 400, {"error": {"message": str(e), "line": e.line, "column": None}}
    except chat_templates.Wrong as e:
        return 400, {"error": {"message": str(e), "field": e.field}}
    except chat_templates.Moved as e:
        return 409, {"error": {"message": str(e)}, "template": row(svc, e.now) if e.now else None}
    except ValueError as e:
        return 400, {"error": {"message": str(e), "line": None, "column": None}}
    except OSError as e:
        return _error(503, f"the folder of the templates failed: {e}")


def _source(req: dict) -> str:
    source = req.get("source")
    if not isinstance(source, str) or len(source) > chat_templates.SOURCE:
        raise ValueError(f"source: the text of the template, at most {chat_templates.SOURCE:,} characters")
    return source


def check(svc, req: dict, library) -> dict:
    return svc.chat_templates.look(_source(req))


def render(svc, req: dict, library) -> dict:
    ident = req.get("id")
    if req.get("source") is not None or ident is None:
        source = _source(req)
    elif ident == chat_templates.ORIGINAL:
        source = svc.template.source
    else:
        t = library.get(ident) if isinstance(ident, str) else None
        if t is None:
            raise ValueError(f"id: no template {ident!r}")
        source = t.source
    return template_view.render(svc, req, source)


def put(svc, ident: str, req: dict, library) -> tuple[int, dict]:
    templates = svc.chat_templates
    if not templates.supported():
        return _error(400, "this model's prompt is not made by a template")
    now = library.get(ident)
    if now is not None and req.get("rev") != now.rev:
        raise chat_templates.Moved(now)
    if (used := chat_templates.used_by(svc).get(ident)) and isinstance(req.get("source"), str):
        checks = templates.look(_source(req))["checks"]
        if any(c["level"] == "stop" for c in checks):
            return 409, {"error": {"message": f"{ident} is used by {', '.join(used)}, and the new text does not pass the checks"}, "checks": checks}
    saved = library.save(ident, req, templates.family, templates.original_sha())
    templates.look_over((ident,))
    return 200, {"template": row(svc, saved)}
