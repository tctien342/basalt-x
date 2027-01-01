"""The comparisons over HTTP (serve/compare), guarded like /v1/benchmarks. `get` and `post` take the shown Service and return (status, JSON); `events` and `file` are what the handler
sends otherwise. The whole contract: serve/compare/README.md.

    GET  /v1/comparisons?limit=&before=&q= | ?ids=a,b      {comparisons: [row], next}, the newest first
    POST /v1/comparisons                                   a spec -> the whole comparison; {comparisons: [spec]} -> {comparisons: [row]}, all or none
    GET  /v1/comparisons/<id>[/events | /files/<k>]        one whole; its live events; the bytes of a file
    POST /v1/comparisons/<id>/aliases                      {model, effort?}: one alias more, the answers that are there stay
    POST /v1/comparisons/<id>/pause | resume | stop | move | set | delete, /v1/comparisons/<id>/answers/<n>/stop | again | mend
    GET  /v1/comparisons/queue, POST /v1/comparisons/queue/pause | resume | skip
    GET  /v1/comparisons/setting, POST the same            what all comparisons do while another request runs

400 with `error.fields` for bad input, 404 for what is not there, 409 for what cannot be done now."""
from __future__ import annotations

import re

from serve.api.train import _call, _error
from serve.compare.spec import BODY_MAX
from serve.train.store import Invalid

PREFIX = "/v1/comparisons"
SETTING = PREFIX + "/setting"
OWN_WHAT = "comparisons can be read and changed"
OFF = "this server keeps no comparisons"
IDS_MAX, LIST_MAX = 100, 100
ONE = re.compile(r"/v1/comparisons/([0-9a-f]{12})(?:/(pause|resume|stop|move|set|delete|aliases)|/answers/(\d{1,3})/(stop|again|mend))?")
EVENTS, FILE = re.compile(r"/v1/comparisons/([0-9a-f]{12})/events"), re.compile(r"/v1/comparisons/([0-9a-f]{12})/files/(\d{1,2})")
__all__ = ["BODY_MAX", "OWN_WHAT", "PREFIX", "events", "file", "get", "owns", "post"]


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def _done(fn) -> tuple[int, dict]:
    status, body = _call(fn)
    return (status, {"error": {**body["error"], "fields": body["errors"]}}) if "errors" in body else (status, body)


def _center(svc):
    if getattr(svc, "comparisons", None) is None:
        raise KeyError(OFF)
    return svc.comparisons


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    asked = lambda k: (query.get(k) or [""])[0]     # noqa: E731

    def number(k, default, most):
        if not (text := asked(k)):
            return default
        if not re.fullmatch(r"[1-9]\d{0,17}", text) or most and int(text) > most:
            raise Invalid({k: "a whole number above 0" + (f", at most {most}" if most else "")})
        return int(text)

    def answer():
        center = _center(svc)
        if path == PREFIX:
            ids = [x for x in asked("ids").split(",") if x]
            if len(ids) > IDS_MAX:
                raise Invalid({"ids": f"at most {IDS_MAX}"})
            return 200, center.rows(ids) if "ids" in query else center.rows(None, number("before", None, None), asked("q").strip()[:200], number("limit", 30, LIST_MAX))
        if path == PREFIX + "/queue":
            return 200, center.line()
        if path == SETTING:
            return 200, center.shown_setting()
        m = ONE.fullmatch(path)
        if not m or m[2] or m[3]:
            return _error(404, "not found")
        return 200, center.get(m[1])
    return _done(answer)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    def answer():
        center = _center(svc)
        if path == PREFIX:
            if "comparisons" not in req:
                return 200, center.get(center.add([req], True)[0])
            many = req["comparisons"]
            if set(req) != {"comparisons"} or not isinstance(many, list) or not many:
                raise Invalid({"comparisons": "a list with at least one, and nothing beside it"})
            return 200, {"comparisons": center.rows(center.add(many, False))["comparisons"]}
        if path == SETTING:
            return 200, center.set_all(req)
        if path in (PREFIX + "/queue/pause", PREFIX + "/queue/resume"):
            center.pause(path.endswith("pause"))
            return 200, center.line()
        if path == PREFIX + "/queue/skip":
            center.skip()
            return 200, center.line()
        m = ONE.fullmatch(path)
        if not m or not (m[2] or m[3]):
            return _error(404, "not found")
        ident, what = m[1], m[2] or m[4]
        if what in ("pause", "resume"):
            center.pause(what == "pause", ident)
        elif what == "stop":
            center.stop(ident, int(m[3]) if m[3] else None)
        elif what == "again":
            center.again(ident, int(m[3]))
        elif what == "mend":
            if set(req) - {"said"}:
                raise Invalid({k: "unknown field" for k in set(req) - {"said"}})
            center.mend(ident, int(m[3]), req.get("said", ""))
        elif what == "aliases":
            center.extend(ident, req)
        elif what == "set":
            center.set(ident, req)
        elif what == "move":
            center.move(ident, req.get("to"), req.get("before"))
            return 200, center.line()
        else:
            center.delete(ident)
            return 200, {"id": ident, "deleted": True}
        return 200, center.get(ident)
    return _done(answer)


def events(svc, path: str):
    """None when `path` names no events; else (what `Center.events` gives, None) or (None, the refusal)."""
    if not (m := EVENTS.fullmatch(path)):
        return None
    found = []
    status, body = _done(lambda: (found.append(_center(svc).events(m[1])), (200, {}))[1])
    return (found[0], None) if found else (None, (status, body))


def file(svc, path: str):
    """The same for the bytes of a file."""
    if not (m := FILE.fullmatch(path)):
        return None
    found = []
    status, body = _done(lambda: (found.append(_center(svc).file(m[1], int(m[2]))), (200, {}))[1])
    return (found[0], None) if found else (None, (status, body))
