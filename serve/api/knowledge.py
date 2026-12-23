"""The Knowledge page's HTTP API (serve/knowledge/center.py), guarded like /v1/train. `get`, `post` and `upload` take the shown
Service and return (status, JSON).

    GET  /v1/knowledge                              {available, reason, sources, files, upload_mib, every_h}
    GET  /v1/knowledge/sources/<id>                 the source: summary, checks, versions, page_list, left (facts that did not fit, by section)
    GET  /v1/knowledge/sources/<id>/page?sha=H      {text, facts, dropped}: what was read of a page, and what was written from it
    GET  /v1/knowledge/sources/<id>/facts?state=S&start=N   {counts, facts}: 100 of the facts that are in, look (the models disagree), left, known, same or dropped
    POST /v1/knowledge/models                       {writer?, checker?}: each null (the engine here) or {url, model, calls?, key?, thinking?, temperature?} -> the two
                                                    as shown, `key` only as true or false. In GET /v1/knowledge as `models`
    POST /v1/knowledge/models/look                  {url, key?} -> {url, models: [{id, owner, refused}], slots, calls, public, thinking, temperature}
    POST /v1/knowledge/models/try                   {url, model, key?, thinking?, temperature?} -> one page: {page, seconds, tok_s, facts, held, problems}
    POST /v1/knowledge/look                         {link}: what is behind it; nothing is kept
    POST /v1/knowledge/sources                      {link, name?, every_h?} (read at once) | {name} (for uploads)
    POST /v1/knowledge/sources/<id>/edit            {name?, every_h?}
    POST /v1/knowledge/sources/<id>/check|stop|delete
    POST /v1/knowledge/sources/<id>/write           {languages?, facts?, wordings?, test_in?, night?, subject?}: the learning text, by the writer that is set
    POST /v1/knowledge/sources/<id>/train           a pack from the learning text as it is: a job of /v1/train, started at once -> the job
    POST /v1/knowledge/sources/<id>/fact            {sha, ident | section, do: pin|unpin|drop|take|edit, fact?, answer?}: for the next writing
    POST /v1/knowledge/sources/<id>/remove          {file}: out of an upload source
    POST /v1/knowledge/sources/<id>/upload?name=F   the file as the raw body (application/octet-stream)

404: training is not configured (--train) or no such source; 400: bad input ({"errors": {field: reason}} for fields); 409: the
source is in no state for it; 502: the site could not be read."""
from __future__ import annotations

import re

from serve.api.train import OFF, _call, _error

PREFIX = "/v1/knowledge"
OWN_WHAT = "knowledge sources can be changed"
MODELS = {PREFIX + "/models": "models", PREFIX + "/models/look": "models_look", PREFIX + "/models/try": "models_try"}
SOURCE = re.compile(r"/v1/knowledge/sources/([a-z0-9-]+)")
ACTION = re.compile(r"/v1/knowledge/sources/([a-z0-9-]+)/(page|facts|fact|edit|check|stop|delete|remove|upload|write|train)")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def is_upload(path: str) -> bool:
    m = ACTION.fullmatch(path)
    return m is not None and m.group(2) == "upload"


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    center = getattr(svc, "knowledge", None)
    if center is None:
        return (200, {"available": False, "reason": OFF, "sources": []}) if path == PREFIX else _error(404, OFF)

    def read():
        if path == PREFIX:
            return 200, center.overview()
        if m := SOURCE.fullmatch(path):
            return 200, center.detail(m.group(1))
        if (m := ACTION.fullmatch(path)) and m.group(2) == "page":
            return 200, center.page(m.group(1), (query.get("sha") or [""])[0])
        if m and m.group(2) == "facts":
            start = (query.get("start") or ["0"])[0]
            return 200, center.facts(m.group(1), (query.get("state") or ["in"])[0], int(start) if re.fullmatch(r"\d{1,6}", start) else 0)
        return _error(404, "not found")
    return _call(read)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    center = getattr(svc, "knowledge", None)
    if center is None:
        return _error(404, OFF)

    def write():
        if path in MODELS:
            return 200, getattr(center, MODELS[path])(req)
        if path == PREFIX + "/look":
            return 200, center.look(req)
        if path == PREFIX + "/sources":
            return 202, center.create(req)
        m = ACTION.fullmatch(path)
        if not m or m.group(2) in ("page", "facts", "upload"):
            return _error(404, "not found")
        ident, verb = m.groups()
        if verb in ("edit", "remove", "write", "fact"):
            return (202 if verb == "write" else 200), getattr(center, verb)(ident, req)
        return (202 if verb in ("check", "train") else 200), getattr(center, verb)(ident)
    return _call(write)


def upload(svc, path: str, query: dict, read, length: int) -> tuple[int, dict]:
    center = getattr(svc, "knowledge", None)
    if center is None:
        return _error(404, OFF)
    return _call(lambda: (200, center.upload(ACTION.fullmatch(path).group(1), (query.get("name") or [""])[0], read, length)))
