"""The Knowledge page's HTTP API (serve/knowledge/center.py), guarded like /v1/train. `get`, `post` and `upload` take the shown
Service and return (status, JSON).

    GET  /v1/knowledge                              {available, reason, sources, files, upload_mib, every_h, who: {writer, checker}}: `who` is set in /v1/helper
    GET  /v1/knowledge/sources/<id>                 the source: summary, checks, versions, page_list, left (facts that did not fit, by section), sample (the first facts of a dataset)
    GET  /v1/knowledge/sources/<id>/page?sha=H      {text, facts, dropped}: what was read of a page, and what was written from it
    GET  /v1/knowledge/sources/<id>/facts?state=S&start=N   {counts, facts}: 100 of the facts that are in, look (the models disagree), weak, left, known, same or dropped
    GET  /v1/knowledge/passage?id=P&around=N        one passage {id, source, title, heading, text, link, at, before, after}: `before`, `after` are the ids beside it on its page or null;
                                                    with around=1-5 also around: {before, after}, each [{id, heading, text}] in the page's order
    POST /v1/knowledge/search                       {query, sources?: [ids], limit?: 1-10, else the setting knowledge-passages}: {passages: [{id, source, source_name, title, heading, text, link, at, score}], ms, how, reranked, rerank_ms: null or its part of ms}
    POST /v1/knowledge/find                         {name}: libraries of that name in Context7's list | {library}: the links of its own documentation; nothing is kept
    POST /v1/knowledge/look                         {link, dataset?}: what is behind it; nothing is kept
    POST /v1/knowledge/sources                      {link, name?, every_h?, dataset?} (read at once) | {name} (for uploads)
                                                    about?: one line for the model that looks things up; origin_note?: "claude": looked up only, never trained on
                                                    wants_pack?: false (default): read, cut and indexed, no model works on it; true: also learned for a pack. `write` and `train` set it
                                                    script?: {text, workers?}, for a dataset: tried before under /v1/scripts
                                                    dataset, for the link of one on Hugging Face: {config?, split?, columns?: {question, answer, subject, relation | messages | text, title}, rows?}
    POST /v1/knowledge/sources/<id>/edit            {name?, every_h?, retrain?, wants_pack?, about?, origin_note?: "claude", or null with sure: true, script?: {blocks} or null, fact_script?: the same}: `script`: tried before under /v1/scripts, everything is prepared anew; `fact_script`: behind the facts that a model picks, from the next writing on; `retrain`: when the night wrote its text anew, its pack goes into the night queue
    POST /v1/knowledge/sources/<id>/check|stop|delete
    POST /v1/knowledge/sources/<id>/write           {languages?, facts?, wordings?, night?, subject?}: the learning text, by the writer that is set
    POST /v1/knowledge/sources/<id>/train           {night?}: a pack from the learning text as it is: a job of /v1/train, started at once or in the night queue -> the job
    POST /v1/knowledge/sources/<id>/advise          {question?}: what the training advisor says of the pack, as in api/train.py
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
SOURCE = re.compile(r"/v1/knowledge/sources/([a-z0-9-]+)")
ACTION = re.compile(r"/v1/knowledge/sources/([a-z0-9-]+)/(page|facts|fact|edit|check|stop|delete|remove|upload|write|train|advise)")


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
        if path == PREFIX + "/passage":
            return 200, center.passage((query.get("id") or [""])[0], (query.get("around") or ["0"])[0])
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
        if path == PREFIX + "/find":
            return 200, center.find(req)
        if path == PREFIX + "/search":
            return 200, center.search(req)
        if path == PREFIX + "/look":
            return 200, center.look(req)
        if path == PREFIX + "/sources":
            return 202, center.create(req)
        m = ACTION.fullmatch(path)
        if not m or m.group(2) in ("page", "facts", "upload"):
            return _error(404, "not found")
        ident, verb = m.groups()
        if verb in ("edit", "remove", "write", "fact", "train", "advise"):
            return (202 if verb in ("write", "train") else 200), getattr(center, verb)(ident, req)
        return (202 if verb == "check" else 200), getattr(center, verb)(ident)
    return _call(write)


def upload(svc, path: str, query: dict, read, length: int) -> tuple[int, dict]:
    center = getattr(svc, "knowledge", None)
    if center is None:
        return _error(404, OFF)
    return _call(lambda: (200, center.upload(ACTION.fullmatch(path).group(1), (query.get("name") or [""])[0], read, length)))
