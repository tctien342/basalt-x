"""The console's conversations over HTTP (serve/chats.py), guarded like /v1/train. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/chats                {available, chats: [{id, title, rev, updated, messages: how many}]}, the newest first
    GET  /v1/chats/<id>           {id, title, rev, updated, settings, messages}
    POST /v1/chats/<id>           {rev, title, settings, messages} -> {id, rev, updated}; `rev`: the one it was made from, 0 for a new one
    POST /v1/chats/<id>/delete

404: no such conversation, or this server keeps none; 409: another page saved it since ({"rev"})."""
from __future__ import annotations

import re

from serve.api.train import _call, _error
from serve.chats import BODY_MAX, Newer

PREFIX = "/v1/chats"
OWN_WHAT = "the conversations of the console can be read and changed"
ONE = re.compile(r"/v1/chats/([a-z0-9-]+)(/delete)?")
OFF = "this server keeps no conversations"
__all__ = ["BODY_MAX", "OWN_WHAT", "PREFIX", "get", "owns", "post"]


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def get(svc, path: str) -> tuple[int, dict]:
    chats = getattr(svc, "chats", None)
    if chats is None:
        return (200, {"available": False, "chats": []}) if path == PREFIX else _error(404, OFF)
    if path == PREFIX:
        return _call(lambda: (200, chats.list()))
    m = ONE.fullmatch(path)
    return _call(lambda: (200, chats.get(m[1]))) if m and not m[2] else _error(404, "not found")


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    chats, m = getattr(svc, "chats", None), ONE.fullmatch(path)
    if chats is None or not m:
        return _error(404, OFF if chats is None else "not found")
    try:
        return _call(lambda: (200, chats.delete(m[1]) if m[2] else chats.save(m[1], req)))
    except Newer as exc:
        return 409, {"error": {"message": str(exc)}, "rev": exc.rev}
