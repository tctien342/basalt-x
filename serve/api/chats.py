"""The console's conversations over HTTP (serve/chats.py), guarded like /v1/train. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/chats                {available, chats: [{id, title, rev, updated, messages: how many}]}, the newest first
    GET  /v1/chats/<id>           {id, title, rev, updated, settings, messages}
    GET  /v1/chats/<id>/last      the same with the last messages only, `before`: how many come before them; files of some size without `url`, with `later`
    POST /v1/chats/<id>           {rev, title, settings, messages} -> {id, rev, updated}; `rev`: the one it was made from, 0 for a new one; with
                                  `keep`: so many of the first messages of that revision stay, `messages` come behind them
    POST /v1/chats/<id>/delete
    GET  /v1/context/<id>         what the model has of it when its alias folds old parts (serve/folds.py): {budget, used, nodes, archived}

404: no such conversation, or this server keeps none, or nothing of it is folded; 409: another page saved it since ({"rev"})."""
from __future__ import annotations

import re

from serve.api.train import _call, _error
from serve.chats import BODY_MAX, Newer

PREFIX = "/v1/chats"
CONTEXT = "/v1/context/"
OWN_WHAT = "the conversations of the console can be read and changed"
ONE = re.compile(r"/v1/chats/([a-z0-9-]+)(/delete|/last)?")
OFF = "this server keeps no conversations"
__all__ = ["BODY_MAX", "CONTEXT", "OWN_WHAT", "PREFIX", "get", "owns", "post"]


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith((PREFIX + "/", CONTEXT))


def get(svc, path: str) -> tuple[int, dict]:
    chats = getattr(svc, "chats", None)
    if chats is None:
        return (200, {"available": False, "chats": []}) if path == PREFIX else _error(404, OFF)
    if path == PREFIX:
        return _call(lambda: (200, chats.list()))
    if path.startswith(CONTEXT):
        return _call(lambda: _folded(svc, chats.get(path.removeprefix(CONTEXT))))
    m = ONE.fullmatch(path)
    if not m or m[2] == "/delete":
        return _error(404, "not found")
    return _call(lambda: (200, chats.last(m[1]) if m[2] else chats.get(m[1])))


def _folded(svc, chat: dict) -> tuple[int, dict]:
    view = svc.folds.view(svc, chat) if svc.folds is not None else None
    return (200, view) if view is not None else _error(404, "nothing of this conversation is folded")


def _delete(svc, ident: str) -> dict:
    """With what was folded of it."""
    if svc.folds is not None:
        chat = svc.chats.get(ident)
        try:
            svc.folds.forget(svc, chat)
        except Exception as exc:                # noqa: BLE001 - the chat goes all the same; its notes go by their age
            print(f"[server] infinity: the notes of {ident} stay: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
    return svc.chats.delete(ident)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    chats, m = getattr(svc, "chats", None), ONE.fullmatch(path)
    if chats is None or not m or m[2] == "/last":
        return _error(404, OFF if chats is None else "not found")
    try:
        return _call(lambda: (200, _delete(svc, m[1]) if m[2] else chats.save(m[1], req)))
    except Newer as exc:
        return 409, {"error": {"message": str(exc)}, "rev": exc.rev}
