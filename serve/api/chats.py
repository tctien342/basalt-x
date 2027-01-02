"""The console's conversations over HTTP (serve/chats.py), guarded like /v1/train. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/chats                {available, chats: [{id, title, rev, updated, messages: how many, main: the one it is a fork of}]}, the newest first
    GET  /v1/chats/<id>           {id, title, rev, updated, settings, messages, fork: {main, at: the message where it left it}}; `main` and `fork` only of a fork
    GET  /v1/chats/<id>/last      the same with the last messages only, `before`: how many come before them; files of some size without `url`, with `later`
    POST /v1/chats/<id>           {rev, title, settings, messages} -> {id, rev, updated}; `rev`: the one it was made from, 0 for a new one; with
                                  `keep`: so many of the first messages of that revision stay, `messages` come behind them;
                                  with `fork` {main, at, from: [id, rev]}: a fork; a new one takes the messages of `keep` from `from`
    POST /v1/chats/<id>/delete    {forks: how many the user knows that go with it}; 409 with {forks} when there are more
    GET  /v1/context/<id>         what the model has of it when its alias folds old parts (serve/folds.py): {budget, used, nodes, archived}

404: no such conversation, or this server keeps none, or nothing of it is folded; 409: another page saved it since ({"rev"})."""
from __future__ import annotations

import re

from serve.api.train import _call, _error
from serve.chats import BODY_MAX, Forked, Newer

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


def _delete(svc, ident: str, forks) -> dict:
    """With its forks, with what was folded of them, and with their sandbox folders."""
    own, others = svc.chats.forks(ident)
    gone = [svc.chats.get(i) for i in (ident, *own)] if svc.folds is not None else []
    done = svc.chats.delete(ident, forks if type(forks) is int else 0)
    if (folders := getattr(getattr(svc, "system_tools", None), "scratch", None)) is not None:
        for i in (ident, *own):
            folders.forget(i)
    for chat in gone:
        try:
            svc.folds.forget(svc, chat, (svc.chats.get(i) for i in others))
        except Exception as exc:                # noqa: BLE001 - the chat goes all the same; its notes go by their age
            print(f"[server] infinity: the notes of {chat['id']} stay: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
    return done


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    chats, m = getattr(svc, "chats", None), ONE.fullmatch(path)
    if chats is None or not m or m[2] == "/last":
        return _error(404, OFF if chats is None else "not found")
    try:
        return _call(lambda: (200, _delete(svc, m[1], req.get("forks")) if m[2] else chats.save(m[1], req)))
    except Newer as exc:
        return 409, {"error": {"message": str(exc)}, "rev": exc.rev}
    except Forked as exc:
        return 409, {"error": {"message": str(exc)}, "forks": exc.forks}
