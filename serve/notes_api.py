"""The notes page's HTTP API (ui/src/features/notes): read and manage the agent notes (serve/notes.py) and their inbox, and
run the dream (serve/dream.py). `get` and `post` take the shown Service and return (status, JSON); the handler
authorizes, checks the origin and reads the body. 404: no store (no dream, for the dream routes); 400: bad input; 409:
the store refused the op; 503: the store's file failed. Writes go through `Notes.apply(source="ui", batch="ui-...")`
and `/notes/inbox/restore` through `Notes.inbox_restore(batch="ui-...")`, so each can be undone. `/notes/project` sets a
project's description and aliases (400 on a conflict). `/notes/search` {question, category?} writes nothing: the search in plain
words (serve/note_search.py) with what was searched, a POST because the question may be long and does not belong in an address.
`/notes/decide` {id, follow} is the owner's answer to a global preference (the overview's `asked` lists the open ones); the
console's chat has no tool for it. `/notes/note` alone carries `around`, the notes closest in meaning (`Notes.around`),
and `alias`, the agent that wrote it. `/notes/facts` {note?, q?} lists the short rows made from the notes (serve/facts.py), `facts/edit`, `facts/delete` and
`facts/restore` change one, `facts/read` has the notes read that were not yet.
`space`, in the query or the JSON, names another store than the shared one (serve/note_spaces.py; 404 for an unknown one); the
overview lists them in `spaces`.
"""
from __future__ import annotations

import re
import sqlite3

from serve import notes as store_mod
from serve.note_spaces import space_name

GET = frozenset({"/notes/overview", "/notes/stamp", "/notes/list", "/notes/note", "/notes/global", "/notes/batch",
                 "/notes/inbox", "/notes/dream/log", "/notes/facts"})
POST = frozenset({"/notes/create", "/notes/edit", "/notes/delete", "/notes/restore", "/notes/revert", "/notes/undo",
                  "/notes/project", "/notes/search", "/notes/decide",
                  "/notes/facts/edit", "/notes/facts/delete", "/notes/facts/restore", "/notes/facts/read",
                  "/notes/inbox/restore", "/notes/inbox/dismiss", "/notes/dream/run", "/notes/dream/cancel"})
PLACEMENT = "system message after the client's leading system messages; new conversations only"
WHY = "deleted in the notes page"
NO_SPACE = "there are no notes of that name"
_BATCH = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _error(code: int, message: str) -> tuple[int, dict]:
    return code, {"error": {"message": message}}


def _clean(fn, *args):
    """A store validator for a request field: its refusal is a 400."""
    try:
        return fn(*args)
    except store_mod._Refuse as exc:
        raise ValueError(str(exc)) from None


def _number(query: dict, name: str, default: int, lo: int, hi: int) -> int:
    raw = (query.get(name) or [""])[0]
    if not raw:
        return default
    if not re.fullmatch(r"\d{1,9}", raw) or not lo <= int(raw) <= hi:
        raise ValueError(f"{name} is a whole number of {lo}-{hi}")
    return int(raw)


def _batch(value) -> str:
    if not isinstance(value, str) or not _BATCH.match(value):
        raise ValueError("batch is a batch id (letters, digits, - and _)")
    return value


def _id(req: dict) -> str:
    ident = req.get("id")
    if store_mod.parse_id(ident) is None:
        raise ValueError('id is a note id like "quizlm#4"')
    return ident


def _inbox_id(req: dict) -> str:
    ident = req.get("id")
    if store_mod.inbox_id(ident) is None:
        raise ValueError('id is an inbox id like "inbox#3"')
    return ident


def _written(batch: str, results: list, many: bool = False) -> tuple[int, dict]:
    """One write's answer: its batch id and its result (`results` when `many`); 409 when the store refused an op, with the
    first reason as `error.message` too."""
    out = {"batch": batch, **({"results": results} if many else {"result": results[0]})}
    refused = next((r["error"] for r in results if "error" in r), None)
    return (200, out) if refused is None else (409, {**out, "error": {"message": refused}})


def _space(svc, shared, value):
    """The store a request names with `space` (serve/note_spaces.py): one there is, or one that an alias has; None for none."""
    spaces = getattr(svc, "note_spaces", None)
    try:
        name = space_name(value)
    except ValueError:
        return None
    if not name or spaces is None:
        return None if name else shared
    return spaces.get(name, make=name in spaces.used())


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    """GET `path` (one of GET) with the parsed query string."""
    store = getattr(svc, "notes", None)
    if store is None:
        return _error(404, "this model has no notes (--mini-tools-notes)")
    if (store := _space(svc, store, (query.get("space") or [""])[0])) is None:
        return _error(404, NO_SPACE)
    try:
        if path == "/notes/overview":
            stamp = store.stamp()                      # first: a write during the reads shows as a newer stamp
            stats, (rev, _) = store.stats(), store.global_rev()
            dream = getattr(svc, "dream", None)
            return 200, {"stamp": stamp, "stats": stats, "dream": dream.state() if dream else None,
                         "tags": store.tags(), "kinds": store.kinds(), "asked": store.asked(),
                         "space": store.space, "spaces": svc.note_spaces.listing() if getattr(svc, "note_spaces", None) else [],
                         "global": {"rev": rev, "tokens": stats["global_tokens"], "cap": stats["global_cap"],
                                    "target": stats["global_target"]}}
        if path == "/notes/stamp":
            dream = getattr(svc, "dream", None)
            return 200, {"stamp": store.stamp(), "dream_active": bool(dream and dream.active)}
        if path == "/notes/list":
            return 200, _list(store, query)
        if path == "/notes/note":
            ident = (query.get("id") or [None])[0]
            return 200, {**store.note(ident), "around": store.around(ident), "alias": store.writer(ident)}
        if path == "/notes/global":
            rev, text = store.global_rev()
            return 200, {"rev": rev, "text": text, "tokens": store.count_tokens(text), "cap": store_mod.GLOBAL_CAP,
                         "target": store_mod.GLOBAL_TARGET, "placement": PLACEMENT}
        if path == "/notes/batch":
            return 200, store.batch_revs(_batch((query.get("id") or [None])[0]))
        if path == "/notes/inbox":
            return 200, store.inbox_listing(_number(query, "limit", 50, 1, store_mod.MAX_LIST),
                                            _number(query, "offset", 0, 0, 10 ** 9))
        if path == "/notes/facts":
            found = store.facts.listing((query.get("note") or [None])[0], (query.get("q") or [""])[0], _number(query, "limit", store_mod.MAX_LIST, 1, store_mod.MAX_LIST),
                                        _number(query, "offset", 0, 0, 10 ** 9))
            return 200, {**found, "reading": store in svc.fact_stores()}
        dream = getattr(svc, "dream", None)            # /notes/dream/log
        return 200, {"runs": dream.history(_number(query, "limit", 20, 1, 100), store) if dream else []}
    except ValueError as exc:
        return _error(400, str(exc))
    except sqlite3.Error:
        return _error(503, "the note store is unavailable")


def _list(store, query: dict) -> dict:
    category = (query.get("category") or [""])[0] or None
    q = (query.get("q") or [""])[0].strip()
    kind = (query.get("kind") or [""])[0] or None
    tag = (query.get("tag") or [""])[0] or None
    deleted = (query.get("deleted") or ["0"])[0]
    if deleted not in ("0", "1"):
        raise ValueError("deleted is 0 or 1")
    if q:                                              # the hybrid search: live notes only, no hit counted
        limit = _number(query, "limit", store_mod.MAX_SEARCH, 1, store_mod.MAX_SEARCH)
        found = store.get(queries=[q], category=category, k=limit, count_hits=False, kind=kind, tag=tag)["results"][0]["notes"]
        rows = [{**{k: v for k, v in store.note(n["id"]).items() if k != "history"}, "score": n["score"]} for n in found]
        return {"total": len(rows), "notes": rows, "query": q}
    return store.listing(category, deleted == "1", _number(query, "limit", 50, 1, store_mod.MAX_LIST),
                         _number(query, "offset", 0, 0, 10 ** 9), (query.get("sort") or ["updated"])[0] or "updated",
                         kind, tag)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    """POST `path` (one of POST) with its JSON object."""
    store, dream = getattr(svc, "notes", None), getattr(svc, "dream", None)
    if store is None:
        return _error(404, "this model has no notes (--mini-tools-notes)")
    if (store := _space(svc, store, req.get("space"))) is None:
        return _error(404, NO_SPACE)
    if dream is None and path.startswith("/notes/dream/"):
        return _error(404, "this model has no notes dream (--mini-tools-notes dream)")
    try:
        if path == "/notes/dream/run":
            out = dream.start_now(store)
            return (202 if out["started"] else 409), out
        if path == "/notes/dream/cancel":
            return 200, dream.cancel_now()
        if path == "/notes/undo":
            batch = _batch(req.get("batch"))
            return 200, {"reverted": store.undo(batch, "ui" if batch.startswith("ui-") else "dream")}
        if path == "/notes/search":
            if store.searcher is None:
                return _error(404, "this server cannot search the notes in plain words")
            got = store.searcher.search(req.get("question"), req.get("category") or None, count_hits=False)
            return 200, {**got, "notes": [{k: v for k, v in store.note(n["id"]).items() if k != "history"} for n in got["notes"]]}
        if path.startswith("/notes/facts/"):
            return 200, _fact(svc, store, path.rpartition("/")[2], req)
        batch = store_mod.ui_batch()
        if path == "/notes/project":
            out = store.apply([{"op": "project", **{k: req.get(k) for k in ("category", "about", "aliases")}}],
                              source="ui", batch=batch)[0]
            return _error(400, out["error"]) if "error" in out else (200, {"batch": batch, "result": out})
        if path == "/notes/decide":
            if type(req.get("follow")) is not bool:
                raise ValueError("follow is true or false")
            return _written(batch, [store.decide(_id(req), req["follow"], batch)])
        if path == "/notes/inbox/restore":
            return _written(batch, [store.inbox_restore(_inbox_id(req), batch)])
        if path == "/notes/inbox/dismiss":
            out = store.inbox_dismiss(_inbox_id(req), req.get("why"))
            return (409, {"result": out, "error": {"message": out["error"]}}) if "error" in out else (200, {"result": out})
        if path == "/notes/restore":
            return _written(batch, [store.restore(_id(req), "ui", batch)])
        if path == "/notes/revert":
            rev = req.get("rev")
            if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
                raise ValueError("rev is a revision number")
            return _written(batch, [store.revert(rev, "ui", batch)])
        return _written(batch, store.apply(_ops(store, path, req), source="ui", batch=batch), many=path == "/notes/edit")
    except ValueError as exc:
        return _error(400, str(exc))
    except sqlite3.Error:
        return _error(503, "the note store is unavailable")


def _fact(svc, store, what: str, req: dict) -> dict:
    """/notes/facts/edit, delete, restore {id} (what a row says, serve/facts.py) and read: all notes of the store that have none yet are read for them."""
    if what == "read":
        store.facts.wanted = True
        svc.curator.wake()
        return {"waiting": len(store.facts.waiting())}
    ident = req.get("id")
    if type(ident) is not int:
        raise ValueError("id is the number of a fact")
    try:
        if what == "edit":
            return {"id": ident, **store.facts.edit(ident, req)}
        store.facts.switch(ident, what == "restore")
        return {"id": ident}
    except KeyError as exc:
        raise ValueError(exc.args[0]) from None


def _ops(store, path: str, req: dict) -> list[dict]:
    """The store ops of /notes/create, /notes/edit or /notes/delete, every field checked first (a bad one is a 400)."""
    if path == "/notes/create":
        text = _clean(store_mod._text, req.get("text"))
        return [{"op": "add", "category": _clean(store_mod._category, req.get("category")), "text": text,
                 "title": _clean(store_mod._title, req.get("title"), text), "kind": _clean(store_mod._kind, req.get("kind")),
                 "tags": _clean(store_mod._tags, req.get("tags"))}]
    ident = _id(req)
    if path == "/notes/delete":
        why = req.get("why", WHY)
        if not isinstance(why, str) or not why.strip():
            raise ValueError("why is a short text")
        return [{"op": "delete", "id": ident, "why": why}]
    edit = {}                                          # /notes/edit
    if req.get("text") is not None:
        edit["text"] = _clean(store_mod._text, req["text"])
    if req.get("title") is not None:
        edit["title"] = _clean(store_mod._title, req["title"], edit.get("text", "x"))
    if req.get("kind") is not None:
        edit["kind"] = _clean(store_mod._kind, req["kind"])
    if req.get("tags") is not None:
        edit["tags"] = _clean(store_mod._tags, req["tags"])
    ops = [{"op": "edit", "id": ident, **edit}] if edit else []
    if req.get("category") is not None:
        category = store.resolve(_clean(store_mod._category, req["category"]))
        if category != store.note(ident)["category"]:
            ops.append({"op": "move", "id": ident, "category": category})
    if not ops:
        raise ValueError("edit needs a text, title, kind, tags or another category")
    return ops
