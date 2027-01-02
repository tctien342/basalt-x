"""The sandbox folder of one conversation of the console over HTTP (serve/scratch.py): what the page's Sandbox panel shows and its Files dialog does. Guarded like /v1/chats. `<chat>`:
the id of a conversation as /v1/chats has it. Only the folder of that conversation is reached: names are walked part by part without following a link (serve/workspace.py), and a new fork has
that of the conversation it left, as in its replies.

    GET  /v1/folder/<chat>?model=      {available, exists, running: a tool works in it now, files, bytes, more: there are more files than were counted, at: last use,
                                       until: when it is cleared if nothing uses it, network: whether the sandboxed tools of that alias reach one (null: it has none),
                                       jobs: [{id, tool, state: running | done | failed | stopped, seconds}], room: bytes of one upload,
                                       cleared: {at, why: idle | room | large | lost} of the folder it had, until it has a new one, or null, newest: [{path, size, at}], the NEWEST last written,
                                       disk: {used: bytes, hidden files too as of the last run, most}, usage: what its runs use (serve/usage.py), or null:
                                         {now: {at, began: seconds of a clock, cpu: seconds used since `began`, memory: bytes, processes, cpus, room: the limits, or null} or null,
                                          last: {cpu, peak, seconds} of the last work that took a second or more, or null}}
    GET  /v1/folder/<chat>/list?path=  {folder, entries: [{name, dir, size, at}], left_out: hidden names, links and those over LISTED}, the folders first
    POST /v1/folder/<chat>/upload?path=&name=   the file as the raw body -> {path, name, size}; a name that is taken gets a number, nothing is written over
    POST /v1/folder/<chat>/file        {path} -> its bytes, to be saved or shown by the page that asked
    POST /v1/folder/<chat>/page|text   {path, page} as /v1/tools/storage/page and /text (serve/file_view.py)

To look does not make the folder live longer; an upload does, and makes the folder when there is none."""
from __future__ import annotations

import contextlib
import heapq
import os
import re
import secrets
import stat
import time

from serve import file_store, file_view, scratch, uploads, usage, workspace
from serve.api.train import _call, _error
from serve.chats import CHAT_ID
from serve.sandbox import USER
from serve.tool_prompt import jailed

PREFIX = "/v1/folder/"
OWN_WHAT = "the files of a conversation's sandbox can be read and added to"
ONE = re.compile(rf"/v1/folder/({CHAT_ID.pattern})(?:/(list|upload|file|page|text))?")
UPLOAD_MAX = 12 << 20                               # bytes of one file, as of an attachment (ui/src/features/chat/attach.ts)
LISTED, COUNTED, NEWEST = 500, 20_000, 2            # entries of one folder that are listed, entries of all that are counted, and files that are named with the count
AGAIN_S = 3.0                                       # while a tool runs the page asks every second: what was counted holds so long
NONE = "this conversation has no folder now: one is cleared when nothing used it for 7 days, when others need the room, and when it holds too much"
OFF = "this server keeps no folder for a conversation"


def owns(path: str) -> bool:
    return path.startswith(PREFIX)


def is_upload(path: str) -> bool:
    return (m := ONE.fullmatch(path)) is not None and m[2] == "upload"


def _store(svc):
    return getattr(getattr(svc, "system_tools", None), "scratch", None)


def _held(svc, chat: str) -> tuple[str, str, dict] | None:
    """(name, path, what is known) of the conversation's folder. A fork that has not been answered yet: of the conversation it left."""
    store = _store(svc)
    if store is None:
        return None
    if (held := store.of_chat(chat, USER)) is None and (main := svc.chats.main(chat) if getattr(svc, "chats", None) is not None else None):
        held = store.of_chat(main, USER)
    return held if held is not None and os.path.isdir(held[1]) else None


def _root(svc, chat: str) -> str:
    if (held := _held(svc, chat)) is None:
        raise KeyError(NONE)
    return held[1]


_counted: tuple = ("", 0.0, None)                    # (folder, until, what): the one that was asked for last


def _count(root: str, again: bool = True) -> tuple[int, int, bool, list]:
    """(files, their bytes, whether COUNTED was reached, the newest). What is hidden and what is a link does not count. `again`: False takes what was counted a moment ago."""
    global _counted
    began, (of, until, got) = time.monotonic(), _counted
    if again or of != root or began > until:
        got = _walked(root)
        _counted = root, (now := time.monotonic()) + max(AGAIN_S, 20 * (now - began)), got
    return got


def _walked(root: str) -> tuple[int, int, bool, list]:
    files, size, seen, newest = 0, 0, 0, []

    def all_of(more: bool) -> tuple[int, int, bool, list]:
        return files, size, more, [{"path": p.encode("utf-8", "replace").decode(), "size": n, "at": at} for at, p, n in sorted(newest, reverse=True)]
    with contextlib.suppress(OSError):
        for where, folders, names, fd in os.fwalk(root, follow_symlinks=False):
            folders[:] = [n for n in folders if n[0] != "."]
            seen += len(folders)
            if seen > COUNTED:
                return all_of(True)
            for name in names:
                seen += 1
                if seen > COUNTED:
                    return all_of(True)
                if name[0] == ".":
                    continue
                with contextlib.suppress(OSError):
                    at = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISREG(at.st_mode):
                        files, size = files + 1, size + at.st_size
                        (heapq.heappush if len(newest) < NEWEST else heapq.heappushpop)(newest, (at.st_mtime, f"/tmp{where[len(root):]}/{name}", at.st_size))
    return all_of(False)


def _network(svc, model: str | None) -> bool | None:
    """Of the tools that run in the folder. An alias that gets them only when a chat asks (`working_folder`): as it would have them then."""
    meta = svc._alias_meta(model) if model else svc._alias_meta()
    for has in (meta, svc._with_folder(meta)):
        tools = svc.system_tools.chosen(has, svc.mini_sandbox)
        if jailed(tools):
            return any("net" in (t.get("kind"), *t.get("kinds", ())) for t in tools.own)
    return None


def _cleared(svc, chat: str) -> dict | None:
    """As `_held`: a fork that has not been answered yet had the folder of the conversation it left."""
    store = _store(svc)
    if f"chat:{chat}" not in store.keys and f"chat:{chat}" not in store.cleared and (main := svc.chats.main(chat) if getattr(svc, "chats", None) is not None else None):
        chat = main
    return store.cleared.get(f"chat:{chat}")


def _state(svc, chat: str, model: str | None) -> dict:
    store = _store(svc)
    if store is None:
        return {"available": False, "exists": False, "jobs": []}
    held = _held(svc, chat)
    out = {"available": True, "exists": held is not None, "network": _network(svc, model), "room": UPLOAD_MAX, "jobs": []}
    if held is None:
        return {**out, "cleared": _cleared(svc, chat)}
    ident, root, entry = held
    files, size, more, newest = _count(root, again=not entry["busy"])
    own = _store(svc).of_chat(chat, USER) is not None       # not what another chat runs there, which this one was only forked from
    return {**out, "newest": newest, "disk": {"used": max(size, entry["bytes"]), "most": scratch.EACH}, "usage": usage.of(root) if own else None,
            "running": entry["busy"] > 0, "files": files, "bytes": size, "more": more, "at": entry["at"], "until": entry["at"] + scratch.IDLE_S, "jobs": svc.system_tools.jobs.states(ident)}


def _list(root: str, path: str) -> dict:
    parts = workspace._parts(path or "/tmp")
    with workspace._said(path), workspace._folder(root, parts) as fd:
        rows, left = [], 0
        for name in os.listdir(fd):
            try:
                at = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError:                         # gone meanwhile
                continue
            if name[0] == "." or not (stat.S_ISREG(at.st_mode) or stat.S_ISDIR(at.st_mode)):
                left += 1
                continue
            folder = stat.S_ISDIR(at.st_mode)
            rows.append({"name": name.encode("utf-8", "replace").decode(), "dir": folder, "size": 0 if folder else at.st_size, "at": at.st_mtime})
    rows.sort(key=lambda r: (not r["dir"], r["name"].lower()))
    return {"folder": "/".join(["/tmp", *parts]), "entries": rows[:LISTED], "left_out": left + max(0, len(rows) - LISTED)}


class _Files:
    """A folder as serve/file_view.py reads a storage. Its names are (path, time, size), so that a file that changed is read again."""

    def __init__(self, root: str):
        self.root = root

    def name(self, path: str) -> str:
        with workspace.opened(self.root, path) as file:
            at = os.fstat(file.fileno())
        return f"{self.root}\0{at.st_mtime_ns}\0{at.st_size}\0{path}"

    @contextlib.contextmanager
    def opened(self, name: str, most: int):
        with file(self.root, name.split("\0", 3)[3], most) as got:
            yield got


@contextlib.contextmanager
def file(root: str, path, most: int | None = None):
    """(size, read) of a file of the folder. What is written behind its end meanwhile is not read."""
    if not isinstance(path, str):
        raise ValueError("path: of a file in /tmp")
    with workspace.opened(root, path) as got:
        size = left = os.fstat(got.fileno()).st_size
        if most is not None and size > most:
            raise ValueError(f"the file is larger than {most >> 20} MiB")

        def read(n: int) -> bytes:
            nonlocal left
            part = got.read(min(n, left))
            left -= len(part)
            return part
        yield size, read


def sent(svc, path: str, req: dict):
    """The file of a `/file` request, to be opened by the handler; None: another request."""
    m = ONE.fullmatch(path)
    return (lambda: file(_root(svc, m[1]), req.get("path"), file_store.MOST)) if m and m[2] == "file" else None


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    m, first = ONE.fullmatch(path), lambda key: (query.get(key) or [""])[0]
    if m is None or m[2] not in (None, "list"):
        return _error(404, "not found")
    return _call(lambda: (200, _list(_root(svc, m[1]), first("path")) if m[2] else _state(svc, m[1], first("model") or None)))


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    m = ONE.fullmatch(path)
    if m is None or m[2] not in ("page", "text"):
        return _error(404, "not found")

    def show():
        files = _Files(_root(svc, m[1]))
        if not isinstance(req.get("path"), str):
            raise ValueError("path: of a file in /tmp")
        name = files.name(req["path"])
        return 200, file_view.page(files, name, req.get("page")) if m[2] == "page" else file_view.text(files, name)
    return _call(show)


def upload(svc, path: str, query: dict, read, length: int) -> tuple[int, dict]:
    store, chat, first = _store(svc), ONE.fullmatch(path)[1], lambda key: (query.get(key) or [""])[0]
    if store is None:
        return _error(404, OFF)

    def put():
        parts = workspace._parts(first("path") or "/tmp")
        if parts[:1] == [os.path.basename(uploads.FOLDER)]:
            raise ValueError("the files attached to messages go into this folder by themselves: choose another one")
        if length > UPLOAD_MAX:
            raise ValueError(f"the file is larger than {UPLOAD_MAX >> 20} MiB")
        if store.free() < scratch.FREE + length:
            raise ValueError("the server's disk has no room for it")
        held = _held(svc, chat)
        ident = store.bind(chat, held[0] if held else None)
        root = store.take(ident, USER)
        try:
            if _count(root)[1] + length > scratch.EACH:
                raise ValueError(f"the folder would hold more than {scratch.EACH >> 30} GiB")
            return 200, _written(root, parts, uploads._file_name(first("name"), "", 1), read, length)
        finally:
            store.give(ident, root)
    return _call(put)


def _written(root: str, parts: list[str], name: str, read, length: int) -> dict:
    """Written under a name of its own first: a tool never sees half a file, and the link to the real name fails where that is taken."""
    where = "/".join(["/tmp", *parts])
    with workspace._said(where), workspace._folder(root, parts) as fd:
        owner, draft = os.fstat(fd), f".upload-{secrets.token_hex(8)}"
        out = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=fd)
        try:
            with os.fdopen(out, "wb") as file:
                left = length
                while left:
                    if not (part := read(min(left, 1 << 20))):
                        raise ValueError("the upload stopped early")
                    file.write(part)
                    left -= len(part)
                if os.geteuid() == 0:
                    os.fchown(file.fileno(), owner.st_uid, owner.st_gid)
            stem, dot, end = name.rpartition(".")
            for n in range(1, 1000):
                given = name if n == 1 else f"{stem}-{n}.{end}" if stem else f"{name}-{n}"
                try:
                    os.link(draft, given, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                    return {"path": f"{where}/{given}", "name": given, "size": length}
                except FileExistsError:
                    continue
            raise ValueError(f"too many files are named {name}")
        finally:
            os.unlink(draft, dir_fd=fd)
