"""The /tmp that a conversation keeps between the runs of its own tools and skills (serve/system_tools.py, serve/skill_run.py): what npx or uvx loaded and what a
script wrote is there at the next call. Each conversation has a folder of its own on the disk; only that one is bound into its jail.

Which conversation a request belongs to: the client's session id, or, where it sends none, what was said. After a reply that used the folder the server notes a
digest of the conversation up to and with that reply (the texts, and the names of the tools it called: the ids of the calls do not come this far); a later request that begins with the same goes on
with the folder. The console's own chat also says its id (`chat`), which names the folder first: the page shows it and puts files into it (serve/api/folder.py), also
before anything was said. Two conversations under one digest have no folder there, also when one of them never used one: a new one is made. So a doubt costs a second download and never shows one chat's files to another.

A folder goes when nothing used it for IDLE_S, when all of them hold more than ALL (the oldest first), when it alone holds more than EACH, or with its chat. It outlives the
server: INDEX says whose each one is. What is not in it is cleared at the start. Of a chat whose folder was cleared it is remembered when and why (`cleared`), until it has a new one.

One server at a time has ROOT (a lock on LOCK, which the kernel gives back when the server ends, however it ends). Another one beside it, for a test, works in ROOT-2, which begins empty."""
from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import itertools
import json
import os
import pwd
import re
import secrets
import shutil
import subprocess
import threading
import time

from serve import workspace
from serve.tool_calls import Event

ROOT = "/var/lib/basalt-sandboxes"                  # not basalt-scratch: releases that had their folders there clear all of it when they start
INDEX, LOCK = "index.json", ".lock"                 # in ROOT, root's alone
WAIT_S = 10.0                                       # at a restart the server before may take a moment to end
IDLE_S = 7 * 86400.0
CLEARED = 500                                       # conversations of which a clearing is remembered
EACH, ALL, FREE = 4 << 30, 20 << 30, 20 << 30       # bytes: of one folder, of all, and what stays free on the disk
DELTA = 16 << 10                                    # characters of one event: some clients take no long line
_PICTURE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")   # clients keep a picture elsewhere and send back another address
_IDENT = re.compile(r"[0-9a-f]{24}")
_NAMED = ("chat:", "id:")                           # keys that are a name; the others are digests of what was said
WHY = {"idle": "nothing used it for 7 days", "room": "other chats needed the room", "large": "it had grown too large", "lost": "it was gone when the server started"}
_TAGGED = re.compile(r"<([a-zA-Z][\w-]*)>.*?</\1>", re.S)      # what clients put into a user's message and change later


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text") or "" for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def _turn(role: str, text: str, called=()) -> bytes:
    return f"{role}\0{''.join(_PICTURE.sub('', text).split())}\0{' '.join(called)}\1".encode("utf-8", "replace")


def _digests(messages: list, ends: list | None = None) -> tuple[object, list[str]]:
    """(the running digest of all of it, one digest behind each turn of the assistant, the last first). System texts and results of tools are left out.
    `ends` gets the index of the last message of each such turn, the first first."""
    now, after, i = hashlib.sha256(), [], 0
    while i < len(messages):
        role = messages[i].get("role") if isinstance(messages[i], dict) else None
        if role == "assistant":
            text, called = "", []
            while i < len(messages) and isinstance(messages[i], dict) and messages[i].get("role") == "assistant":     # some clients send one turn in pieces
                text += _text(messages[i])
                called += [str((c.get("function") or {}).get("name")) for c in messages[i].get("tool_calls") or [] if isinstance(c, dict)]
                i += 1
            now.update(_turn(role, text, called))
            after.append(now.hexdigest())
            if ends is not None:
                ends.append(i - 1)
            continue
        if role == "user":
            now.update(_turn(role, _TAGGED.sub("", _text(messages[i]))))
        i += 1
    return now, after[::-1]


def after(now, text: str, called) -> str:
    """The digest of a conversation that stood at `now` once this reply is in it."""
    now = now.copy()
    now.update(_turn("assistant", text, called))
    return now.hexdigest()


class Held:
    """One run's hold on the folder. `path`: None without one; `stop`: ends the run, also when the disk gets full; `note`: what the model has to know."""

    def __init__(self, path: str | None, stop):
        self.path, self.stop, self.note = path, stop, None


class Place:
    """The folder of the conversation of one request, looked up or made when a run needs it."""

    def __init__(self, store: "Scratch", session: str | None, messages: list, chat: str | None = None):
        self.store, self.session, self.messages, self.ident, self._now = store, session, messages, None, None
        self.chat = [f"chat:{chat}"] if chat else []
        self.back: dict = {}                 # path -> bytes, or what reads them: files that earlier answers showed (workspace.seen) and the user attached (serve/uploads.py)
        self._brought = set()                # the folders that have them
        self.given: dict[str, str] = {}      # files for the user (serve/workspace.py `send`): path -> what the answer shows of it
        self.heard = None                    # called with the digest of the conversation and this reply (Monitor.talk)
        self.lock = threading.Lock()

    def _find(self) -> str:
        with self.lock:
            if self.ident is None or self.ident not in self.store.folders:
                keys = [f"id:{self.session}"] if self.session else []
                if not keys:
                    self._now, keys = _digests(self.messages)
                self.ident = self.store.of(self.chat + keys)
                if self.chat:
                    self.store.name(self.chat[0], self.ident)
                if self.session:
                    self.store.note(keys[0], self.ident)
            return self.ident

    def known(self) -> str | None:
        """The folder it has already; None: none yet."""
        with self.lock:
            return self.ident or self.store.at(self.chat + ([f"id:{self.session}"] if self.session else _digests(self.messages)[1]))

    @contextlib.contextmanager
    def using(self, user: str, stop=None):
        """The folder for a run as `user`, kept until the run is over."""
        store = self.store
        if store.free() < FREE:
            store.clean(0)
            if store.free() < FREE:
                yield Held(None, stop)
                return
        ident = self._find()
        path, ends, over = store.take(ident, user), threading.Event(), threading.Event()

        def watch():
            while not over.wait(0.25):
                if stop is not None and stop.is_set() or store.free() < FREE // 2:
                    ends.set()
                    return
        threading.Thread(target=watch, daemon=True, name="scratch").start()
        held = Held(path, ends)
        held.note = store.told(ident)
        with self.lock:
            if path not in self._brought:
                self._brought.add(path)
                workspace.bring_back(path, self.back)
        try:
            yield held
        finally:
            over.set()
            if store.give(ident, path):
                self._brought.discard(path)
                held.note = f"/tmp held more than {EACH >> 30} GiB and was emptied: load what you need again"

    def following(self, reply):
        """The reply's events as they are; what the client gets of it names the conversation the next time."""
        text, calls, before = [], {}, []        # `before`: the answers of this reply that a message of the user ended (serve/steering.py), and those messages

        def with_files():
            """The files go behind the text: before the first call to the client's tools, or at the end."""
            for item in reply:
                if self.given and (item[0] == "done" or item[0] == "event" and item[1].kind in ("tool_start", "tool_call")):
                    files, self.given = "\n\n".join(self.given.values()), {}
                    files = ("\n\n" if text else "") + files + "\n"
                    for i in range(0, len(files), DELTA):
                        yield "event", Event("content", files[i:i + DELTA])
                yield item
        try:
            for item in with_files():
                if item[0] == "event":
                    if item[1].kind == "content":
                        text.append(item[1].text or "")
                    elif item[1].kind in ("tool_start", "tool_call"):       # a call that is streamed has a start alone
                        calls[item[1].call.id] = item[1].call.name
                elif item == ("guard", "call") and calls:       # the last one is taken back
                    calls.popitem()
                elif item[0] == "user" and item[1].get("at") == "answer":
                    before.append(("".join(text), "\n\n".join(item[1]["messages"])))
                    text = []
                yield item
        finally:
            reply.close()
            if not self.session and (self.heard or self.ident is not None or self.store.keys):
                now = (self._now or _digests(self.messages)[0]).copy()
                keys = [after(now, "".join([*(said for said, _ in before), *text]), calls.values())] if before else []       # for a client that does not know of the messages
                for said, asked in before:
                    now.update(_turn("assistant", said) + _turn("user", _TAGGED.sub("", asked)))
                for key in [*keys, after(now, "".join(text), calls.values())]:
                    if self.heard is not None:
                        self.heard(key)
                    if self.ident is not None or self.store.keys:
                        self.store.note(key, self.ident)


class Scratch:
    def __init__(self, root: str = ROOT, clock=time.time):
        self.clock, self.lock, self._saved = clock, threading.RLock(), ""
        self.folders: dict[str, dict] = {}              # ident -> {"at", "busy", "bytes", "lost": why the one before it was cleared, until the model knows}
        self.given: dict[bytes, None] = {}              # what files went into answers (workspace.send)
        self.keys: dict[str, str | None] = {}           # digest or session id -> ident; None: of two
        self.cleared: dict[str, dict] = {}              # a name among `keys` -> {"at", "why"}, the oldest first
        self.root = self._own(root)
        self._load()

    def _own(self, root: str) -> str:
        for n in itertools.count(1):
            at = root if n == 1 else f"{root}-{n}"
            os.makedirs(at, mode=0o711, exist_ok=True)
            os.chmod(at, 0o711)                         # the users of the jail reach their own folder by its name and cannot list the others
            self._held = open(os.path.join(at, LOCK), "a", opener=lambda path, flags: os.open(path, flags, 0o600))
            end = time.monotonic() + (WAIT_S if n == 1 else 0)
            while True:
                try:
                    fcntl.flock(self._held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if time.monotonic() >= end:
                        break
                    time.sleep(0.1)
                    continue
                if n > 1:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(os.path.join(at, INDEX))
                    print(f"[server] warning: another server has the sandbox folders in {root}: this one keeps its own in {at}, and they go when the next one starts there", flush=True)
                return at
            self._held.close()

    def close(self) -> None:
        """For a test: the root is free for the next one, as when the server has ended."""
        self._held.close()

    def _load(self) -> None:
        """What the last server left: the folders that INDEX knows. The rest is cleared."""
        try:
            with open(os.path.join(self.root, INDEX)) as f:
                was = json.load(f)
            folders = {i: {"at": float(e["at"]), "busy": 0, "bytes": int(e["bytes"]), **({"lost": e["lost"]} if e.get("lost") in WHY else {})} for i, e in was["folders"].items() if _IDENT.fullmatch(i)}
            keys = {str(k): i for k, i in was["keys"].items() if i is None or i in folders}
            cleared = {str(k): {"at": float(e["at"]), "why": e["why"]} for k, e in was["cleared"].items() if e["why"] in WHY}
            self.folders, self.keys, self.cleared = folders, keys, cleared
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"[server] warning: the list of the sandbox folders cannot be read, so they are cleared: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        there = set()
        for name in os.listdir(self.root):
            if (ident := name.split("-")[0]) in self.folders:
                there.add(ident)
            elif name not in (INDEX, LOCK):
                self._gone(os.path.join(self.root, name))
        with self.lock:
            for ident in self.folders.keys() - there:
                self._drop(ident, "lost")
            self.clean()
            self._save()

    def _save(self) -> None:
        """Whole or not at all. Called with the lock after each change that a restart must not forget."""
        text = json.dumps({"folders": {i: {k: v for k, v in e.items() if k != "busy"} for i, e in self.folders.items()}, "keys": self.keys, "cleared": self.cleared})
        if text == self._saved:
            return
        at = os.path.join(self.root, INDEX)
        try:
            with open(f"{at}.new", "w", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
                f.write(text)
            os.replace(f"{at}.new", at)
            self._saved = text
        except OSError as exc:
            print(f"[server] warning: the list of the sandbox folders was not saved: {exc}", flush=True)

    def start(self) -> None:
        def clean():
            while True:
                time.sleep(600)
                self.clean()
        threading.Thread(target=clean, daemon=True, name="scratch-clean").start()

    def place(self, session: str | None, messages: list, chat: str | None = None) -> Place:
        return Place(self, session, messages, chat)

    def of_chat(self, chat: str, user: str) -> tuple[str, str, dict] | None:
        """(its name, its path, {"at", "busy", "bytes"}) of the folder that a chat of the console has; None: none yet, or it is gone. To look is no use: it lives no longer for it."""
        with self.lock:
            ident = self.keys.get(f"chat:{chat}")
            if ident is None or ident not in self.folders:
                return None
            return ident, os.path.join(self.root, f"{ident}-{user}"), dict(self.folders[ident])

    def bind(self, chat: str, ident: str | None) -> str:
        """The folder `ident` is this chat's from now on; None: the one it has, or a new one."""
        with self.lock:
            ident = ident if ident in self.folders else self.of([f"chat:{chat}"])
            self.name(f"chat:{chat}", ident)
            return ident

    def name(self, key: str, ident: str) -> None:
        with self.lock:
            self.keys[key] = ident
            self._save()

    def forget(self, chat: str) -> None:
        """The chat was deleted: its folder goes too, unless it has another name as well, as with a fork, or something runs there."""
        with self.lock:
            ident = self.keys.pop(f"chat:{chat}", None)
            self.cleared.pop(f"chat:{chat}", None)
            if ident in self.folders and not self.folders[ident]["busy"] and not self._names(ident):
                self._drop(ident)
            self._save()

    def told(self, ident: str) -> str | None:
        """Once, for the model: that files it may look for are gone."""
        with self.lock:
            why = self.folders[ident].pop("lost", None)
            self._save()
        return why and f"this chat's /tmp was cleared since a tool last ran here, because {WHY[why]}: what was made there is gone. Files that the user attached and that your answers showed are there again; make anything else anew"

    def free(self) -> int:
        at = os.statvfs(self.root)
        return at.f_bavail * at.f_frsize

    def at(self, keys: list[str]) -> str | None:
        """The folder that the first known one of `keys` names."""
        with self.lock:
            return next((self.keys[key] for key in keys if key in self.keys), None)

    def of(self, keys: list[str]) -> str:
        """The folder that the first known one of `keys` names, or a new one."""
        self.clean()
        with self.lock:
            if ident := self.at(keys):
                return ident
            ident = secrets.token_hex(12)
            self.folders[ident] = {"at": self.clock(), "busy": 0, "bytes": 0}
            self._save()
            return ident

    def note(self, key: str, ident: str | None) -> None:
        """`key` names this folder. None: a conversation without one says the same, so the key names none."""
        with self.lock:
            if ident is None:
                if key in self.keys:
                    self.keys[key] = None
            elif ident in self.folders:
                self.keys[key] = ident if self.keys.get(key, ident) == ident else None
            self._save()

    def take(self, ident: str, user: str) -> str:
        with self.lock:
            entry = self.folders.setdefault(ident, {"at": 0, "busy": 0, "bytes": 0})
            entry["at"], entry["busy"] = self.clock(), entry["busy"] + 1
            path = os.path.join(self.root, f"{ident}-{user}")
            if not os.path.isdir(path):
                os.mkdir(path, 0o700)
                if os.geteuid() == 0:
                    who = pwd.getpwnam(user)
                    os.chown(path, who.pw_uid, who.pw_gid)
                for key in self._names(ident):
                    if (was := self.cleared.pop(key, None)) and was["why"] != "large":      # of that the run itself told the model
                        entry["lost"] = was["why"]
            self._save()
        return path

    def give(self, ident: str, path: str) -> bool:
        """The run is over. True: its folder had grown too large and is empty now."""
        size = 0
        with contextlib.suppress(OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            size = int(subprocess.run(["du", "-sx", "-B1", path], capture_output=True, text=True, timeout=30).stdout.split()[0])
        with self.lock:
            entry = self.folders[ident]
            entry.update(at=self.clock(), busy=entry["busy"] - 1, bytes=size)
            if over := size > EACH and not entry["busy"]:
                self._gone(path)
                self._remember(ident, "large")
                entry["bytes"] = 0
            self._save()
            return over

    def clean(self, room: int = ALL) -> None:
        """Takes away what nobody used for long, then the oldest until `room` holds the rest."""
        with self.lock:
            rows = sorted((e["at"], i) for i, e in self.folders.items() if not e["busy"])
            total = sum(e["bytes"] for e in self.folders.values())
            for at, ident in rows:
                idle = at < self.clock() - IDLE_S
                if not idle and total <= room:
                    continue
                total -= self.folders[ident]["bytes"]
                self._drop(ident, "idle" if idle else "room")
            self._save()

    def _names(self, ident: str) -> list[str]:
        return [k for k, i in self.keys.items() if i == ident and k.startswith(_NAMED)]

    def _remember(self, ident: str, why: str) -> None:
        for key in self._names(ident):
            self.cleared.pop(key, None)
            self.cleared[key] = {"at": self.clock(), "why": why}
        for key in list(self.cleared)[:-CLEARED]:
            del self.cleared[key]

    def _drop(self, ident: str, why: str | None = None) -> None:
        """`why`: remembered for its conversations, if there was something to clear."""
        there = [name for name in os.listdir(self.root) if name.startswith(ident)]
        if why and (there or self.folders[ident]["bytes"]):
            self._remember(ident, why)
        del self.folders[ident]
        self.keys = {k: i for k, i in self.keys.items() if i != ident}
        for name in there:
            self._gone(os.path.join(self.root, name))

    def _gone(self, path: str) -> None:
        """Out of the way at once, deleted beside the work."""
        away = os.path.join(self.root, f"gone-{secrets.token_hex(6)}")
        with contextlib.suppress(OSError):
            os.rename(path, away)
            threading.Thread(target=shutil.rmtree, args=(away,), kwargs={"ignore_errors": True}, daemon=True).start()


def heard(run):
    """For `Service.run`: the place of the request hears its reply."""
    @functools.wraps(run)
    def with_place(self, *args, **kw):
        place = (self.request_ctx.__dict__.get("prepared") or {}).get("scratch")
        reply = run(self, *args, **kw)
        yield from reply if place is None else place.following(reply)
    return with_place


def using(place: Place | None, user: str, stop):
    return contextlib.nullcontext(Held(None, stop)) if place is None else place.using(user, stop)
