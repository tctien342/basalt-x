"""The prompts of the next new chat, read ahead (`Service.warm`).

With the dialect's `own_part_before` a thinking request's system turn goes from what changes least to what changes most
(serve/service_prompt.py `prepare`): A the server's own part (effort text, helper instructions, alias block, the owner's
approved preferences, private tool), B the client's tools and system messages, C the notes. Two kinds of entry are read while nobody waits:

- a VARIANT (alias, effort, with the python tool or not): A alone, the same for every client, so the first message of a
  client never seen before starts behind it. Kept in a small JSON file, the VARIANTS used last.
- a CLIENT (a variant with the B of a client seen at least twice): the whole system turn A + B + C, the CLIENTS used
  last. After a note change only C is read again, B comes from its checkpoint. B is a client's own text: it is held in
  memory only, never in a file or a log; what stays of it over a restart is the engine's conversation cache, as of every chat.

An entry is read when the engine is a new one or when its text or adapters have changed (`digest`), so every saved alias,
updated skill and changed note counts, whoever wrote it; several changes within SETTLE_S are one. Each request reads one
short user turn more: with a deeper checkpoint beside it the engine copies the shared one for another conversation and the
entry stays (conversation_cache.hpp `shares_start_only`). `_pin` names the entry for the engine (INFO `pins=1`): it writes it
to its disk tier whatever its length, keeps it from being pushed out, replaces the entry of the same name, and loads it
into RAM after a start; the request that follows then finds it and reads only its short end. Only with the engine up,
awake and free; a request that arrives stops the reading.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

VARIANTS, CLIENTS = 8, 3
SEEN = 16                   # clients remembered, so that one seen twice is known
SETTLE_S = 5.0              # without a request and without another change
POLL_S = 2.0
HELLO = {"role": "user", "content": "Hello"}


def _hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class Warm:
    """`busy() -> str | None`: why the engine is not free (serve.dream.busy_of)."""

    def __init__(self, svc, path: str | None, busy):
        self.svc, self.path, self.busy = svc, path, busy
        self.lock, self.halt, self.cancel = threading.Lock(), threading.Event(), threading.Event()
        self.last = time.monotonic()                     # when the last generation request came
        self.variants = self._load()                     # (alias, effort, python), the last used first
        self.clients: dict[str, list] = {}               # hash -> [variant, system messages, tools, times seen], the last used last
        self.done: dict[tuple, str] = {}                 # entry -> the digest it was read with
        self.due: tuple | None = None                    # (the digests that are not read yet, since when)

    def _load(self) -> list[tuple]:
        try:
            rows = json.loads(Path(self.path).read_text(encoding="utf-8")) if self.path else []
            return [(str(a), None if e is None else str(e), p is True) for a, e, p in rows][:VARIANTS]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError) as exc:
            print(f"[server] warning: warm start: {self.path} is not readable ({exc}); it begins empty", flush=True)
            return []

    def _save(self, rows: list[tuple]) -> None:
        if not self.path:
            return
        try:
            tmp = self.path + ".tmp"
            Path(tmp).write_text(json.dumps(rows), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            print(f"[server] warning: warm start: {self.path} not written ({exc})", flush=True)

    def arrived(self) -> None:
        """A generation request came (Service.load): it goes first."""
        self.last = time.monotonic()
        self.cancel.set()

    def used(self, alias: str, effort, python: bool, messages: list, tools) -> None:
        """A request is being prepared: `messages` and `tools` as the client sent them."""
        variant = (alias, None if effort is None else str(effort), python)
        lead = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
        client = _hash(variant, messages[:lead], tools or [])
        with self.lock:
            seen = self.clients.pop(client, None) or [variant, messages[:lead], list(tools or []), 0]
            seen[3] += 1
            self.clients[client] = seen
            while len(self.clients) > SEEN:
                self.clients.pop(next(iter(self.clients)))
            if self.variants[:1] == [variant]:
                return
            known = variant in self.variants
            self.variants = [variant, *(v for v in self.variants if v != variant)][:VARIANTS]
            rows = list(self.variants)
        if not known:                                    # the order alone is not worth a write per request
            self._save(rows)

    def ready(self) -> bool:
        svc = self.svc
        return (time.monotonic() - self.last >= SETTLE_S and svc.loaded() and not svc.external_sleep
                and getattr(svc.engine, "asleep", False) is not True and self.busy() is None)

    def entries(self) -> list[tuple]:
        """(entry, variant, system messages, tools): the variants first, for a client's entry goes on from its variant's."""
        with self.lock:
            clients = [(k, v) for k, v in reversed(self.clients.items()) if v[3] >= 2][:CLIENTS]
            return [((v,), v, [], None) for v in self.variants] + [((c[0], k), c[0], c[1], c[2]) for k, c in clients]

    def prepared(self, variant: tuple, lead: list, tools, client: bool):
        """(prompt, digest) of an entry, on this thread's request context; None for a prompt without an own part."""
        svc, (alias, effort, python) = self.svc, variant
        ctx = svc.request_ctx
        ctx.path, ctx.model, ctx.session, ctx.arrived = None, alias, None, time.time()
        ids, _, _ = svc.prepare([*lead, HELLO], tools, {} if effort is None else {"reasoning_effort": effort}, 1,
                                mini="python" if python else True, warm="client" if client else "own")
        if not ctx.prepared.get("block_mark"):
            return None
        plan = getattr(svc, "lora_plan", None)
        v = svc.variants()[alias]
        adapters = [getattr(plan, "adapters", {}).get(n) for n in getattr(v, "adapters", ())]
        engine = getattr(svc.engine, "proc", None) or svc.engine
        return ids, _hash(ids.body, id(engine), getattr(v, "lweights", None), getattr(v, "packs", None), adapters)

    def round(self) -> int:
        """Read what is missing or changed, one entry after the other; how many were read."""
        if not self.ready():
            return 0
        served = self.svc.variants()
        with self.lock:                                  # an alias that is gone
            kept = [v for v in self.variants if v[0] in served]
            gone, self.variants = len(kept) != len(self.variants), kept
            self.clients = {k: c for k, c in self.clients.items() if c[0][0] in served}
        if gone:
            self._save(kept)
        todo = []
        for entry, variant, lead, tools in self.entries():
            got = self.prepared(variant, lead, tools, len(entry) > 1)
            if got and self.done.get(entry) != got[1]:
                todo.append((entry, variant, lead, tools, got[1]))
        digests = tuple(t[4] for t in todo)
        if not todo:
            self.due = None
            return 0
        if self.due is None or self.due[0] != digests:   # another change: wait until it is quiet
            self.due = (digests, time.monotonic())
        if time.monotonic() - self.due[1] < SETTLE_S:
            return 0
        n = 0
        for entry, variant, lead, tools, _ in todo:
            self.cancel.clear()                          # before ready(): a request from here on is seen
            if self.halt.is_set() or not self.ready() or not self.read(entry, variant, lead, tools):
                break
            n += 1
        return n

    def read(self, entry: tuple, variant: tuple, lead: list, tools) -> bool:
        got = self.prepared(variant, lead, tools, len(entry) > 1)
        if got is None:
            return False
        ids, digest = got
        began, last = time.monotonic(), None
        pin = {"_pin": _hash(entry)[:16]} if (getattr(self.svc.engine, "info", None) or {}).get("pins") else {}
        for last in self.svc.run(ids, True, [], 1, {"temperature": 0.0, **pin}, self.cancel):
            pass
        if self.cancel.is_set() or not last or last[0] != "done":
            return False
        self.done[entry] = digest
        alias, effort, python = variant
        print(f"[server] warm start: {alias}{', effort ' + effort if effort else ''}{'' if python else ', without python'}"
              f"{', a client seen lately' if len(entry) > 1 else ''}: {len(ids)} tokens, {last[1].get('reused') or 0} still there, "
              f"{time.monotonic() - began:.1f} s", flush=True)
        return True

    def start(self) -> threading.Thread:
        def loop():
            while not self.halt.wait(POLL_S):
                try:
                    self.round()
                except Exception as exc:                 # noqa: BLE001 - the thread outlives any fault
                    print(f"[server] warm start: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        thread = threading.Thread(target=loop, name="warm-start", daemon=True)
        thread.start()
        return thread
