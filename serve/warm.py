"""The prompts of the next new chat, read ahead (`Service.warm`).

With the dialect's `own_part_before` a thinking request's system turn goes from what changes least to what changes most
(serve/service_prompt.py `prepare`): A the server's own part (effort text, helper instructions, alias block, the owner's
approved preferences, private tool), B the client's tools and system messages, C the notes. Two kinds of entry are read while nobody waits:

- a VARIANT (alias, effort, with the python tool or not): A alone, the same for every client, so the first message of a
  client never seen before starts behind it. Kept in a small JSON file, the VARIANTS used last.
- a CLIENT (a variant with one list of tools), the CLIENTS used last. Sessions that all begin with the same B, seen at least
  twice: the whole system turn A + B + C; after a note change only C is read again, B comes from its checkpoint. Sessions
  whose B differs (a folder, a date): only as far as the last STARTS of them are the same, and there the client's requests
  put their kept checkpoint too (`parted`), so the next session starts behind it whatever follows. B is a client's own
  text: it is never logged, and kept in a file of mode 0600 beside the VARIANTS' (`.warm-clients.json`), so that after a new
  release the first chat of each client does not read it all again. One not used for KEPT_S is forgotten.

An entry is read when the engine is a new one or when its text or adapters have changed (`digest`), so every saved alias,
updated skill and changed note counts, whoever wrote it; several changes within SETTLE_S are one. Each request reads one
short user turn more: with a deeper checkpoint beside it the engine copies the shared one for another conversation and the
entry stays (conversation_cache.hpp `shares_start_only`). `_pin` names the entry for the engine (INFO `pins=1`): it writes it
to its disk tier whatever its length, evicts it last, keeps it for days after its last use (live setting
`conversation-cache-prompt-days`) and replaces the entry of the same name. The names are in the engine's memory only: after a start the same requests find their files, load them into RAM and name them again. Only with the
engine up, awake and free; a request that arrives holds the reading (serve/background.py), which then goes on.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

VARIANTS, CLIENTS = 8, 8      # together what the engine names at most (ConversationStore::kPins)
KEPT_S = 7 * 86400          # a client not seen for so long is forgotten, as the engine's cache does
FILE_MAX = 8 << 20          # bytes of the clients' file: the clients used last that fit
SEEN = 16                   # clients remembered, so that one seen twice is known
STARTS = 4                  # different texts of one client that are compared
PART_MIN = 4000             # characters its sessions must share, else each text is a client of its own
SETTLE_S = 5.0              # without a request and without another change
POLL_S = 2.0
HELLO = {"role": "user", "content": "Hello"}


def _hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _parting(texts: list[str]) -> int:
    """How far all texts are the same, back to the start of a line that begins with no space (the tokens before it are then
    the same too, whatever follows); 0 when that is under PART_MIN or there are not two."""
    if len(texts) < 2:
        return 0
    same = os.path.commonprefix(texts)
    at = len(same)
    while (at := same.rfind("\n", 0, at)) >= PART_MIN:
        if at + 1 < len(same) and not same[at + 1].isspace():
            return at + 1
    return 0


class Warm:
    """`busy() -> str | None`: why the engine is not free (serve.dream.busy_of)."""

    def __init__(self, svc, path: str | None, busy):
        self.svc, self.path, self.busy = svc, path, busy
        self.lock, self.halt, self.cancel = threading.Lock(), threading.Event(), threading.Event()
        self.last = time.monotonic()                     # when the last generation request came
        self.variants = self._load()                     # (alias, effort, python), the last used first
        # hash of variant and tools -> [variant, tools, {hash: [system messages, times seen, their text in the prompt]}, last used], the last used last
        self.clients_path = path.removesuffix(".warm.json") + ".warm-clients.json" if path and path.endswith(".warm.json") else None
        self.clients: dict[str, list] = self._load_clients()
        self.unsaved = False                             # the clients have changed since their file was written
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

    def _load_clients(self) -> dict[str, list]:
        try:
            rows = json.loads(Path(self.clients_path).read_text(encoding="utf-8")) if self.clients_path else []
            return {str(k): [(str(v[0]), v[1], v[2] is True), list(tools), {str(h): [list(m), int(n), str(t)] for h, (m, n, t) in starts.items()}, float(at)]
                    for k, (v, tools, starts, at) in rows if time.time() - at < KEPT_S}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError, IndexError) as exc:
            print(f"[server] warning: warm start: the clients' file is not readable ({type(exc).__name__}); it begins empty", flush=True)
            return {}

    def _save_clients(self) -> None:
        with self.lock:
            if not self.unsaved or not self.clients_path:
                return
            self.unsaved, rows, size = False, [], 0
            for key, client in reversed(self.clients.items()):
                size += len(row := json.dumps([key, client], ensure_ascii=False))
                if size > FILE_MAX:
                    break
                rows.append(row)
        tmp = self.clients_path + ".tmp"
        try:
            with open(os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8", errors="surrogatepass") as f:
                f.write("[" + ",".join(reversed(rows)) + "]")
            os.replace(tmp, self.clients_path)
        except OSError as exc:
            print(f"[server] warning: warm start: the clients' file is not written ({exc})", flush=True)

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
        """A generation request came (Service.load): what is not begun waits for quiet again."""
        self.last = time.monotonic()

    def cleared(self) -> None:
        """The conversation cache was emptied: the clients' texts go with it, and what was read is gone."""
        with self.lock:
            self.clients.clear()
            self.unsaved = True
        self._save_clients()
        self.done = {}

    def used(self, alias: str, effort, python: bool, messages: list, tools) -> tuple[str, str]:
        """A request is being prepared: `messages` and `tools` as the client sent them. What `parted` is asked with."""
        variant = (alias, None if effort is None else str(effort), python)
        lead = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
        client, start = _hash(variant, tools or []), _hash(messages[:lead])
        with self.lock:
            seen = self.clients.pop(client, None) or [variant, list(tools or []), {}, 0.0]
            seen[3], self.unsaved = time.time(), True
            self.clients[client], starts = seen, seen[2]
            starts[start] = starts.pop(start, None) or [messages[:lead], 0, ""]
            starts[start][1] += 1
            while len(starts) > STARTS:
                starts.pop(next(iter(starts)))
            while len(self.clients) > SEEN:
                self.clients.pop(next(iter(self.clients)))
            if self.variants[:1] == [variant]:
                return client, start
            known = variant in self.variants
            self.variants = [variant, *(v for v in self.variants if v != variant)][:VARIANTS]
            rows = list(self.variants)
        if not known:                                    # the order alone is not worth a write per request
            self._save(rows)
        return client, start

    def parted(self, used: tuple[str, str], text: str) -> int:
        """`text` is the client's part of the prompt of a request `used` was told of: the offset in it where the client's
        sessions part, 0 when they do not or it is not known."""
        with self.lock:
            starts = self.clients.get(used[0], (None, None, {}))[2]
            if used[1] in starts:
                starts[used[1]][2] = text
            texts = [s[2] for s in starts.values() if s[2]]
        return _parting(texts)

    def ready(self) -> bool:
        svc = self.svc
        return (time.monotonic() - self.last >= SETTLE_S and svc.loaded() and not svc.external_sleep
                and getattr(svc.engine, "asleep", False) is not True and self.busy() is None)

    def entries(self) -> list[tuple]:
        """(entry, variant, system messages, tools, characters of the client's part that count, 0 for all): the variants
        first, for a client's entry goes on from its variant's."""
        with self.lock:
            rows, clients = [((v,), v, [], None, 0) for v in self.variants], []
            for key, (variant, tools, starts, _) in reversed(self.clients.items()):
                last = list(reversed(starts.items()))
                if part := _parting([s[2] for _, s in last if s[2]]):
                    clients.append(((variant, key), variant, last[0][1][0], tools, part))
                else:
                    clients += [((variant, key, k), variant, s[0], tools, 0) for k, s in last if s[1] >= 2]
        return rows + clients[:CLIENTS]

    def prepared(self, variant: tuple, lead: list, tools, client: bool, part: int = 0):
        """(prompt, digest) of an entry, on this thread's request context; None for a prompt without an own part."""
        svc, (alias, effort, python) = self.svc, variant
        ctx = svc.request_ctx
        ctx.path, ctx.model, ctx.session, ctx.arrived = None, alias, None, time.time()
        v = svc.variants()[alias]
        if v.refused:
            return None
        ids, _, _ = svc.prepare([*lead, HELLO], tools, {} if effort is None else {"reasoning_effort": effort}, 1,
                                mini="python" if python else True, warm="client" if client else "own")
        if not ctx.prepared.get("block_mark"):
            return None
        if part:                                         # the system turn ends where the sessions part
            ids, ctx.prepared["block_mark"] = svc.cut_to_part(ids, part)
        plan = getattr(svc, "lora_plan", None)
        adapters = [getattr(plan, "adapters", {}).get(n) for n in getattr(v, "adapters", ())]
        engine = getattr(svc.engine, "proc", None) or svc.engine
        return ids, _hash(ids.body, id(engine), v.rope, getattr(v, "loop", 0), getattr(v, "lweights", None), getattr(v, "packs", None), adapters, *(d for k, d in getattr(v, "defaults", ()) if k in ("expert_mode", "expert_reads", "layer_runs")))

    def round(self) -> int:
        """Read what is missing or changed, one entry after the other; how many were read."""
        if time.monotonic() - self.last >= SETTLE_S:     # a burst of requests is one write
            self._save_clients()
        if not self.ready():
            return 0
        served = self.svc.variants()
        with self.lock:                                  # an alias that is gone
            kept = [v for v in self.variants if v[0] in served]
            gone, self.variants = len(kept) != len(self.variants), kept
            self.clients = {k: c for k, c in self.clients.items() if c[0][0] in served and time.time() - c[3] < KEPT_S}
        if gone:
            self._save(kept)
        todo = []
        for row in self.entries():
            got = self.prepared(*row[1:4], len(row[0]) > 1, row[4])
            if got and self.done.get(row[0]) != got[1]:
                todo.append((*row, got[1]))
        digests = tuple(t[5] for t in todo)
        if not todo:
            self.due = None
            return 0
        if self.due is None or self.due[0] != digests:   # another change: wait until it is quiet
            self.due = (digests, time.monotonic())
        if time.monotonic() - self.due[1] < SETTLE_S:
            return 0
        n = 0
        for *row, _ in todo:
            self.cancel.clear()
            if self.halt.is_set() or not self.ready() or not self.read(*row):
                break
            n += 1
        return n

    def read(self, entry: tuple, variant: tuple, lead: list, tools, part: int) -> bool:
        got = self.prepared(variant, lead, tools, len(entry) > 1, part)
        if got is None:
            return False
        ids, digest = got
        began, last = time.monotonic(), None
        pin = {"_pin": _hash(entry)[:16]} if (getattr(self.svc.engine, "info", None) or {}).get("pins") else {}
        with self.svc.background.turn(self.cancel) as call:
            call.svc = self.svc
            self.svc.request_ctx.background = call
            try:
                for last in self.svc.run(ids, True, [], 1, {"temperature": 0.0, "quality_mode": "quality", "expert_prior": "off", "prompt_mode": "quality", **pin}, self.cancel):
                    pass
            finally:
                del self.svc.request_ctx.background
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
