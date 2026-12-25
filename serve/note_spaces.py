"""Note namespaces: which note store an alias uses.

The shared store (serve/notes.py, `--mini-tools-notes` path) is every alias's by default. An alias with a `note_space`
(serve/engine/lora_library.py) reads and writes the store of that name alone: a file of its own, `spaces/NAME.sqlite` beside
the shared one, with the whole of the shared store's behaviour (global block, projects, inbox, dream). Nothing crosses
between two stores, the owner's preferences included; aliases with the same name share one. A store is made the first time
an alias that names it is used, and stays when no alias names it any more. One that cannot be opened means no notes for the
request, never the shared store.
"""
from __future__ import annotations

import os
import re
import threading

from serve.notes import Notes

NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
SHARED = ("", "global", "shared")       # what an owner may write for the shared store
FOLDER = "spaces"


def space_name(value) -> str:
    """The name as stored, "" for the shared store; ValueError for none."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("a text")
    name = value.strip().lower()
    if name in SHARED:
        return ""
    if not NAME.fullmatch(name):
        raise ValueError('at most 40 of a-z, 0-9, "-" and "_", beginning with a letter or a digit; empty for the shared notes')
    return name


class Spaces:
    """`wire(store)`: gives a new store what the shared one has from the server (the curator's wake, the searcher).
    `used() -> {name: [aliases]}`: the names the aliases have now."""

    def __init__(self, shared: Notes, wire=lambda store: None, used=dict):
        self.shared, self.wire, self.used = shared, wire, used
        self.folder = os.path.join(os.path.dirname(os.path.abspath(shared.path)), FOLDER)
        self.lock = threading.Lock()
        self.open: dict[str, Notes] = {}
        self.broken: dict[str, str] = {}               # why one could not be opened, said once

    def names(self) -> list[str]:
        """The stores there are, open or not."""
        try:
            files = os.listdir(self.folder)
        except OSError:
            files = []
        return sorted({f[:-len(".sqlite")] for f in files if f.endswith(".sqlite") and NAME.fullmatch(f[:-len(".sqlite")])} | set(self.open))

    def get(self, name: str, make: bool = False) -> Notes | None:
        """The store of `name` ("" the shared one); None when there is none (and not `make`) or it cannot be opened."""
        if not name:
            return self.shared
        if not NAME.fullmatch(name):
            return None
        with self.lock:
            store = self.open.get(name)
            path = os.path.join(self.folder, name + ".sqlite")
            if store is not None or not (make or os.path.exists(path)):
                return store
            s = self.shared
            store = Notes(path, s.embed, s.fusion, s.weight, s.max_notes, s.count_tokens, s.near)
            store.space = name
            if why := store.problem():
                if self.broken.get(name) != why:
                    print(f"[server] notes: the notes of {name} cannot be opened: {why}", flush=True)
                self.broken[name] = why
                return None
            self.wire(store)
            self.open[name] = store
            return store

    def all(self) -> list[Notes]:
        """Every store that opens, the shared one first."""
        return [self.shared, *(s for s in map(self.get, self.names()) if s is not None)]

    def listing(self) -> list[dict]:
        """For the notes page: [{"name", "live", "aliases"}], the shared store first and without its aliases."""
        used = self.used()
        out = [{"name": "", "live": self.shared.count(), "aliases": []}]
        for name in sorted({*self.names(), *used}):
            store = self.get(name)
            out.append({"name": name, "live": store.count() if store else 0, "aliases": sorted(used.get(name, []))})
        return out
