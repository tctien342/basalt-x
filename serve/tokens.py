"""The owner's secrets for other services, in one file of mode 0600 (`Secrets`: `entry`, `keep`). The tokens of KINDS are written, checked and removed by the page over
/v1/engine/secrets, which sees "set" and the last 4 characters; another part of the server may keep an entry of its own beside them. A value is never answered or logged, and
whoever sends one reads it at the moment of the request and sends it to its own service only. Stdlib only."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from typing import NamedTuple

from serve import github, hf


class Kind(NamedTuple):
    label: str                      # whose token it is
    check: Callable[[str], tuple[bool, dict]]                # (whether the service takes it, numbers to show with it)


_FLAT = ("checked", "user_ok")     # of the hf-token, which the file holds as a plain string with these beside it
TOKEN = re.compile(r"[A-Za-z0-9_\-]{8,200}")
KINDS = {"hf-token": Kind("Hugging Face", hf.check), "github-token": Kind("GitHub", github.check)}


class Secrets:
    """`path`: the JSON file, {name: its entry}. The entry of a token of KINDS is {"value", and after a check "checked", "user_ok", ...}; another name's belongs to who keeps it.
    In the file the hf-token is a plain string: releases up to 23d read it so, and one that finds an object sends it as the token."""

    def __init__(self, path: str):
        self.path, self.lock = str(path), threading.RLock()

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        checked = {k: data.pop(k) for k in _FLAT if k in data}
        if isinstance(value := data.get("hf-token"), str):
            data["hf-token"] = {"value": value, **checked}
        return data

    def entry(self, name: str) -> dict:
        """What is kept under `name`, {} for nothing. It may hold a secret: not for an answer or a log line."""
        with self.lock:
            return dict(self._read().get(name) or {})

    def keep(self, name: str, entry: dict | None) -> None:
        """Replaces what is kept under `name`, None removes it; every other name stays as it is."""
        with self.lock:
            data = self._read()
            data.pop(name, None)
            self._write({**data, name: entry} if entry is not None else data)

    def _write(self, data: dict) -> None:
        if entry := data.get("hf-token"):                       # as the releases before this module read it, for a way back to them
            data = {**data, **{k: entry[k] for k in _FLAT if k in entry}, "hf-token": entry["value"]}
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".secrets-", dir=folder)       # mkstemp creates it 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def token(self, name: str) -> str | None:
        return self.entry(name).get("value") or None

    def describe(self) -> dict:
        out = {}
        for name in KINDS:
            entry = self.entry(name)
            value = entry.pop("value", None) or ""
            out[name] = {"set": bool(value), "hint": value[-4:] or None, "checked": None, "user_ok": None, **entry}
        return out

    def set(self, spec: dict) -> dict:
        """{name: value | null, ...}; null deletes, what is not named stays. ValueError for anything else."""
        if not isinstance(spec, dict) or not spec or set(spec) - set(KINDS):
            raise ValueError(f'send {{name: "..."}} or {{name: null}}; names: {", ".join(KINDS)}')
        for name, value in spec.items():
            if value is not None and not (isinstance(value, str) and TOKEN.fullmatch(value.strip())):
                raise ValueError(f"{name}: the token as {KINDS[name].label} shows it (letters, digits, _ and -)")
        for name, value in spec.items():
            self.keep(name, None if value is None else {"value": value.strip()})
        return self.describe()

    def check(self, name: str) -> dict:
        """Try the token at its service (only on the owner's click); whether it was accepted is kept, and the numbers with it."""
        if not isinstance(name, str) or name not in KINDS:
            raise ValueError(f"names: {', '.join(KINDS)}")
        if not (value := self.token(name)):
            raise ValueError(f"no {name} is set")
        ok, more = KINDS[name].check(value)
        with self.lock:
            if self.token(name) == value:                           # not replaced meanwhile
                self.keep(name, {"value": value, "checked": int(time.time()), "user_ok": ok, **more})
        return self.describe()
