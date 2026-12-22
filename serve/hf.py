"""The owner's Hugging Face token (`hf-token`) and the one way the server sends it: as an Authorization header to
https://huggingface.co only. A redirect to another host (the download CDN) goes without it. The token lives in a 0600
file (`Secrets`), is never logged and never answered back: the page sees "set" and the last 4 characters. Stdlib only."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

HOST = "huggingface.co"
AGENT = "basalt"
TOKEN = re.compile(r"[A-Za-z0-9_\-]{8,200}")
_source = lambda: None          # the server sets it (Secrets.token); no token without it


def set_token_source(fn) -> None:
    global _source
    _source = fn


def is_hub(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc.lower() == HOST


def token_for(url: str) -> str | None:
    """The token to send with `url`, None for any address but the hub's."""
    return (_source() or None) if is_hub(url) else None


class _Redirect(urllib.request.HTTPRedirectHandler):
    """urllib never copies an "unredirected" header to the next request; the hub's own redirects get it again."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
            auth = req.get_header("Authorization")
            if auth and is_hub(newurl):
                new.add_unredirected_header("Authorization", auth)
        return new


_opener = urllib.request.build_opener(_Redirect)


def urlopen(url: str, *, headers: dict | None = None, timeout: float = 30.0, token: str | None = None):
    """GET `url`; the token goes along only when `url` is on the hub. `token`: instead of the stored one (the check)."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, **(headers or {})})
    token = token or token_for(url)
    if token and is_hub(url):
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return _opener.open(req, timeout=timeout)


class Secrets:
    """`path`: a JSON file of mode 0600. `opener` is `urlopen` (tests replace it)."""

    def __init__(self, path: str, opener=urlopen):
        self.path, self._open = str(path), opener
        self.lock = threading.Lock()

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict) -> None:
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

    def token(self) -> str | None:
        with self.lock:
            return self._read().get("hf-token") or None

    def describe(self) -> dict:
        with self.lock:
            data = self._read()
        value = data.get("hf-token") or ""
        return {"hf-token": {"set": bool(value), "hint": value[-4:] if value else None,
                             "checked": data.get("checked"), "user_ok": data.get("user_ok")}}

    def set(self, spec: dict) -> dict:
        """{"hf-token": value | null}; null deletes. ValueError for anything else."""
        if not isinstance(spec, dict) or set(spec) != {"hf-token"}:
            raise ValueError('send {"hf-token": "..."} or {"hf-token": null}')
        value = spec["hf-token"]
        if value is not None and not (isinstance(value, str) and TOKEN.fullmatch(value.strip())):
            raise ValueError("hf-token: the token as Hugging Face shows it (letters, digits, _ and -)")
        with self.lock:
            self._write({} if value is None else {"hf-token": value.strip()})
        return self.describe()

    def check(self) -> dict:
        """Ask the hub who the token belongs to (only on the owner's click); only whether it was accepted is kept."""
        value = self.token()
        if not value:
            raise ValueError("no hf-token is set")
        try:
            with self._open(f"https://{HOST}/api/whoami-v2", token=value, timeout=15) as r:
                r.read()
            ok = True
        except urllib.error.HTTPError as e:
            if e.code not in (401, 403):
                raise RuntimeError(f"Hugging Face answered HTTP {e.code}") from None
            ok = False
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RuntimeError(f"Hugging Face could not be reached: {str(getattr(e, 'reason', e))[:120]}") from None
        with self.lock:
            data = self._read()
            if data.get("hf-token") == value:
                data.update(checked=int(time.time()), user_ok=ok)
                self._write(data)
        return self.describe()
