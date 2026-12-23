"""Which models write and check the learning text: the engine here, or an OpenAI-compatible endpoint that the owner names (another
machine of theirs, say). Unlike the sources' links (`web.py`) such an endpoint may be plain http and a private address: the owner types it
in, no page or model does. No redirect is followed, and a key goes to the address it was saved for only. Kept in `<root>/models.json`,
readable by this user alone; the key is never shown again. Stdlib only."""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
from pathlib import Path
from urllib.parse import urlsplit

from serve.train.evaluate import Cancelled, exchange
from serve.train.origin import is_claude
from serve.train.store import Invalid, read_json

ROLES = ("writer", "checker")
HERE = "this engine"
CALLS_MAX, CALLS_DEFAULT = 16, 2
SPARE_SLOTS = 2                     # of the endpoint's places, left to its owner
LOOK_S, ANSWER_S = 10.0, 600.0
REPLY_MAX = 8 << 20
THOUGHT = 3000                      # tokens on top of the answer's for a model that thinks first
NOT_CLAUDE = "Claude's output must not train another model: take another model"


class Away(RuntimeError):
    """The endpoint does not answer now; it may later."""


class Unusable(RuntimeError):
    """An empty reply, or one that was cut: the model's settings do not fit the work."""


class Endpoint:
    """`endpoint(messages, cancel, ...)` -> the reply's text and usage. Away when it cannot be reached or is overloaded, Cancelled when `cancel` is set."""

    def __init__(self, url: str, model: str = "", calls: int = CALLS_DEFAULT, key: str = "", thinking: bool | None = None, temperature: float | None = None):
        """`thinking`: switched on or off in the request, None: the endpoint's own way. `temperature`: for all calls, None: what each step asks for."""
        self.url, self.model, self.calls, self.key, self.thinking, self.temperature = url, model, calls, key, thinking, temperature
        at = urlsplit(url)
        self.https, self.host, self.port, self.path = at.scheme == "https", at.hostname, at.port, at.path
        self.name = at.netloc

    def _open(self, seconds: float):
        if self.https:
            return http.client.HTTPSConnection(self.host, self.port, timeout=seconds, context=ssl.create_default_context())
        return http.client.HTTPConnection(self.host, self.port, timeout=seconds)

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "User-Agent": "docs-reader/1.0", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def public(self) -> bool:
        """Whether what is sent leaves the local network; an unknown name counts as public."""
        try:
            return any(ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in socket.getaddrinfo(self.host, self.port or 80, type=socket.SOCK_STREAM))
        except (OSError, ValueError):
            return True

    def _get(self, path: str):
        conn = self._open(LOOK_S)
        try:
            conn.request("GET", path, headers=self._headers())
            reply = conn.getresponse()
            data = reply.read(REPLY_MAX)
        except (OSError, http.client.HTTPException) as exc:
            raise Away(f"{self.name} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        finally:
            conn.close()
        if reply.status != 200:
            raise Away(f"{self.name} answers HTTP {reply.status} to {path}" + (": it wants a key" if reply.status in (401, 403) else ""))
        try:
            return json.loads(data)
        except ValueError:
            raise Away(f"{self.name} does not speak the OpenAI API: no JSON at {path}") from None

    def models(self) -> list[dict]:
        got = self._get(self.path + "/models")
        rows = got.get("data") if isinstance(got, dict) else None
        if not isinstance(rows, list):
            raise Away(f"{self.name} does not speak the OpenAI API: no list of models")
        return [{"id": m["id"], "owner": str(m.get("owned_by") or ""), "refused": is_claude(f"{m['id']} {m.get('owned_by') or ''}")} for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)][:500]

    def slots(self) -> int | None:
        """How many requests it serves at once, when it says so (llama.cpp's /slots)."""
        try:
            got = self._get(self.path.removesuffix("/v1") + "/slots")
        except Away:
            return None
        return len(got) if isinstance(got, list) and got else None

    def thinks(self) -> bool | None:
        """True when its model's chat template has a switch for thinking (llama.cpp's /props). On is the better default: gemma-4-e4b picked 35 usable
        facts of 38 with it, and mostly cut or empty replies without."""
        try:
            got = self._get(self.path.removesuffix("/v1") + "/props")
        except Away:
            return None
        return True if isinstance(got, dict) and "enable_thinking" in str(got.get("chat_template") or "") else None

    def __call__(self, messages: list[dict], cancel: threading.Event, *, max_tokens: int, temperature: float, schema: dict) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens + (THOUGHT if self.thinking else 0),
                "temperature": temperature if self.temperature is None else self.temperature, **({} if self.thinking is None else {"chat_template_kwargs": {"enable_thinking": self.thinking}}),
                "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}}
        try:
            status, data = exchange(self._open(ANSWER_S), self.path + "/chat/completions", body, self._headers(), cancel)
        except (OSError, http.client.HTTPException) as exc:
            raise Away(f"{self.name} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        if status == 429 or status >= 500:
            raise Away(f"{self.name} answers HTTP {status}")
        if status != 200:
            raise RuntimeError(f"{self.name}: HTTP {status}: {data[:160].decode(errors='replace')}")
        try:
            got = json.loads(data)
            text = (got["choices"][0]["message"].get("content") or "").rsplit("<channel|>", 1)[-1].strip()      # gemma's thought may stand before it
            cut = got["choices"][0].get("finish_reason") == "length"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError(f"{self.name}: not an answer of the OpenAI API") from None
        if is_claude(str(got.get("model") or "")):          # an endpoint may answer with another model than it was asked for
            raise RuntimeError(f"{self.name} answered with {got['model']}. {NOT_CLAUDE}")
        if cut or not text:
            raise Unusable(f"{self.name}: {self.model} gave {'a reply that was cut' if cut else 'an empty reply'}; try it with thinking switched {'off' if self.thinking else 'on'}")
        return {"content": text, "usage": got.get("usage") or {}, "timings": got.get("timings") or {}}


def clean_url(value) -> str:
    """`http://host:port/v1`; ValueError with the reason."""
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError("an address such as http://192.168.1.20:8080")
    at = urlsplit(value.strip())
    try:
        port = at.port
    except ValueError:
        port = -1
    if at.scheme not in ("http", "https") or not at.hostname or port == -1 or re.search(r"[\s\\]", value.strip()):
        raise ValueError("an address such as http://192.168.1.20:8080")
    if at.username or at.password or at.query or at.fragment:
        raise ValueError("only the address: a key has its own field")
    if is_claude(at.hostname):
        raise ValueError(NOT_CLAUDE)
    path = at.path.rstrip("/")
    return f"{at.scheme}://{at.netloc}{path if path.endswith('/v1') else path + '/v1'}"


class Models:
    def __init__(self, root):
        self.file, self.lock = Path(root) / "models.json", threading.Lock()

    def _saved(self) -> dict:
        return read_json(self.file) or {}

    def of(self, role: str) -> Endpoint | None:
        """None: the engine here."""
        got = self._saved().get(role)
        return Endpoint(**got) if got else None

    def shown(self) -> dict:
        return {role: {"url": e.url, "model": e.model, "calls": e.calls, "key": bool(e.key), "public": e.public(), "thinking": e.thinking, "temperature": e.temperature} if (e := self.of(role)) else None for role in ROLES}

    def _endpoint(self, spec, errors: dict, at: str = "") -> Endpoint | None:
        """`spec` {"url", "model"?, "calls"?, "key"?, "thinking"?, "temperature"?}: a key that is left out is the one saved for the same address."""
        if not isinstance(spec, dict) or set(spec) - {"url", "model", "calls", "key", "thinking", "temperature"}:
            errors[at + "url"] = "url, model, calls, key, thinking, temperature"
            return None
        try:
            url = clean_url(spec.get("url"))
        except ValueError as exc:
            errors[at + "url"] = str(exc)
            return None
        key, calls, model = spec.get("key"), spec.get("calls", CALLS_DEFAULT), spec.get("model", "")
        if key is None:
            key = next((s["key"] for s in self._saved().values() if s and s["url"] == url and s["key"]), "")
        if not isinstance(key, str) or len(key) > 500 or re.search(r"[^\x21-\x7e]", key):
            errors[at + "key"] = "the key without spaces"
        if type(calls) is not int or not 1 <= calls <= CALLS_MAX:
            errors[at + "calls"] = f"1-{CALLS_MAX}"
        if not isinstance(model, str) or len(model) > 200:
            errors[at + "model"] = "one of the endpoint's models"
        thinking, temperature = spec.get("thinking"), spec.get("temperature")
        if thinking not in (None, True, False) or type(thinking) is int:
            errors[at + "thinking"] = "true, false or null"
        if temperature is not None and (type(temperature) not in (int, float) or not 0 <= temperature <= 2):
            errors[at + "temperature"] = "0 to 2, or null"
        return None if errors else Endpoint(url, model, calls, key, thinking, temperature)

    def _listed(self, e: Endpoint, errors: dict, at: str = "") -> None:
        row = next((m for m in e.models() if m["id"] == e.model), None)
        if row is None:
            errors[at + "model"] = "the endpoint has no such model"
        elif row["refused"]:
            errors[at + "model"] = NOT_CLAUDE

    def look(self, spec: dict) -> dict:
        """What an endpoint offers, before it is saved."""
        errors: dict = {}
        e = self._endpoint(spec, errors)
        if errors:
            raise Invalid(errors)
        models, slots = e.models(), e.slots()
        return {"url": e.url, "models": models, "slots": slots, "calls": min(CALLS_MAX, max(1, slots - SPARE_SLOTS)) if slots else CALLS_DEFAULT, "public": e.public(),
                "thinking": (thinks := e.thinks()), "temperature": 0 if thinks else None}

    def checked(self, spec: dict) -> Endpoint:
        """The endpoint of `spec` with a model that it has and that may be used."""
        errors: dict = {}
        e = self._endpoint(spec, errors)
        if e:
            self._listed(e, errors)
        if errors:
            raise Invalid(errors)
        return e

    def save(self, spec: dict) -> dict:
        """{"writer"?: endpoint or null, "checker"?: ...}; null is the engine here, a role left out stays."""
        if not isinstance(spec, dict) or not spec or set(spec) - set(ROLES):
            raise Invalid({"body": "writer, checker"})
        errors, new = {}, {}
        for role, value in spec.items():
            mine: dict = {}
            e = self._endpoint(value, mine, role + ".") if value is not None else None
            if e:
                self._listed(e, mine, role + ".")
            errors.update(mine)
            new[role] = {"url": e.url, "model": e.model, "calls": e.calls, "key": e.key, "thinking": e.thinking, "temperature": e.temperature} if e else None
        if errors:
            raise Invalid(errors)
        with self.lock:
            text = json.dumps({**self._saved(), **new})
            tmp = self.file.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(text)
            os.replace(tmp, self.file)
        return self.shown()
