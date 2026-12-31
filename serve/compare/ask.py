"""One answer of an alias over the server's own port, as a background call (serve/background.py): for the comparisons and the backgrounds (serve/grounds). Stdlib only."""
from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading

from serve.background import HEADER, HELD_S


class Refused(Exception):
    """The server will not answer this."""


class Trouble(Exception):
    """It could not now; it may later."""


def stream(host: str, port: int, key: str | None, body: dict, ident: str, cancel: threading.Event, add) -> tuple[str, dict, dict]:
    """(finish, usage, timings) once the whole answer has come; `add(thinking, text)` gets it piece by piece. `ident`: of the call."""
    conn, done = http.client.HTTPConnection(host, port, timeout=1800 + HELD_S), threading.Event()

    def hang_up():
        while not done.is_set():
            if cancel.wait(0.2):
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                return
    try:
        conn.connect()
        sock = conn.sock                    # `conn` lets go of it as soon as the answer begins
        threading.Thread(target=hang_up, daemon=True).start()
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", HEADER: ident, **({"Authorization": f"Bearer {key}"} if key else {})})
        reply = conn.getresponse()
        if reply.status != 200:
            data = reply.read()
            try:
                said = json.loads(data)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                said = data[:200].decode(errors="replace")
            raise (Refused if reply.status in (400, 404, 413, 422) else Trouble)(str(said)[:500])
        finish = usage = None
        timings: dict = {}
        for line in reply:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            part = json.loads(line[6:])
            if "error" in part:
                raise Trouble(str((part["error"] or {}).get("message", part["error"]))[:500])
            usage, timings = part.get("usage") or usage, part.get("timings") or timings
            for choice in part.get("choices") or ():
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                thinking, text = delta.get("reasoning_content") or "", delta.get("content") or ""
                if thinking or text:
                    add(thinking, text)
        if finish is None or usage is None:
            raise Trouble("the answer broke off")
        return finish, usage, timings
    finally:
        done.set()
        conn.close()
