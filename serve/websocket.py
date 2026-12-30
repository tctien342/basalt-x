"""The server's end of a WebSocket (RFC 6455), as much of it as an API of JSON texts needs: the handshake, text messages in pieces or whole, ping, pong and close. No
extensions. Standard library only; what the messages mean is serve/responses_ws.py."""
from __future__ import annotations

import base64
import hashlib
import socket
import threading
import time

QUIET_S = 30.0              # so long nothing comes before the other end is asked whether it is there; as long again and it is taken for gone
_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
TEXT, BINARY, CLOSE, PING, PONG = 0x1, 0x2, 0x8, 0x9, 0xA


class Closed(Exception):
    """The connection is over. `code`: what to tell the other end, None when it closed itself or is gone."""

    def __init__(self, why: str, code: int | None = None):
        super().__init__(why)
        self.code = code


def asked(headers) -> bool:
    return (headers.get("Upgrade") or "").strip().lower() == "websocket" and "upgrade" in (headers.get("Connection") or "").lower()


def key_of(headers) -> str | None:
    """The key of a proper handshake of version 13."""
    key = (headers.get("Sec-WebSocket-Key") or "").strip()
    try:
        whole = len(base64.b64decode(key, validate=True)) == 16
    except ValueError:
        whole = False
    return key if whole and (headers.get("Sec-WebSocket-Version") or "").strip() == "13" else None


class WebSocket:
    """One connection. `read` belongs to one thread, `send` and `close` to any."""

    def __init__(self, connection: socket.socket, key: str, most: int):
        self.sock, self.most, self.lock, self.over, self.buf = connection, most, threading.Lock(), False, bytearray()
        accept = base64.b64encode(hashlib.sha1((key + _GUID).encode()).digest()).decode()
        self.sock.settimeout(QUIET_S)
        self.sock.sendall(f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode())

    # ---- out ----

    def _frame(self, kind: int, data: bytes) -> None:
        n = len(data)
        head = bytes([0x80 | kind]) + (bytes([n]) if n < 126 else b"\x7e" + n.to_bytes(2, "big") if n < 1 << 16 else b"\x7f" + n.to_bytes(8, "big"))
        with self.lock:
            if self.over:
                raise Closed("it is closed")
            self.over = kind == CLOSE
            try:
                self.sock.sendall(head + data)
            except OSError as exc:
                self.over = True
                raise Closed(f"the other end is gone ({exc})") from None

    def send(self, text: str) -> None:
        self._frame(TEXT, text.encode("utf-8"))

    def close(self, code: int = 1000, why: str = "") -> None:
        try:
            self._frame(CLOSE, code.to_bytes(2, "big") + why.encode("utf-8")[:120])
        except Closed:
            pass

    # ---- in ----

    def _bytes(self, n: int) -> bytes:
        asked_at = None
        while len(self.buf) < n:
            try:
                got = self.sock.recv(1 << 16)
            except TimeoutError:
                if asked_at is not None and time.monotonic() - asked_at >= QUIET_S / 2:
                    raise Closed("the other end does not answer") from None
                asked_at = asked_at or time.monotonic()
                self._frame(PING, b"")
                continue
            except OSError as exc:
                raise Closed(f"the connection broke ({exc})") from None
            if not got:
                raise Closed("the other end left")
            asked_at = None
            self.buf += got
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _next(self, room: int) -> tuple[bool, int, bytes]:
        """One frame: (whether it is the last of its message, its kind, its data)."""
        first, second = self._bytes(2)
        last, kind, n = bool(first & 0x80), first & 0x0F, second & 0x7F
        if first & 0x70 or kind not in (0, TEXT, BINARY, CLOSE, PING, PONG):
            raise Closed("a frame of no known kind", 1002)
        if not second & 0x80:
            raise Closed("a client masks its frames", 1002)
        if kind >= CLOSE and (n > 125 or not last):
            raise Closed("a control frame is short and whole", 1002)
        if n >= 126:
            n = int.from_bytes(self._bytes(2 if n == 126 else 8), "big")
        if n > room:
            raise Closed(f"a message holds at most {self.most} bytes", 1009)
        mask, data = self._bytes(4), self._bytes(n)
        return last, kind, (int.from_bytes(data, "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big")).to_bytes(n, "big")

    def read(self) -> str:
        """The next text message; pings are answered on the way. Closed: there is none any more."""
        parts, size, open_ = [], 0, False
        while True:
            last, kind, data = self._next(self.most - size if open_ else self.most)
            if kind == PING:
                self._frame(PONG, data)
            elif kind == CLOSE:
                self.close(int.from_bytes(data[:2], "big") if len(data) >= 2 else 1000)
                raise Closed("the other end closed it")
            elif kind != PONG:
                if open_ != (kind == 0):
                    raise Closed("the pieces of a message come one after the other", 1002)
                if kind == BINARY:
                    raise Closed("text messages only", 1003)
                parts.append(data)
                size, open_ = size + len(data), not last
                if last:
                    try:
                        return b"".join(parts).decode("utf-8")
                    except UnicodeDecodeError:
                        raise Closed("a text is UTF-8", 1007) from None
