"""The one way a knowledge source is read from the internet: https GET to public addresses only, robots.txt honoured, bounded
in bytes and time, and nothing about this machine or its owner in a request (no cookie, no referrer, no token but the one that
serve/github.py sends to api.github.com, which no redirect takes elsewhere). A host name is
resolved once and the connection goes to the address that was checked. What comes back is a stranger's: data. Stdlib only."""
from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
import zlib
from dataclasses import dataclass, field
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

AGENT = "docs-reader/1.0"
AGENT_NAME = "docs-reader"              # what a robots.txt may call it
PAGE_MAX = 4 << 20
ROBOTS_MAX = 512 << 10
REDIRECTS = 5
SOCKET_S, PAGE_S = 20.0, 60.0
PACE_S, DELAY_MAX_S = 0.1, 10.0         # between two requests to a host; a longer Crawl-delay is cut to the second
# is_global calls these public, but they carry an IPv4 address that may not be
_EMBEDDED = [ipaddress.ip_network(n) for n in ("2002::/16", "64:ff9b::/96", "2001::/32")]


class WebError(RuntimeError):
    """A page that could not be read, with why. `status`: the site's answer when there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Refused(WebError):
    """An address this server does not read, or the site does not want read."""


@dataclass
class Reply:
    status: int
    url: str
    headers: dict
    body: bytes = b""
    type: str = field(init=False)

    def __post_init__(self):
        self.type = self.headers.get("content-type", "").split(";")[0].strip().lower()

    def text(self) -> str:
        m = re.search(r"charset=[\"']?([\w-]+)", self.headers.get("content-type", ""), re.I) or \
            re.search(rb"<meta[^>]{0,200}charset=[\"']?([\w-]+)", self.body[:2048], re.I)
        name = m.group(1) if m else "utf-8"
        try:
            return self.body.decode(name if isinstance(name, str) else name.decode(), "replace")
        except LookupError:
            return self.body.decode("utf-8", "replace")


def public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast and not any(ip in net for net in _EMBEDDED if net.version == ip.version)


def clean_url(url: str) -> str:
    """`url` as it is asked for: https, a host name, no user, no other port, no fragment. Refused otherwise."""
    try:
        parts = urlsplit(url.strip())
        port, host = parts.port, (parts.hostname or "").encode("idna").decode()
    except (ValueError, UnicodeError):
        raise Refused("not a web address") from None
    if parts.scheme.lower() != "https":
        raise Refused("only https:// links are read")
    if not host or parts.username is not None or parts.password is not None or port not in (None, 443):
        raise Refused("a link with a user name or a port of its own is not read")
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=~-._")
    return urlunsplit(("https", f"[{host}]" if ":" in host else host, path, quote(parts.query, safe="/%:@!$&'()*+,;=~-._?"), ""))


def host_of(url: str) -> str:
    return urlsplit(url).hostname or ""


class _Pinned(http.client.HTTPSConnection):
    """A connection to `address`, with the certificate checked for the host's name."""

    def __init__(self, host: str, address: str):
        super().__init__(host, timeout=SOCKET_S, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        sock = socket.create_connection((self.address, 443), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def https_get(host: str, address: str, target: str, headers: dict, limit: int) -> tuple[int, dict, bytes]:
    conn, end = _Pinned(host, address), time.monotonic() + PAGE_S
    try:
        conn.request("GET", target, headers=headers)
        reply = conn.getresponse()
        got = {k.lower(): v for k, v in reply.getheaders()}
        if reply.status != 200:
            return reply.status, got, b""
        coding = got.get("content-encoding", "identity").strip().lower()
        if coding not in ("identity", "", "gzip"):
            raise WebError(f"the site answers in {coding[:20]}, which was not asked for")
        unzip, body = zlib.decompressobj(31) if coding == "gzip" else None, bytearray()
        while chunk := reply.read1(1 << 16):
            body += unzip.decompress(chunk, limit + 1 - len(body)) if unzip else chunk
            if len(body) > limit:
                raise WebError(f"larger than {limit >> 20 or 1} MiB")
            if time.monotonic() > end:
                raise WebError("the site is too slow")
        return reply.status, got, bytes(body)
    finally:
        conn.close()


# -- robots.txt (RFC 9309) --
def _matches(pattern: str, target: str) -> bool:
    """`*` is any text, a `$` at the end is the end of the address. Each part is looked for once: no backtracking to abuse."""
    end = pattern.endswith("$")
    first, *rest = (pattern[:-1] if end else pattern).split("*")
    if not target.startswith(first):
        return False
    if not rest:
        return not end or target == first
    at = len(first)
    for part in rest[:-1] if end else rest:
        at = target.find(part, at)
        if at < 0:
            return False
        at += len(part)
    return not end or (len(target) - at >= len(rest[-1]) and target.endswith(rest[-1]))


class Robots:
    """What a site lets this reader read: the group that names it, else the one for everybody; the longest rule wins."""

    def __init__(self, text: str):
        groups: dict[str, dict] = {}
        agents, open_group, self.sitemaps = [], False, []
        for line in text.splitlines()[:20_000]:
            key, _, value = line.split("#", 1)[0].partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "sitemap":
                self.sitemaps.append(value)
            elif key == "user-agent":
                agents = [*agents, value.lower()] if open_group else [value.lower()]
                open_group = True
                groups.setdefault(value.lower(), {"rules": [], "delay": 0.0})
            elif key in ("allow", "disallow", "crawl-delay"):
                open_group = False
                for group in (groups[a] for a in agents):
                    if key == "crawl-delay":
                        if re.fullmatch(r"\d{1,4}(\.\d+)?", value):
                            group["delay"] = min(float(value), DELAY_MAX_S)
                    elif value and len(group["rules"]) < 2000:
                        group["rules"].append((key == "allow", value))
        mine = groups.get(AGENT_NAME) or groups.get("*") or {"rules": [], "delay": 0.0}
        self.rules, self.delay = sorted(mine["rules"], key=lambda r: (-len(r[1]), not r[0])), mine["delay"]

    def allows(self, target: str) -> bool:
        return next((allow for allow, rule in self.rules if _matches(rule, target)), True)


class Web:
    """The reads of one check of a source. `cancel` ends it before the next request; `seconds` bounds the whole.
    `transport` and `resolve` are replaced by the tests."""

    def __init__(self, *, seconds: float = 1800.0, cancel: threading.Event | None = None, transport=https_get, resolve=socket.getaddrinfo,
                 pause=time.sleep):
        self.end, self.cancel = time.monotonic() + seconds, cancel or threading.Event()
        self.transport, self.resolve, self.pause = transport, resolve, pause
        self.addresses: dict[str, str] = {}
        self.rules: dict[str, Robots] = {}
        self.last: dict[str, float] = {}
        self.requests = 0

    def _address(self, host: str) -> str:
        if host not in self.addresses:
            try:
                found = list(dict.fromkeys(row[4][0] for row in self.resolve(host, 443, type=socket.SOCK_STREAM)))
            except (OSError, UnicodeError):
                raise WebError(f"{host} was not found") from None
            if not found or not all(map(public, found)):
                raise Refused(f"{host} is not a public internet address")
            self.addresses[host] = found[0]
        return self.addresses[host]

    def _ask(self, url: str, headers: dict, limit: int) -> Reply:
        if self.cancel.is_set():
            raise WebError("stopped")
        if time.monotonic() > self.end:
            raise WebError("the check took too long")
        parts, host = urlsplit(url), host_of(url)
        address, rules = self._address(host), self.rules.get(host)
        wait = self.last.get(host, -1e9) + max(PACE_S, rules.delay if rules else 0) - time.monotonic()
        if wait > 0:
            self.pause(wait)
        self.last[host] = time.monotonic()
        self.requests += 1
        try:
            status, got, body = self.transport(host, address, parts.path + (f"?{parts.query}" if parts.query else ""),
                                               {"User-Agent": AGENT, "Accept-Encoding": "gzip", **headers}, limit)
        except WebError:
            raise
        except (OSError, http.client.HTTPException, zlib.error, ValueError) as exc:
            raise WebError(f"{host} could not be read: {type(exc).__name__}") from None
        return Reply(status, url, got, body)

    def _follow(self, url: str, headers: dict, limit: int, robots: bool) -> Reply:
        url = clean_url(url)
        for _ in range(REDIRECTS + 1):
            if robots:
                parts = urlsplit(url)
                if not self.robots(url).allows(parts.path + (f"?{parts.query}" if parts.query else "")):
                    raise Refused("the site's robots.txt asks not to read this page")
            reply = self._ask(url, headers, limit)
            if reply.status not in (301, 302, 303, 307, 308):
                return reply
            url, was = clean_url(urljoin(url, reply.headers.get("location") or "")), url
            if host_of(url) != host_of(was):
                headers = {k: v for k, v in headers.items() if k != "Authorization"}
        raise WebError("too many redirects")

    def robots(self, url: str) -> Robots:
        host = host_of(url)
        if host not in self.rules:
            reply = self._follow(f"https://{'[' + host + ']' if ':' in host else host}/robots.txt", {}, ROBOTS_MAX, False)
            if reply.status >= 500 or reply.status == 429:              # RFC 9309: unreachable is "everything disallowed"
                raise WebError(f"{host}: its robots.txt could not be read (HTTP {reply.status})", reply.status)
            self.rules[host] = Robots(reply.text() if reply.status == 200 else "")
        return self.rules[host]

    def get(self, url: str, headers: dict | None = None, *, limit: int = PAGE_MAX, robots: bool = True) -> Reply:
        """The page after its redirects, whatever its status. WebError when there is no answer, Refused when it may not be read. `robots`: False for an API, which is there for programs."""
        return self._follow(url, headers or {}, limit, robots)
