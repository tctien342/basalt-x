"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import copy
import functools
import gzip
import http.client
import io
import json
import math
import os
import re
import time
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit
from serve.api import systemone
from serve.adapted import base_of, on_replica
from serve.api.logs import stream_logs
from serve.api.responses import error_body as responses_error_body
from serve import ROOT, background, clients, expert_modes, file_store, notes_api, responses_ws, steering, websocket
from serve.api import lora as lora_api
from serve.api import ple as ple_api
from serve.api import skills as skills_api
from serve.api import train as train_api
from serve.api import grounds as grounds_api
from serve.api import helper as helper_api
from serve.api import thinking as thinking_api
from serve.api import tools as tools_api
from serve.api import alias_check as alias_check_api
from serve.api import chat_templates as chat_templates_api
from serve.api import benchmarks as benchmarks_api
from serve.api import comparisons as comparisons_api
from serve.api import model_choice as model_choice_api
from serve.api import chats as chats_api
from serve.api import folder as folder_api
from serve.api import knowledge as knowledge_api
from serve.api import scripts as scripts_api
from serve.api import web as web_api
from serve.api.documents import sources as document_sources
from serve.engine.errors import (ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy,
                                 ModelUnavailable, QueueFull, QueueTimeout, ServerPaused, ServerStarting)
from serve.security import (frame_ancestors, host_allowed, key_matches, may_edit, origin_allowed, page_origin,
                            peer_of, remote_reason)
from serve.live import AnswerNowRefused, SteerRefused
from serve.monitor import clear as clear_monitor, gather, name_client, more as monitor_more, conversation, conversations
from serve.prompt import ContextOverflow
from serve.router import POOL_PREFIX_CHARS, Router
from serve.session_dates import session_date_kw
from serve.startup import RETRY_AFTER_S
from serve.service_core import QUEUE_BEAT_S
from serve.service import Service
from serve.util.ui_state import stream_state
from serve.handler_body import BadBody, _json_object, body_reading
from serve.handler_chat import ChatRoutes
from serve.handler_pages import CONFIG_ROUTES, CONTROL_BODY_MAX, page_routes
from serve.handler_raw import RawRoutes, stream_request
from serve.handler_server import Server, _server, listen_socket, serve_http
from serve.api.openapi import docs_page, spec as openapi_spec
from serve.image_ids import owner as image_owner


# Routes that answer only a POST. A GET on one is a client that probed the address (a connectivity check from an
# editor or an HTTP tool) rather than a path that does not exist, so it is told the method, not "not found" (#1220).
POST_ONLY_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/completions/stream", "/v1/messages", "/v1/messages/count_tokens",
    "/v1/responses", "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream",
    "/api/extra/tokencount", "/notes/embed", "/notes/dream",
}) | notes_api.POST
# OpenAI families this server has no route of at all: any path in one - the family or anything under it - is refused
# as not implemented (501), the same way, rather than as an unknown URL. A family it partly serves is not here
# (/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, /v1/models); their unserved subpaths, like
# stored chat completions, stay unknown URLs.
NOT_IMPLEMENTED_FAMILIES = (
    "/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
    "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
    "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
    "/v1/vector_stores", "/v1/videos", "/v1/webhooks",
)


PACKED = (".css", ".js", ".svg")                               # the page's files that are sent compressed
HASHED = re.compile(r"-[A-Za-z0-9_-]{8}\.(?:css|js)$")         # the build's names (ui/vite.config.ts)


@functools.lru_cache(maxsize=128)
def packed_file(path, _changed: int) -> bytes:
    return gzip.compress(path.read_bytes(), 9, mtime=0)


def unimplemented_family(path: str) -> str | None:
    """The OpenAI family `path` belongs to that this server does not implement, or None.  Segment-wise: `/v1/files`
    answers for `/v1/files/file-1/content` and not for `/v1/filestore`."""
    return next((f for f in NOT_IMPLEMENTED_FAMILIES if path == f or path.startswith(f + "/")), None)
# The model's routes outside /v1/: like /v1/*, a foreign page's POST to one is refused when the server has no API key
MODEL_PATHS = frozenset({
    "/tokenize", "/detokenize", "/apply-template", "/api/v1/generate", "/api/extra/generate/stream",
    "/api/extra/tokencount", "/notes/embed", "/notes/dream",
}) | notes_api.POST   # the notes routes are the model's too: a foreign page's POST is refused like a /v1 one
# Routes that mutate server/model state: require JSON + same-origin (or trusted origin) before reading any body
OWN_PAGE_ROUTES = {
    "/api/monitor/clear": "the request monitor can be cleared",
    "/api/monitor/clients": "a client can be named",
    "/sleep": "the model can be put to sleep or woken",
    "/wake": "the model can be put to sleep or woken",
    "/pause": "the server can be paused and resumed",
    "/unload": "the model can be loaded or unloaded",
    "/load": "the model can be loaded or unloaded",
    "/v1/load": "the model can be loaded or unloaded",
    "/v1/unload": "the model can be loaded or unloaded",
    "/models/load": "the model can be loaded or unloaded",
    "/models/unload": "the model can be loaded or unloaded",
    "/api/pricing": "pricing can be changed",
    "/api/totals-reset": "totals can be reset",
    "/v1/vram": "the VRAM reserve can be changed",
    "/v1/trace": "a trace dump can be written",
    "/notes/dream": "a note dream can be run",
    **dict.fromkeys(notes_api.POST, "the notes can be changed and the dream run"),
    "/v1/cache/clear": "the conversation cache can be emptied",
    "/v1/caches/reset": "a cache can be emptied",
    "/v1/engine/settings": "the engine's settings can be changed",
    "/v1/engine/profile": "the engine can be measured",
    "/v1/engine/guard": "the device guard can be changed",
    "/api/salty/propose": "a config change can be proposed",
    "/api/salty/save": "the config can be changed",
    **CONFIG_ROUTES,
}
_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# The longest a connection may stay silent before its handler thread gives it up. Without one, a client whose
# connection died without a close (a laptop sleeping, a link dropping mid-body) left the thread blocked in
# rfile.read() for the life of the server: the request never reached the engine and the thread was lost. It is a
# per-read deadline, not a total one - a slow client that keeps sending bytes is never cut off. A header read that
# expires is ended by handle_one_request itself; a body that stops arriving is the 408 in _body. The request line and
# headers, which come before any authentication, also have a total deadline (handler_body.HTTP_HEAD_S).
HTTP_BODY_S = 60.0
# A refusal's drain holds the connection this long for a body that stops arriving, as _control_body does.
DRAIN_BODY_S = 2.0
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}
# The page and its own data: with --web-port split from --port, these routes live on the web listener and the API
# listener answers 404 for them (a client with the key through a tunnel must not open the monitor), while the web
# listener answers 404 for the client APIs. The model controls (/load, /v1/load, /sleep, /wake, ...) belong to the
# page: they stay on the web listener, and the page reaches the client APIs on the API origin it is given. The health
# checks answer on both: a proxy in front of the API reads them as much as a watcher of the page does.
WEB_PATHS = frozenset({
    "", "/api-monitor", "/monitor.html", "/notes", "/status", "/notes/dream", *notes_api.GET, *notes_api.POST,
    "/api/state/stream", "/api/logs", "/api/logs/stream", "/api/monitor", "/api/monitor/clear", "/api/monitor/clients",
    "/api/pricing", "/api/totals-reset", "/api/docs/search", "/api/docs/read", "/api/salty/config",
    "/api/salty/propose", "/api/salty/save", *CONFIG_ROUTES,
    "/load", "/unload", "/sleep", "/wake", "/pause", "/models/load", "/models/unload",
    "/v1/load", "/v1/unload", "/v1/vram", "/v1/trace", "/v1/cache/clear", "/v1/caches", "/v1/caches/reset", "/v1/engine/settings", "/v1/engine/guard", "/v1/engine/experts", "/v1/engine/profile",
})
WEB_PREFIXES = ("/web/", "/fonts/", lora_api.PREFIX, ple_api.PREFIX, skills_api.PREFIX,     # the libraries and the training pages are the
                train_api.PREFIX, train_api.SECRETS, knowledge_api.PREFIX, scripts_api.PREFIX, helper_api.PREFIX, tools_api.PREFIX, thinking_api.PREFIX, chat_templates_api.PREFIX, web_api.PREFIX, chats_api.PREFIX, chats_api.CONTEXT, folder_api.PREFIX, benchmarks_api.PREFIX, comparisons_api.PREFIX, grounds_api.PREFIX, alias_check_api.PREFIX, model_choice_api.PREFIX)      # console's: they answer on the web listener
BOTH_PATHS = frozenset({"/health", "/api/health", "/openapi.json", "/docs", "/redoc"})


def _upload_api(path: str):
    """The API that takes `path`'s body as a file, None for every other route."""
    return next((api for api in (train_api, knowledge_api, folder_api) if api.is_upload(path)), None)


def _serves(path: str, surface) -> bool:
    """Whether this listener answers `path`: one socket (surface None) answers everything; split, the page's own
    routes answer on the web listener and the client APIs on the API listener, each 404ing the other's."""
    if (path == "/api/config" or path.startswith("/api/config/")) and path not in CONFIG_ROUTES:
        return False
    if surface is None or path in BOTH_PATHS:
        return True
    web = path in WEB_PATHS or path.startswith(WEB_PREFIXES)
    return web if surface == "web" else not web


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


def starting_guard(method):
    """A route that needs a model the server has not registered yet answers 503 with Retry-After."""
    def guarded(self):
        try:
            return method(self)
        except ServerStarting as e:
            self._starting(e)
    return guarded


def api_origin_script(api_host: str | None, api_port: int) -> bytes:
    """The script that tells a page on the web listener where the client APIs are: the host the browser used for the
    page (a LAN address, a host name, localhost), or `api_host` when the API listens on an address of its own."""
    host = json.dumps(api_host).replace("<", "\\u003c")
    return (f'<script>window.BT_API_ORIGIN = location.protocol + "//" + ({host} || location.hostname) + ":{api_port}/";'
            f'</script>\n').encode()


def make_handler(target: Service | Router, surface=None, web_port=None, api_script=b""):
    """`surface` None: one socket, every route. "api" or "web": one of the two listeners of split ports; the API one
    takes `web_port` (the page's, whose origin it lets in), the web one `api_script` (api_origin_script)."""
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared                                  # the settings every model shares

    class Handler(ChatRoutes, RawRoutes, page_routes(router, shared), body_reading(shared), BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
        # every header, body read and write carries the deadline, so no half-open client holds a thread forever
        disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

        watch_done = None                                   # stops this request's disconnect watcher
        cancel = None                                       # set when the client left
        turn = None                                         # this request's router turn
        asked = None                                        # serve/background.py's books, while a request of the owner runs
        sse_open = False                                    # the stream's headers went out
        live = None                                         # this request's entry in router.live (answer now)

        # a request's session identity, the headers a load balancer names its flows by (tinyllb's order), then the
        # request body's own field; the slot the engine runs a conversation in follows it.  The grok build CLI names
        # its conversations with x-grok-conv-id / x-grok-session-id on every request, to any base URL.  Deliberately
        # not here: x-client-request-id, which identifies one request and would give every turn a session of its own.
        SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                           "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")

        def _session_id(self, req) -> str | None:
            """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
            extra = getattr(router.shared, "session_headers", ())
            headers = (*extra, *(h for h in self.SESSION_HEADERS if h not in extra)) if extra else self.SESSION_HEADERS
            for h in headers:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            v = req.get("session_id") if isinstance(req, dict) else None
            return v if isinstance(v, str) and v else None

        def _pin_session(self) -> bool:
            """Per-request opt-in (`x-session-conversations: 1`): keep this session pinned to a single slot."""
            return (self.headers.get("x-session-conversations") or "").strip() == "1"

        def _session_date_kw(self, kw, req, session, *, pin: bool = True):
            """Template kwargs with the session's pinned date, and the call that pins it once the prompt has rendered."""
            return session_date_kw(router.session_dates, self.svc.dialect, kw, req, session, pin=pin)

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            """A chat response names its request id."""
            if self.live is not None:
                self.send_header("X-Request-Id", self.live.id)
            if getattr(self, "_image_session", None):
                self.send_header("X-Basalt-Image-Session", self._image_session)
            super().end_headers()

        def _open_live(self, rid: str, req: dict, session=None) -> None:
            """Register this request under its response id (and the client's x-client-request-id) for answer now."""
            self.live = router.live.open(rid, self._session_id(req) if session is None else session, (self.headers.get("x-client-request-id") or "").strip()[:256] or None)
            if req.get("stream") and request_path(self.path) in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                self.live.no_steer = steering.refusal(self.svc, req)

        def parse_request(self):
            """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
            self._image_session = None
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if shared.api_key or host_allowed(host, shared.host_names, "*" in shared.allowed_hosts):
                return True
            print(f"[server] error: refused Host {host!r} from {self.client_address[0]} "
                  f"(--api-key KEY, or --allowed-host)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching the server under this "
                             f"name on purpose? Start the server with --allowed-host NAME, "
                             f"or with --api-key KEY, which turns this check off"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, refuse a /v1 or MODEL_PATHS POST from another site's page: its Origin must be
            allowed (no Origin is fine) and, with one, the body must be JSON."""
            origin = self.headers.get("Origin")
            if shared.api_key or not origin:
                return False
            if self._foreign_origin(origin):
                return True
            if not self._is_json_content_type() and not _upload_api(request_path(self.path)):
                self._json(415, {"error": {"message": "send application/json"}})     # (an upload has its own type check)
                return True
            return False

        def _foreign_origin(self, origin: str) -> bool:
            if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                  [*shared.trusted_origins, *shared.cors_origins]) and not self._split_page(origin):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            return False

        def _websocket(self) -> None:
            """GET /v1/responses with an upgrade: the Responses API over one connection (serve/responses_ws.py)."""
            origin = self.headers.get("Origin")
            if not self._authorized() or origin and not shared.api_key and self._foreign_origin(origin):
                return
            if (key := websocket.key_of(self.headers)) is None:
                return self._json(426, {"error": {"type": "invalid_request_error", "message": "a WebSocket handshake of version 13"}}, headers={"Sec-WebSocket-Version": "13"})
            self.close_connection = True
            responses_ws.Talk(self, router.live, key, shared.max_payload).run()

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if shared.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(shared.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _beat(self, stream: bool):
            """To be called again and again while the request waits: a stream gets its headers and keep-alives; ClientGone when the client has left."""
            cancel, last = self._client_cancel(), time.monotonic()

            def beat():
                nonlocal last
                if cancel.is_set():
                    raise ClientGone
                if stream and time.monotonic() - last >= QUEUE_BEAT_S:
                    last = time.monotonic()
                    try:
                        self._sse()
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    except OSError:
                        raise ClientGone from None
            return beat

        def _take_turn(self, stream: bool = False, *, messages=None, prompt: str = "", forced: bool = False) -> None:
            """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
            its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
            live = self.live
            prefix = ""
            if live is not None and not live.session and base_of(self.svc) in router.pools:
                if messages is None:
                    prefix = "text\n" + prompt[:POOL_PREFIX_CHARS]
                else:
                    # Each message has its own boundary so adding turns preserves the earlier prefix.
                    chunks, remaining = ["chat\n"], POOL_PREFIX_CHARS - len("chat\n")
                    for message in messages:
                        chunk = json.dumps(message, sort_keys=True, ensure_ascii=False)[:remaining] + "\n"
                        chunks.append(chunk)
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
                    prefix = "".join(chunks)
            self.turn = router.join(self.svc, generation=live is not None, session=live.session if live else None,
                                    prefix=prefix, forced=forced, inside=self.headers.get(background.HEADER) in (background.ONCE, background.INSIDE),
                                    own=getattr(self.svc.request_ctx, "background", None) is not None)
            if not router.wait(self.turn, 0):
                beat = self._beat(stream)
                while not router.wait(self.turn, router.poll_s(self.turn, TURN_POLL_S)):
                    router.check_timeout(self.turn)
                    beat()
            self.svc = on_replica(self.svc, self.turn.replica)
            self.svc.request_ctx.waiting = lambda: self._beat(stream)       # for what `prepare` waits for (serve/folds.py)

        def _split_page(self, origin) -> bool:
            """On the API listener of split ports: `origin` is this server's own page, on the web port."""
            return surface == "api" and page_origin(origin, self.headers.get("Host"), shared.host_names, web_port)

        def _cors(self):
            """CORS headers, only for /v1/* and a listed origin or, with split ports, the server's own page."""
            if not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in shared.cors_origins:
                allow = "*"
            elif origin and (origin in shared.cors_origins or self._split_page(origin)):
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # echo the requested headers: "*" does not cover Authorization
            asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if not asked or len(asked) > 4096 or not _CORS_HEADER_RE.fullmatch(asked):
                asked = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
            self.send_header("Access-Control-Allow-Headers", asked)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id, X-Basalt-Image-Session")

        def do_OPTIONS(self):
            # preflights carry no credentials, so no API key check
            if not _serves(request_path(self.path), surface):
                return self._json(404, {"error": {"message": "not found"}})
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _stream_error(self, obj) -> None:
            """An error after the stream's headers went out, in the API's own form."""
            path = request_path(self.path)
            for x in self.live.over() if self.live is not None else ():      # messages that came in before the reply began
                more = b"event: basalt_steer\ndata: " + json.dumps({"type": "basalt_steer", **x}, ensure_ascii=False).encode() if path == "/v1/messages" else \
                    b"event: response.basalt_steer\ndata: " + json.dumps({"type": "response.basalt_steer", **x}, ensure_ascii=False).encode() if path == "/v1/responses" else \
                    b"data: " + json.dumps({"object": "chat.completion.chunk", "choices": [], "basalt_steer": x}, ensure_ascii=False).encode()
                self.wfile.write(more + b"\n\n")
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
            if path == "/v1/messages":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "error": err}, ensure_ascii=False).encode() + b"\n\n"
            elif path == "/v1/responses":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "code": err.get("code"), "message": err.get("message")},
                                                            ensure_ascii=False).encode() + b"\n\n"
            else:
                data = b"data: " + json.dumps({"error": err}, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n"
            self.wfile.write(data)
            self.wfile.flush()

        def _queue_refused(self, e) -> None:
            """A queue limit's answer, in the shape of the API called: 429 for a full queue, 503 for a wait that ran
            out; a stream that already sent its keep-alives gets it as its error event."""
            full = isinstance(e, QueueFull)
            if request_path(self.path) == "/v1/messages":
                body = {"type": "error", "error": {"type": "rate_limit_error" if full else "overloaded_error",
                                                   "message": str(e)}}
            else:
                body = responses_error_body(str(e), "rate_limit_error" if full else "server_error",
                                            code="rate_limit_exceeded" if full else "queue_timeout")
            self._json(429 if full else 503, body, {"Retry-After": str(RETRY_AFTER_S)})

        def _starting(self, e) -> None:
            self._drain_body()
            self._json(503, {"error": {"type": "server_error", "message": str(e)}}, {"Retry-After": str(RETRY_AFTER_S)})

        def _json(self, code, obj, headers=None, packed=False):
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.json(code, obj)
            if self.sse_open:
                return self._stream_error(obj)
            body = json.dumps(obj, ensure_ascii=False).encode()
            if packed and "gzip" in (self.headers.get("Accept-Encoding") or ""):
                body, headers = gzip.compress(body, 1), {**(headers or {}), "Content-Encoding": "gzip"}
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._cors()
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _died(self, e) -> str:
            """An engine error's message; the restart hint applies while the server runs."""
            return str(e) if router.stopping else f"{e}; the next request restarts it"

        def _drain_body(self) -> None:
            """Read and drop a body this route will not read, up to the control-body cap: a connection closed
            with unread bytes in its receive buffer is reset on Windows, and the client can lose the answer
            owed to it; a body above the cap is left unread rather than held. A body already read is not read
            again, and a body that stops arriving, or drips, holds the refusal for the control-body deadline in all,
            not the socket's."""
            if getattr(self, "_body_read", False):
                return
            timeout = self.connection.gettimeout()
            self.connection.settimeout(DRAIN_BODY_S)
            self.rfile.raw.deadline = time.monotonic() + DRAIN_BODY_S
            try:
                self._body(limit=CONTROL_BODY_MAX)
            except (BadBody, OSError, ValueError):
                self.close_connection = True
            finally:
                self.rfile.raw.deadline = None
                self.connection.settimeout(timeout)

        def _authorized(self) -> bool:
            if not shared.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, shared.api_key):
                return True
            self._drain_body()
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _html(self, body: bytes) -> None:
            """A page of this server. Another site's page may not frame it: its buttons control the model."""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", frame_ancestors(shared.trusted_origins))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @starting_guard
        def do_GET(self):
            path = request_path(self.path)
            if not _serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                small = ext in PACKED and "gzip" in (self.headers.get("Accept-Encoding") or "")
                body = packed_file(f, f.stat().st_mtime_ns) if small else f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                # a name with a hash is another file after every change: the browser need not ask again
                self.send_header("Cache-Control", "max-age=31536000, immutable" if HASHED.search(name) else "no-cache")
                if ext in PACKED:
                    self.send_header("Vary", "Accept-Encoding")
                if small:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/openapi.json":                          # the API's own document; inert without a client, like the page
                build = router.build()
                return self._json(200, openapi_spec(build["version"] if build else None))
            if path in ("/docs", "/redoc"):
                return self._html(docs_page(path).encode())
            if path in ("", "/api-monitor", "/monitor.html", "/notes"):   # the one shell (index.html), on the tab of an old page URL; inert without data
                body = (ROOT / "serve" / "web" / "index.html").read_bytes()
                if api_script:                              # split ports: before any script, where the client APIs are
                    body = body.replace(b"<script", api_script + b"<script", 1)
                return self._html(body)
            if path in ("/v1/engine/settings", "/v1/engine/experts", "/v1/engine/profile"):   # the Engine page's: a key is needed
                if self._authorized():
                    shown = router.shown()
                    ask = {"settings": shown.engine_settings.get, "experts": shown.engine_settings.experts, "profile": shown.engine_settings.profile}[path.rsplit("/", 1)[1]]
                    self._json(*ask(router.replicas_for(shown)))
                return
            if path == "/v1/engine/guard" and router.device_guard is not None:   # the device guard: a key is needed
                if self._authorized():
                    self._json(*router.device_guard.get())
                return
            if path == "/v1/caches":                        # the Engine page's Cache view: a key is needed
                if self._authorized():
                    self._json(*router.shown().caches.get())
                return
            if lora_api.owns(path):                         # the LoRA library: a key is needed
                if self._authorized():
                    self._json(*lora_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if path == "/v1/expert-modes":                  # the lists of experts an alias can be held to (serve/expert_modes.py)
                if self._authorized():
                    lists = expert_modes.LIBRARY
                    self._json(200, {"available": lists is not None, "experts": lists.layers * lists.experts if lists else 0, "modes": lists.rows() if lists else []})
                return
            if ple_api.owns(path):                          # the knowledge packs: a key is needed
                if self._authorized():
                    self._json(*ple_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if skills_api.owns(path):                       # the skills library: a key is needed
                if self._authorized():
                    self._json(*skills_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if train_api.owns(path):                        # training jobs and the hub token: a key is needed
                if self._authorized():
                    self._json(*train_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if knowledge_api.owns(path):                    # knowledge sources: a key is needed
                if self._authorized():
                    self._json(*knowledge_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if scripts_api.owns(path):                      # the scripts that prepare rows: a key is needed
                if self._authorized():
                    self._json(*scripts_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if helper_api.owns(path):                       # the helper and who does which job: a key is needed
                if self._authorized():
                    self._json(*helper_api.get(router.shown(), path))
                return
            if tools_api.owns(path):                        # the server's own tools: a key is needed
                if self._authorized():
                    self._json(*tools_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if thinking_api.owns(path):                     # the thinking templates: a key is needed
                if self._authorized():
                    self._json(*thinking_api.get(router.shown(), path))
                return
            if chat_templates_api.owns(path):               # the chat templates: a key is needed
                if self._authorized():
                    self._json(*chat_templates_api.get(router.shown(), path))
                return
            if chats_api.owns(path):                        # the console's conversations: a key is needed
                if self._authorized():
                    self._json(*chats_api.get(router.shown(), path), packed=True)
                return
            if folder_api.owns(path):                       # the sandbox folder of one of them: a key is needed
                if self._authorized():
                    self._json(*folder_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if benchmarks_api.owns(path):                   # the benchmark's past runs: a key is needed
                if self._authorized():
                    self._json(*benchmarks_api.get(router.shown(), path))
                return
            if comparisons_api.owns(path):                  # the comparisons: a key is needed
                if self._authorized():
                    self._comparisons(path)
                return
            if grounds_api.owns(path):                      # the backgrounds of the shared picture: a key is needed
                if self._authorized():
                    self._json(*grounds_api.get(router.shown(), path), packed=True)
                return
            if model_choice_api.owns(path):                 # the model in use and the others: a key is needed, no model
                if self._authorized():
                    self._json(*model_choice_api.get(router))
                return
            if alias_check_api.owns(path):                  # the closeness test of an alias: a key is needed
                if self._authorized():
                    self._json(*alias_check_api.get(router.shown(), path))
                return
            if web_api.owns(path):                          # the web tools of the console's agent: a key is needed
                if self._authorized():
                    self._json(*web_api.get(router.shown(), path))
                return
            if path in notes_api.GET:                       # notes are private: a key is needed
                if self._authorized():
                    self._json(*notes_api.get(router.shown(), path, parse_qs(urlsplit(self.path).query)))
                return
            if path == "/api/monitor/clients":              # those a request can be named as by hand
                return self._json(200, {"clients": clients.choices()}) if self._authorized() else None
            if path == "/api/monitor":
                if not self._authorized():
                    return
                q = parse_qs(urlsplit(self.path).query)
                before = {"before": float(q["before"][0])} if re.fullmatch(r"\d{1,12}(\.\d{1,9})?", (q.get("before") or [""])[0]) else {}
                if "sessions" in q:
                    size = (q.get("limit") or [""])[0]
                    return self._json(200, conversations(router.services, int(size) if re.fullmatch(r"[1-9]\d{0,5}", size) else 60, **{k: q[k][0] for k in ("find", "who", "model", "state") if k in q}, **before))
                if "session" in q:
                    at = {k: float(q[k][0]) for k in ("after", "before") if re.fullmatch(r"\d{1,12}(\.\d{1,9})?", (q.get(k) or [""])[0])}
                    data = conversation(router.services, q["session"][0], **at)
                    return self._json(200, data) if data is not None else self._json(404, {"error": {"message": "session not found"}})
                rid = (q.get("id") or [None])[0]
                at = [(q.get(k) or ["0" if k == "steps" else ""])[0] for k in ("output", "reasoning", "steps")]      # how much of the two texts the reader has
                data = monitor_more(router.services, rid, *map(int, at)) if rid and all(re.fullmatch(r"\d{1,7}", n) for n in at) else gather(
                    router.services, rid, **{k: q[k][0] for k in ("kind", "model", "state", "who", "find") if k in q}, **before,
                    **({"limit": int(q["limit"][0])} if re.fullmatch(r"[1-9]\d{0,5}", (q.get("limit") or [""])[0]) else {}))
                if rid is not None and data is None:
                    return self._json(404, {"error": {"message": "request not found"}})
                return self._json(200, data)
            if path == "/metrics":
                if self._authorized():
                    qs = parse_qs(urlsplit(self.path).query)
                    name = qs.get("model", [None])[0]
                    fmt = qs.get("format", [None])[0]
                    from serve.prometheus import (CONTENT_TYPE as PROM_CT, prom_entries, render_prometheus,
                                                  wants_prometheus)
                    if wants_prometheus(self.headers.get("Accept"), fmt):
                        if name is not None:
                            svcs = [router.service_for(name)]
                            if svcs[0] is None:
                                self._json(404, {"error": {"message": "model not found"}})
                                return
                        else:
                            svcs = list(router.services) if getattr(router, "services", None) else [router.shown()]
                        body = render_prometheus(prom_entries(router, svcs)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", PROM_CT)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    shown = router.shown() if name is None else router.service_for(name)
                    if shown is None:
                        self._json(404, {"error": {"message": "model not found"}})
                    else:
                        self._json(200, router.metrics(shown, combined=name is None))
            elif path in ("/api/docs/search", "/api/docs/read", "/api/salty/config"):
                if self._authorized():
                    self._salty(path)
            elif path == "/api/logs":
                if self._authorized():
                    self._logs()
            elif path == "/api/logs/stream":
                if self._authorized():
                    stream_logs(self, shared.logs)
            elif path == "/api/state/stream":
                if self._authorized():
                    stream_state(self, self.server.ui_state,
                                 may_edit(self.client_address, self.headers, shared.api_key, shared.host_names))
            elif path in ("/health", "/api/health"):
                return self._health()
            elif path == "/status":
                if not self._authorized():                  # it shows the last answer's tail
                    return
                self._status()
            elif path == "/api/extra/version":
                self._json(200, {"result": "KoboldCpp", "version": "1.122.1-basalt-raw"})
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    models = router.api_models()
                    # "data" is the OpenAI list shape; "models" is what newer Codex builds decode
                    self._json(200, {"object": "list", "data": models, "models": models})
            elif path.startswith("/v1/models/") or path.startswith("/models/"):
                if self._authorized():
                    self._one_model(path.split("/models/", 1)[1])
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    self._json(200, router.slot_rows(router.shown()))
            elif path == "/v1/status":
                if self._authorized():
                    self._v1_status()
            elif path == "/v1/responses" and websocket.asked(self.headers):
                self._websocket()
            elif path in POST_ONLY_PATHS:
                self._json(405, {"error": {"type": "invalid_request_error",
                                           "message": f"{path} answers a POST, not a GET"}}, headers={"Allow": "POST"})
            else:
                family = unimplemented_family(path)           # a GET on an unserved family, like the POSTs beside it
                if family is None:
                    self._json(404, {"error": {"message": "not found"}})
                elif self._authorized():
                    self._unsupported(family)

        def do_PUT(self):
            """The Tools page's, the thinking templates' and the chat templates': the same guards and the same way as a POST. No other route has a PUT or DELETE."""
            if not (tools_api.owns(path := request_path(self.path)) or thinking_api.owns(path) or chat_templates_api.owns(path)):
                return self.send_error(501, f"Unsupported method ({self.command!r})")
            self.do_POST()

        do_DELETE = do_PUT

        @starting_guard
        def do_POST(self):
            path = request_path(self.path)   # clients post /v1/messages?beta=true
            if not _serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if not self._authorized():
                return
            if (path.startswith(("/v1/", "/v1beta/")) or path in MODEL_PATHS) and self._foreign_page():
                self._drain_body()
                return
            if _upload_api(path):
                return self._upload(path)
            # own page and JSON only before reading any body: a form POST from any site must not control the server
            own_what = (train_api.OWN_WHAT if train_api.owns(path) else
                        knowledge_api.OWN_WHAT if knowledge_api.owns(path) else
                        scripts_api.OWN_WHAT if scripts_api.owns(path) else
                        helper_api.OWN_WHAT if helper_api.owns(path) else
                        tools_api.OWN_WHAT if tools_api.owns(path) else
                        thinking_api.OWN_WHAT if thinking_api.owns(path) else
                        chat_templates_api.OWN_WHAT if chat_templates_api.owns(path) else
                        web_api.OWN_WHAT if web_api.owns(path) else
                        chats_api.OWN_WHAT if chats_api.owns(path) else
                        folder_api.OWN_WHAT if folder_api.owns(path) else
                        benchmarks_api.OWN_WHAT if benchmarks_api.owns(path) else
                        comparisons_api.OWN_WHAT if comparisons_api.owns(path) else
                        grounds_api.OWN_WHAT if grounds_api.owns(path) else
                        alias_check_api.OWN_WHAT if alias_check_api.owns(path) else
                        model_choice_api.OWN_WHAT if model_choice_api.owns(path) else
                        lora_api.OWN_WHAT if lora_api.owns(path) else
                        ple_api.OWN_WHAT if ple_api.owns(path) else
                        skills_api.OWN_WHAT if skills_api.owns(path) else OWN_PAGE_ROUTES.get(path))
            if own_what is not None and not self._own_page(own_what):
                return
            if path in ("/unload", "/load", "/api/monitor/clear", "/notes/dream") and not self._control_body():
                return
            if path == "/api/monitor/clear":
                return self._json(200, clear_monitor(router.services))
            if path in ("/unload", "/v1/unload", "/models/unload", "/sleep") and router.services:
                router.services[0].background.drop_held()
            if path == "/unload":                            # unload between requests
                try:
                    r = router.unload(router.shown())
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/notes/dream":                       # one dream now, for the gates: it waits for the run
                dream = getattr(router.shown(), "dream", None)
                if dream is None:
                    return self._json(404, {"error": {"message": "this model has no notes dream (--mini-tools-notes dream)"}})
                return self._json(200, dream.run(force=True))
            if path == "/load":                              # load ahead of a request
                self.svc = router.shown()
                try:
                    self._take_turn()
                    router.load(self.svc)
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStuck, EngineDied) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except ServerPaused as e:
                    self._starting(e)
                except (QueueFull, QueueTimeout) as e:
                    self._queue_refused(e)
                except ClientGone:
                    pass
                finally:
                    self._end_request()
                return
            try:
                body_limit = None if own_what is None else train_api.BODY_MAX if train_api.owns(path) else chats_api.BODY_MAX if chats_api.owns(path) else comparisons_api.BODY_MAX if comparisons_api.owns(path) else grounds_api.BODY_MAX if grounds_api.owns(path) else tools_api.BODY_MAX if tools_api.owns(path) else chat_templates_api.BODY_MAX if chat_templates_api.owns(path) else skills_api.BODY_MAX if skills_api.owns(path) else CONTROL_BODY_MAX
                if path == "/v1/completions/stream":
                    req, stream_lines = stream_request(self)     # the first NDJSON line; the rest streams in
                else:
                    req, stream_lines = _json_object(self._body(body_limit) or b"{}"), None
                if path in ("/api/salty/propose", "/api/salty/save"):
                    return self._salty_change(path, req)
                if path in CONFIG_ROUTES:
                    return self._config_text(path.rpartition("/")[2], req)
                if path in notes_api.POST:
                    return self._json(*notes_api.post(router.shown(), path, req))
                if path == "/v1/engine/settings":
                    shown = router.shown()
                    return self._json(*shown.engine_settings.post(router.replicas_for(shown), req.get("set")))
                if path == "/api/monitor/clients":
                    return self._json(*name_client(router.services, req))
                if path == "/v1/engine/guard" and router.device_guard is not None:
                    return self._json(*router.device_guard.post(req.get("set")))
                if path == "/v1/engine/profile":
                    shown = router.shown()
                    return self._json(*shown.engine_settings.profile(router.replicas_for(shown), req.get("windows", 64)))
                if path == "/v1/caches/reset":
                    shown = router.shown()
                    return self._json(*shown.caches.post(req, router.replicas_for(shown)))
                if train_api.owns(path):
                    return self._json(*train_api.post(router.shown(), path, req))
                if knowledge_api.owns(path):
                    return self._json(*knowledge_api.post(router.shown(), path, req))
                if scripts_api.owns(path):
                    return self._json(*scripts_api.post(router.shown(), path, req))
                if helper_api.owns(path):
                    return self._json(*helper_api.post(router.shown(), path, req))
                if path == tools_api.FILE:
                    return self._file_bytes(lambda: router.shown().system_tools.files.opened(req.get("link"), file_store.MOST))
                if tools_api.owns(path):
                    return self._json(*tools_api.change(router.shown(), self.command, path, req, self._client_cancel))
                if thinking_api.owns(path):
                    return self._json(*thinking_api.change(router.shown(), self.command, path, req))
                if chat_templates_api.owns(path):
                    return self._json(*chat_templates_api.change(router.shown(), self.command, path, req))
                if chats_api.owns(path):
                    return self._json(*chats_api.post(router.shown(), path, req))
                if folder_api.owns(path):
                    if (opened := folder_api.sent(router.shown(), path, req)) is not None:
                        return self._file_bytes(opened)
                    return self._json(*folder_api.post(router.shown(), path, req))
                if benchmarks_api.owns(path):
                    return self._json(*benchmarks_api.post(router.shown(), path, req))
                if comparisons_api.owns(path):
                    return self._json(*comparisons_api.post(router.shown(), path, req))
                if grounds_api.owns(path):
                    return self._json(*grounds_api.post(router.shown(), path, req))
                if model_choice_api.owns(path):
                    return self._json(*model_choice_api.post(router, req))
                if alias_check_api.owns(path):
                    return self._json(*alias_check_api.post(router.shown(), path, req))
                if web_api.owns(path):
                    return self._json(*web_api.post(router.shown(), path, req))
                if lora_api.owns(path):
                    return self._json(*lora_api.post(router.shown(), path, req))
                if ple_api.owns(path):
                    return self._json(*ple_api.post(router.shown(), path, req))
                if skills_api.owns(path):
                    return self._json(*skills_api.post(router.shown(), path, req, self._client_cancel))
                if path in ("/sleep", "/wake"):
                    if req and set(req) != {"model"}:
                        raise ValueError('send an empty JSON object, or {"model": NAME}')
                    if req:                                     # one model, as idle-sleep: its next request wakes it
                        router.await_model(req["model"])
                        target = router.service_for(req["model"])
                        if target is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        result = router.sleep_model(target, wake=path == "/wake")
                    else:                                       # every loaded model, held until POST /wake
                        result = router.sleep_control(wake=path == "/wake")
                    code = (200 if result in ("asleep", "awake") else 409 if result == "busy"
                            else 501 if result == "unsupported" else 503)
                    body = {"status": str(result)}
                    if getattr(result, "reason", None):                 # a refusal: its numbers, then why
                        body = {**result.fields, "status": str(result), "reason": result.reason}
                    self._json(code, body)
                    return
                if path == "/pause":                             # refuse new requests at once; unload if asked
                    if req and set(req) != {"unload"}:
                        raise ValueError('send an empty JSON object, or {"unload": true|false}')
                    unload = req.get("unload", False)
                    if not isinstance(unload, bool):
                        raise ValueError("unload: true or false")
                    result = router.pause(unload)
                    self._json(200, {"status": "paused"} if result == "paused"
                                else {"status": "paused", "unload": result})
                    return
                if path == "/v1/responses/steer":            # a message to a running reply (serve/steering.py)
                    target, back = req.get("previous_response_id"), req.get("cancel")
                    try:
                        if any(x is not None and not isinstance(x, str) for x in (target, back)):
                            raise SteerRefused(400, "invalid_input", "previous_response_id and cancel: strings")
                        self._json(200, router.live.steered(target, None if target else self._session_id(req), req.get("input"), req.get("mode") or "instant", back))
                    except SteerRefused as e:
                        self._json(e.status, e.body(target, req.get("input")))
                    return
                if path.startswith("/v1/responses/"):        # nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload", "/models/load", "/models/unload"):
                    if req.get("model") is not None:
                        router.await_model(req["model"])
                    target = router.shown() if req.get("model") is None else router.service_for(req["model"])
                    if target is None:
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    self.svc = target = base_of(target)
                    if path in ("/v1/unload", "/models/unload"):
                        result = router.unload(target)
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    elif target in router.pools or target.loading:                 # a load in progress: wait for it like any request
                        self._take_turn()
                        router.load(target)
                        result = "loaded"
                    else:
                        self._take_turn()                # another model's turn: this load waits for it
                        if not target.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with target.status_lock:
                                if target.status.get("busy") or target.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            target.ensure_loaded()
                            target.last_request_at = time.time()
                        finally:
                            target.fifo.release()
                        result = "loaded"
                    build = router.build()
                    self._json(200, {"status": result, **target.v1_status(), "engine": build["version"] if build else None})
                    return
                if path in ("/api/pricing", "/api/totals-reset"):
                    # A model change since the dialog opened must not redirect an edit to another account.
                    if "model" in req:
                        name = req["model"]
                        if not isinstance(name, str) or not name.strip():
                            raise ValueError("model: a non-empty model name")
                        router.await_model(name)
                        shown = next((s for s in list(router.services) if s.model == name), None)
                        if shown is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                    else:
                        shown = router.shown()
                if path == "/api/pricing":
                    updates: dict[str, float | None] = {}
                    for field in ("cost_input_per_million", "cost_output_per_million",
                                  "cost_cache_write_per_million", "cost_cache_hit_per_million"):
                        if field in req:
                            v = req[field]
                            if v is not None:
                                if isinstance(v, bool) or not isinstance(v, (int, float)):
                                    raise ValueError(f"{field}: a number or null")
                                if not math.isfinite(v):
                                    raise ValueError(f"{field}: a finite number or null")
                                if v < 0:
                                    raise ValueError(f"{field}: a non-negative number or null")
                            updates[field] = float(v) if v is not None else None
                    from serve.totals import totals_with_cost
                    with shown.status_lock:
                        for attr, val in updates.items():
                            setattr(shown, attr, val)
                        if shown.totals_path:
                            shown._save_totals()
                        totals = {"since": int(shown.totals_since), "requests": shown.requests_done, **shown.totals}
                        totals_with_cost(totals, shown.cost_input_per_million, shown.cost_output_per_million,
                                         shown.cost_cache_write_per_million, shown.cost_cache_hit_per_million)
                    self._json(200, {"status": "ok", "changed": list(updates), "totals": totals})
                    return
                if path == "/api/totals-reset":
                    if not shown.totals_path:
                        self._json(400, {"error": {"message": "no totals file configured"}})
                        return
                    from serve.totals import totals_reset_file
                    with shown.status_lock:
                        prev = totals_reset_file(shown.totals_path)
                        shown.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
                        shown.requests_done = 0
                        shown.totals_since = time.time()
                        shown._save_totals()
                    self._json(200, {"status": "reset", "previous": str(prev) if prev else None})
                    return
                if path == "/v1/answer_now":
                    rid = req.get("request_id")
                    if rid is not None and not isinstance(rid, str):
                        raise ValueError("request_id: a string")
                    try:
                        self._json(200, router.live.answer_now(rid, None if rid else self._session_id(req)))
                    except AnswerNowRefused as e:
                        self._json(e.status, e.body())
                    return
                if path == "/v1/vram":                       # resize the VRAM reserve
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        out = router.vram(r)
                        self._json(202 if out.get("status") == "pending" else 200, out)
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/trace":                      # a flight recorder dump (--trace-ring), also mid-decode
                    try:
                        self._json(200, router.trace())
                    except TimeoutError as e:
                        self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    except ValueError as e:
                        self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/cache/clear":                # empty the conversation cache's RAM and disk tiers
                    try:
                        self._json(200, router.clear_cache())
                    except TimeoutError as e:
                        self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    except ValueError as e:
                        self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in systemone.PATHS:                  # without a "decisions" block these are unknown URLs, as before
                    served = [svc for svc in router.services if getattr(svc, "decisions", None) is not None]
                    if served and self._not_in_use(path, req.get("model")):
                        return
                    if served:
                        return self._decisions(path, req, served)
                requested = req.get("model")
                # llama.cpp's tokenizer and template routes name no model: the shown one's tokenizer, as /props describes it
                raw_model_optional = requested is None and path in (
                    "/tokenize", "/detokenize", "/apply-template", "/v1/completions", "/v1/completions/stream",
                    "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount",
                    "/notes/embed")
                router.await_model(requested)                # a model still being registered is waited for, bounded
                self.svc = router.shown() if raw_model_optional else router.service_for(requested)
                if (self.svc is None and router.one_name and isinstance(requested, str) and requested.strip()
                        and not requested.endswith(("-ucen", ":looped"))):
                    # One model loaded: the name cannot route anywhere else, so an unknown one is still served by it,
                    # as Strata and llama.cpp's single-model servers do (#456). The reply names the served model, never
                    # the requested one (below). A missing or blank name stays a 404: a conversation must name its model.
                    # A name of another model of this server's choice is no unknown one: it gets no answer of this model.
                    if self._not_in_use(path, requested):
                        return
                    self.svc = router.shown()
                if self.svc is None:
                    if isinstance(requested, str) and requested.endswith(":looped"):   # never another model's plain run
                        self._model_not_available(path, f"The model '{requested}' is not available on this server: "
                                                        "only a listed alias has a ':looped' variant")
                    else:
                        self._unknown_model(path, requested)
                    return
                # an alias of this model whose adapters the engine does not run (yet): named, refused
                variant = self.svc.variants().get(requested) if isinstance(requested, str) else None
                if variant is not None and variant.refused is not None:
                    return self._model_not_available(
                        path, f"The model '{requested}' is not available on this server yet: {variant.refused}")
                if req.get("console") is True and any(req.get(k) is not None for k in ("chat_template_source", "bare", "working_folder", "chat", "max_tool_calls", "remind")) and not self._own_page("a draft of a template is tried, and the working folder, the limit of tool calls and a reminder asked for"):
                    return                                   # without `console` takes_chat_template refuses them
                self._whose(path in background.GENERATES)
                if path in background.GENERATES:
                    self.svc.monitor.begin(path, req, headers=self.headers, peer=self.client_address)
                self.svc.request_ctx.path = path
                self.svc.request_ctx.model = requested if variant is not None else self.svc.model
                self.svc.request_ctx.arrived = time.time()   # arrival timestamp for end-to-end / TTFT histograms
                self.svc.request_ctx.thread = next((f"thread:{v}" for h in ("thread-id", "session-id", "session_id") if (v := (self.headers.get(h) or "").strip()[:256])), None)      # Codex: for its /tmp alone (serve/scratch.py), not for the slot
                self.svc.request_ctx.session = self._session_id(req)   # the conversation's note inbox visibility
                with document_sources(self._image_access()):   # a document by URL or path follows the image rules
                    responses = path == "/v1/responses"
                    if responses or path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
                        cache = self.svc.image_ids
                        if cache.requested(req, responses=responses):
                            scope, self._image_session = image_owner(self.headers, shared.api_key)
                            req = cache.request(req, scope, self.svc.vision, self._image_access(), responses=responses)
                    if path == "/v1/responses":
                        self._responses(req)
                    elif path == "/v1/chat/completions":
                        self._openai(req)
                    elif path == "/v1/completions":
                        self._completions(req)
                    elif path == "/v1/completions/stream":
                        self._completions_stream(req, stream_lines)
                    elif path == "/api/v1/generate" or path == "/api/extra/generate/stream":
                        self._kobold_generate(req)
                    elif path == "/api/extra/tokencount":
                        text = req.get("prompt")
                        if not isinstance(text, str):
                            raise ValueError("prompt: a string")
                        self._json(200, {"results": [{"value": len(self.svc.tok.encode(text, parse_special=True))}]})
                    elif path == "/v1/messages":
                        self._anthropic(req)
                    elif path == "/v1/messages/count_tokens":
                        self._count_tokens(req)
                    elif path == "/tokenize":
                        self._tokenize(req)
                    elif path == "/notes/embed":
                        self._notes_embed(req)
                    elif path == "/detokenize":
                        self._detokenize(req)
                    elif path == "/apply-template":
                        self._apply_template(req)
                    else:
                        family = unimplemented_family(path)   # a family with no route here is not an unknown URL
                        if family is not None:
                            self._unsupported(family)
                        elif path.startswith("/v1/"):         # OpenAI's own shape, which clients parse
                            self._json(404, {"error": {"type": "invalid_request_error", "param": None,
                                                       "code": "unknown_url", "message": f"Invalid URL (POST {path})"}})
                        else:
                            self._json(404, {"error": {"message": "not found"}})
            except EngineError as e:                         # the engine failed: not the request's fault
                if path == "/v1/responses":
                    self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                else:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
            except BadBody as e:
                self.close_connection = True
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e)))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif path == "/v1/messages" and isinstance(e, ContextOverflow):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": e.anthropic_text()}})
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except ServerStarting as e:
                self._starting(e)
            except ServerPaused as e:                         # the pause's refusal carries Retry-After
                self._starting(e)
            except (QueueFull, QueueTimeout) as e:
                self._queue_refused(e)
            except (GpuBusy, EngineStarting, ModelUnavailable) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started
                self._json(503, {"error": {"type": "server_error", "message": self._died(e)}})
            except EngineStuck as e:                         # the engine could not be ended
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ClientGone:                               # it left while queued
                pass
            finally:
                self._end_request()

        def _upload(self, path):
            """POST /v1/train/jobs/ID/upload and /v1/knowledge/sources/ID/upload: a file as the raw body, streamed to disk. From the server's own page
            only: application/octet-stream is not a type another site's page may send without a preflight."""
            api = _upload_api(path)
            if not self._own_page(api.OWN_WHAT, "application/octet-stream"):
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = 0
            if self._chunked() or length <= 0:
                self.close_connection = True
                return self._json(411, {"error": {"message": "send the file with its Content-Length"}})
            self.close_connection = True                 # a refused upload is not read to its end
            try:
                status, body = api.upload(router.shown(), path, parse_qs(urlsplit(self.path).query), self._read, length)
            except BadBody as e:
                status, body = e.status, {"error": {"message": str(e)}}
            self._json(status, body)

        def _comparisons(self, path):
            """GET /v1/comparisons...: JSON, the bytes of a file, or the live events of one until the page leaves or it is deleted."""
            svc = router.shown()
            if (got := comparisons_api.file(svc, path)) is not None:
                data, refused = got
                if refused:
                    return self._json(*refused)
                self.send_response(200)
                for k, v in (("Content-Type", "application/octet-stream"), ("Content-Disposition", "attachment"), ("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store"), ("Content-Length", str(len(data)))):
                    self.send_header(k, v)
                self._cors()
                self.end_headers()
                self.wfile.write(data)
                return
            if (got := comparisons_api.events(svc, path)) is None:
                return self._json(*comparisons_api.get(svc, path, parse_qs(urlsplit(self.path).query, keep_blank_values=True)), packed=True)
            events, refused = got
            if refused:
                return self._json(*refused)
            self._sse()
            self.close_connection = True
            try:
                for e in events:
                    self.wfile.write(b": keep-alive\n\n" if e is None else f"event: {e[1]}\nid: {e[0]}\ndata: {json.dumps({'seq': e[0], **e[2]}, ensure_ascii=False)}\n\n".encode("utf-8", "replace"))
                    self.wfile.flush()
            except OSError:                                 # the page was left
                pass

        def _file_bytes(self, opened):
            """POST /v1/tools/storage/file and /v1/folder/ID/file: a file of the owner's storage or of a conversation's folder, `opened()` -> (size, read), passed on as it comes. Never as a page or a picture of this server: only what asked for it makes something of it."""
            def send():
                with opened() as (size, read):
                    try:
                        self.send_response(200)
                        for k, v in (("Content-Type", "application/octet-stream"), ("Content-Disposition", "attachment"), ("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store"), ("Content-Length", str(size))):
                            self.send_header(k, v)
                        self._cors()
                        self.end_headers()
                        while part := read(256 << 10):
                            self.wfile.write(part)
                    except (OSError, http.client.HTTPException):    # one of both sides left: the client sees that bytes are missing
                        self.close_connection = True
                return 200, None
            status, why = tools_api.stored(send)
            if why is not None:
                self._json(status, why)

        def _decisions(self, path, req, served):
            """POST /v1/systemone and /v1beta/decisions (serve/api/systemone.py): each question is one engine request that
            reads the label tokens' log probabilities, nothing is generated. `model` names a decision arm or any alias;
            without it the alias chosen on the Engine page decides, else the config's default arm; with `decider` that one, or the alias chosen for the job it names. Of an alias a decision takes
            the adapters with their weights, the knowledge packs and the list of experts; its instructions, notes, skills, tools
            and thinking would change the prompt, and its sampling and quality mode are for replies.
            `served`: the services that have a `decisions` block. A client that leaves cancels the engine requests."""
            began = time.monotonic()
            parsed = (systemone.parse_decisions_request if path == "/v1beta/decisions" else systemone.parse_systemone)(req)
            if parsed.model is None and len(served) > 1:
                raise ValueError("model: required, several models serve decisions")
            name = parsed.model
            if name is None and parsed.decider != systemone.BUILT_IN:
                name, why = served[0].decision_choice(parsed.decider)
                served[0].decisions.fell_back(name, why)
                if why:
                    name = None
            svc = arm = None
            for candidate, with_aliases in [(s, False) for s in served] + [(s, True) for s in served]:     # an arm's name wins
                aliases = [n for n, v in candidate.decision_aliases().items() if n == name or not (v.hidden or v.refused)] if with_aliases else ()
                try:
                    arm, svc = candidate.decisions.arm(name, aliases), candidate
                    break
                except ValueError as e:
                    error = e
            if svc is None:
                raise error
            self.svc = svc
            if (job := svc.helper.jobs.get(parsed.decider)) is not None:
                job.ran(name or systemone.BUILT_IN)
            variant = svc.variants().get(arm.alias)
            if variant is None or variant.refused is not None:
                why = "this server does not serve it" if variant is None else variant.refused
                return self._model_not_available(path, f"The decision model '{arm.name}' (alias '{arm.alias}') is not "
                                                       f"available on this server: {why}")
            self._whose(True)
            svc.monitor.begin(path, req, arm.alias, self.headers, self.client_address)
            svc.request_ctx.path = path
            svc.request_ctx.model = arm.alias
            svc.request_ctx.arrived = time.time()
            access, decisions = self._image_access(), svc.decisions
            self._open_live("sys1-" + uuid.uuid4().hex[:24], req)
            turn_began = time.monotonic()
            self._take_turn(prompt="decide\n" + "".join(p.get("text", "") for p in parsed.parts)[:POOL_PREFIX_CHARS])
            turn_ended = time.monotonic()
            self.svc.load()
            cancel = self._client_cancel()
            try:
                own = expert_modes.for_decision(svc.alias_defaults())
                with svc.adapter_seats(own) as adapter:      # one mask for every question of the request
                    result = systemone.run(parsed, arm, decisions.tokens(self.svc.tok), decisions,
                                           lambda prompt: self.svc.decide(prompt, parsed.parts, cancel, access, adapter,
                                                                          arm.alias, path, parsed.mode, own.get("_experts"), own.get("layer_runs")), cancel,
                                           systemone.in_passes(svc.engine, adapter, own, parsed.parts))
            except systemone.Cancelled:
                raise ClientGone from None
            except systemone.Busy as e:     # the queue is full: nothing of this request ran, the client asks again later
                return self._json(503, {"error": {"type": "server_error", "message": f"{e}; try again in {e.retry_after} s"}},
                                  {"Retry-After": str(e.retry_after)})
            except Exception as e:      # the reply is an empty 500 (or a 400): the class and message of what failed go to the log
                print(f"[server] warning: {path} failed: {type(e).__name__}: {e}", flush=True)
                raise
            body_began = time.monotonic()
            body = systemone.decisions_body(result, arm) if parsed.beta else systemone.systemone_body(result)
            timing = result.timing   # validation joins the engine requests' render and tokenize, the turn their queue
            timing.parse += (turn_began - began) * 1000.0
            timing.queue += (turn_ended - turn_began) * 1000.0
            timing.post += (time.monotonic() - body_began) * 1000.0
            self._json(200, body, systemone.headers(arm, timing))

        def _whose(self, generates: bool) -> None:
            """A call of the server's own, or a request of the owner: that one holds the others until it ends."""
            ident = self.headers.get(background.HEADER)
            call = self.svc.background.of(ident, self.svc)
            self.svc.request_ctx.background = call
            self.svc.request_ctx.keep = call is None and ident != background.ONCE
            if generates and call is None:
                self.asked = self.svc.background
                self.asked.begin(self.svc)

        def _end_request(self) -> None:
            if self.asked is not None:
                self.asked.end()
                self.asked = None
            if getattr(self, "svc", None) is not None:
                self.svc.drop_embeddings()
                self.svc.monitor.finish()
                self.svc.request_ctx.__dict__.pop("model", None)
                self.svc.request_ctx.__dict__.pop("prepared", None)
                self.svc.request_ctx.__dict__.pop("session", None)
                self.svc.request_ctx.__dict__.pop("background", None)
                self.svc.request_ctx.__dict__.pop("keep", None)
                self.svc.request_ctx.__dict__.pop("knowledge", None)
                for name in ("template_asked", "template_now", "bare", "folder", "chat", "most_calls", "remind"):
                    self.svc.request_ctx.__dict__.pop(name, None)
                self.svc.request_ctx.__dict__.pop("waiting", None)
            if self.turn is not None:
                router.leave(self.turn)
                self.turn = None
            if self.watch_done is not None:
                self.watch_done.set()
            if self.live is not None:
                router.live.close(self.live)

    class Created(Handler):
        """A `response.create` of a WebSocket: answered as the POST of the same body is, over the connection of `outer`."""

        def __init__(self, outer, talk, req: dict, asked: dict, cancel):
            self.server, self.client_address, self.connection, self.request = outer.server, outer.client_address, outer.connection, outer.request
            self.talk, self.asked_for, self.cancel, body = talk, asked, cancel, json.dumps(req).encode()
            self.command, self.path, self.request_version, self.requestline, self.close_connection = "POST", "/v1/responses", outer.request_version, "POST /v1/responses", True
            self.headers = copy.copy(outer.headers)
            self.headers._headers = [(k, v) for k, v in outer.headers.items() if k.lower() not in ("content-length", "content-type", "transfer-encoding", "x-client-request-id")]
            self.headers["Content-Type"], self.headers["Content-Length"] = "application/json", str(len(body))
            self.rfile, self.wfile, self._image_session = io.BytesIO(body), io.BytesIO(), None      # keep-alives and headers go nowhere: the connection has its own

        def _sse(self) -> None:
            self.sse_open = True

        def _json(self, code, obj, headers=None, packed=False) -> None:
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.json(code, obj)
            for e in self.talk.wait_for_tools(self.live.id, [(x["id"], x["input"]) for x in self.live.over()]) if self.live is not None else ():
                self.talk.send(e)
            self.talk.refused(code, obj)

        def _end_request(self) -> None:
            super()._end_request()
            for svc in router.services:             # a POST has a thread of its own, and leaves nothing for the next one
                svc.request_ctx.__dict__.clear()

        def _send_event(self, e: dict) -> None:
            self.wfile.seek(0)
            self.wfile.truncate()
            self.talk.send(e)

        def _assembled(self, make):
            return responses_ws.Reply(self.talk, self.asked_for, make(self.live.id), make)

    Handler.Created = Created
    return Handler


def serve(target: Service | Router, host="127.0.0.1", port=8080, web_host="127.0.0.1", web_port=None, sock=None):
    return serve_http(target, make_handler=make_handler, api_origin_script=api_origin_script,
                      host=host, port=port, web_host=web_host, web_port=web_port, sock=sock)
