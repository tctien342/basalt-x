"""The Responses API over a WebSocket (GET /v1/responses), as OpenAI's websocket mode and steering describe it. The client sends `response.create` (the body of the POST) and
`response.steer`; it gets the events of the stream.

- A create runs as the POST of the same body does (`Handler.Created`): same checks, queue and errors. They run one after the other, also those of different `stream_id`s,
  which come back at each event.
- `previous_response_id` works within the connection: the last KEPT responses are in memory, each with the whole conversation up to it.
- A message to a running reply (serve/steering.py) ends the response of the moment as incomplete, reason "steered", and a new one goes on; underneath it is one reply. The
  words that the server puts around the message are not shown. When the reply ends in calls to the client's tools the message waits for the create with their results.

What the next request reads is the reply as a client that keeps everything would send it back (`Reply.items`), so it goes on from the tokens the engine holds."""
from __future__ import annotations

import copy
import json
import queue
import re
import threading
from collections import OrderedDict

from serve.api.responses import new_id
from serve.engine.process_control import WakeEvent
from serve.live import Steer, SteerRefused, words
from serve.websocket import Closed, WebSocket

KEPT, WAITING = 32, 8                   # responses that can be gone on from (together no longer than a message may be, but for the last); creates that may wait
_STREAM = re.compile(r"[A-Za-z0-9_.\-]{1,256}")
_CALLS = {"function_call": "function_call_output", "custom_tool_call": "custom_tool_call_output", "tool_search_call": "tool_search_output"}


def _user(text: str) -> dict:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _wrong(code: str, message: str, param: str | None = None) -> dict:
    return {"error": {"type": "invalid_request_error", "code": code, "message": message, "param": param}}


def _open_calls(items: list) -> list[dict]:
    """The client's calls without a result."""
    done = {x.get("call_id") for x in items if x.get("type") in _CALLS.values()}
    return [x for x in items if x.get("type") in _CALLS and x.get("call_id") not in done]


class Reply:
    """The responses that one reply of the model is to the client; takes the place of the one Assembler that a POST has."""

    def __init__(self, talk: "Talk", asked: dict, asm, make):
        self.talk, self.asked, self.asm, self.make, self.live = talk, asked, asm, make, asm.response["id"]
        self.items, self.ids, self.late, self.quiet, self.done = [], [self.live], [], False, False      # items: what the reply holds before the response of the moment
        self.asm.response["previous_response_id"] = asked["previous"]
        talk.reply = self

    def __getattr__(self, name):                    # start, in_progress, logprob
        return getattr(self.asm, name)

    def _keep(self) -> None:
        for item in copy.deepcopy(self.asm.response["output"]):
            if item["type"] == "message" and self.items and self.items[-1].get("role") == "assistant":     # one text, though two responses hold it
                self.items[-1]["content"][0]["text"] += item["content"][0]["text"]
            else:
                self.items.append(item)
        self.talk.keep(self.asm.response["id"], [*self.asked["items"], *copy.deepcopy(self.items)])

    def feed(self, ev) -> list[dict]:
        if self.quiet and ev.kind == "reasoning":   # the message as the model reads it
            self.quiet = False
            self.items.append({"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": ev.text}]})
            return []
        return self.asm.feed(ev)

    def user(self, x: dict) -> list[dict]:
        if x["state"] != "applied":
            self.late += [] if x.get("cancelled") else [(x["id"], x["input"])]
            return []
        out = self.asm.close()
        self.asm.response.update(status="incomplete", incomplete_details={"reason": "steered"})
        out.append(self.asm.event("response.incomplete", response=self.asm.snapshot()))
        self._keep()
        if x["at"] == "answer":
            self.items.append(_user("\n\n".join(x["messages"])))
        self.quiet = x["at"] == "thinking"
        was, self.asm = self.asm.response["id"], self.make(new_id("resp"))
        self.asm.response["previous_response_id"] = was
        self.ids.append(self.asm.response["id"])
        return out + self.asm.start()

    def finish(self, done: dict) -> list[dict]:
        out = self.asm.finish(done)
        self._keep()
        self.done = True
        return out

    def failed(self, message: str, code: str = "server_error") -> dict:
        return self.asm.failed(message, code)


class Talk:
    """One connection. The handler's thread runs the replies, another one reads."""

    def __init__(self, handler, live, key: str, most: int):
        self.handler, self.live = handler, live
        self.socket = WebSocket(handler.connection, key, most)
        self.creates: queue.Queue = queue.Queue(WAITING)
        self.past: OrderedDict[str, dict] = OrderedDict()       # response id -> {"items": the conversation up to its end, "steers": messages that wait for its tools}
        self.lock, self.gone, self.cancel = threading.RLock(), threading.Event(), None
        self.reply, self.stream, self.number = None, None, 0

    # ---- out ----

    def send(self, event: dict, stream: str | None = None) -> None:
        """`stream`: None is that of the running create, "" none. OSError when the client has left, as a stream has it."""
        with self.lock:
            stream = self.stream if stream is None else stream
            event = {**event, **({"stream_id": stream} if stream else {})}
            if event["type"] != "error":
                event["sequence_number"], self.number = self.number, self.number + 1
            try:
                self.socket.send(json.dumps(event, ensure_ascii=False))
            except Closed as exc:
                raise ConnectionError(str(exc)) from None

    def refused(self, code: int, obj: dict, stream: str | None = None) -> None:
        """An error that a POST has as its answer."""
        self.send({"type": "error", "status": code, "error": obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}}, stream)

    # ---- the client's messages ----

    def _read(self) -> None:
        try:
            while True:
                try:
                    self._take(json.loads(self.socket.read()))
                except (ValueError, RecursionError):
                    self.refused(400, _wrong("invalid_json", "a message is one JSON object"), "")
        except Closed as exc:
            if exc.code is not None:
                self.socket.close(exc.code, str(exc))
        except ConnectionError:
            pass
        finally:
            with self.lock:
                self.gone.set()
                if self.cancel is not None:
                    self.cancel.set()
            try:
                self.creates.put_nowait(None)
            except queue.Full:                      # `run` looks at `gone` after each
                pass

    def _take(self, msg) -> None:
        kind = msg.get("type") if isinstance(msg, dict) else None
        stream = msg.pop("stream_id", None) if isinstance(msg, dict) else None
        if stream is not None and not (isinstance(stream, str) and _STREAM.fullmatch(stream)):
            return self.refused(400, _wrong("invalid_stream_id", "stream_id: 1 to 256 letters, digits, _, - or .", "stream_id"), "")
        if kind not in ("response.create", "response.steer"):
            return self.refused(400, _wrong("invalid_request", "type: response.create or response.steer", "type"), stream or "")
        if kind == "response.steer":
            return self._steer(msg, stream)
        try:
            self.creates.put_nowait((msg, stream))
        except queue.Full:
            self.refused(429, {"error": {"type": "rate_limit_error", "code": "rate_limit_exceeded", "message": f"{WAITING} requests wait already"}}, stream or "")

    def _steer(self, msg: dict, stream) -> None:
        target, given = msg.get("previous_response_id"), msg.get("input")
        with self.lock:                             # the answer comes before anything that the message does
            try:
                if not isinstance(target, str) or not target:
                    raise SteerRefused(400, "invalid_input", "previous_response_id: the response to steer")
                if self.reply is not None and target in self.reply.ids:
                    try:
                        ident = self.live.steered(self.reply.live, None, given, msg.get("mode") or "instant")["steer"]["id"]
                    except SteerRefused as exc:
                        if exc.code != "response_not_found":
                            raise
                        ident = Steer(target, given, words(given), "next").id       # it just ended: `_create` says what becomes of the message
                        self.reply.late.append((ident, given))
                    return self.send({"type": "response.steer.accepted", "steer": {"id": ident, "previous_response_id": target}}, stream or "")
                was = self.past.get(target)
                if was is None or not _open_calls(was["items"]):
                    raise SteerRefused(404, "response_not_found", f"no running response {target}")
                steer = Steer(target, given, words(given), "next")
                self.send({"type": "response.steer.accepted", "steer": {"id": steer.id, "previous_response_id": target}}, stream or "")
                for event in self.wait_for_tools(target, [(steer.id, given)]):
                    self.send(event, stream or "")
            except SteerRefused as exc:
                self.send(exc.body(target, given), stream or "")

    def wait_for_tools(self, target: str, steers: list[tuple]) -> list[dict]:
        """The events of messages that the reply had no place for: they wait for the results of its calls, if it made any."""
        with self.lock:
            was = self.past.get(target)
            calls = _open_calls(was["items"]) if was is not None else []
            if calls:
                was["steers"] += [given for _, given in steers]
                return [{"type": "response.steer.pending", "steer": {"id": ident, "previous_response_id": target}, "reason": "waiting_for_required_input",
                         "required_input": [{"type": _CALLS[c["type"]], "call_id": c["call_id"], "name": c.get("name")} for c in calls]} for ident, _ in steers]
        return [{**SteerRefused(409, "response_not_found", "the reply ended before the message had a place in it").body(target, given), "steer": {"id": ident, "previous_response_id": target, "input": given}}
                for ident, given in steers]

    # ---- the replies ----

    def keep(self, ident: str, items: list) -> None:
        with self.lock:
            self.past[ident] = {"items": items, "steers": [], "size": len(json.dumps(items))}
            while len(self.past) > KEPT or len(self.past) > 1 and sum(x["size"] for x in self.past.values()) > self.socket.most:
                self.past.popitem(last=False)

    def run(self) -> None:
        reader = threading.Thread(target=self._read, daemon=True, name="responses-ws")
        reader.start()
        try:
            while not self.gone.is_set() and (job := self.creates.get()) is not None:
                self._create(*job)
        except ConnectionError:
            pass
        finally:
            self.socket.close(1001, "the server ends this connection")
            try:
                self.handler.connection.shutdown(2)         # wakes the reader
            except OSError:
                pass
            reader.join(5)

    def _create(self, req: dict, stream) -> None:
        with self.lock:
            if self.gone.is_set():
                return
            self.stream, self.number, self.cancel = stream, 0, WakeEvent()
        steers = []
        try:
            previous, given = req.pop("previous_response_id", None), req.get("input")
            for key in ("type", "stream"):
                req.pop(key, None)
            if req.pop("generate", True) is False:
                return self.refused(400, _wrong("unsupported_parameter", "generate: false is not supported", "generate"))
            if previous is not None:
                with self.lock:
                    was = self.past.get(previous) if isinstance(previous, str) else None
                    if was is not None:
                        steers, was["steers"] = was["steers"], []
                if was is None:
                    return self.refused(400, _wrong("previous_response_not_found", f"Previous response with id '{previous}' not found.", "previous_response_id"))
            if isinstance(given, list) and all(isinstance(x, dict) for x in given) or isinstance(given, str) or given is None and previous is not None:
                new = [_user(given)] if isinstance(given, str) else list(given or ())
                at = max((i for i, x in enumerate(new, 1) if x.get("type") in _CALLS.values()), default=0)
                given = [*(was["items"] if previous is not None else ()), *new[:at], *(_user(words(s)) for s in steers), *new[at:]]
            asked = {"previous": previous, "items": given if isinstance(given, list) else []}
            ran = self.handler.Created(self.handler, self, {**req, "input": given, "stream": True}, asked, self.cancel)
            ran.do_POST()
        finally:
            with self.lock:
                reply, self.reply, self.cancel = self.reply, None, None
                if steers and (reply is None or not reply.done):    # it failed: they wait for the next one
                    was["steers"] = [*steers, *was["steers"]]
                if reply is not None and not self.gone.is_set():
                    for event in self.wait_for_tools(reply.asm.response["id"], reply.late):
                        self.send(event)
                self.stream = None
