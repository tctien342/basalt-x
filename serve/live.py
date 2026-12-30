"""The requests being answered, by id and by session, so a client can steer one while it runs: answer now, and messages of the user (serve/steering.py)."""
from __future__ import annotations

import collections
import secrets
import threading

FINISHED_KEPT = 1024                # finished ids remembered, so a late call hears "finished" rather than "unknown"

# What a request is doing.  "queued": waiting for its turn; "prompt": the engine reads the prompt; "thinking" and
# "answering": writing its reply, in or after the thinking; "finished": ended.
STATES = ("queued", "prompt", "thinking", "answering", "finished")


STEERS_WAITING = 16                 # messages of the user that may wait at one reply
MODES = ("instant", "next")
NOT_STREAMED = "only a streamed chat reply can be steered"


class Steer:
    """A message the user sent to a running reply. `input` is as the client sent it, `text` what the model reads."""

    def __init__(self, target: str, given, text: str, mode: str):
        self.id, self.target, self.input, self.text, self.mode = "steer_" + secrets.token_hex(16), target, given, text, mode

    def returned(self, **more) -> dict:
        return {"id": self.id, "state": "returned", "input": self.input, **more}


class LiveRequest:
    """One request's id, session and state, its answer-now signal, which Service.run reads in its token loop, and the user's messages that wait for their place.
    `no_steer`: why it takes none ("": it does). `due`: one of them is to be read as soon as possible. Every message taken in here leaves by `take`, `drop` or `over`."""

    def __init__(self, rid: str, session: str | None, client_id: str | None):
        self.id = rid
        self.session = session
        self.client_id = client_id
        self.state = "queued"
        self.thinking = None                     # whether the reply thinks; None until the prompt is rendered
        self.answer_now = threading.Event()
        self.no_steer, self.tool, self.due = NOT_STREAMED, False, False      # `tool`: one of the server's own runs
        self.lock, self.waiting, self.dropped, self.read, self.ended = threading.Lock(), [], [], set(), False

    def steer(self, steer: Steer) -> str:
        """Takes the message in; the state it met."""
        with self.lock:
            if self.ended:
                raise SteerRefused(409, "response_not_found", f"request {self.id} is over")
            if self.no_steer:
                raise SteerRefused(400, "steering_not_supported", self.no_steer)
            if len(self.waiting) >= STEERS_WAITING:
                raise SteerRefused(429, "too_many_pending_steers", f"{STEERS_WAITING} messages wait already")
            self.waiting.append(steer)
            self.due = self.due or steer.mode == "instant"
            return "queued" if steer.mode == "next" else "prompt" if self.state in ("queued", "prompt") else "tool" if self.tool else "thinking" if self.state == "thinking" else "answering"

    def take(self, instant: bool = False) -> list[Steer]:
        """The messages that wait, in order; `instant`: only those that do not wait for the end of the output."""
        with self.lock:
            out = [s for s in self.waiting if s.mode == "instant" or not instant]
            self.waiting, self.due = [s for s in self.waiting if s not in out], False
            self.read.update(s.id for s in out)
            return out

    def drop(self, ident: str) -> None:
        """The user takes one back."""
        with self.lock:
            if (steer := next((s for s in self.waiting if s.id == ident), None)) is None:
                raise SteerRefused(409, "already_applied", f"{ident} is in the reply already") if ident in self.read else \
                    SteerRefused(404, "response_not_found", f"no message {ident} waits at request {self.id}")
            self.waiting.remove(steer)
            self.dropped.append(steer)
            self.due = any(s.mode == "instant" for s in self.waiting)

    def over(self) -> list[dict]:
        """No message is taken any more. The events of those that had no place."""
        with self.lock:
            self.ended, self.due = True, False
            out, self.waiting = self.waiting, []
        return [*self.taken_back(), *(s.returned() for s in out)]

    def taken_back(self) -> list[dict]:
        with self.lock:
            out, self.dropped = self.dropped, []
        return [s.returned(cancelled=True) for s in out]


class SteerRefused(Exception):
    """A message for a running reply that cannot be taken: the HTTP status, a stable code and the sentence."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code

    def body(self, target, given=None) -> dict:
        return {"type": "response.steer.failed", "steer": {"previous_response_id": target, "input": given}, "error": {"code": self.code, "message": str(self)}}


def words(given) -> str:
    """What the user wrote: a text, or messages of the user with text parts."""
    bad = SteerRefused(400, "invalid_input", "input: a text, or a list of user messages with text")
    if isinstance(given, str):
        texts = [given]
    else:
        texts = []
        for m in given if isinstance(given, list) else ():
            if not isinstance(m, dict) or m.get("type", "message") != "message" or m.get("role") != "user":
                raise bad
            for part in [m["content"]] if isinstance(m.get("content"), str) else m.get("content") if isinstance(m.get("content"), list) else [None]:
                part = {"type": "text", "text": part} if isinstance(part, str) else part
                if isinstance(part, dict) and part.get("type") not in ("text", "input_text"):
                    raise SteerRefused(400, "steering_not_supported", "a running reply takes text only")
                if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                    raise bad
                texts.append(part["text"])
    if not (text := "\n\n".join(t.strip() for t in texts if t.strip())):
        raise bad
    return text


class AnswerNowRefused(Exception):
    """An answer-now call that cannot apply: the HTTP status, a stable code, the sentence and the request's state."""

    def __init__(self, status: int, code: str, message: str, state: str | None = None):
        super().__init__(message)
        self.status, self.code, self.state = status, code, state

    def body(self) -> dict:
        err = {"type": "not_found_error" if self.status == 404 else "invalid_request_error", "code": self.code,
               "message": str(self)}
        if self.state is not None:
            err["state"] = self.state
        return {"error": err}


class LiveRequests:
    """Every running request across the served models, and the ids of the last ones that finished."""

    def __init__(self):
        self.lock = threading.Lock()
        self.live: dict[str, LiveRequest] = {}
        self.finished: collections.OrderedDict[str, str] = collections.OrderedDict()   # id -> its request id

    def open(self, rid: str, session: str | None = None, client_id: str | None = None) -> LiveRequest:
        req = LiveRequest(rid, session, client_id)
        with self.lock:
            self.live[rid] = req
        return req

    def close(self, req: LiveRequest) -> None:
        with self.lock:
            req.state = "finished"
            req.over()
            if self.live.get(req.id) is req:
                del self.live[req.id]
            for key in (req.id, req.client_id):
                if key:
                    self.finished[key] = req.id
                    self.finished.move_to_end(key)
            while len(self.finished) > FINISHED_KEPT:
                self.finished.popitem(last=False)

    def _find(self, request_id: str | None, session: str | None) -> LiveRequest:
        """The live request named by its id (Basalt's or the client's x-client-request-id), else the session's newest."""
        if request_id:
            req = self.live.get(request_id) or next((r for r in reversed(self.live.values())
                                                     if r.client_id == request_id), None)
            if req is not None:
                return req
            if request_id in self.finished:
                raise AnswerNowRefused(409, "not_thinking", f"request {self.finished[request_id]} has finished",
                                       "finished")
            raise AnswerNowRefused(404, "unknown_request", f"no running or recent request {request_id}")
        req = next((r for r in reversed(self.live.values()) if r.session == session), None)
        if req is None:
            raise AnswerNowRefused(404, "unknown_session", f"no running request in session {session}")
        return req

    def answer_now(self, request_id: str | None = None, session: str | None = None) -> dict:
        """Ask a request to end its thinking and answer; the reply names its state.  A request still queued or reading
        its prompt takes it too: its thinking closes at its first token.  AnswerNowRefused when it cannot apply."""
        if not request_id and not session:
            raise AnswerNowRefused(400, "no_target", "name the request: request_id, or session_id (or a session header)")
        with self.lock:
            req = self._find(request_id, session)
            state = req.state
            if req.thinking is False:
                raise AnswerNowRefused(409, "not_thinking", f"request {req.id} runs with thinking off", state)
            if state not in ("queued", "prompt", "thinking"):
                raise AnswerNowRefused(409, "not_thinking", f"request {req.id} is already {state}", state)
            req.answer_now.set()
        return {"object": "answer_now", "request_id": req.id, "state": state}

    def steered(self, target: str | None, session: str | None, given=None, mode="instant", cancel: str | None = None) -> dict:
        """POST /v1/responses/steer: a message for the running reply `target` (or the session's newest), or `cancel`, one that waits, taken back. SteerRefused when it cannot be."""
        if not target and not session:
            raise SteerRefused(400, "invalid_input", "name the reply: previous_response_id, or session_id (or a session header)")
        text = words(given) if cancel is None else ""
        if mode not in MODES:
            raise SteerRefused(400, "invalid_input", "mode: instant or next")
        with self.lock:
            try:
                req = self._find(target, session)
            except AnswerNowRefused as exc:
                raise SteerRefused(exc.status, "response_not_found", str(exc)) from None
        if cancel is not None:
            req.drop(cancel)
            return {"type": "response.steer.cancelled", "steer": {"id": cancel, "previous_response_id": target or req.id}}
        steer = Steer(target or req.id, given, text, mode)
        state = req.steer(steer)
        return {"type": "response.steer.accepted", "steer": {"id": steer.id, "previous_response_id": steer.target}, "state": state}
