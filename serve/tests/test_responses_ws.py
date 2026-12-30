"""The Responses API over a WebSocket (serve/responses_ws.py, serve/websocket.py): the handshake and the frames, replies one after the other, messages to a running one."""
import base64
import json
import os
import socket
import struct
import threading
import time
from unittest import mock

from serve import websocket
from serve.handler import serve
from serve.tests.test_steering import ANSWER, READ, THOUGHT, Base
from serve.tests.test_thinking_batch import CLIENT

TOOL = {"type": "function", **READ}


class Client:
    """The other end, by hand."""

    def __init__(self, port, headers=(), path="/v1/responses"):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=20)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [f"GET {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Upgrade: websocket", "Connection: keep-alive, Upgrade", f"Sec-WebSocket-Key: {key}",
                 "Sec-WebSocket-Version: 13", *headers]
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        self.file = self.sock.makefile("rb")
        self.status = int(self.file.readline().split()[1])
        self.headers = {}
        while line := self.file.readline().strip().decode():
            name, _, value = line.partition(":")
            self.headers[name.lower()] = value.strip()

    def frame(self, kind, data=b"", last=True, masked=True):
        n = len(data)
        size = bytes([n | 0x80 * masked]) if n < 126 else bytes([126 | 0x80 * masked]) + struct.pack(">H", n) if n < 65536 else bytes([127 | 0x80 * masked]) + struct.pack(">Q", n)
        mask = os.urandom(4) if masked else b""
        self.sock.sendall(bytes([0x80 * last | kind]) + size + mask + (bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if masked else data))

    def send(self, **event):
        self.frame(1, json.dumps(event).encode())

    def read(self):
        """(kind, data) of the next frame."""
        first, n = self.file.read(2)
        if n >= 126:
            n = int.from_bytes(self.file.read(2 if n == 126 else 8), "big")
        return first & 15, self.file.read(n)

    def event(self):
        kind, data = self.read()
        assert kind == 1, (kind, data)
        return json.loads(data)

    def until(self, *kinds):
        """The events up to the first of `kinds`."""
        out = []
        while not out or out[-1]["type"] not in kinds:
            out.append(self.event())
        return out

    def close(self):
        self.file.close()
        self.sock.close()


END = ("response.completed", "error", "response.failed")


def kinds(events):
    return [e["type"] for e in events if not e["type"].endswith((".delta", ".done", ".added", "in_progress"))]


class Talking(Base):
    def open(self, *scripts, at=None, headers=(), **server):
        self.svc = self.service(*scripts)
        self.engine.at = at or {}
        for k, v in server.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(lambda: (self.httpd.shutdown(), self.httpd.server_close()))
        return self.again(headers)

    def again(self, headers=(), **kw):
        c = Client(self.httpd.server_address[1], headers, **kw)
        self.addCleanup(c.close)
        return c

    def seen(self, i=-1):
        return self.tok.decode(self.engine.requests[i][0])


class Connection(Talking):
    def test_the_handshake(self):
        c = self.open("x")
        self.assertEqual((c.status, c.headers["upgrade"]), (101, "websocket"))
        self.assertEqual(self.again(["Sec-WebSocket-Version: 12"]).status, 101)       # the first of two counts
        self.assertEqual(self.again(path="/v1/chat/completions").status, 405)
        with mock.patch.object(websocket, "_GUID", websocket._GUID), mock.patch("os.urandom", lambda n: b"the sample nonce"[:n]):
            self.assertEqual(self.again().headers["sec-websocket-accept"], "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")     # RFC 6455, 1.3

    def test_key_and_origin(self):
        self.assertEqual(self.open("x", headers=["Origin: http://evil.example"]).status, 403)
        self.assertEqual(self.again([f"Origin: http://127.0.0.1:{self.httpd.server_address[1]}"]).status, 101)
        self.assertEqual(self.open("x", api_key="s3cret").status, 401)
        self.assertEqual(self.again(["Authorization: Bearer wrong"]).status, 401)
        self.assertEqual(self.again(["Authorization: Bearer s3cret", "Origin: http://evil.example"]).status, 101)

    def test_frames(self):
        c = self.open("Hm.\n</think>\n\nOne.")
        c.frame(9, b"there?")
        self.assertEqual(c.read(), (10, b"there?"))
        body = json.dumps({"type": "response.create", "model": "basalt", "input": "x", "metadata": {"long": "é" * 40000}}, ensure_ascii=False).encode()
        c.frame(1, body[:70000], last=False)
        c.frame(9, b"between")
        c.frame(0, body[70000:])
        self.assertEqual(c.read(), (10, b"between"))
        self.assertEqual(c.until(*END)[-1]["response"]["output"][-1]["content"][0]["text"], "One.")
        c.frame(8, struct.pack(">H", 1000))
        self.assertEqual(c.read(), (8, struct.pack(">H", 1000)))
        self.assertEqual(c.file.read(), b"")

    def test_what_ends_it(self):
        self.open("x", max_payload=1000)
        for code, send in {1002: lambda c: c.frame(1, b"{}", masked=False), 1003: lambda c: c.frame(2, b"{}"), 1007: lambda c: c.frame(1, b"\xff"), 1009: lambda c: c.frame(1, b" " * 1001)}.items():
            with self.subTest(code=code):
                c = self.again()
                send(c)
                kind, data = c.read()
                self.assertEqual((kind, int.from_bytes(data[:2], "big")), (8, code))
        c = self.again()
        c.frame(1, b" " * 600, last=False)
        c.frame(0, b" " * 600)
        self.assertEqual(int.from_bytes(c.read()[1][:2], "big"), 1009)

    def test_a_silent_client_is_asked_and_then_left(self):
        with mock.patch.object(websocket, "QUIET_S", 0.2):
            c = self.open("x")
            self.assertEqual(c.read(), (9, b""))
            c.frame(10)
            self.assertEqual(c.read(), (9, b""))
            c.sock.settimeout(5)
            self.assertIn(c.file.read(1), (b"", b"\x88"))

    def test_messages_that_are_none(self):
        c = self.open("Hm.\n</think>\n\nOne.")
        for raw, code in ((b"{", "invalid_json"), (b"[1]", "invalid_request"), (b'{"type":"x"}', "invalid_request"), (b'{"type":"response.create","stream_id":"a b"}', "invalid_stream_id"),
                          (b'{"type":"response.create"}', "missing_required_parameter"), (b'{"type":"response.create","input":"x","background":true}', "unsupported_parameter"),
                          (b'{"type":"response.create","input":"x","generate":false}', "unsupported_parameter"), (b'{"type":"response.create","input":[1]}', None),
                          (b'{"type":"response.create","input":"x","previous_response_id":"resp_no"}', "previous_response_not_found")):
            with self.subTest(raw=raw):
                c.frame(1, raw)
                e = c.event()
                self.assertEqual((e["type"], e["status"]), ("error", 400), e)
                if code:
                    self.assertEqual(e["error"]["code"], code, e)
        c.send(type="response.create", input="x")                 # it goes on
        self.assertEqual(c.until(*END)[-1]["type"], "response.completed")

    def test_a_client_that_leaves_ends_the_reply(self):
        left, over = threading.Event(), threading.Event()
        c = self.open("one, two, " * 4000 + "\n</think>\n\nx", at={"one, two, one": lambda: left.wait(10)})
        run = self.svc.run

        def watched(*a, **k):
            try:
                yield from run(*a, **k)
            finally:
                over.set()
        self.svc.run = watched
        c.send(type="response.create", input="x")
        c.until("response.in_progress")
        c.close()
        time.sleep(0.2)
        left.set()
        self.assertTrue(over.wait(10))
        self.assertLess(len(self.engine.wrote), 1000)


class Replies(Talking):
    def test_a_talk(self):
        c = self.open("Hm.\n</think>\n\nOne.", "So.\n</think>\n\nTwo.", "Well.\n</think>\n\nThree.")
        c.send(type="response.create", stream_id="main", input="First?", instructions="Be short.")
        events = c.until(*END)
        first = events[-1]["response"]
        self.assertEqual(([e["sequence_number"] for e in events], {e["stream_id"] for e in events}), (list(range(len(events))), {"main"}))
        self.assertEqual((events[0]["type"], first["previous_response_id"], first["output"][-1]["content"][0]["text"]), ("response.created", None, "One."))
        held = self.held()
        c.send(type="response.create", input=[{"role": "user", "content": "Second?"}], instructions="Be short.", previous_response_id=first["id"])
        second = c.until(*END)[-1]
        self.assertNotIn("stream_id", second)
        self.assertEqual(second["response"]["previous_response_id"], first["id"])
        self.assertEqual(self.engine.requests[-1][0][:len(held)], held)
        c.send(type="response.create", input="Other?", instructions="Be short.", previous_response_id=first["id"])          # from the first one again
        self.assertEqual(c.until(*END)[-1]["type"], "response.completed")
        self.assertIn("One.", self.seen())
        self.assertNotIn("Second?", self.seen())
        other = self.again()                                    # another connection knows none of them
        other.send(type="response.create", input="x", previous_response_id=first["id"])
        self.assertEqual(other.event()["error"]["code"], "previous_response_not_found")

    def test_the_events_are_those_of_the_stream(self):
        script = "Hm.\n</think>\n\nOne."
        c = self.open(script, script)
        c.send(type="response.create", input="x", model="basalt")
        mine = c.until(*END)
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/responses", data=json.dumps({"input": "x", "model": "basalt", "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            theirs = [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: {")]

        def bare(x):
            return {k: bare(v) for k, v in x.items() if not k.endswith(("id", "_at"))} if isinstance(x, dict) else [bare(v) for v in x] if isinstance(x, list) else x
        self.assertEqual(bare(mine), bare(theirs))

    def test_results_of_the_clients_tools(self):
        c = self.open(f"Hm.\n</think>\n\n{CLIENT}", "Read.\n</think>\n\nIt is so.")
        c.send(type="response.create", input="Read it.", tools=[TOOL])
        r = c.until(*END)[-1]["response"]
        call = r["output"][-1]
        held = self.held()
        c.send(type="response.create", previous_response_id=r["id"], tools=[TOOL], input=[{"type": "function_call_output", "call_id": call["call_id"], "output": "42"}])
        self.assertEqual(c.until(*END)[-1]["response"]["output"][-1]["content"][0]["text"], "It is so.")
        self.assertEqual(self.engine.requests[-1][0][:len(held)], held)

    def test_two_wait_for_their_turn(self):
        c = self.open("Hm.\n</think>\n\nOne.", "Hm.\n</think>\n\nTwo.")
        c.send(type="response.create", input="a", stream_id="a")
        c.send(type="response.create", input="b", stream_id="b")
        self.assertEqual([(e["stream_id"], e["response"]["output"][-1]["content"][0]["text"]) for e in (c.until(*END)[-1], c.until(*END)[-1])], [("a", "One."), ("b", "Two.")])


class Steered(Talking):
    def taken(self):
        """Until the message waits in the running reply, or `go` is set."""
        end = time.monotonic() + 10
        while time.monotonic() < end and not self.go.wait(0.005) and not any(r.waiting for r in list(self.httpd.router.live.live.values())):
            pass

    def run_steered(self, scripts, where, words="In words.", mode=None, tools=()):
        ready, self.go = threading.Event(), threading.Event()
        c = self.open(*scripts, at={where: lambda: (ready.set(), self.taken())})
        c.send(type="response.create", input="What is 2+2?", stream_id="main", tools=list(tools))
        first = c.until("response.created")[0]["response"]["id"]
        self.assertTrue(ready.wait(10))
        c.send(type="response.steer", stream_id="main", previous_response_id=first, input=words, **({"mode": mode} if mode else {}))
        return c, first

    def test_in_the_thinking(self):
        c, first = self.run_steered([f"{THOUGHT}\n</think>\n\n{ANSWER}", "Hm.\n</think>\n\nBye."], "First I")
        events = c.until(*END)
        self.assertEqual(kinds(events), ["response.steer.accepted", "response.incomplete", "response.created", "response.completed"])
        accepted, cut, new, done = [e for e in events if e["type"] in kinds(events)]
        self.assertEqual(accepted["steer"]["previous_response_id"], first)
        self.assertEqual((cut["response"]["id"], cut["response"]["status"], cut["response"]["incomplete_details"]), (first, "incomplete", {"reason": "steered"}))
        self.assertEqual((new["response"]["previous_response_id"], done["response"]["id"]), (first, new["response"]["id"]))
        self.assertNotEqual(new["response"]["id"], first)
        self.assertEqual([o["type"] for o in done["response"]["output"]], ["reasoning", "message"])
        self.assertEqual(done["response"]["output"][-1]["content"][0]["text"], ANSWER)
        self.assertNotIn("In words.", json.dumps(events[1:]))           # the words that the model reads are not shown
        self.assertEqual(self.seen().count("In words."), 1)
        held = self.held()
        c.send(type="response.create", input="And now?", previous_response_id=done["response"]["id"])
        self.assertEqual(c.until(*END)[-1]["type"], "response.completed")
        self.assertEqual(self.engine.requests[-1][0][:len(held)], held)

    def test_in_the_answer(self):
        c, first = self.run_steered([f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour.", "Hm.\n</think>\n\nBye."], "It is f")
        events = c.until(*END)
        cut, done = (e["response"] for e in events if e["type"] in ("response.incomplete", "response.completed"))
        self.assertTrue(ANSWER.startswith(cut["output"][-1]["content"][0]["text"]))
        self.assertLess(len(cut["output"][-1]["content"][0]["text"]), len(ANSWER))
        self.assertEqual(done["output"][-1]["content"][0]["text"], "Four.")
        held = self.held()
        c.send(type="response.create", input="And now?", previous_response_id=done["id"])
        self.assertEqual(c.until(*END)[-1]["type"], "response.completed")
        self.assertEqual(self.engine.requests[-1][0][:len(held)], held)

    def test_behind_the_answer(self):
        c, _ = self.run_steered([f"{THOUGHT}\n</think>\n\n{ANSWER}", "Less.\n</think>\n\nFour."], "It is f", mode="next")
        cut, done = (e["response"] for e in c.until(*END) if e["type"] in ("response.incomplete", "response.completed"))
        self.assertEqual((cut["output"][-1]["content"][0]["text"], done["output"][-1]["content"][0]["text"]), (ANSWER, "Four."))

    def test_the_clients_tools_first(self):
        c, first = self.run_steered([f"Hm.\n</think>\n\n{CLIENT}", "Read.\n</think>\n\nIt is so."], "<function=read_file>", tools=[TOOL])
        done = c.until("response.steer.pending")
        self.assertEqual(kinds(done), ["response.steer.accepted", "response.completed", "response.steer.pending"])
        call, pending = done[-2]["response"]["output"][-1], done[-1]
        self.assertEqual((pending["steer"], pending["reason"]), (done[-1]["steer"], "waiting_for_required_input"))
        self.assertEqual(pending["required_input"], [{"type": "function_call_output", "call_id": call["call_id"], "name": "read_file"}])
        c.send(type="response.steer", previous_response_id=first, input="And in French.")        # one more, while nothing runs
        self.assertEqual(kinds(c.until("response.steer.pending")), ["response.steer.accepted", "response.steer.pending"])
        c.send(type="response.create", previous_response_id=first, input=[1])                    # a create that fails loses them not
        self.assertEqual(c.event()["type"], "error")
        c.send(type="response.create", previous_response_id=first, tools=[TOOL], input=[{"type": "function_call_output", "call_id": call["call_id"], "output": "42"}])
        self.assertEqual(c.until(*END)[-1]["type"], "response.completed")
        seen = self.seen()
        self.assertTrue(0 < seen.index("42") < seen.index("In words.") < seen.index("And in French."), seen[-600:])

    def test_what_is_refused(self):
        c, first = self.run_steered([f"{THOUGHT}\n</think>\n\n{ANSWER}"], "First I", words=[{"role": "user", "content": [{"type": "input_image", "image_url": "data:x"}]}])
        failed = c.until("response.steer.failed")[-1]
        self.go.set()
        c.until(*END)
        self.assertEqual((failed["error"]["code"], failed["steer"]["previous_response_id"], failed["stream_id"]), ("steering_not_supported", first, "main"))
        for ident, words, code in (("resp_no", "x", "response_not_found"), (first, "x", "response_not_found"), (None, "x", "invalid_input")):
            c.send(type="response.steer", previous_response_id=ident, input=words)
            e = c.event()
            self.assertEqual((e["type"], e["error"]["code"], e["steer"]["input"]), ("response.steer.failed", code, words))


if __name__ == "__main__":
    import unittest
    unittest.main()
