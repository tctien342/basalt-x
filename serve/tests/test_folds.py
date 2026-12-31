"""Context size Infinity through the server (serve/folds.py): requests over HTTP to a scripted worker that speaks the engine's protocol and keeps every prompt it is given.
No GPU and no weights; a token is a byte."""
import contextlib
import io
import json
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import background, chats, folds, server
from serve.engine import lora
from serve.engine.process import ProcessEngine
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.helper import Helper
from serve.infinity import NOTE, TOOLS, Infinity, Lost, Store
from serve.infinity.core import LEASE
from serve.models.qwen import Qwen
from serve.service import Service
from serve.tests.test_context_size import K256, M1, TEMPLATE
from serve.tests.test_looped_alias import WORKER
from serve.tests.test_notes import store
from serve.tests.test_thinking_batch import Tok, joined, run
from serve.util.text import ByteTokenizer

ENDLESS = {"context": {"size": "infinity", "base": K256}}
PLAN = lora.parse_plan({}, {"plain": [], "endless": {"adapters": [], "defaults": ENDLESS}, "thinks": {"adapters": [], "defaults": {**ENDLESS, "reasoning_effort": "high"}}})
ASKED = "Write the notes about messages "
# the worker answers the question about the old part as a sound model would, and writes down each prompt and each run
FAST = {"STEP = 0.02": "STEP = 0.0005", "prefix else 32": "prefix else 65536",
        "    hseq += 1\n": '''    hseq += 1
    raw = bytearray()
    for t in pids:
        raw += bytes([t]) if t < 256 else SPECIALS[t - 256].encode() if t - 256 < len(SPECIALS) else b""
    open(args[args.index("--log") + 1] + f".{hseq}", "wb").write(raw)
''',
        "def reply(ids):": '''import json, re
def reply(ids):
    end = bytes(int(x) & 255 for x in ids if int(x) < 256).decode("utf-8", "replace")
    m = re.findall(r"''' + ASKED + r'''(\d+)\.\.(\d+)", end)
    if m:
        while os.path.exists(args[args.index("--log") + 1] + ".hold") and not stop.is_set():
            time.sleep(0.01)
        lo, hi = map(int, m[-1])
        bad = args[args.index("--log") + 1] + ".bad"
        if os.path.exists(bad):
            os.unlink(bad)
            return list(json.dumps({"tasks": [], "facts": [], "rules": [], "now": {"doing": "the zebra", "next": "", "blockers": ""}}).encode()) + [257]
        return list(json.dumps({"tasks": [{"title": "leak found", "status": "claimed", "outcome": "", "why": "", "avoid": [], "src": [lo, hi]}], "facts": [], "rules": [],
                                "now": {"doing": "", "next": "", "blockers": ""}}).encode()) + [257]
    return answer(ids)
def answer(ids):''',
        '        log.write("CMD "': '        log.write("RAN " + f[-1].lstrip("#") + " " + str(max_new) + "\\n"); log.write("CMD "'}


def worker(text=WORKER):
    for old, new in FAST.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


U, A = (lambda t: {"role": "user", "content": t}), (lambda t, **more: {"role": "assistant", "content": t, **more})
LEAD = {"role": "system", "content": "You are the application."}


def talk(size, name="", start=0):
    """Questions and answers of about `size` bytes."""
    rows, n = [], start
    while size > 0:
        rows += [U(f"{name} question {n}: " + "the pool leaks after a retry " * 60), A(f"answer {n}: " + "the config was checked again " * 60)]
        size, n = size - 3600, n + 1
    return rows


class Base(unittest.TestCase):
    MINI = False

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script, self.log = self.tmp / "worker.py", self.tmp / "wire.log"
        script.write_text(f"#!{sys.executable}\n" + worker(), encoding="utf-8")
        script.chmod(0o700)
        self.engine = ProcessEngine(str(script), ["--max-running", "2", "--log", str(self.log), "--continuous", "--share-head", "--multi", "8", "--no-loop", "--ready", str(M1)])
        self.addCleanup(self.engine.unload)
        dialect = Qwen()
        self.svc = Service(self.engine, ByteTokenizer(), dialect.template(TEMPLATE.read_text(encoding="utf-8")), model_name="plain", dialect=dialect)
        self.svc.lora_plan, self.svc.mini_tools_helper, self.svc.answer_room = PLAN, self.MINI, 0
        self.svc.chats = chats.Chats(str(self.tmp / "chats.sqlite"))
        self.enterContext(mock.patch.object(background, "GO_ON_S", 0.05))
        self.begin()
        with mock.patch("serve.router.Router.start_telemetry"):
            httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def begin(self, start=True):
        self.folds = self.svc.folds = folds.Folds(self.svc, str(self.tmp / "context.sqlite"))
        if start:
            thread = self.folds.start()
            self.addCleanup(thread.join, 10)
            self.addCleanup(self.folds.stop)

    def call(self, path, body=None):
        req = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def ask(self, messages, model="endless", stream=False, **more):
        code, text = self.call("/v1/chat/completions", {"model": model, "messages": messages, "max_tokens": 64, "stream": stream, **more})
        return (code, [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")] if stream and code == 200 else json.loads(text))

    def runs(self):
        """[(the prompt, its max_new)] of all runs so far."""
        rows = [x.split()[1:] for x in self.log.read_text().splitlines() if x.startswith("RAN ")] if self.log.exists() else []
        return [(Path(f"{self.log}.{h.partition('+')[0]}").read_text(encoding="utf-8"), int(n)) for h, n in rows]

    def asked(self):
        """The prompts without the server's own."""
        return [p for p, n in self.runs() if ASKED not in p and n != 1 and p.endswith("<think>\n")]        # (the reply's second run closes the thinking)

    def wait(self, what, seconds=30):
        until = time.monotonic() + seconds
        while not (got := what()):
            self.assertLess(time.monotonic(), until, "it did not come")
            time.sleep(0.02)
        return got

    def states(self):
        return [r[0] for r in self.folds.past.store.db.execute("SELECT state FROM renders ORDER BY id")]


class Beside(Base):
    def test_without_infinity_every_prompt_is_what_it_was(self):
        self.svc.folds = None
        messages = [LEAD, *talk(200_000)]
        for model in ("plain", "endless"):
            self.assertEqual(self.ask(messages, model)[0], 200)
        self.svc.folds = self.folds
        self.assertEqual(self.ask(messages, "plain")[0], 200)
        self.assertEqual(self.ask([LEAD, U("short")])[0], 200)
        first, second, third, short = self.asked()
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.svc.folds = None
        self.ask([LEAD, U("short")])
        self.assertEqual(self.asked()[-1], short)
        self.assertEqual(self.states(), [])

    def test_a_long_chat_folds_beside_the_reply_and_the_next_request_uses_it(self):
        messages = [LEAD, *talk(150_000)[:-1]]
        code, rows = self.ask(messages, stream=True, console=True)
        self.assertEqual(code, 200)
        told = [r["context_fold"] for r in rows if "context_fold" in r]
        self.assertEqual([t["state"] for t in told], ["plan"])
        self.assertIn("question 0:", self.asked()[0])                       # this reply reads the whole
        self.wait(lambda: self.states() == ["ready"])
        warm = self.wait(lambda: [p for p, n in self.runs() if n == 1])[-1]
        self.assertNotIn("question 3:", warm)
        messages += [A("ok, done."), U("and now?")]
        code, rows = self.ask(messages, stream=True, console=True)
        told = [r["context_fold"] for r in rows if "context_fold" in r]
        self.assertEqual([t["state"] for t in told], ["swapped"])
        for text in (warm, self.asked()[-1]):                               # no private tools here: neither names one
            self.assertIn("say that it is not in your notes, never guess it.", text)
            self.assertNotIn("internal_context", text)
        self.assertLess(told[0]["after"], told[0]["before"])
        prompt = self.asked()[-1]
        self.assertIn("leak found", prompt)
        self.assertIn("You are the application.", prompt)
        head = warm[:warm.rindex("<|im_start|>assistant")]                  # all but the opening of a reply that is there now
        self.assertTrue(prompt.startswith(head), "what was read ahead is not what the request sends")
        self.assertGreater(len(head), 20_000)
        code, body = self.ask(messages, console=True)                       # a client's own request sees nothing of it, whole or streamed
        for more in ({}, {"stream": True}):
            code, body = self.ask([*messages, A("yes"), U("go on")], **more)
            self.assertNotIn("context_fold", json.dumps(body))

    def test_the_question_goes_into_the_cache_of_the_conversation(self):
        messages = [LEAD, *talk(150_000)[:-1]]
        for model in ("endless", "thinks"):
            with self.subTest(model=model):
                rows = [LEAD, U(model), A("ok"), *messages[1:]]
                self.assertEqual(self.ask(rows, model)[0], 200)
                mine = lambda: [p for p, _ in self.runs() if f"user\n{model}<" in p]
                question = self.wait(lambda: [p for p in mine() if ASKED in p])[0]
                prompt = mine()[0]
                head = prompt[:prompt.rindex("<|im_start|>assistant")]
                self.assertTrue(question.startswith(head), "the question does not begin with what the model has read")
                self.wait(lambda: self.states()[-1] == "ready")

    def test_a_request_during_a_fold_is_not_held(self):
        hold = Path(f"{self.log}.hold")
        hold.touch()
        self.ask([LEAD, *talk(150_000)[:-1]])
        self.wait(lambda: any(ASKED in p for p, _ in self.runs()))
        rows = [s for s in json.loads(self.call("/slots")[1])]
        self.assertIn(folds.WHAT, json.dumps(rows))
        began = time.monotonic()
        self.assertEqual(self.ask([U("quick")], "plain")[0], 200)
        self.assertLess(time.monotonic() - began, 5)
        self.assertEqual(self.states(), ["summarize"])
        hold.unlink()
        self.wait(lambda: self.states() == ["ready"])
        self.assertEqual(self.call("/metrics")[1].count('"path":"/v1/chat/completions"') + self.call("/metrics")[1].count('"path": "/v1/chat/completions"'), 2)     # the owner's two and no other

    def test_two_chats_at_once_and_an_edit(self):
        chat = {name: [LEAD, *talk(150_000, name)[:-1]] for name in ("red", "blue")}
        threads = [threading.Thread(target=self.ask, args=(m,)) for m in chat.values()]
        [t.start() for t in threads], [t.join() for t in threads]
        self.wait(lambda: self.states() == ["ready"] * 2, 60)
        for name, other in (("red", "blue"), ("blue", "red")):
            self.assertEqual(self.ask([*chat[name], A("ok"), U("next")])[0], 200)
            self.assertIn("leak found", self.asked()[-1])
            self.assertNotIn(f"{other} question", self.asked()[-1])
        edited = [chat["red"][0], U("something else"), *chat["red"][2:], A("ok"), U("next")]
        self.assertEqual(self.ask(edited)[0], 200)                          # before the cut: nothing of the old notes
        self.assertNotIn("leak found", self.asked()[-1])
        back = chat["red"][:21]
        self.assertEqual(self.ask([*back, U("again from here")])[0], 200)
        self.assertNotIn("leak found", self.asked()[-1])


class Ahead(Base):
    """What is read ahead is what the next request begins with, byte for byte, with all that the server puts into a prompt."""
    MINI = True

    def rounds(self, size):
        """An agent's steps: each answer thinks and calls a tool of the client."""
        rows = [U("Find the leak. " + "x" * 200)]
        for n in range(size // 3000):
            call = {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/m{n}.py"})}}
            rows += [A("", reasoning_content=f"I read {n}.", tool_calls=[call]), {"role": "tool", "tool_call_id": f"c{n}", "content": f"file {n}: " + "the pool leaks " * 190}]
        return rows

    def begins(self, sent, model, **more):
        self.assertEqual(self.ask(sent, model, **more)[0], 200)
        first = self.asked()[-1]
        self.wait(lambda: self.states() == ["ready"])
        warm = self.wait(lambda: [p for p, n in self.runs() if n == 1])[-1]
        question = next(p for p, _ in self.runs() if ASKED in p)
        for head, whole in ((warm, None), (first, question)):
            head = head[:head.rindex("<|im_start|>assistant")]
            if whole is None:
                self.assertEqual(self.ask([*sent, A("ok, done.", reasoning_content="ok, done."), U("and now?")], model, **more)[0], 200)
                whole = self.asked()[-1]
                self.assertIn("leak found", whole)
                for text in (warm, whole):                                  # what is read ahead names the tools just as the next request does
                    self.assertIn("internal_mini_batch", text)
                    self.assertIn("look it up with internal_context_search before you answer", text)
            self.assertGreater(len(head), 20_000)
            self.assertEqual(whole[:len(head)], head)
        return first, warm

    def test_a_chat(self):
        with mock.patch("serve.mini_batch.CTX_MILESTONES", (30, 45)):
            first, warm = self.begins([LEAD, *talk(150_000)[:-1]], "endless", reasoning_effort="high")
        self.assertIn("[context: ", first)                                  # the milestone was said, and is where every later request has it
        self.assertIn("[context: ", warm)
        self.assertIn(NOTE, first)

    def test_an_agent(self):
        tool = {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        sent = [LEAD, *self.rounds(150_000)]
        self.assertEqual(self.ask(sent, "thinks", tools=[tool])[0], 200)
        self.wait(lambda: self.states() == ["ready"])
        warm = self.wait(lambda: [p for p, n in self.runs() if n == 1])[-1]
        head = warm[:warm.rindex("<|im_start|>assistant")]
        call = {"id": "z", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "z"}'}}
        self.assertEqual(self.ask([*sent, A("", reasoning_content="ok", tool_calls=[call]), {"role": "tool", "tool_call_id": "z", "content": "z"}], "thinks", tools=[tool])[0], 200)
        self.assertEqual(self.asked()[-1][:len(head)], head)
        self.assertIn("read_file", head)


class Chosen(Base):
    def test_who_writes_the_notes(self):
        job = self.svc.helper.job("chat-folds", lambda: None)
        variants = {n: SimpleNamespace(refused=why, room=room) for n, why, room in (("chat", None, 200), ("wide", None, 200), ("small", None, 100), ("broken", "no file", 200))}
        svc = SimpleNamespace(variants=lambda: variants, alias_context=lambda v: v.room)
        self.folds.job, asked = job, SimpleNamespace(svc=svc, alias="chat")
        for who, does in ((None, None), ("wide", "wide"), ("small", None), ("broken", None), ("gone", None), ("chat", None)):
            job.helper.saved = {"jobs": {"chat-folds": who}}
            self.assertEqual(self.folds._writer(asked), does, who)

    def test_another_alias_reads_only_its_part_and_the_chat_stays_in_its_cache(self):
        self.folds.job = job = self.svc.helper.job("chat-folds", lambda: None)
        self.addCleanup(setattr, self.folds, "job", None)
        job.helper.saved = {"jobs": {"chat-folds": "thinks"}}
        messages = [LEAD, *talk(150_000)[:-1]]
        self.assertEqual(self.ask(messages, console=True)[0], 200)
        self.wait(lambda: self.states() == ["ready"])
        chat, asked = self.asked()[0], [p for p, _ in self.runs() if ASKED in p]
        for p in asked:
            self.assertNotIn("You are the application.", p)                 # not the conversation: its instructions stay with its alias
            self.assertFalse(p.startswith(chat[:chat.rindex("<|im_start|>assistant")][:2000]))
        self.assertIn("question 0:", "".join(asked))                        # the messages stand in the question itself
        warm = self.wait(lambda: [p for p, n in self.runs() if n == 1])[-1]
        self.assertIn("You are the application.", warm)                     # read ahead for the chat's own alias
        self.ask([*messages, A("ok, done."), U("and now?")])
        self.assertTrue(self.asked()[-1].startswith(warm[:warm.rindex("<|im_start|>assistant")]))
        self.assertIn("leak found", self.asked()[-1])
        self.assertEqual(job.helper.last["chat-folds"]["by"], "thinks")


class Waits(Base):
    def test_a_request_that_does_not_fit_waits_for_its_fold(self):
        messages = [LEAD, *talk(320_000)[:-1]]
        code, rows = self.ask(messages, stream=True, console=True)
        self.assertEqual(code, 200)
        self.assertEqual([r["context_fold"]["state"] for r in rows if "context_fold" in r], ["sync"])
        self.assertIn("leak found", self.asked()[-1])
        self.assertLess(len(self.asked()[-1].encode()), K256)

    def test_its_stream_is_kept_alive(self):
        hold = Path(f"{self.log}.hold")
        hold.touch()
        threading.Timer(1.0, hold.unlink).start()
        with mock.patch("serve.handler.QUEUE_BEAT_S", 0.1):
            code, text = self.call("/v1/chat/completions", {"model": "endless", "messages": [LEAD, *talk(320_000)[:-1]], "stream": True, "max_tokens": 64})
        self.assertEqual(code, 200)
        self.assertIn(": keep-alive", text)
        self.assertIn("[DONE]", text)

    def test_a_model_that_never_ends_leaves_the_notes_to_the_log(self):
        Path(f"{self.log}.hold").touch()
        self.addCleanup(Path(f"{self.log}.hold").unlink)
        with mock.patch.object(folds, "CALL_S", 0.5):
            self.assertEqual(self.ask([LEAD, *talk(320_000)[:-1]])[0], 200)
        self.assertNotIn("leak found", self.asked()[-1])
        self.assertIn("messages, asked:", self.asked()[-1])
        self.assertIn('why: the user said: "question 0: the pool leaks', self.asked()[-1])

    def test_a_refused_answer_is_said_and_asked_for_again_with_the_reason(self):
        Path(f"{self.log}.bad").touch()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.ask([LEAD, *talk(320_000)[:-1]])[0], 200)
        self.assertIn("infinity: no use of an answer about m0-", out.getvalue())
        self.assertIn("try 1: there is no task (", out.getvalue())
        self.assertNotIn("zebra", out.getvalue())                           # the reason, not the words
        job = json.loads(self.folds.past.store.db.execute("SELECT job FROM renders ORDER BY id").fetchone()[0])
        self.assertEqual([(r["try"], r["why"]) for r in job["refused"]], [(1, "there is no task")])
        one, two = [p for p, _ in self.runs() if ASKED in p][:2]
        self.assertNotIn("could not be used", one)
        self.assertIn("could not be used: there is no task. Answer once more, shorter", two)
        self.assertIn("leak found", self.asked()[-1])
        self.assertIn("say that it is not in your notes, never guess it.\nFrom m", self.asked()[-1])
        self.assertNotIn("internal_context", self.asked()[-1])              # this server offers no private tools

    def test_what_cannot_work_is_a_400_with_the_reason(self):
        code, body = self.ask([{"role": "system", "content": "rule " * 50_000}, *talk(60_000)[:-1]])
        self.assertEqual(code, 400)
        self.assertIn("context size Infinity: ", body["error"]["message"])
        code, body = self.ask([{"role": "system", "content": "rule " * 50_000}, *talk(60_000)[:-1]], stream=True)
        self.assertEqual(code, 400)

    def test_a_large_answer_limit_is_cut_to_the_room(self):
        messages = [LEAD, *talk(110_000)[:-1]]
        self.assertEqual(self.ask(messages, max_tokens=250_000)[0], 200)
        self.assertEqual(self.ask(messages, "plain", max_tokens=500_000)[0], 400)       # another alias as before


class Stops(Base):
    def test_a_fold_goes_on_where_it_stopped(self):
        """The server ends between any two steps."""
        self.folds.stop()
        self.begin(start=False)
        messages = [LEAD, *talk(150_000)[:-1]]
        self.ask(messages)
        for step in range(12):
            job = self.folds.jobs.popitem()[1] if self.folds.jobs else None
            if job is None:
                break
            job.work.step(lambda req: self.folds._beside(job, lambda call, tick: self.folds._ask(job.asked, req, call, tick)), lambda m: self.folds._warm(job, m))
            if job.work.state == "ready":
                break
            self.begin(start=False)                                         # another process, by the store
            self.assertEqual(self.ask(messages)[0], 200)
        self.assertEqual(self.states(), ["ready"])
        self.assertGreater(step, 2)
        self.ask([*messages, A("ok"), U("next")])
        self.assertIn("leak found", self.asked()[-1])

    def test_the_engine_is_never_started_for_it_and_the_next_request_goes_on(self):
        self.folds.stop()
        self.begin(start=False)
        messages = [LEAD, *talk(150_000)[:-1]]
        self.ask(messages)
        job = self.folds.jobs.popitem()[1]
        self.engine.unload()
        with mock.patch.object(folds, "AWAY_S", 0.1), mock.patch.object(folds, "POLL_S", 0.05):
            self.folds.fold(job)
        self.assertFalse(self.svc.loaded())
        self.assertEqual(self.states(), ["summarize"])
        self.ask(messages)                                                  # this one starts the engine
        self.assertEqual(len(self.folds.jobs), 1)
        self.folds.fold(self.folds.jobs.popitem()[1])
        self.assertEqual(self.states(), ["ready"])

    def test_standing_still_is_no_working_time(self):
        """An owner who writes all the time: the time limit of an answer counts only what the model worked."""
        self.folds.stop()
        self.begin(start=False)
        self.ask([LEAD, *talk(150_000)[:-1]])
        job, hub = self.folds.jobs.popitem()[1], self.svc.background

        def run(call, tick):
            for _ in range(4):
                hub.begin(self.svc)
                call.waits()
                time.sleep(0.3)
                hub.end()
                while call.waits():
                    time.sleep(0.01)
                tick()                                                      # the first sign of life since the hold began
            time.sleep(0.6)
            self.assertRaisesRegex(TimeoutError, "no answer in", tick)
            return "over"
        with mock.patch.object(folds, "CALL_S", 0.5):
            self.assertEqual(self.folds._beside(job, run), "over")

    def test_an_alias_that_is_gone_ends_it_quietly(self):
        self.folds.stop()
        self.begin(start=False)
        self.ask([LEAD, *talk(150_000)[:-1]])
        job = self.folds.jobs.popitem()[1]
        job.asked.alias = "gone"
        self.folds.fold(job)
        self.assertEqual(job.work.row["owner"], "")
        self.assertEqual(self.ask([U("hi")])[0], 200)


class Chats(Base):
    """GET /v1/context/<id>, with a chat as the page saves it (ui/src/features/chat/store.ts)."""
    ID = "c-12345678"
    PICTURE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

    def test_a_saved_chat_is_found(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "metrics", "arguments": '{"what": "slots"}'}}
        notes = "data:text/plain;base64,aGVsbG8gd29ybGQ="
        saved = [{"role": "user", "content": "What runs?", "meta": {"open": "Open on the user's page: Slots"}},
                 {"role": "assistant", "content": "", "reasoning_content": "I look.", "tool_calls": [call]}, {"role": "tool", "content": '{"slots": 6}', "tool_call_id": "call_1"},
                 {"role": "assistant", "content": "Six."},
                 {"role": "user", "content": "And this file?", "files": [{"name": "a.txt", "type": "text/plain", "size": 11, "url": notes}, {"name": "old.pdf", "type": "application/pdf", "size": 9}]},
                 {"role": "assistant", "content": "It says hello."}, *talk(150_000)[:-1]]
        sent = [LEAD]
        for m in saved:                                                     # as store.ts sends it
            m = {k: v for k, v in m.items() if k not in ("meta", "files")}
            if m["content"] == "What runs?":
                m["content"] += "\n\n[Open on the user's page: Slots]"
            if m["content"] == "And this file?":
                m["content"] = [{"type": "file", "file": {"filename": "a.txt", "file_data": notes}}, {"type": "text", "text": "[The file old.pdf is not kept any more.]\n"}, {"type": "text", "text": m["content"]}]
            sent.append(m)
        doc = {"rev": 0, "title": "t", "settings": {"model": "endless"}, "messages": saved}
        self.svc.chats.save(self.ID, doc)
        self.assertEqual(self.call(f"/v1/context/{self.ID}")[0], 404)
        self.assertEqual(self.ask(sent, console=True)[0], 200)
        self.wait(lambda: self.states() == ["ready"])
        more = [A("ok, done."), U("and now?")]
        self.assertEqual(self.ask([*sent, *more], console=True)[0], 200)
        self.svc.chats.save(self.ID, {**doc, "rev": 1, "messages": [*saved, *more, A("ok, done.")]})
        code, text = self.call(f"/v1/context/{self.ID}")
        self.assertEqual(code, 200, text)
        view = json.loads(text)
        self.assertEqual(set(view), {"budget", "used", "nodes", "archived"})
        self.assertEqual(set(view["budget"]), {"pins", "facts", "flow", "tail", "out", "total"})
        self.assertEqual(set(view["nodes"][0]), {"id", "level", "status", "title", "tokens", "lo", "hi"})
        self.assertEqual(view["nodes"][0]["title"], "leak found")
        self.assertEqual(self.call("/v1/context/c-87654321")[0], 404)
        self.assertEqual(self.call(f"/v1/chats/{self.ID}/delete", {})[0], 200)
        self.assertEqual(self.states(), [])
        self.assertEqual(self.call(f"/v1/context/{self.ID}")[0], 404)

    def test_a_fork_goes_and_the_main_chat_keeps_its_notes(self):
        saved = [U("What runs?"), *talk(150_000)[1:-1]]
        self.svc.chats.save(self.ID, {"rev": 0, "title": "t", "settings": {"model": "endless"}, "messages": saved})
        self.assertEqual(self.ask([LEAD, *saved])[0], 200)
        self.wait(lambda: self.states() == ["ready"])
        for text in ("one", "two"):
            fork = [*saved, A("ok, done."), U(text)]
            self.assertEqual(self.ask([LEAD, *fork])[0], 200)
            self.svc.chats.save(f"c-fork-{text}", {"rev": 0, "title": text, "settings": {"model": "endless"}, "messages": fork, "fork": {"main": self.ID, "at": len(fork) - 1}})
        self.assertEqual(self.call("/v1/context/c-fork-one")[0], 200)
        self.assertEqual(self.call("/v1/chats/c-fork-one/delete", {})[0], 200)
        self.assertEqual((self.call("/v1/context/c-fork-two")[0], self.call(f"/v1/context/{self.ID}")[0]), (200, 200))
        self.assertEqual(self.call(f"/v1/chats/{self.ID}/delete", {})[0], 409)
        self.assertEqual(self.call(f"/v1/context/{self.ID}")[0], 200)
        self.assertEqual(self.call(f"/v1/chats/{self.ID}/delete", {"forks": 1})[0], 200)
        self.assertEqual((self.states(), self.call("/v1/chats/c-fork-two")[0]), ([], 404))

    def test_a_chat_whose_notes_cannot_be_found_is_deleted_all_the_same(self):
        self.svc.chats.save(self.ID, {"rev": 0, "title": "t", "settings": {"model": "endless"}, "messages": [{"role": "assistant", "tool_calls": [{"function": 3}]}]})
        self.assertEqual(self.call(f"/v1/chats/{self.ID}/delete", {})[0], 200)
        self.assertEqual(self.call(f"/v1/chats/{self.ID}")[0], 404)

    def test_a_key_is_needed(self):
        self.svc.api_key = "k"
        self.assertEqual(self.call(f"/v1/context/{self.ID}")[0], 401)


class Tools(unittest.TestCase):
    """The two private tools, as a reply uses them."""

    def service(self, replies, tmp):
        tok, dialect = Tok(), Qwen()
        engine = MockEngine(tok, replies, max_context=K256)
        svc = Service(engine, tok, dialect.template(TEMPLATE.read_text(encoding="utf-8")), dialect=dialect)
        svc.mini_tools_helper, svc.answer_room, svc.lora_plan = True, 0, PLAN
        svc.folds = folds.Folds(svc, str(Path(tmp) / "context.sqlite"))
        return svc, engine

    def test_they_look_up_the_requests_own_history(self):
        frame = lambda **args: "<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n" + json.dumps([{"id": "a", **args}]) + "\n</parameter>\n</function>\n</tool_call>"
        search, show = (t["name"] for t in TOOLS)
        with tempfile.TemporaryDirectory() as tmp:
            svc, engine = self.service(["Hm.\n" + frame(tool=search, query="zebra"), "I open it.\n" + frame(tool=show, ref="m1"), "Good.</think>It was 7."], tmp)
            svc.request_ctx.model = "endless"
            messages = [U("one"), A("the zebra has 7 stripes"), U("How many stripes?")]
            kind, events, done = run(svc, messages, {"reasoning_effort": "high"})
            first, second, third = (svc.tok.decode(r[0]) for r in engine.requests)
            for text in (NOTE, search, show):
                self.assertIn(text, first)
            self.assertIn("m1", second[len(first):])
            self.assertIn("the zebra has 7 stripes", third[len(second):])
            self.assertIn("It was 7.", joined(events, "content"))
            svc.request_ctx.model = "plain"
            engine2 = svc.engine
            ids, _, _ = svc.prepare(messages, None, {"reasoning_effort": "high"}, 64, mini=True)
            self.assertNotIn(search, svc.tok.decode(ids))
            svc.request_ctx.model = "endless"
            ids, _, _ = svc.prepare(messages, None, {"reasoning_effort": "high"}, 64, mini=False)
            self.assertNotIn(search, svc.tok.decode(ids))


    def test_a_reply_without_thinking_looks_up_too(self):
        search = TOOLS[0]["name"]
        call = "<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n" + json.dumps([{"id": "a", "tool": search, "query": "zebra"}]) + "\n</parameter>\n</function>\n</tool_call>"
        with tempfile.TemporaryDirectory() as tmp:
            svc, engine = self.service([call, "It was 7."], tmp)
            svc.notes = store()
            svc.request_ctx.model = "endless"
            kind, events, done = run(svc, [U("one"), A("the zebra has 7 stripes"), U("How many stripes?")], {"enable_thinking": False})
            first, second = (svc.tok.decode(r[0]) for r in engine.requests)
            self.assertIn(f"do not call them, except {search} and {TOOLS[1]['name']}, which look up the earlier part of the conversation.", first)
            self.assertIn("the zebra has 7 stripes", second[len(first):])
            self.assertIn("It was 7.", joined(events, "content"))


class Small(unittest.TestCase):
    def test_the_file_lies_beside_the_notes_and_without_notes_nothing_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = lambda notes, mock_engine=False: SimpleNamespace(mock_engine=mock_engine, mini_tools_notes=notes)
            notes, svc = {"path": str(Path(tmp) / "notes.sqlite")}, SimpleNamespace(system_tools=SimpleNamespace(hide=str, calls=None), helper=Helper())
            self.assertIsNone(server.folds_of(args(None), svc))
            self.assertIsNone(server.folds_of(args(notes, True), svc))
            made = server.folds_of(args(notes), svc)
            made.stop()
            self.assertEqual((Path(tmp) / "context.sqlite").stat().st_mode & 0o777, 0o600)
            bad = {"path": str(Path(tmp) / "notes.sqlite" / "x" / "notes.sqlite")}
            (Path(tmp) / "notes.sqlite").touch()
            self.assertIsNone(server.folds_of(args(bad), svc))              # said in the log; the server starts

    def test_a_touched_fold_stays_with_its_worker_and_a_left_one_is_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [1000.0]
            store = Store(str(Path(tmp) / "c.sqlite"), clock=lambda: now[0])
            count = lambda text: len(text)
            one, two = Infinity(store, count), Infinity(store, count)
            messages = talk(150_000)[:-1]
            work = one.turn(messages, K256, 100).work
            now[0] += LEASE - 1
            work.touch()
            now[0] += LEASE - 1
            self.assertIsNone(two.turn(messages, K256, 100).work if two.owner == one.owner else one.turn(messages, K256, 100).work)
            work.leave()
            again = one.turn(messages, K256, 100).work
            self.assertIsNotNone(again)
            self.assertRaises(Lost, work.touch)

    def test_what_the_server_adds_to_a_message_is_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            inf = Infinity(Store(str(Path(tmp) / "c.sqlite")), len, read=lambda m: [m, *({"role": "system", "content": t} for t in m.get("_after", ()))])
            plain = inf._size(U("hello"))
            self.assertGreaterEqual(inf._size({**U("hello"), "_after": ("x" * 500,)}), plain + 500)
            self.assertEqual(inf._size(U("hello")), plain)


if __name__ == "__main__":
    unittest.main()
