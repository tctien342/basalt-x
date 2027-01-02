"""serve/scratch.py: which conversation gets which folder, when one goes, and that a jail and a skill find in it what an earlier run left. The runs need root and the installed jail."""
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

from serve import mini_batch, scratch, skill_run
from serve.sandbox import USER, NetSandbox, Sandbox
from serve.system_tools import KEEPS, LIMITS, Tools
from serve.tool_prompt import ToolSet
from serve.tests.test_magic_call import Client, call, made

TOOL = {**KEEPS, **dict.fromkeys(LIMITS)}
WHO = USER if os.geteuid() == 0 else ""
READY = NetSandbox().problem() is None
USES = 'print(tools.internal_run_skill(name="rep", command="x")["output"])'
user = lambda text: {"role": "user", "content": text}
said = lambda text, *names: {"role": "assistant", "content": text, "tool_calls": [{"function": {"name": n}} for n in names]}


class Base(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory(dir="/var/tmp")
        os.chmod(home.name, 0o711)          # the jail's user goes through it
        self.addCleanup(home.cleanup)
        self.root, self.now = os.path.join(home.name, "s"), 1000.0
        self.store = scratch.Scratch(self.root, clock=lambda: self.now)
        self.addCleanup(lambda: self.store.close())

    def again(self):
        """Another server on the same root, the one before gone without a word."""
        self.store.close()
        self.store = scratch.Scratch(self.root, clock=lambda: self.now)
        return self.store

    def folder(self, messages, reply=None, session=None, who=None):
        """The folder that a request gets; `reply`: (text, *tools called) it ends with."""
        place = self.store.place(session, messages)
        with place.using(who or WHO, None) as held:
            pass
        text, *names = reply or ("",)
        events = [("event", SimpleNamespace(kind="content", text=text)), *(("event", SimpleNamespace(kind="tool_call", call=SimpleNamespace(id=n, name=n))) for n in names), ("done", {})]
        self.assertEqual(list(place.following(x for x in events)), events)
        return held.path


class Whose(Base):
    def test_a_conversation_goes_on_with_its_folder_and_another_gets_its_own(self):
        a, b = self.folder([user("hi")], ("Hello A",)), self.folder([user("hi")], ("Hello B",))
        self.assertNotEqual(a, b)
        chat = [{"role": "system", "content": "today"}, user("hi <system-reminder>new</system-reminder>"), said(" Hello  A\n"), user("go on")]
        self.assertEqual(self.folder(chat, ("", "c1")), a)
        self.assertEqual(self.folder([*chat, said("", "c1"), {"role": "tool", "content": "x"}]), a)      # no use in between is needed either
        self.assertEqual(self.folder([user("hi"), said("Hello B"), user("go on")]), b)
        self.assertNotIn(self.folder([user("hi"), said("Hello C"), user("go on")]), (a, b))

    def test_two_that_are_the_same_to_the_word_share_nothing(self):
        a, b = (self.folder([user("hi")], ("Hello",)) for _ in range(2))
        self.assertNotIn(self.folder([user("hi"), said("Hello"), user("on")]), (a, b))

    def test_the_client_s_session_decides_where_there_is_one(self):
        a = self.folder([user("hi")], session="one")
        self.assertEqual(self.folder([user("all new words")], session="one"), a)
        self.assertNotEqual(self.folder([user("hi")], session="two"), a)

    def test_a_reply_of_the_server_in_two_chats(self):
        """Through Service: the skill's runs of one chat get one folder, those of the other another."""
        seen = []

        class Skills:
            client_items = staticmethod(lambda *_: None)

            def start(self, tools, sandbox, args, stop, place=None):
                with place.using(WHO, stop) as held:
                    seen.append(held.path)
                return lambda: {"output": "ok"}, time.monotonic() + 5, "failed", "late"
        svc, _ = made([call(USES), "</think>\n\nAnswer A.", call(USES), "</think>\n\nMore A.", call(USES), "</think>\n\nAnswer B."])
        svc.system_tools.scratch = self.store
        svc.alias_skills_requested, svc.alias_skill_runs, svc.alias_skill_session = lambda: True, lambda: [{"name": "rep"}], Skills
        was = svc.prepare

        def prepare(*args, **kw):
            got = was(*args, **kw)
            svc.request_ctx.prepared["mini_skills"] = True
            return got
        svc.prepare = prepare
        a, b = Client(svc), Client(svc)
        a.send()
        a.messages.append(user("again"))
        a.send()
        b.send()
        self.assertEqual((len(seen), seen[0] == seen[1], seen[0] == seen[2]), (3, True, False))


class Stays(Base):
    def test_a_restart_keeps_the_files_and_each_chat_finds_its_own(self):
        by_session, by_words, by_chat = self.folder([user("x")], session="one"), self.folder([user("hi")], ("Hello",)), self.store.place(None, [user("q")], "c-1")
        with by_chat.using(WHO) as held:
            with open(held.path + "/made.txt", "w") as f:
                f.write("here")
            at = self.now
            self.again()                                # killed in the middle of a run
        self.assertEqual({e["busy"] for e in self.store.folders.values()}, {0})
        self.assertEqual(self.folder([user("other words")], session="one"), by_session)
        self.assertEqual(self.folder([user("hi"), said("Hello"), user("on")]), by_words)
        ident, path, entry = self.store.of_chat("c-1", WHO)
        self.assertEqual((path, entry["at"], open(path + "/made.txt").read()), (held.path, at, "here"))
        self.assertNotIn(self.folder([user("hi"), said("Hellos"), user("on")]), (by_session, by_words, path))

    def test_two_that_are_the_same_to_the_word_share_nothing_after_a_restart_either(self):
        a, b = (self.folder([user("hi")], ("Hello",)) for _ in range(2))
        self.again()
        self.assertNotIn(self.folder([user("hi"), said("Hello"), user("on")]), (a, b))

    def test_what_the_list_does_not_know_goes_and_one_that_is_gone_is_told(self):
        paths = [self.store.take(self.store.bind(chat, None), WHO) for chat in ("a", "b")]
        for path in paths:
            self.store.give(os.path.basename(path).split("-")[0], path)
        for name in ("gone-1", "0" * 24 + "-x"):
            os.mkdir(f"{self.root}/{name}")
        os.rename(paths[0], f"{self.root}/gone-2")
        self.again()
        for _ in range(100):
            if len(os.listdir(self.root)) == 3:
                break
            time.sleep(0.02)
        self.assertEqual(sorted(os.listdir(self.root)), sorted([scratch.LOCK, scratch.INDEX, os.path.basename(paths[1])]))
        self.assertEqual({k: e["why"] for k, e in self.store.cleared.items()}, {"chat:a": "lost"})

    def test_a_list_that_cannot_be_read_clears_all_and_the_server_starts(self):
        for broken in ("", "{", "[]", '{"folders": {}}', '{"folders": {"%s": {"at": "x", "bytes": 1}}, "keys": {}, "cleared": {}}' % ("a" * 24), "\0\xff"):
            with self.subTest(broken):
                path = self.folder([user("hi")], session="one")
                with open(f"{self.root}/{scratch.INDEX}", "w") as f:
                    f.write(broken)
                with mock.patch("builtins.print") as said_:
                    self.again()
                self.assertIn("cannot be read", said_.call_args[0][0])
                self.assertEqual((os.path.exists(path), self.store.folders), (False, {}))

    def test_a_second_server_has_a_root_of_its_own(self):
        path = self.folder([user("hi")], session="one")
        with mock.patch.object(scratch, "WAIT_S", 0.2), mock.patch("builtins.print") as said_:
            other = scratch.Scratch(self.root)
            self.addCleanup(lambda: other.close())
            self.assertEqual((other.root, other.folders, os.path.exists(path)), (f"{self.root}-2", {}, True))
            self.assertIn("another server", said_.call_args[0][0])
            theirs = other.take(other.bind("c-1", None), WHO)
            third = scratch.Scratch(self.root)
            self.addCleanup(third.close)
            self.assertEqual(third.root, f"{self.root}-3")
            other.clean(0)
            self.assertTrue(os.path.exists(path) and os.path.exists(theirs))
            other.close()
            other = scratch.Scratch(self.root)
            self.assertEqual((other.root, other.folders, os.path.exists(theirs)), (f"{self.root}-2", {}, False))       # it begins empty
        self.assertEqual(self.folder([user("more")], session="one"), path)

    def test_at_a_restart_it_waits_for_the_server_before(self):
        path, old = self.folder([user("hi")], session="one"), self.store
        threading.Timer(0.4, old.close).start()
        self.store = scratch.Scratch(self.root, clock=lambda: self.now)
        self.assertEqual((self.store.root, self.folder([user("more")], session="one")), (self.root, path))

    def test_the_list_is_root_s_alone(self):
        self.folder([user("hi")], session="one")
        self.assertEqual([os.stat(f"{self.root}/{name}").st_mode & 0o777 for name in (scratch.INDEX, scratch.LOCK)], [0o600, 0o600])
        if not READY:
            self.skipTest("no jail here")
        look = f"""import os
for path in ("{self.root}/index.json", "/tmp/../index.json", "/proc/1/root{self.root}/index.json"):
    try: print(open(path).read())
    except OSError as exc: print(type(exc).__name__)
"""
        with self.store.place("one", []).using(USER) as held:
            got = NetSandbox().run(look, tmp=held.path)
        self.assertTrue(got["ok"], got)
        self.assertNotIn("folders", got["stdout"])
        self.assertEqual(len(got["stdout"].split()), 3)
        outside = subprocess.run(["setpriv", f"--reuid={USER}", f"--regid={USER}", "--clear-groups", "cat", f"{self.root}/{scratch.INDEX}"], capture_output=True, text=True)
        self.assertEqual((outside.stdout, "Permission denied" in outside.stderr), ("", True))


class Goes(Base):
    def test_unused_for_long_and_too_much_in_all(self):
        a = self.folder([user("a")], ("A",))
        self.now += scratch.IDLE_S - 1
        b = self.folder([user("b")], ("B",))
        self.now += 2
        self.store.clean()
        self.assertEqual((os.path.exists(a), os.path.exists(b), len(self.store.keys)), (False, True, 1))
        self.store.folders[os.path.basename(b).split("-")[0]]["bytes"] = scratch.ALL + 1
        c = self.folder([user("c")])
        self.assertEqual((os.path.exists(b), os.path.exists(c)), (False, True))

    def test_one_in_use_stays_and_one_that_grew_too_large_is_emptied(self):
        place = self.store.place("s", [])
        with place.using(WHO, None) as held:
            self.now += 2 * scratch.IDLE_S
            self.store.clean(0)
            self.assertTrue(os.path.exists(held.path))
            most, scratch.EACH = scratch.EACH, 1
            self.addCleanup(setattr, scratch, "EACH", most)
        self.assertIn("emptied", held.note)
        self.assertFalse(os.path.exists(held.path))

    def test_why_it_went_is_remembered_and_the_model_hears_of_it_once(self):
        def use(chat):
            with self.store.place(None, [user(chat)], chat).using(WHO) as held:
                open(held.path + "/made", "w").close()
                note = held.note
            return note
        self.assertIsNone(use("a"))
        self.now += scratch.IDLE_S + 1
        use("b")
        self.assertEqual(self.store.cleared, {"chat:a": {"at": self.now, "why": "idle"}})
        self.store.clean(0)
        self.again()                                    # also over a restart
        self.assertEqual(self.store.cleared["chat:b"]["why"], "room")
        self.store.place(None, [user("never")], "never")
        self.store.of_chat("never", WHO)
        self.assertEqual(sorted(self.store.cleared), ["chat:a", "chat:b"])
        root = self.store.take(self.store.bind("a", None), WHO)         # an upload: the page needs no warning any more, the model has not heard of it
        self.store.give(self.store.keys["chat:a"], root)
        self.assertNotIn("chat:a", self.store.cleared)
        self.again()
        self.assertIn("nothing used it for 7 days", use("a"))
        self.assertIsNone(use("a"))
        with mock.patch.object(scratch, "EACH", -1):
            use("b")
        self.assertEqual(self.store.cleared["chat:b"]["why"], "large")
        self.assertIsNone(use("b"))                     # the run that made it too large has told the model
        self.assertEqual(self.store.cleared, {})
        with mock.patch.object(scratch, "CLEARED", 2):
            for chat in "cde":
                use(chat)
                self.store.clean(0)
                self.now += 1
        self.assertEqual(sorted(self.store.cleared), ["chat:d", "chat:e"])

    @unittest.skipUnless(READY, "needs root and the jail")
    def test_a_python_run_says_it_too(self):
        session = Tools(scratch=self.store, net=NetSandbox()).session(ToolSet(), "", Sandbox())
        session.place = self.store.place(None, [user("a")], "a")
        session.place.back = {"/tmp/upload/a.txt": b"one"}
        with session.place.using(WHO):
            pass
        self.now += scratch.IDLE_S + 1
        self.store.clean()
        rows = [mini_batch._python_row(Sandbox(), "print(open('/tmp/upload/a.txt').read())", time.monotonic() + 30, session) for _ in range(2)]
        self.assertEqual([row.get("stdout", "").strip() for row in rows], ["one", "one"], rows)
        notes = [row.get("note") for row in rows]
        self.assertIn("nothing used it for 7 days", notes[0])
        self.assertIsNone(notes[1])

    def test_a_deleted_chat_takes_its_folder_along_unless_a_fork_has_it(self):
        ident = self.store.bind("a", None)
        path = self.store.take(ident, WHO)
        self.store.bind("fork", ident)
        self.store.note("a digest of what was said", ident)
        self.store.forget("a")
        self.assertTrue(os.path.exists(path))
        self.store.forget("fork")                       # something runs there
        self.assertTrue(os.path.exists(path))
        self.store.bind("fork", ident)
        self.store.give(ident, path)
        self.store.forget("fork")
        self.store.forget("never there")
        self.assertEqual((os.path.exists(path), self.store.keys, self.store.cleared, self.store.folders), (False, {}, {}, {}))

    def test_a_full_disk_keeps_nothing_and_ends_what_runs(self):
        self.store.free = lambda: 0
        with self.store.place("s", []).using("", None) as held:
            self.assertIsNone(held.path)
        space = [scratch.FREE, scratch.FREE]
        self.store.free = lambda: space.pop() if space else 0
        with self.store.place("s", []).using(WHO, threading.Event()) as held:
            self.assertTrue(held.stop.wait(3))


@unittest.skipUnless(READY, "needs root and the jail")
class Runs(Base):
    def test_a_tool_finds_what_it_left_and_no_other_chat_does(self):
        tools = Tools(net=NetSandbox(), scratch=self.store)
        tool = {**KEEPS, **dict.fromkeys(LIMITS), "kind": "net", "code": "import os\ndef run():\n    had = os.path.exists('/tmp/x')\n    open('/tmp/x', 'w').close()\n    return [had, os.path.exists('/tmp/' + 'main.py'), len(os.listdir('/tmp'))]"}

        def once(session):
            with self.store.place(session, []).using(USER, None) as held:
                return tools.run(None, tool, {}, None, held.stop, tmp=held.path)["result"][0]
        self.assertEqual([once("a"), once("a"), once("b"), once("a")], [False, True, False, True])
        self.assertFalse(tools.run(None, tool, {}, None)["result"][0])

    def test_commands_of_one_call_start_together_in_one_folder(self):
        """No run finds a file of the skill that another is still writing."""
        tools, place = Tools(net=NetSandbox(), scratch=self.store), self.store.place("s", [])
        files = {f"f{i}.txt": "x" * 200_000 + "\n" for i in range(9)}
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(lambda _: skill_run.execute(tools, None, {"id": "set", "run": "net"}, files, "cat f*.txt | wc -c; ls -A | wc -l", None, "", place), range(8)))
        self.assertEqual({g["output"].split()[0] for g in got}, {str(9 * 200_001)}, got)
        self.assertEqual(skill_run.execute(tools, None, {"id": "set", "run": "net"}, files, "ls -A | wc -l", None, "", place)["output"], "9\n")

    def test_with_and_without_a_network_they_share_the_folder_of_their_chat(self):
        """A tool that downloads, one without a network that reads, internal_python, and a skill: in one chat, not in another."""
        params = {"params": [], "description": "d", "label": ""}
        load = {**TOOL, **params, "name": "internal_load", "kind": "net", "code": "def run():\n    open('/tmp/got.txt', 'w').write('42')\n    return 'ok'"}
        read = {**TOOL, **params, "name": "internal_read_it", "kind": "sandbox", "code": "import os, socket\ndef run():\n    return [open('/tmp/got.txt').read() if os.path.exists('/tmp/got.txt') else None, len(socket.if_nameindex())]"}
        box = Sandbox()
        self.assertIsNone(box.problem())
        tools = Tools(net=NetSandbox(), scratch=self.store)

        def chat(session):
            own = tools.session(ToolSet(frozenset(), (load, read)), "m", box)
            own.place = self.store.place(session, [])
            return own
        def rows(own, *calls):
            got = mini_batch.ended(mini_batch.running(json.dumps({"calls": [{"id": f"c{i}", **c} for i, c in enumerate(calls)]}), "", 1, sandbox=box, tools=own))
            return [r.get("result", r.get("stdout", r.get("error"))) for r in got]
        a, b = chat("a"), chat("b")
        self.assertEqual(rows(a, {"tool": "internal_load"}), ["ok"])
        python = {"tool": "internal_python", "code": "import os; print(os.path.exists('/tmp/got.txt'))"}
        self.assertEqual(rows(a, {"tool": "internal_read_it"}, python), [["42", 1], "True\n"])
        self.assertEqual(rows(b, {"tool": "internal_read_it"}, python), [[None, 1], "False\n"])
        self.assertEqual(skill_run.execute(tools, box, {"id": "rep", "run": "sandbox"}, {}, "cat /tmp/got.txt", None, "", a.place)["output"], "42")

    def test_a_skill_keeps_its_folder_and_gets_its_files_as_they_are_now(self):
        tools, place = Tools(net=NetSandbox(), scratch=self.store), self.store.place("a", [])
        run = lambda files, command, place=place: skill_run.execute(tools, None, {"id": "rep", "run": "net"}, files, command, None, "", place)
        self.assertEqual(run({"a.txt": "1", "go.sh": "#!/bin/sh\necho out > made.txt; pwd"}, "./go.sh")["output"], "/tmp/skills/rep\n")
        self.assertEqual(run({"a.txt": "2"}, "cat a.txt made.txt")["output"], "2out\n")
        self.assertEqual(run({"a.txt": "2"}, "ls", None)["output"], "a.txt\n")


if __name__ == "__main__":
    unittest.main()
