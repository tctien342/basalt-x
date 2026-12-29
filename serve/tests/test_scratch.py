"""serve/scratch.py: which conversation gets which folder, when one goes, and that a jail and a skill find in it what an earlier run left. The runs need root and the installed jail."""
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from serve import mini_batch, scratch, skill_run
from serve.sandbox import USER, NetSandbox, Sandbox
from serve.system_tools import KEEPS, LIMITS, Tools
from serve.tool_prompt import ToolSet
from serve.tests.test_magic_call import Client, call, made

TOOL = {**KEEPS, **dict.fromkeys(LIMITS)}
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

    def folder(self, messages, reply=None, session=None, who=None):
        """The folder that a request gets; `reply`: (text, *tools called) it ends with."""
        place = self.store.place(session, messages)
        with place.using(who or (USER if os.geteuid() == 0 else ""), None) as held:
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
                with place.using(USER if os.geteuid() == 0 else "", stop) as held:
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


class Goes(Base):
    def test_unused_for_long_too_much_in_all_and_at_the_start(self):
        a = self.folder([user("a")], ("A",))
        self.now += scratch.IDLE_S - 1
        b = self.folder([user("b")], ("B",))
        self.now += 2
        self.store.clean()
        self.assertEqual((os.path.exists(a), os.path.exists(b), len(self.store.keys)), (False, True, 1))
        self.store.folders[os.path.basename(b).split("-")[0]]["bytes"] = scratch.ALL + 1
        c = self.folder([user("c")])
        self.assertEqual((os.path.exists(b), os.path.exists(c)), (False, True))
        scratch.Scratch(self.root)
        self.assertFalse(os.path.exists(c))

    def test_one_in_use_stays_and_one_that_grew_too_large_is_emptied(self):
        place = self.store.place("s", [])
        with place.using(USER if os.geteuid() == 0 else "", None) as held:
            self.now += 2 * scratch.IDLE_S
            self.store.clean(0)
            self.assertTrue(os.path.exists(held.path))
            most, scratch.EACH = scratch.EACH, 1
            self.addCleanup(setattr, scratch, "EACH", most)
        self.assertIn("emptied", held.note)
        self.assertFalse(os.path.exists(held.path))

    def test_a_full_disk_keeps_nothing_and_ends_what_runs(self):
        self.store.free = lambda: 0
        with self.store.place("s", []).using("", None) as held:
            self.assertIsNone(held.path)
        space = [scratch.FREE, scratch.FREE]
        self.store.free = lambda: space.pop() if space else 0
        with self.store.place("s", []).using(USER if os.geteuid() == 0 else "", threading.Event()) as held:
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
