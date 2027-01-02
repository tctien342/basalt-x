"""The working folder (serve/workspace.py): what is read, written and given to a user, that no path leads out of the folder, and a whole reply with it. Commands need root
and the installed jail."""
import base64
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch, scratch, tool_prompt, workspace
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.models.qwen import Qwen
from serve.sandbox import NetSandbox, Sandbox
from serve.magic_call import Runs
from serve.system_tools import Tools
from serve.tool_calls import Event, ToolCall
from serve.tests.test_magic_call import Client, service
from serve.tests.test_thinking_batch import CLIENT, frame

READY = NetSandbox().problem() is None and Sandbox().problem() is None
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 40
PAGE = "<!doctype html>\n<p>```hi```</p>\n"


class Base(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory(dir="/var/tmp")
        os.chmod(home.name, 0o711)
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.root = str(self.home / "work")
        os.mkdir(self.root)

    def refused(self, why, run, *args):
        with self.assertRaises(ValueError) as caught:
            run(*args)
        self.assertIn(why, str(caught.exception))


class Files(Base):
    def test_write_edit_read_and_list(self):
        workspace.write(self.root, "/tmp/site/index.html", PAGE)
        workspace.edit(self.root, "site/index.html", "hi", "hello")
        self.assertEqual(workspace.read(self.root, "/tmp/site/index.html")["text"], PAGE.replace("hi", "hello"))
        self.assertIn("0 times", workspace.edit(self.root, "site/index.html", "nope", "x")["error"])
        self.assertIn("2 times", workspace.edit(self.root, "site/index.html", "```", "x")["error"])
        self.assertEqual(workspace.read(self.root, "/tmp")["entries"], ["site/"])
        self.assertEqual(os.listdir(self.root + "/site"), ["index.html"])          # nothing of the writing is left
        workspace.write(self.root, "run.sh", "#!/bin/sh\n")
        workspace.edit(self.root, "run.sh", "sh\n", "sh\nls\n")
        self.assertTrue(os.access(self.root + "/run.sh", os.X_OK))

    def test_an_edit_that_does_not_fit_says_where_it_would(self):
        body = "import os\n\ndef first(a):\n    return a + 1\n\ndef second(a):\n    return a + 1\n"
        workspace.write(self.root, "a.py", body)
        row = workspace.edit(self.root, "a.py", "return a + 1", "return a")
        self.assertEqual(row["lines"], [4, 7])
        row = workspace.edit(self.root, "a.py", "def second(a, b):\n  return a + 1", "x")        # another indent and another word
        self.assertEqual((row["line"], row["there"]), (6, "def second(a):\n    return a + 1"))
        workspace.edit(self.root, "a.py", row["there"], "def second(a):\n    return a")
        self.assertEqual(workspace.read(self.root, "a.py")["text"], body[:-5] + "\n")
        row = workspace.edit(self.root, "a.py", "#### 0123456789 ####", "x")
        self.assertNotIn("there", row)
        self.assertEqual(workspace.read(self.root, "a.py")["text"], body[:-5] + "\n")            # a refused edit changes nothing

    def test_a_long_text_is_read_in_parts_that_cut_no_character(self):
        text = "ộ" * 20_000
        workspace.write(self.root, "a.txt", text)
        got, at = "", 0
        while at is not None:
            row = workspace.read(self.root, "a.txt", at)
            got, at = got + row["text"], row.get("next_offset")
        self.assertEqual(got, text)

    def test_no_path_leads_out(self):
        (self.home / "secret").write_text("s")
        os.symlink(self.home / "secret", self.root + "/link")
        os.symlink(self.home, self.root + "/up")
        os.mkfifo(self.root + "/pipe")
        for path, why in (("link", "link"), ("up/secret", "link"), ("up", "link"), ("../secret", ".."), ("/etc/passwd", "only what lies in /tmp"), ("pipe", "no regular file"), ("none", "there is no")):
            self.refused(why, workspace.read, self.root, path)
            self.refused(why, workspace.send, self.root, path, {})
        self.refused("link", workspace.write, self.root, "up/new", "x")
        self.refused("link", workspace.edit, self.root, "link", "s", "x")
        workspace.write(self.root, "link", "mine")                                 # takes the place of the link, not of what it names
        self.assertEqual((self.home / "secret").read_text(), "s")

    def test_a_picture_is_seen_and_other_bytes_are_not_text(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("needs Pillow")
        Image.new("RGB", (3000, 1000), "red").save(self.root + "/a.webp")
        row = workspace.read(self.root, "a.webp")
        with Image.open(__import__("io").BytesIO(row["images"][0])) as im:
            self.assertEqual((row["size"], im.size), ([3000, 1000], (1536, 512)))
        self.refused("cannot see", workspace.read, self.root, "a.webp", 0, False)
        Path(self.root, "b.png").write_bytes(PNG)
        self.refused("as a picture", workspace.read, self.root, "b.png")
        Path(self.root, "c.bin").write_bytes(b"a\0b")
        self.refused("no text", workspace.read, self.root, "c.bin")

    def test_what_a_user_is_given_and_what_the_model_reads_of_it(self):
        given = {}

        def send(path, data):
            Path(self.root, path).write_bytes(data)
            return workspace.send(self.root, path, given)
        row, page = send("page.html", PAGE.encode())
        self.assertEqual(page, "📄 `/tmp/page.html`\n\n````html\n" + PAGE + "````")
        self.assertNotIn("doctype", json.dumps(row))
        _, picture = send("a [b].png", PNG)
        self.assertRegex(picture, r"^!\[/tmp/a _b_\.png\]\(data:image/png;base64,[\w+/=]+\)$")
        for path, data in (("a.zip", b"PK\3\4\0"), ("big.py", b"x" * (workspace.SHOWN_BYTES + 1)), ("bad.py", b"\xff\xfe")):
            self.refused("only a picture or a text", send, path, data)
        answer = {"role": "assistant", "content": f"Here.\n\n{page}\n\n{picture}\n"}
        (got,), files = workspace.seen([answer], given)
        self.assertEqual((got["content"], got[workspace.AFTER]), ("Here.", ["[The user was shown, below your last answer: /tmp/a _b_.png, /tmp/page.html. What is in /tmp is still there.]"]))
        copied = "[the picture /tmp/x.png was shown to the user here; it is in your working folder]"           # the model's own, of before 2026-12-29
        self.assertEqual(workspace.seen([{"role": "assistant", "content": f"A.\n\n{copied}\n\nB.\n\n{copied}\n\n{picture}"}], {})[0][0]["content"], "A.\n\nB.")
        plain = [{"role": "assistant", "content": "  Kept as it is.\n\n\n"}]
        self.assertEqual(workspace.seen(plain, {})[0], plain)
        self.assertEqual(files, {"/tmp/page.html": PAGE.encode(), "/tmp/a _b_.png": PNG})
        changed = {**answer, "content": page.replace("hi", "my own")}
        kept = str(Path(self.root) / "k.sqlite")
        for key in given:
            workspace.Given(Runs(kept))[key] = None
        self.assertEqual(workspace.seen([answer], workspace.Given(Runs(kept)))[0][0], got)       # the server started again
        self.assertEqual(workspace.seen([changed], given), ([changed], {}))                      # the user changed it: the model reads it
        self.assertEqual(workspace.seen([{"role": "user", "content": page}], given)[0][0]["content"], page)
        self.assertNotIn("base64", str(workspace.seen([{"role": "user", "content": [{"type": "text", "text": "ASSISTANT: " + picture}]}], {})[0]))

    def test_a_diagram_and_a_chart_are_drawn_from_their_files(self):
        self.assertEqual([workspace._language(n) for n in ("a.mmd", "a.mermaid", "a.chart", "a.html", "a.bin")], ["mermaid", "mermaid", "chart", "html", "text"])

    def test_a_picture_goes_out_as_it_is_up_to_the_most(self):
        big = PNG + b"\1" * (3 << 20)
        Path(self.root, "n.png").write_bytes(big)
        _, text = workspace.send(self.root, "n.png", {})
        self.assertEqual(base64.b64decode(text.split("base64,")[1][:-1]), big)
        with mock.patch.object(workspace, "SHOWN_PICTURE", 1 << 20):
            self.refused("at most 1 MiB", workspace.send, self.root, "n.png", {})

    def test_what_is_missing_is_brought_back_and_what_is_there_stays(self):
        workspace.write(self.root, "b.txt", "newer")
        workspace.bring_back(self.root, {"/tmp/site/a.html": b"a", "/tmp/b.txt": b"old", "/tmp/../x": b"no"})
        self.assertEqual((workspace.read(self.root, "site/a.html")["text"], workspace.read(self.root, "b.txt")["text"], os.listdir(self.home)), ("a", "newer", ["work"]))


class Prompt(unittest.TestCase):
    def test_off_until_it_is_switched_on_and_the_network_apart(self):
        tools = Tools(scratch=mock.Mock(), net=mock.Mock(problem=lambda: None))
        said = lambda **on: tool_prompt.helper(tools.chosen({"tools": on}, object()), True, False)
        self.assertNotIn(workspace.BASH, json.dumps(said()))
        self.assertNotIn(workspace.BASH, json.dumps(said(workspace_net=True)))
        text, tool = said(workspace=True)
        self.assertIn("without a network", text)
        fields = tool["parameters"]["properties"]["calls"]["items"]["properties"]
        self.assertEqual({*workspace.NAMES} - set(fields["tool"]["enum"]), set())
        self.assertLessEqual({"command", "path", "text", "old", "new", "offset", "timeout_s"}, set(fields))
        self.assertIn("local network", said(workspace=True, workspace_net=True)[0])


@unittest.skipUnless(READY, "needs root and the jail")
class Replies(Base):
    def client(self, scripts):
        svc, engine = service(scripts)
        svc.dialect = Qwen()
        svc.template = svc.dialect.template(svc.template.source)            # as serve/server.py does it: the template says whether it takes system turns inside
        svc.mini_sandbox = Sandbox()
        svc.system_tools = Tools(scratch=scratch.Scratch(tempfile.mkdtemp(dir=self.home)), net=NetSandbox())
        svc.system_tools.save("workspace", {"default": True})
        return Client(svc), engine

    def test_a_page_is_drafted_checked_and_given_in_one_reply(self):
        client, engine = self.client(["Draft.\n" + frame({"id": "w", "tool": workspace.WRITE, "path": "/tmp/p.html", "text": PAGE}, {"id": "e", "tool": workspace.EDIT, "path": "/tmp/p.html", "old": "hi", "new": "yo"},
                                                         {"id": "b", "tool": workspace.BASH, "command": "pwd; sleep 0.3; grep -c yo p.html"}, {"id": "s", "tool": workspace.SEND, "path": "p.html"}),
                                      "Good.\n</think>\n\nHere it is.", "Again.\n" + frame({"id": "r", "tool": workspace.READ, "path": "/tmp"}), "</think>\n\nStill there.",
                                      "Hm.\n" + frame({"id": "r", "tool": workspace.READ, "path": "p.html"}), "</think>\n\nDone."])
        client.send()
        answer = client.messages[-1]["content"]
        self.assertEqual(answer.rstrip(), "Here it is.\n\n📄 `/tmp/p.html`\n\n````html\n" + PAGE.replace("hi", "yo") + "````")
        self.assertIn("/tmp\\n1\\n", client.svc.tok.decode(engine.requests[1][0]))      # in their order: the edit was there when the command ran
        client.messages.append({"role": "user", "content": "and now?"})
        client.send()
        prompt = client.svc.tok.decode(engine.requests[3][0])
        self.assertIn("p.html (", prompt)                    # the next request found the folder
        self.assertIn("Here it is.<|im_end|>\n<|im_start|>system\n[The user was shown, below your last answer: /tmp/p.html. What is in /tmp is still there.]<|im_end|>\n<|im_start|>user\nand now?", prompt)
        self.assertTrue(prompt.startswith(client.svc.tok.decode(list(engine.requests[1][0]))))                # all that the engine holds is found again
        self.assertNotIn("📄", prompt)
        self.assertEqual(prompt.count("doctype"), 1)          # in the call that wrote it, which the engine still holds
        client.svc.system_tools.scratch.clean(-1)                                # hours later: the folder is gone, the client still has the answer
        client.messages.append({"role": "user", "content": "change it"})
        client.send()
        self.assertIn("doctype", client.svc.tok.decode(engine.requests[-1][0]))

    def test_a_request_of_the_console_has_the_folder_that_its_alias_has_not(self):
        path = "/tmp/upload/page-0a1b2c3d.html"
        edit = "Change it.\n" + frame({"id": "e", "tool": workspace.EDIT, "path": path, "old": "hi", "new": "yo"}, {"id": "n", "tool": workspace.BASH, "command": "ls /sys/class/net | wc -l"}, {"id": "s", "tool": workspace.SEND, "path": path})
        client, engine = self.client([edit, "</think>\n\nDone.", "</think>\n\nNo tools."])
        svc = client.svc
        svc.system_tools.save("workspace", {"default": False})
        ask = {"type": "file", "file": {"filename": path, "file_data": "data:text/plain;base64," + base64.b64encode(PAGE.encode()).decode(), "in_prompt": False}}
        client.messages = [{"role": "user", "content": [ask, {"type": "text", "text": "Say yo"}]}]
        svc.takes_chat_template({"console": True, "working_folder": True})
        self.assertEqual([svc.has_folder(svc.model), svc.has_folder(svc.model, asked=True)], [False, True])
        client.send()
        self.assertEqual(client.messages[-1]["content"], "Done.\n\n📄 `" + path + "`\n\n````html\n" + PAGE.replace("hi", "yo") + "````\n")
        self.assertIn("without a network", svc.tok.decode(engine.requests[0][0]))
        svc.takes_chat_template({"console": True})               # the next request says nothing: as the alias has it
        client.messages = [{"role": "user", "content": "Hello"}]
        client.send()
        self.assertNotIn(workspace.EDIT, svc.tok.decode(engine.requests[-1][0]))
        svc.system_tools.save("workspace", {"enabled": False})   # the owner has switched the tool off for everybody
        svc.takes_chat_template({"console": True, "working_folder": True})
        self.assertFalse(svc.has_folder(svc.model, asked=True))
        self.assertNotIn(workspace.EDIT, [t["name"] for t in svc.system_tools.chosen(svc._alias_meta(), svc.mini_sandbox).own])

    def test_a_path_of_the_user_s_machine_is_answered_with_the_way_there(self):
        client, engine = self.client(["Go.\n" + frame({"id": "b", "tool": workspace.BASH, "command": "cat /home/me/shop/a.py"}, {"id": "r", "tool": workspace.READ, "path": "/home/me/shop/a.py"},
                                                         {"id": "c", "tool": workspace.BASH, "command": "cat none.py"}), "</think>\n\nDone."])
        client.send()
        self.assertEqual(client.svc.tok.decode(engine.requests[1][0]).count(workspace.ELSEWHERE), 2)

    def test_a_main_py_of_the_model_is_its_own(self):
        client, engine = self.client(["Go.\n" + frame({"id": "w", "tool": workspace.WRITE, "path": "main.py", "text": "print('mine')"}, {"id": "b", "tool": workspace.BASH, "command": "python main.py; ls"}), "</think>\n\nDone."])
        client.send()
        self.assertIn('"output":"mine\\nmain.py\\n"', client.svc.tok.decode(engine.requests[1][0]).replace('": ', '":'))

    def test_a_grammar_of_the_tools_alone_does_not_fix_the_answer(self):
        for spec, fixed in (({"kind": "tools", "tools": []}, False), ({"kind": "json_object", "tools": []}, True), (None, False)):
            client, engine = self.client(["Go.\n" + frame({"id": "w", "tool": workspace.WRITE, "path": "a.py", "text": "x = 1"}, {"id": "s", "tool": workspace.SEND, "path": "a.py"}), "</think>\n\n{}"])
            ids, thinking, cap = client.svc.prepare(client.messages, None, {}, 2048, mini=True)
            list(client.svc.run(ids, thinking, None, cap, {GRAMMAR_KEY: spec} if spec else {}, threading.Event()))
            self.assertEqual("a fixed form" in client.svc.tok.decode(engine.requests[1][0]), fixed, spec)

    def test_a_streamed_call_names_the_conversation(self):
        store = scratch.Scratch(str(self.home / "s"))
        asked, call = [{"role": "user", "content": "go"}], ToolCall("bash", {}, "call_1")
        place = store.place(None, asked)
        place.ident = place._find()
        list(place.following(e for e in [("event", Event("content", "Look")), ("event", Event("tool_start", call=call)), ("event", Event("tool_args", "{}", call=call)), ("done", {})]))
        again = store.place(None, [*asked, {"role": "assistant", "content": "Look", "tool_calls": [{"function": {"name": "bash"}}]}, {"role": "tool", "content": "x"}, {"role": "user", "content": "on"}])
        self.assertEqual(again._find(), place.ident)
        other = store.place(None, asked)                    # another chat that says the same and never used a folder
        list(other.following(e for e in [("event", Event("content", "Look")), ("event", Event("tool_start", call=call)), ("done", {})]))
        self.assertNotEqual(store.place(None, again.messages)._find(), place.ident)

    def test_a_file_goes_out_before_the_client_s_own_tool(self):
        client, _ = self.client(["Go.\n" + frame({"id": "w", "tool": workspace.WRITE, "path": "a.py", "text": "x"}, {"id": "s", "tool": workspace.SEND, "path": "a.py"}), "</think>\n\n" + CLIENT])
        calls = client.send()
        self.assertEqual(len(calls), 0 if not calls else 1)
        self.assertIn("```python\nx\n```", client.messages[-1]["content"])

    def test_a_picture_reaches_a_model_that_had_none(self):
        client, engine = self.client(["Look.\n" + frame({"id": "r", "tool": workspace.READ, "path": "a.png"}), "</think>\n\nRed."])
        client.svc.system_tools.sees = lambda: True
        rows = Path(self.home, "rows")
        rows.write_bytes(b"")
        seen = []
        client.svc.more_pictures = lambda old, new: (seen.append((old, new)), (rows, [7, 7]))[1]
        with mock.patch.object(workspace, "read", lambda *_: {"path": "a.png", "images": [PNG]}):
            client.send()
        self.assertEqual((seen, client.messages[-1]["content"]), ([([], [PNG])], "Red."))
        self.assertFalse(rows.exists())

    def test_commands_reach_a_network_only_with_its_switch(self):
        store = scratch.Scratch(str(self.home / "s"))
        tools = Tools(scratch=store, net=NetSandbox())
        count = {}
        for net in (False, True):
            s = tools.session(tools.chosen({"tools": {"workspace": True, "workspace_net": net}}, Sandbox()), "m", Sandbox())
            s.place = store.place(str(net), [])
            work = s.start(workspace.BASH, {"command": "ls /sys/class/net 2>/dev/null | wc -l; python3 -c 'import socket; print(len(socket.if_nameindex()))'"}, 0, threading.Event())[0]
            count[net] = int(work()["result"]["output"].split()[-1])
        self.assertEqual(count[False], 1)
        self.assertGreater(count[True], 1)


if __name__ == "__main__":
    unittest.main()
