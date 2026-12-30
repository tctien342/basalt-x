"""What a user attached, in the working folder (serve/uploads.py)."""
import base64
import os
import tempfile
import unittest

from serve import scratch, tool_env, uploads, workspace
from serve.api.responses import input_messages
from serve.frontend import _decode_param, anthropic_to_messages, openai_to_messages
from serve.models.qwen import Qwen
from serve.tests.test_magic_call import service
from serve.tests.test_thinking_batch import frame
from serve.tests.test_workspace import READY, Replies as Working

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
B64 = base64.b64encode(PNG).decode()


def data(raw: bytes, media: str) -> str:
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


def picture(name=None, raw=PNG):
    return {"type": "image_url", "image_url": {"url": data(raw, "image/png")}, **({"filename": name} if name else {})}


def paths(messages) -> tuple[list, dict]:
    msgs, _, _ = openai_to_messages({"messages": messages})
    return uploads.named(msgs, lambda: True)


class Named(unittest.TestCase):
    def test_each_file_gets_one_path_that_stays_and_the_message_says_it(self):
        text = {"type": "file", "file": {"filename": "../bán hàng.csv", "file_data": data(b"a,b\n", "text/csv")}}
        first = {"role": "user", "content": [picture("Ảnh nhà.jpg"), text, {"type": "text", "text": "look"}]}
        told, files = paths([first])
        self.assertEqual({p: f() for p, f in files.items()}, {"/tmp/upload/Ảnh_nhà.png": PNG, "/tmp/upload/bán_hàng.csv": b"a,b\n"})
        self.assertEqual(told[0][uploads.AFTER], ["[Attached here, and saved for your internal_ tools as: /tmp/upload/Ảnh_nhà.png, /tmp/upload/bán_hàng.csv]"])
        later, more = paths([first, {"role": "assistant", "content": "ok"}, {"role": "user", "content": [picture("Ảnh nhà.jpg", PNG + b"x"), picture("Ảnh nhà.jpg"), picture()]}])
        self.assertEqual(later[0], told[0])                       # or the prompt would be read again
        self.assertEqual(list(more), [*files, "/tmp/upload/Ảnh_nhà-2.png", "/tmp/upload/image-5.png"])

    def test_links_answers_and_tools_bring_none_and_untold_nothing_changes(self):
        plain = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}, {"role": "assistant", "content": [picture()]}]
        self.assertEqual(paths(plain)[1], {})
        msgs, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [picture()]}]})
        out, files = uploads.named(msgs, lambda: False)
        self.assertEqual((files, [len(m["content"]) for m in out], uploads.KEY in out[0]), ({}, [1], False))

    def test_the_messages_api(self):
        doc = {"type": "document", "title": "notes", "source": {"type": "text", "media_type": "text/plain", "data": "50%25 ü"}}
        msgs, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}, doc]}]})
        self.assertEqual({p: f() for p, f in uploads.named(msgs, lambda: True)[1].items()}, {"/tmp/upload/image-1.png": PNG, "/tmp/upload/notes.txt": "50%25 ü".encode()})

    def test_the_responses_api(self):
        parts = [{"type": "input_image", "image_url": data(PNG, "image/png")}, {"type": "input_file", "filename": "a.csv", "file_data": data(b"1,2", "text/csv")}]
        self.assertEqual(list(uploads.named(input_messages({"input": [{"role": "user", "content": parts}]}), lambda: True)[1]), ["/tmp/upload/image-1.png", "/tmp/upload/a.csv"])

    def test_a_file_for_the_folder_alone_is_no_text_and_keeps_its_own_path(self):
        alone = lambda path, raw: {"type": "file", "file": {"filename": path, "file_data": data(raw, "text/plain"), "in_prompt": False}}
        talk = [{"role": "user", "content": [alone("/tmp/site/a.html", b"one"), picture(), {"type": "text", "text": "fix"}]}, {"role": "user", "content": [alone("/tmp/site/a.html", b"two"), {"type": "text", "text": "again"}]}]
        told, files = paths(talk)
        self.assertEqual({p: f() for p, f in files.items()}, {"/tmp/site/a.html": b"two", "/tmp/upload/image-1.png": PNG})      # the newer one, and the numbers of the others stay
        self.assertEqual([m.get(uploads.AFTER) for m in told], [["[Attached here, and saved for your internal_ tools as: /tmp/upload/image-1.png]"], None])
        self.assertEqual((told[1]["content"], "one" in str(told)), ("again", False))
        flat = {"type": "input_file", "filename": "/tmp/b.html", "file_data": data(b"x", "text/html"), "in_prompt": False}
        got, files = uploads.named(input_messages({"input": [{"role": "user", "content": [flat, {"type": "input_text", "text": "fix"}]}]}), lambda: True)
        self.assertEqual((got[0]["content"], list(files)), ("fix", ["/tmp/b.html"]))
        with self.assertRaises(ValueError):
            paths([{"role": "user", "content": [alone("a.html", b"x")]}])

    def test_names_that_are_none(self):
        for name in ("", "..", "/", "$(rm -rf x)", "a" * 400 + ".png", "🙂" * 90, "x\n]y.png", None, 7):
            got = uploads._file_name(name, "image/png", 1)
            self.assertRegex(got, r"\A[\w][\w.\-]*\.png\Z")
            self.assertLess(len(got.encode()), 255)


class Turns(unittest.TestCase):
    def test_the_words_of_the_server_have_a_turn_or_go_to_the_user_never_to_the_model(self):
        svc, _ = service(["ok"])
        svc.dialect = Qwen()
        told = svc._told
        talk = [told({"role": "user", "content": "a"}, "[one]"), told({"role": "assistant", "content": "b"}, "[two]"), told({"role": "user", "content": [{"type": "text", "text": "c"}]}, "[three]"),
                {"role": "assistant", "content": "d", "tool_calls": []}, told({"role": "tool", "content": "e"}, "[four]"), told({"role": "assistant", "content": "f"}, "[five]")]
        svc.dialect.late_system = True
        self.assertEqual([(m["role"], m["content"]) for m in svc._server_turns(talk)], [("user", "a"), ("system", "[one]"), ("assistant", "b"), ("system", "[two]"), ("user", [{"type": "text", "text": "c"}]),
                         ("system", "[three]"), ("assistant", "d"), ("tool", "e"), ("system", "[four]"), ("assistant", "f")])
        svc.dialect.late_system = False
        got = svc._server_turns(talk)
        self.assertEqual([m["role"] for m in got], [m["role"] for m in talk])
        self.assertEqual([got[i]["content"] for i in (0, 1, 3, 5)], ["a\n\n[one]", "b", "d", "f"])
        self.assertEqual([p["text"] for p in got[2]["content"]], ["c", "\n\n[two]", "\n\n[three]"])
        self.assertIn("[four]", got[4]["content"])
        self.assertFalse(any(uploads.AFTER in m for m in got))


class Folder(unittest.TestCase):
    def test_every_folder_of_a_reply_gets_them_and_what_was_changed_stays(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as root:
            place = scratch.Scratch(root).place("s", [])
            place.back = {"/tmp/upload/a.txt": lambda: b"one"}
            for user in ("root", "nobody"):
                with place.using(user) as held:
                    self.assertEqual(open(held.path + "/upload/a.txt").read(), "one")
                    workspace.write(held.path, "/tmp/upload/a.txt", "two")
                with place.using(user) as held:
                    self.assertEqual(open(held.path + "/upload/a.txt").read(), "two")


@unittest.skipUnless(READY, "needs root and the jail")
class Reply(Working):
    def test_a_command_reads_the_file_itself_and_a_folder_outside_is_explained(self):
        client, engine = self.client(["Look.\n" + frame({"id": "a", "tool": workspace.BASH, "command": "wc -c < /tmp/upload/sales.csv; mkdir /image"}), "</think>\n\nSeven.",
                                      "Again.\n" + frame({"id": "b", "tool": workspace.BASH, "command": "cat /tmp/upload/sales.csv"}), "</think>\n\nThere."])
        client.messages[0]["content"] = [{"type": "file", "file": {"filename": "sales.csv", "file_data": data(b"a,b\r\n77", "text/csv")}}, {"type": "text", "text": "How long is it?"}]
        client.send()
        read = lambda i: client.svc.tok.decode(list(engine.requests[i][0]))
        self.assertIn("How long is it?<|im_end|>\n<|im_start|>system\n[Attached here, and saved for your internal_ tools as: /tmp/upload/sales.csv]<|im_end|>\n<|im_start|>assistant", read(0))
        self.assertIn('"output":"7\\n"', read(1))
        self.assertIn("only /tmp can be written here", read(1))
        client.svc.system_tools.scratch.clean(-1)               # hours later
        client.messages.append({"role": "user", "content": "show it"})
        client.send()
        self.assertEqual(read(2).count("saved for your internal_"), 1)
        self.assertIn("a,b\\r\\n77", read(3))

    def test_a_page_of_a_reply_is_patched_and_not_written_again(self):
        """As "Ask for a fix" on the console's chat sends it (ui/src/features/chat/attach.ts)."""
        pages = [f"<!doctype html>\n<p id=a></p>\n<script>{s}</script>" for s in ("b.x()", "a.x()", "a.y = 1")]
        path, block = "/tmp/upload/page-1a2b3c4d.html", "Here.\n\n```html\n" + pages[0] + "\n```"
        fix = lambda old, new: "Look.\n" + frame({"id": "e", "tool": workspace.EDIT, "path": path, "old": old, "new": new}, {"id": "s", "tool": workspace.SEND, "path": path})
        client, engine = self.client(["</think>\n\n" + block, fix("b.x()", "a.x()"), "Good.\n</think>\n\nMended.", fix("a.x()", "a.y = 1"), "Good.\n</think>\n\nNow it runs.", "</think>\n\nYou are welcome."])
        read = lambda i: client.svc.tok.decode(list(engine.requests[i][0]))

        def ask(page, why):
            said = f"Fix this page.\n\n[{path} holds the page you gave the user. {why}]"
            client.messages.append({"role": "user", "content": [{"type": "file", "file": {"filename": path, "file_data": data(page.encode(), "text/plain"), "in_prompt": False}}, {"type": "text", "text": said}]})
            client.send()
            return client.messages[-1]["content"]
        client.send()
        self.assertIn(f"Mended.\n\n📄 `{path}`\n\n```html\n{pages[1]}\n```", ask(pages[0], "b is not defined (line 3)"))
        self.assertEqual((read(1).count("<!doctype html>"), read(1).count("b.x()")), (1, 1))         # in the answer above, and there alone
        self.assertTrue(read(1).startswith(read(0)))
        client.svc.system_tools.scratch.clean(-1)               # hours later
        self.assertIn(f"\n{pages[2]}\n```", ask(pages[1], "a.x is not a function (line 3)"))       # the patched one was there, not the first
        self.assertTrue(read(3).startswith(read(2) + "Good.\n</think>\n\nMended."), read(3)[-1500:])     # all that the engine holds is found again
        client.messages.append({"role": "user", "content": "thanks"})
        client.send()
        self.assertTrue(read(5).startswith(read(4) + "Good.\n</think>\n\nNow it runs."), read(5)[-1500:])
        self.assertEqual(read(5).count("<!doctype html>"), 1)

    def test_python_alone_reads_it_too_and_has_no_folder_without_a_file(self):
        for attached in (True, False):
            client, engine = self.client(["Look.\n" + frame({"id": "a", "tool": "internal_python", "code": "import os\nprint(os.path.exists('/tmp/upload/a.csv'), 40 + 2)"}), "</think>\n\nYes."])
            client.svc.system_tools.save("workspace", {"default": False})
            if attached:
                client.messages[0]["content"] = [{"type": "file", "file": {"filename": "a.csv", "file_data": data(b"1", "text/csv")}}, {"type": "text", "text": "Is it there?"}]
            client.send()
            self.assertIn(f"{attached} 42", client.svc.tok.decode(list(engine.requests[1][0])))
            self.assertEqual("saved for your internal_" in client.svc.tok.decode(list(engine.requests[0][0])), attached)


for name in [n for n in dir(Working) if n.startswith("test")]:
    setattr(Reply, name, None)                                  # those run in test_workspace


class Env(unittest.TestCase):
    def test_a_folder_of_a_variable_lies_below_tmp_in_the_jail(self):
        for name, value, want in (("OMNI_IMAGE_DIR", "/image", "/tmp/image"), ("out_folder", "/a/b/", "/tmp/a/b"), ("X_DIR", "/tmp/x", "/tmp/x"), ("X_DIR", "/usr/share/fonts", "/usr/share/fonts"),
                                  ("X_DIR", "out", "out"), ("API_PATH", "/v1", "/v1"), ("REDIR", "/x", "/x"), ("X_DIR", "/", "/")):
            self.assertEqual(tool_env.in_jail(name, value), want)


class Python(unittest.TestCase):
    def test_a_boolean_as_python_writes_it(self):
        self.assertIs(_decode_param("True", {"type": "boolean"}), True)
        self.assertIs(_decode_param("False", {"type": ["boolean", "null"]}), False)
        self.assertEqual([_decode_param("True", s) for s in ({"type": "string"}, None, {"type": "integer"})], ["True"] * 3)


if __name__ == "__main__":
    unittest.main()
