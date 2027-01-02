"""The sandbox folder of a console conversation over HTTP (serve/api/folder.py): whose it is, that no name leads out of it, uploads that overwrite nothing, and what the panel is told."""
import contextlib
import http.client
import io
import json
import os
import threading
import time
import unittest
import zipfile
from unittest import mock

from serve import chats, file_view, scratch, tool_jobs
from serve.api import chats as chats_api
from serve.api import folder as api
from serve.sandbox import USER
from serve.server import serve
from serve.router import Router
from serve.tests.test_magic_call import made
from serve.tests.test_scratch import Base as Folders, said, user

A, B, FORK = "c-00000000000000aa", "c-00000000000000bb", "c-00000000000000ff"
ME = USER if os.geteuid() == 0 else ""
OWN = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}


class Base(Folders):
    def setUp(self):
        super().setUp()
        for target, name, value in ((api, "USER", ME), (scratch, "FREE", 0)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.svc, _ = made(["x"])
        self.svc.system_tools.scratch = self.store
        self.svc.chats = chats.Chats(os.path.join(os.path.dirname(self.root), "chats.sqlite"))

    def put(self, name, data=b"data", chat=A, at="/tmp"):
        body = io.BytesIO(data)
        return api.upload(self.svc, f"/v1/folder/{chat}/upload", {"name": [name], "path": [at]}, body.read, len(data))

    def state(self, chat=A):
        return api.get(self.svc, f"/v1/folder/{chat}", {})[1]

    def list(self, path="/tmp", chat=A):
        code, got = api.get(self.svc, f"/v1/folder/{chat}/list", {"path": [path]})
        return [e["name"] + "/" * e["dir"] for e in got["entries"]] if code == 200 else (code, got["error"]["message"])

    def read(self, path, chat=A):
        with api.sent(self.svc, f"/v1/folder/{chat}/file", {"path": path})() as (size, read):
            return read(size + 10)

    def root_of(self, chat=A):
        return self.store.of_chat(chat, ME)[1]


class Whose(Base):
    def test_the_page_s_chat_and_its_replies_have_one_folder(self):
        self.assertFalse(self.state()["exists"])
        self.assertEqual(self.put("a.txt")[1]["path"], "/tmp/a.txt")                        # before a word was said
        place = self.store.place(None, [user("hi")], A)
        with place.using(ME) as held:
            self.assertEqual(os.listdir(held.path), ["a.txt"])
        self.assertEqual(self.list(chat=B)[0], 404)
        self.put("b.txt", chat=B)
        self.assertEqual((self.list(), self.list(chat=B)), (["a.txt"], ["b.txt"]))
        again = self.store.place(None, [user("hi"), said("Hm"), user("what nobody noted")], A)
        self.assertEqual(again.known(), place.ident)

    def test_a_folder_that_a_reply_made_is_the_chat_s(self):
        place = self.store.place(None, [user("hi")], A)
        with place.using(ME) as held:
            open(held.path + "/made.txt", "w").close()
            self.assertTrue(self.state()["running"])
        self.assertEqual((self.list(), self.state()["running"]), (["made.txt"], False))

    def test_a_fork_has_the_folder_of_its_chat_in_its_replies_and_before(self):
        doc = {"rev": 0, "title": "t", "settings": {}, "messages": [user("hi"), {"role": "assistant", "content": "Hello"}]}
        self.svc.chats.save(A, doc)
        self.svc.chats.save(FORK, {**doc, "fork": {"main": A, "at": 2}})
        self.put("a.txt")
        self.assertEqual(self.list(chat=FORK), ["a.txt"])
        self.put("f.txt", chat=FORK)
        self.assertEqual(self.list(), ["a.txt", "f.txt"])
        self.assertEqual(self.list(chat=B)[0], 404)

    def test_to_look_keeps_nothing_alive(self):
        self.put("a.txt")
        self.now += scratch.IDLE_S + 1
        self.assertLess(self.state()["until"], self.now)
        self.store.clean()
        self.assertEqual((self.state()["exists"], self.list()[0]), (False, 404))


    def test_what_its_runs_use_is_told_to_this_chat_alone(self):
        self.put("a.txt")
        self.put("b.txt", chat=B)
        root, used = self.root_of(), {"now": None, "last": {"cpu": 1.0, "peak": 5, "seconds": 2.0}}
        with mock.patch.object(api.usage, "of", lambda folder: used if folder == root else None):
            self.assertEqual((self.state()["usage"], self.state(B)["usage"]), (used, None))
            with mock.patch.object(self.svc.chats, "main", lambda chat: A if chat == FORK else None):
                fork = self.state(FORK)
                self.assertEqual((fork["files"], fork["usage"]), (1, None))

    def test_the_newest_files_and_the_disk(self):
        for i, name in enumerate(("old.txt", "new.txt", "older.txt")):
            self.put(name, b"x" * (i + 1))
            os.utime(f"{self.root_of()}/{name}", (0, (50, 90, 10)[i]))
        got = self.state()
        self.assertEqual([(n["path"], n["size"]) for n in got["newest"]], [("/tmp/new.txt", 2), ("/tmp/old.txt", 1)])
        self.assertEqual(got["disk"]["most"], scratch.EACH)
        self.assertGreaterEqual(got["disk"]["used"], 6)


    def test_a_cleared_folder_is_told_until_there_is_a_new_one(self):
        self.assertIsNone(self.state()["cleared"])
        self.put("a.txt")
        self.now += scratch.IDLE_S + 1
        self.store.clean()
        got = self.state()
        self.assertEqual((got["exists"], got["cleared"], self.state(B)["cleared"]), (False, {"at": self.now, "why": "idle"}, None))
        with mock.patch.object(self.svc.chats, "main", lambda chat: A if chat == FORK else None):
            self.assertEqual(self.state(FORK)["cleared"]["why"], "idle")
        self.put("b.txt")
        self.assertEqual((self.state().get("cleared"), self.list()), (None, ["b.txt"]))

    def test_a_chat_that_is_deleted_takes_it_along(self):
        for chat in (A, B):
            self.svc.chats.save(chat, {"rev": 0, "title": "x", "settings": {}, "messages": [user("hi")]})
            self.put("a.txt", chat=chat)
        root = self.root_of()
        self.assertEqual(chats_api.post(self.svc, f"/v1/chats/{A}/delete", {})[0], 200)
        self.assertEqual((os.path.exists(root), self.list(chat=B)), (False, ["a.txt"]))


class Paths(Base):
    def test_no_name_leads_out(self):
        self.put("a.txt")
        self.put("secret.txt", b"of another chat", chat=B)
        root, other = self.root_of(), self.root_of(B)
        os.symlink(other, root + "/away")
        os.symlink(other + "/secret.txt", root + "/link.txt")
        os.symlink("/etc", root + "/etc")
        for path in ("/tmp/../" + os.path.basename(other) + "/secret.txt", "../x", "/etc/passwd", "/tmp/link.txt", "/tmp/away/secret.txt", "/tmp/etc/passwd", "a\0b", "/tmp", None, 7):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.read(path)
        for path in ("/tmp/..", "/tmp/away", "/etc", "/tmp/etc", "/tmp/none"):
            with self.subTest(list=path):
                self.assertEqual(self.list(path)[0], 400)
                self.assertEqual(self.put("x.txt", at=path)[0], 400)
        self.assertEqual(self.list(), ["a.txt"])                          # links are left out
        self.assertEqual(os.listdir(other), ["secret.txt"])
        self.assertEqual(api.get(self.svc, f"/v1/folder/{A}/list", {})[1]["left_out"], 3)
        for chat in ("..", "../x", "C-1", "a" * 50, ""):
            self.assertEqual(api.get(self.svc, f"/v1/folder/{chat}", {})[0], 404)

    def test_names_of_uploads_are_made_plain(self):
        got = [self.put(n)[1]["name"] for n in ("../../etc/passwd", "a b;rm.txt", "..", ".bashrc", "C:\\x\\y.csv", "Makefile")]
        self.assertEqual(got, ["passwd", "a_b_rm.txt", "file-1", "bashrc", "y.csv", "Makefile"])
        self.assertEqual(len(self.list()), 6)


class Uploads(Base):
    def test_a_name_that_is_taken_gets_a_number(self):
        names = [self.put("a.tar.gz", data)[1]["name"] for data in (b"1", b"2", b"3")]
        self.assertEqual(names, ["a.tar.gz", "a.tar-2.gz", "a.tar-3.gz"])
        self.assertEqual([self.read("/tmp/" + n) for n in names], [b"1", b"2", b"3"])
        os.symlink("/etc/passwd", self.root_of() + "/b.txt")
        self.assertEqual(self.put("b.txt")[1]["name"], "b-2.txt")
        if ME:
            self.assertNotEqual(os.stat(self.root_of() + "/a.tar.gz").st_uid, 0)

    def test_into_a_folder_and_not_where_attachments_go(self):
        self.put("a.txt")
        os.mkdir(self.root_of() + "/site")
        self.assertEqual(self.put("i.html", at="/tmp/site")[1]["path"], "/tmp/site/i.html")
        self.assertEqual((self.list(), self.list("/tmp/site")), (["site/", "a.txt"], ["i.html"]))
        self.assertEqual(self.put("x", at="/tmp/upload")[0], 400)

    def test_limits(self):
        with mock.patch.object(api, "UPLOAD_MAX", 3):
            self.assertIn("larger than", self.put("a.txt")[1]["error"]["message"])
        with mock.patch.object(scratch, "FREE", 1 << 60):
            self.assertIn("no room", self.put("a.txt")[1]["error"]["message"])
        self.assertFalse(self.state()["exists"])
        self.put("a.txt")
        with mock.patch.object(scratch, "EACH", 1 << 20):
            self.assertIn("would hold more", self.put("b.txt", b"x" * (1 << 20))[1]["error"]["message"])
        self.assertEqual(self.list(), ["a.txt"])
        short = api.upload(self.svc, f"/v1/folder/{A}/upload", {"name": ["c.txt"]}, io.BytesIO(b"12").read, 9)
        self.assertEqual((short[0], os.listdir(self.root_of())), (400, ["a.txt"]))            # no half file is left

    def test_many_entries_are_cut(self):
        self.put("a.txt")
        for i in range(8):
            open(f"{self.root_of()}/n{i}", "w").close()
        with mock.patch.object(api, "LISTED", 5), mock.patch.object(api, "COUNTED", 6):
            got = api.get(self.svc, f"/v1/folder/{A}/list", {})[1]
            self.assertEqual((len(got["entries"]), got["left_out"], self.state()["more"]), (5, 4, True))
        self.assertEqual((self.state()["files"], self.state()["bytes"], self.state()["more"]), (9, 4, False))


class Shown(Base):
    def test_the_text_of_an_office_file_and_a_changed_one_is_read_again(self):
        def docx(text):
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("word/document.xml", f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')
            return out.getvalue()
        self.put("a.docx", docx("first"))
        ask = lambda: api.post(self.svc, f"/v1/folder/{A}/text", {"path": "/tmp/a.docx"})       # noqa: E731
        self.assertIn("first", ask()[1]["text"])
        with open(self.root_of() + "/a.docx", "wb") as f:
            f.write(docx("second one"))
        self.assertIn("second one", ask()[1]["text"])
        self.assertEqual(api.post(self.svc, f"/v1/folder/{A}/text", {"path": "/tmp/../x"})[0], 400)
        self.assertEqual(api.post(self.svc, f"/v1/folder/{A}/page", {"path": "/tmp/a.docx", "page": 1})[0], 400)
        self.assertEqual(api.post(self.svc, f"/v1/folder/{B}/text", {"path": "/tmp/a.docx"})[0], 404)

    def test_the_network_of_the_alias_s_tools(self):
        for kinds, says in (([], None), (["sandbox"], False), (["sandbox", "net"], True)):
            with mock.patch.object(type(self.svc.system_tools), "chosen", lambda *_, k=kinds: mock.Mock(own=tuple({"name": "t", "kind": x} for x in k))):
                self.assertIs(self.state()["network"], says)

    def test_jobs(self):
        place, go = self.store.place(None, [user("hi")], A), threading.Event()
        jobs = tool_jobs.Jobs(self.svc.system_tools.jobs, place)

        def begin(result):
            def work():
                go.wait(5)
                if isinstance(result, Exception):
                    raise result
                return result
            return lambda stop: (work, time.monotonic() + 9, "failed", "late")
        made_ = [jobs.start(f"t{i}", {}, begin(r)) for i, r in enumerate(({"ok": 1}, {"error": "no"}, ValueError("bad")))]
        with place.using(ME):
            self.assertEqual([(j["tool"], j["state"]) for j in self.state()["jobs"]], [("t2", "running"), ("t1", "running"), ("t0", "running")])
        go.set()
        for job in made_:
            job.run.join(5)
        jobs.news()                                                         # the model has them: the page still sees how they ended
        self.assertEqual([j["state"] for j in self.state()["jobs"]], ["failed", "failed", "done"])
        go.clear()
        jobs.start("t3", {}, begin({}))
        jobs.left(True)
        self.assertEqual(self.state()["jobs"][0]["state"], "stopped")
        go.set()


class OverHttp(Base):
    def setUp(self):
        super().setUp()
        self.svc.api_key = None
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.router.stop)

    def ask(self, method, path, body=None, **heads):
        port = self.httpd.server_address[1]
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as line:
            line.request(method, path, body, {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin", **heads})
            got = line.getresponse()
            return got.status, got.headers, got.read()

    def test_up_and_down_again(self):
        raw = {"Content-Type": "application/octet-stream"}
        code, _, body = self.ask("POST", f"/v1/folder/{A}/upload?name=p.html&path=/tmp", b"<script>1</script>", **raw)
        self.assertEqual((code, json.loads(body)["path"]), (200, "/tmp/p.html"))
        code, heads, body = self.ask("POST", f"/v1/folder/{A}/file", json.dumps({"path": "/tmp/p.html"}), **{"Content-Type": "application/json"})
        self.assertEqual((code, body, heads["Content-Type"], heads["Content-Disposition"], heads["X-Content-Type-Options"]), (200, b"<script>1</script>", "application/octet-stream", "attachment", "nosniff"))
        self.assertEqual(self.ask("POST", f"/v1/folder/{A}/file", json.dumps({"path": "/tmp/none"}), **{"Content-Type": "application/json"})[0], 400)
        self.assertEqual(json.loads(self.ask("GET", f"/v1/folder/{A}")[2])["files"], 1)
        # another site's page, and a form
        evil = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
        self.assertEqual(self.ask("POST", f"/v1/folder/{A}/upload?name=x", b"1", **raw, **evil)[0], 403)
        self.assertEqual(self.ask("POST", f"/v1/folder/{A}/file", "{}", **{"Content-Type": "application/json"}, **evil)[0], 403)
        self.assertIn(self.ask("POST", f"/v1/folder/{A}/upload?name=x", b"1", **{"Content-Type": "text/plain"})[0], (403, 415))
        with mock.patch.object(api, "UPLOAD_MAX", 3):
            self.assertEqual(self.ask("POST", f"/v1/folder/{A}/upload?name=x", b"1234", **raw)[0], 400)

    def test_a_key_is_needed_where_there_is_one(self):
        with mock.patch.object(self.router.shared, "api_key", "k"):
            self.assertEqual([self.ask("GET", f"/v1/folder/{A}")[0], self.ask("POST", f"/v1/folder/{A}/file", "{}")[0]], [401, 401])
            self.assertEqual(self.ask("GET", f"/v1/folder/{A}", Authorization="Bearer k")[0], 200)


if __name__ == "__main__":
    unittest.main()
