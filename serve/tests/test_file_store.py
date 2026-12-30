"""Files for a user in a bucket (serve/file_store.py, serve/workspace.py `send`): the signatures against the examples in Amazon's documents, a made-up server, and what the model and
the client get, in a chat program and in a terminal."""
import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import re
import shutil
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

from serve import file_store, workspace
from serve.api import tools as api
from serve.system_tools import Tools

ACCESS, SECRET, DAY = "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "20130524T000000Z"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 40


class Bucket(http.server.BaseHTTPRequestHandler):
    """Takes what is signed right, by the same functions that the examples of the documents hold to."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def say(self, status, body=b""):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_one(self):
        srv, at = self.server, urlsplit(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        by_link = self.command == "GET" and not self.headers["Authorization"]
        if by_link and not at.query.startswith(("X-Amz", "response")):        # nobody signed it
            if not srv.open or at.query and not srv.lists:
                return self.say(403, b"<Error><Code>AccessDenied</Code></Error>")
            return self.say(200, b"" if at.query else srv.held[at.path]) if at.query or at.path in srv.held else self.say(404)
        if by_link:
            q = {k: v[0] for k, v in parse_qs(at.query).items()}
            more = {k: v for k, v in q.items() if not k.startswith("X-Amz")}
            right = q and file_store.signed_link(f"http://{self.headers['Host']}", unquote(at.path), ACCESS, SECRET, "us-east-1", int(q["X-Amz-Expires"]), q["X-Amz-Date"], more).endswith(self.path)
        else:
            more = {k: self.headers[k] for k in ("content-type", "content-disposition") if self.headers[k]} if self.command == "PUT" else {}
            srv.saved_as = self.headers["Content-Disposition"]
            want = file_store.signed_headers(self.command, self.headers["Host"], at.path, ACCESS, SECRET, "us-east-1", hashlib.sha256(body).hexdigest(), self.headers["x-amz-date"], more)
            right = self.headers["Authorization"] == want["Authorization"]
        if not right:
            return self.say(403, b"<Error><Code>SignatureDoesNotMatch</Code><Message>no</Message></Error>")
        if not at.path.startswith("/files/"):
            return self.say(404, b"<Error><Code>NoSuchBucket</Code><Message>The bucket does not exist</Message></Error>")
        if self.command == "PUT":
            srv.held[at.path] = body
            return self.say(200)
        if self.command == "DELETE":
            srv.held.pop(at.path, None)
            return self.say(204)
        return self.say(200, srv.held[at.path]) if at.path in srv.held else self.say(404)
    do_GET = do_PUT = do_DELETE = handle_one


class Signatures(unittest.TestCase):
    """docs.aws.amazon.com/AmazonS3/latest/API: sigv4-query-string-auth and sig-v4-header-based-auth."""

    def test_a_link(self):
        link = file_store.signed_link("https://examplebucket.s3.amazonaws.com", "/test.txt", ACCESS, SECRET, "us-east-1", 86400, DAY)
        self.assertTrue(link.endswith("X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"), link)

    def test_a_request(self):
        got = file_store.signed_headers("PUT", "examplebucket.s3.amazonaws.com", "/test%24file.text", ACCESS, SECRET, "us-east-1", hashlib.sha256(b"Welcome to Amazon S3.").hexdigest(), DAY,
                                        {"date": "Fri, 24 May 2013 00:00:00 GMT", "x-amz-storage-class": "REDUCED_REDUNDANCY"})
        self.assertTrue(got["Authorization"].endswith("98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"), got)


class Store(unittest.TestCase):
    def setUp(self):
        self.far = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Bucket)
        self.far.held, self.far.open, self.far.lists = {}, False, False
        self.far.handle_error = lambda *_: None                 # a reader that leaves early
        threading.Thread(target=self.far.serve_forever, daemon=True).start()
        self.addCleanup(self.far.server_close)
        self.addCleanup(self.far.shutdown)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path, self.root = home.name + "/s.tools.sqlite", home.name + "/work"
        os.mkdir(self.root)
        self.tools = Tools(self.path)
        self.svc = SimpleNamespace(system_tools=self.tools)
        for name, value in (("S3_KEY", ACCESS), ("S3_SECRET", SECRET)):
            self.tools.set_variable({"name": name, "value": value})
        self.doc = {"endpoint": f"http://127.0.0.1:{self.far.server_address[1]}", "bucket": "files", "prefix": "basalt/out", "access": "S3_KEY", "secret": "S3_SECRET"}

    def post(self, path="", **body):
        return api.change(self.svc, "POST", "/v1/tools/storage" + path, body)

    def send(self, name, data, **how):
        Path(self.root, name).write_bytes(data)
        return workspace.send(self.root, name, {}, self.tools.hide, self.tools.files if self.tools.files.ready() else None, **how)

    def held(self, text):
        link = re.search(r"\]\((http[^)]+)\)", text)[1]
        with urllib.request.urlopen(link, timeout=10) as got:
            return link, got.read()

    def test_settings_are_tried_before_they_are_kept(self):
        self.assertFalse(self.tools.files.ready())
        code, got = self.post(**{**self.doc, "bucket": "nope"})
        self.assertEqual((code, "NoSuchBucket" in got["error"]["message"]), (502, True))
        self.assertIsNone(api.get(self.svc, "/v1/tools/storage", {})[1]["storage"])
        code, got = self.post(**self.doc)
        self.assertEqual((code, got["tried"], self.far.held), (200, {"link": True, "why": None, "deleted": True, "listed": False}, {}))
        self.assertNotIn(SECRET, json.dumps(got))
        self.assertTrue(Tools(self.path).files.ready())                              # it stays over a restart
        self.assertEqual([u["kind"] for u in api.get(self.svc, "/v1/tools/env", {})[1]["entries"][0]["used_by"]], ["storage"])
        code, got = self.post(**{**self.doc, "public": "http://127.0.0.1:9"})         # the users' address need not work from here
        self.assertEqual((code, got["tried"]["link"]), (200, False))
        self.assertEqual(self.post("/test")[0], 200)
        self.tools.set_variable({"name": "S3_SECRET", "value": "another-secret"})
        code, got = self.post("/test")
        self.assertEqual((code, "SignatureDoesNotMatch" in got["error"]["message"]), (502, True))
        self.tools.drop_variable({"name": "S3_SECRET"})
        self.assertEqual((self.tools.files.ready(), api.get(self.svc, "/v1/tools/storage", {})[1]["storage"]["missing"]), (False, ["S3_SECRET"]))
        self.assertIsNone(self.post(endpoint=None)[1]["storage"])

    def test_what_is_refused(self):
        for bad in ({"endpoint": "ftp://a"}, {"endpoint": "http://a/path"}, {"endpoint": "http://u:p@a"}, {"endpoint": "http://a\r\nX: 1"}, {"bucket": "A"}, {"bucket": "../x"}, {"days": 8}, {"days": -1}, {"days": False}, {"days": True}, {"prefix": "../a"},
                    {"access": "NOPE"}, {"secret": ""}, {"region": "a b"}, {"extra": 1}, {"public": None}):
            self.assertEqual(self.post(**{**self.doc, **bad})[0], 400, bad)

    def test_a_chat_program_gets_pictures_and_texts_as_such_and_the_rest_as_a_link(self):
        with self.assertRaisesRegex(ValueError, "no file storage is set up"):
            self.send("a.zip", b"PK\0\1")
        self.post(**self.doc)
        self.assertIn("data:image/png", self.send("a.png", PNG)[1])
        self.assertIn("```python", self.send("a.py", b"print(1)\n")[1])
        row, text = self.send("b\u00e1o c\u00e1o [1].zip", b"PK\0\1")
        link, body = self.held(text)
        self.assertEqual(body, b"PK\0\1")
        self.assertTrue(text.startswith("\U0001f4ce [b\u00e1o c\u00e1o _1_.zip]("), text)
        self.assertIn("filename%2A%3DUTF-8%27%27b%25C3%25A1o", link)
        self.assertNotIn("link", row)                                               # the model need not read it
        self.assertEqual(self.held(self.send("long.txt", b"line\n" * 100_000)[1])[1], b"line\n" * 100_000)
        (told,), files = workspace.seen([{"role": "assistant", "content": "Here.\n\n" + text + "\n"}], {})
        self.assertEqual((told["content"], told[workspace.AFTER], files), ("Here.", ["[The user was shown, below your last answer: b\u00e1o c\u00e1o _1_.zip (as a link).]"], {}))

    def test_links_that_never_end(self):
        """A plain link: the bucket must let anybody read a file, and the owner hears when it lists them too."""
        doc = {**self.doc, "days": 0}
        code, got = self.post(**doc)
        self.assertEqual((code, "GetObject" in got["errors"]["days"], self.far.held, self.tools.files.ready()), (400, True, {}, False))
        self.far.open = True
        self.assertEqual(self.post(**doc)[1]["tried"], {"link": True, "why": None, "deleted": True, "listed": False})
        self.far.lists = True
        self.assertTrue(self.post("/test")[1]["tried"]["listed"])
        _, text = self.send("b\u00e1o c\u00e1o.zip", b"PK\0\1")
        link, body = self.held(text)
        self.assertEqual((body, "?" in link, self.far.saved_as), (b"PK\0\1", False, "attachment; filename*=UTF-8''b%C3%A1o%20c%C3%A1o.zip"))
        self.assertTrue(text.endswith("the link does not end)"), text)
        (told,), _ = workspace.seen([{"role": "assistant", "content": "Here.\n\n" + text + "\n"}], {})
        self.assertEqual((told["content"], len(told[workspace.AFTER])), ("Here.", 1))
        plain = "See [the page](https://example.com/20261229/x)."                    # a link of the model's own stays
        self.assertEqual(workspace.seen([{"role": "assistant", "content": plain}], {})[0][0]["content"], plain)

    def test_a_terminal_gets_a_link_for_everything_and_the_model_too(self):
        self.assertIn("```python", self.send("a.py", b"print(1)\n", terminal=True)[1])
        with self.assertRaisesRegex(ValueError, "terminal"):
            self.send("a.png", PNG, terminal=True)
        self.post(**self.doc)
        for name, data in (("a.png", PNG), ("a.py", b"print(1)\n")):
            row, text = self.send(name, data, terminal=True)
            link, body = self.held(text)
            self.assertEqual((body, row["link"]), (data, link))

    def test_a_key_does_not_go_out_in_a_text(self):
        self.post(**self.doc)
        self.assertEqual(self.held(self.send("c.env", b"KEY=" + SECRET.encode() + b"\n", terminal=True)[1])[1], b"KEY=[S3_SECRET hidden]\n")

    def test_a_client_with_tools_of_unknown_names_gets_a_picture_by_a_link(self):
        """A chat program shows it, a harness that nobody has heard of prints one line; a text stays in the answer."""
        self.assertIn("](data:image/png;base64,", self.send("a.png", PNG, agent=True)[1])       # no storage: as before
        self.post(**self.doc)
        row, text = self.send("a.png", PNG, agent=True)
        self.assertTrue(text.startswith("![a.png](http") and row["link"] in text and "base64" not in text)
        self.assertIn("```python", self.send("a.py", b"print(1)\n", agent=True)[1])
        self.assertIn("](data:image/png;base64,", self.send("a.png", PNG)[1])
        got, _ = workspace.seen([{"role": "assistant", "content": text}], {})
        self.assertNotIn("X-Amz", got[0]["content"])

    def test_the_consoles_chat_gets_a_picture_by_a_lasting_link_and_the_folder_gets_it_back(self):
        out = __import__("io").BytesIO()
        __import__("PIL.Image").Image.new("RGB", (30, 20)).save(out, "PNG")
        png = out.getvalue()
        self.assertIn("](data:image/png;base64,", self.send("a.png", png, page=True)[1])        # no storage
        self.post(**self.doc)
        self.assertIn("](data:image/png;base64,", self.send("a.png", png, page=True, agent=True)[1])        # its links end, the chat does not
        large = b"<p>" + b"x" * workspace.SHOWN_BYTES
        self.assertRegex(self.send("site.html", large, page=True)[1], r"\A📎 \[/tmp/site\.html\]\(http")        # the page asks for a fix of it by its path
        self.assertRegex(self.send("a [b].html", large, page=True)[1], r"\A📎 \[a _b_\.html\]\(http")          # no path that is another one
        self.assertRegex(self.send("site.html", large)[1], r"\A📎 \[site\.html\]\(http")
        self.far.open = True
        self.assertEqual(self.post(**{**self.doc, "days": 0})[0], 200)
        row, text = self.send("a.png", png, page=True, agent=True)
        self.assertRegex(text, r"^!\[/tmp/a\.png\]\(http://[^)]+/\d{8}/[0-9a-f]{32}/a\.png#30x20\)$")
        self.assertEqual(row["shown"], "the picture")
        (told,), files = workspace.seen([{"role": "assistant", "content": "Here.\n\n" + text + "\n"}], {}, self.tools.files)
        self.assertEqual((told["content"], files["/tmp/a.png"]()), ("Here.", png))
        self.assertIn("/tmp/a.png", told[workspace.AFTER][0])
        self.assertNotIn("as a link", told[workspace.AFTER][0])
        page = workspace.seen([{"role": "assistant", "content": self.send("site.html", large, page=True)[1]}], {}, self.tools.files)[1]
        self.assertEqual(page["/tmp/site.html"](), large)               # and a large page, by its path
        elsewhere = text.replace("http://", "http://evil.example/")
        self.assertEqual(workspace.seen([{"role": "assistant", "content": elsewhere}], {}, self.tools.files)[1], {})     # no other address is opened
        self.far.held.clear()
        with self.assertRaisesRegex(ValueError, "404"):
            files["/tmp/a.png"]()
        with unittest.mock.patch.object(self.tools.files, "put", side_effect=ValueError("down")):
            self.assertIn("](data:image/png;base64,", self.send("a.png", png, page=True)[1])

    def test_the_page_reads_a_file_by_its_link_and_nothing_else(self):
        opened = self.tools.files.opened
        with self.assertRaises(KeyError), opened("http://127.0.0.1/files/x", 9):       # no storage
            pass
        self.post(**self.doc)
        link = self.held(self.send("a.zip", b"PK\0\1")[1])[0]                       # a signed one
        base, _, query = link.partition("?")
        self.assertIn("X-Amz-Signature", query)
        for good in (link, base, base + "?X-Amz-Expires=1&X-Amz-Signature=0", base + "#3x4"):       # the server asks with its own keys, whatever became of the link
            with opened(good, 4) as (size, read):
                self.assertEqual((size, read(size)), (4, b"PK\0\1"))
        home, _, name = base.rpartition("/")
        asked, ask = [], self.tools.files._answer
        with unittest.mock.patch.object(self.tools.files, "_answer", lambda *a: asked.append(a) or ask(*a)):
            for bad in (base.replace("/files/", "/others/"), base.replace("127.0.0.1", "127.0.0.2"), base.replace("http://", "http://evil.example/"), base.replace("http://", "http://evil.example@"), base.replace("/files/", "/files/../others/"),
                        home + "/..", home + "/%2e%2e", home + "/x/../../y", home + "/" + name + "\r\nX: 1", home + "/" + name + "\n", home + "/", self.doc["endpoint"] + "/files/secret.txt", self.doc["endpoint"] + "/files?list-type=2", "file:///etc/passwd", "", None, 5, [link]):
                with self.assertRaises(KeyError, msg=bad), opened(bad, 99):
                    pass
        self.assertEqual(asked, [])
        with self.assertRaisesRegex(ValueError, "more than"), opened(link, 3):
            pass
        self.far.held.clear()
        with self.assertRaisesRegex(KeyError, "not in the storage any more"), opened(link, 9):
            pass
        self.far.shutdown()
        self.far.server_close()
        with self.assertRaises(RuntimeError) as why, opened(link, 9):
            pass
        self.assertNotIn(name, str(why.exception))

    def test_over_http(self):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ["hi"]), tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"), model_name="m")
        svc.system_tools, svc.api_key, svc.mini_tools_helper = self.tools, "k", True
        with unittest.mock.patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def ask(link, what="file", key="k", **heads):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/tools/storage/{what}", json.dumps({"link": link}).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}", **heads})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    return r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, e.headers, e.read()
        self.post(**self.doc)
        page = b"<script>alert(1)</script>\0" + os.urandom(700_000)                    # more than one piece
        link = self.held(self.send("a.html", page)[1])[0]
        with unittest.mock.patch("sys.stdout", new=__import__("io").StringIO()) as said:
            code, heads, body = ask(link)
            for bad, want in (("http://169.254.169.254/latest", 404), (link.replace("/files/", "/other/"), 404), (None, 404)):
                self.assertEqual(ask(bad)[0], want, bad)
            with unittest.mock.patch.object(file_store, "MOST", 1000):
                self.assertEqual(ask(link)[0], 400)
            self.assertEqual((ask(link, key="x")[0], ask(link, Origin="http://evil.example")[0], ask(link, **{"Content-Type": "text/plain"})[0]), (401, 403, 415))
        self.assertEqual((code, body == page), (200, True))
        self.ends_early(httpd.server_address[1], link)
        self.assertEqual([heads[k] for k in ("Content-Type", "X-Content-Type-Options", "Content-Disposition", "Cache-Control", "Content-Length")], ["application/octet-stream", "nosniff", "attachment", "no-store", str(len(page))])
        for secret in ("X-Amz", SECRET, link.split("/")[-2]):                          # no log tells an address
            self.assertNotIn(secret, said.getvalue())

    def ends_early(self, port, link):
        """A storage that stops in the middle: a client that keeps its connection learns it at once."""
        with unittest.mock.patch.object(file_store.FileStore, "opened", lambda *_: contextlib.nullcontext((900, io.BytesIO(b"x" * 500).read))):
            line = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            self.addCleanup(line.close)
            line.request("POST", "/v1/tools/storage/file", json.dumps({"link": link}), {"Content-Type": "application/json", "Authorization": "Bearer k"})
            with self.assertRaises(http.client.IncompleteRead):
                line.getresponse().read()

    def ask(self, what, **body):
        return api.change(self.svc, "POST", "/v1/tools/storage/" + what, body)

    @unittest.skipUnless(shutil.which("pdftoppm"), "no poppler")
    def test_the_pages_of_a_pdf_as_pictures(self):
        from pypdf import PdfWriter
        def pdf(*sides, key=None):
            out, made = __import__("io").BytesIO(), PdfWriter()
            for w, h in sides:
                made.add_blank_page(w, h)
            if key:
                made.encrypt(key)
            made.write(out)
            return out.getvalue()
        self.post(**self.doc)
        link = self.held(self.send("a.pdf", pdf((300, 400), (4000, 400)))[1])[0]
        for number, sides in ((1, (1650, 2200)), (2, (2200, 220))):
            code, got = self.ask("page", link=link, page=number)
            self.assertEqual((code, got["pages"], got["image"][:23]), (200, 2, "data:image/jpeg;base64,"))
            shown = __import__("PIL.Image").Image.open(__import__("io").BytesIO(__import__("base64").b64decode(got["image"][23:]))).size
            self.assertTrue(max(shown) == 2200 and all(abs(a - b) <= 1 for a, b in zip(shown, sides)), shown)
        self.far.held.clear()                                                       # the file is asked for once
        self.assertEqual(self.ask("page", link=link, page=1)[0], 200)
        for number in (0, 3, "1", True, None):
            self.assertEqual(self.ask("page", link=link, page=number)[0], 400, number)
        for name, data, why in (("b.pdf", b"%PDF-1.4\0 no", "cannot be read"), ("c.pdf", pdf((9, 9), key="x"), "password")):
            code, got = self.ask("page", link=self.held(self.send(name, data)[1])[0], page=1)
            self.assertEqual((code, why in got["error"]["message"]), (400, True), got)
        self.assertEqual(self.ask("page", link="http://evil.example/a.pdf", page=1)[0], 404)

    def test_the_text_of_an_office_file(self):
        import zipfile
        out = __import__("io").BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>B\u00e1o c\u00e1o</w:t></w:r></w:p></w:body></w:document>')
        self.post(**self.doc)
        code, got = self.ask("text", link=self.held(self.send("a.docx", out.getvalue())[1])[0])
        self.assertEqual((code, got["text"].strip(), got["cut"]), (200, "B\u00e1o c\u00e1o", False))
        self.assertEqual(self.ask("text", link=self.held(self.send("a.zip", b"PK\0\1")[1])[0])[0], 400)

    def test_who_is_a_terminal(self):
        for name, yes in (("Bash", True), ("shell", True), ("exec_command", True), ("get_weather", False)):
            self.assertEqual(workspace.in_terminal([{"name": name}]), yes)
        self.assertFalse(workspace.in_terminal(None))


if __name__ == "__main__":
    unittest.main()
