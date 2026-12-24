"""The web tools of the console's agent (serve/web_tools.py, serve/api/web.py): the sources behind the search address and the one that steps in, the
parts of a page, what is refused, the memory, and that the token is in no answer. A stand-in search over HTTP and a made-up internet; no engine, no GPU."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from serve import web_tools
from serve.api import web as api
from serve.handler import serve
from serve.knowledge import web
from serve.router import Router
from serve.tests.test_knowledge import Site
from serve.tests.test_thinking_batch import service
from serve.tokens import Secrets

TOKEN = "sekret-token-9876"


class Search(ThreadingHTTPServer):
    """The owner's router. `answers`: source -> its results, a status or a callable; `names`: what GET /search lists, None for a server without a list."""
    daemon_threads = True

    def __init__(self, names, **answers):
        self.names, self.answers, self.asked = names, answers, []
        outer = self

        class Face(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def say(self, status, body, **headers):
                data = json.dumps(body).encode()
                self.send_response(status)
                for k, v in {"Content-Length": str(len(data)), **headers}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.say(*((404, {}) if outer.names is None else (200, {"object": "list", "data": [{"id": n} for n in outer.names]})))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.asked.append((self.path, body, self.headers.get("Authorization")))
                got = outer.answers.get((body.get("provider") or "plain").replace("-", "_"), 400)
                got = got() if callable(got) else got
                if isinstance(got, int):
                    return self.say(got, {"error": {"message": f"you sent {self.headers.get('Authorization')}"}}, **({"Location": "https://elsewhere.example/"} if got == 302 else {}))
                self.say(200, {"results": got})
        super().__init__(("127.0.0.1", 0), Face)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_address[1]}/v1"


def rows(n, text="An excerpt."):
    return [{"title": f"<b>Page</b> {i}", "url": f"https://docs.example/{i}", "snippet": text, "content": None} for i in range(n)]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.secrets = Secrets(os.path.join(folder.name, "secrets.json"))
        self.site, self.now = Site(), 1000.0
        self.tools = web_tools.WebTools(lambda: self.secrets, web=self.site.web, clock=lambda: self.now)
        self.svc = mock.Mock(web_tools=self.tools)

    def router(self, names=("context7", "zeta-search", "duckduckgo-free", "codex-search", "keenable-search", "brave-search"), **answers):
        far = Search(names, **{**{n.replace("-", "_"): rows(2) for n in names or () if n != "brave-search"}, **answers})
        self.addCleanup(far.server_close)
        self.addCleanup(far.shutdown)
        return far

    def ask(self, verb="", **body):
        return api.post(self.svc, "/v1/web" + (f"/{verb}" if verb else ""), body)

    def saved(self, far):
        code, got = self.ask(url=far.url, token=TOKEN)
        self.assertEqual(code, 200, got)
        far.asked.clear()
        return got


class Sources(Base):
    def test_only_what_answered_is_offered_the_best_first(self):
        self.secrets.keep("github-token", {"value": "other"})
        far = self.router(duckduckgo_free=[])                           # an answer without a page is an answer
        got = self.saved(far)
        self.assertEqual(got["search"], {"url": far.url, "token": {"set": True, "hint": "9876"}, "sources": ["keenable-search", "codex-search", "duckduckgo-free", "context7", "zeta-search"], "tested": mock.ANY})
        self.assertEqual([t["why"] for t in got["tried"] if t["why"]], ["brave-search answers HTTP 400"])
        self.assertEqual((api.get(self.svc, "/v1/web")[1]["search"], self.secrets.entry("github-token")), (got["search"], {"value": "other"}))
        self.assertEqual(os.stat(self.secrets.path).st_mode & 0o777, 0o600)
        # a later test that nobody answers leaves everything as it was
        far.answers = {}
        self.assertEqual((self.ask("test")[0], api.get(self.svc, "/v1/web")[1]["search"]["sources"][0]), (502, "keenable-search"))
        self.assertEqual(self.ask(url=None), (200, {"search": None}))
        self.assertEqual((self.ask("search", query="x")[0], self.secrets.entry("github-token")), (400, {"value": "other"}))


    def test_the_hf_token_stays_a_plain_string_in_the_file(self):
        """An older release reads it so, and would send an object as the token."""
        entry = {"value": "hf_abcdefgh", "checked": 1, "user_ok": True}
        for before in ({"hf-token": "hf_abcdefgh", "checked": 1, "user_ok": True}, {"hf-token": entry}):
            with open(self.secrets.path, "w", encoding="utf-8") as f:
                json.dump(before, f)
            self.secrets.keep("github-token", {"value": "other"})
            with open(self.secrets.path, encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"hf-token": "hf_abcdefgh", "checked": 1, "user_ok": True, "github-token": {"value": "other"}})
            self.assertEqual(self.secrets.entry("hf-token"), entry)
        self.secrets.keep("hf-token", None)
        with open(self.secrets.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"github-token": {"value": "other"}})

    def test_a_token_goes_to_its_own_address_only(self):
        far, other = self.router(), self.router()
        self.saved(far)
        self.assertEqual(self.ask(url=far.url + "/search/")[0], 200)
        self.assertEqual({auth for _, _, auth in far.asked}, {f"Bearer {TOKEN}"})
        self.assertEqual(self.ask(url=other.url)[0], 200)
        self.assertEqual({auth for _, _, auth in other.asked}, {None})
        for bad in ("ftp://x", "https://u:p@x/v1", "x"):
            self.assertIn("url", self.ask(url=bad)[1]["errors"], bad)
        self.assertIn("token", self.ask(url=far.url, token="two words")[1]["errors"])

    def test_the_agent_chooses_and_the_result_says_who_answered(self):
        far = self.router()
        self.saved(far)
        code, got = self.ask("search", query="  what is   it ", max_results=1)
        self.assertEqual((code, got), (200, {"results": [{"title": "Page 0", "url": "https://docs.example/0", "excerpt": "An excerpt."}], "note": web_tools.STRANGERS, "source": "keenable-search"}))
        self.assertEqual(self.ask("search", query="what", source="context7")[1]["source"], "context7")
        self.assertEqual([(p, b) for p, b, _ in far.asked], [("/v1/search", {"query": "what is it", "max_results": 1, "provider": "keenable-search"}), ("/v1/search", {"query": "what", "max_results": 8, "provider": "context7"})])
        self.assertIn("source: one of keenable-search", self.ask("search", query="what", source="brave-search")[1]["error"]["message"])
        for bad in ({"query": ""}, {"query": "x" * 401}, {"query": "x", "max_results": 9}, {"query": 3}):
            self.assertEqual(self.ask("search", **bad)[0], 400, bad)

    def test_another_source_steps_in_once_and_never_the_one_that_knows_names_only(self):
        far = self.router()
        self.saved(far)
        far.answers["keenable_search"] = []
        got = self.ask("search", query="a")[1]
        self.assertEqual((got["source"], got["before"]), ("codex-search", "keenable-search found nothing"))
        far.answers["codex_search"] = 500
        code, got = self.ask("search", query="b")
        self.assertEqual((code, got), (200, {"results": [], "before": "keenable-search found nothing; codex-search answers HTTP 500"}))
        self.assertEqual(self.ask("search", query="b", source="duckduckgo-free")[1]["source"], "duckduckgo-free")
        far.answers["keenable_search"] = 401
        far.asked.clear()
        code, got = self.ask("search", query="c")
        self.assertEqual((code, len(far.asked), got["error"]["message"]), (502, 2, "keenable-search answers HTTP 401: the token is refused; codex-search answers HTTP 500"))
        far = self.router(names=("duckduckgo-free", "context7"))
        self.saved(far)
        far.answers["duckduckgo_free"] = []
        self.assertEqual((self.ask("search", query="d")[1]["results"], len(far.asked)), ([], 1))

    def test_one_search_without_a_list_of_sources(self):
        far = self.router(names=None, plain=[{"title": "T", "url": "https://docs.example/", "content": {"text": "Long " * 2000}}, {"url": "javascript:x"}, {"url": "https://a b"}, 7])
        self.assertEqual(self.saved(far)["search"]["sources"], [])
        got = self.ask("search", query="a")[1]
        self.assertEqual((len(got["results"]), "source" in got, "provider" in far.asked[0][1]), (1, False, False))
        self.assertLess(len(json.dumps(got)), 6000)

    def test_eight_long_results_stay_small(self):
        far = self.router(keenable_search=rows(12, "word " * 900))
        self.saved(far)
        got = self.ask("search", query="a")[1]
        self.assertEqual(len(got["results"]), 8)
        self.assertLess(len(json.dumps(got)), 6000)                     # about 1,500 tokens

    def test_the_token_is_in_no_answer_and_no_log_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            far = self.router()
            seen = [self.saved(far), api.get(self.svc, "/v1/web")]
            for status in (302, 401, 500):                              # their bodies repeat the token; a redirect is not followed
                far.answers = dict.fromkeys(far.answers, status)
                seen += [self.ask("search", query=f"q{status}"), self.ask("test")]
            far.shutdown()
            far.server_close()
            seen += [self.ask("search", query="gone"), self.ask(url=far.url, token=TOKEN)]
        self.assertNotIn(TOKEN, json.dumps(seen) + out.getvalue())

    def test_a_slow_source_is_given_up(self):
        far = self.router()
        self.saved(far)
        far.answers["keenable_search"] = lambda: time.sleep(5) or rows(1)
        began = time.monotonic()
        with mock.patch.object(web_tools, "SEARCH_S", 0.3):
            got = self.ask("search", query="a")[1]
        self.assertEqual((got["source"], got["before"]), ("codex-search", "keenable-search gave no answer within 0.3 s"))
        self.assertLess(time.monotonic() - began, 3)


PAGE = "<title>Cache</title><main><h1>Cache</h1>" + "".join(f"<p>Paragraph {i} tells of {'the needle and thread' if i in (90, 400) else 'hay'}. {'Filler text. ' * 8}</p>" for i in range(500)) + \
    '<a href="/docs/life#x">a</a><a href="/docs/life">b</a><a href="/about">c</a><a href="https://far.example/needle">d</a></main>'


class Pages(Base):
    def test_a_page_in_parts_and_the_passages_with_some_words(self):
        self.site.put("https://docs.example/docs/cache", PAGE)
        url = "https://docs.example/docs/cache"
        code, one = self.ask("fetch", url=url)
        self.assertEqual((code, one["title"], one["part"], one["note"]), (200, "Cache", 1, web_tools.STRANGERS))
        self.assertEqual(one["links"], ["https://docs.example/docs/life", "https://docs.example/about", "https://far.example/needle"])
        rest = [self.ask("fetch", url=url, part=n)[1] for n in range(2, one["parts"] + 1)]
        whole = "\n\n".join(p["text"] for p in [one, *rest])
        self.assertTrue(all(f"Paragraph {i} tells" in whole for i in range(500)) and "links" not in rest[0])
        self.assertLessEqual(max(len(p["text"].encode()) for p in [one, *rest]), web_tools.PART)
        found = self.ask("fetch", url=url, find="Needle THREAD")[1]
        self.assertEqual((found["passages"], found["given"], found["words_in_each"], found["links"][0]), (2, 2, "2 of 2", "https://far.example/needle"))
        self.assertTrue(found["text"].startswith("[part 2]") and "Paragraph 400 " in found["text"] and "Paragraph 200 " not in found["text"])
        self.assertEqual(self.ask("fetch", url=url, find="needle unicorn")[1]["words_in_each"], "1 of 2")
        self.assertEqual({k: self.ask("fetch", url=url, find="unicorn")[1][k] for k in ("passages", "text")}, {"passages": 0, "text": ""})
        self.assertEqual(self.ask("fetch", url=url, part=99)[0], 400)
        self.assertEqual(self.site.urls(), [url])                       # all of it was one read
        self.now += web_tools.KEEP_S + 1
        self.ask("fetch", url=url)
        self.assertEqual(len(self.site.urls()), 2)

    def test_json_is_read_as_lines(self):
        self.site.put("https://docs.example/react/latest", json.dumps({"name": "react", "version": "19.2.1", "files": ["x" * 90] * 400}), type="application/json")
        url = "https://docs.example/react/latest"
        code, one = self.ask("fetch", url=url)
        self.assertEqual((code, one["part"], one["links"]), (200, 1, []))
        self.assertIn('"version": "19.2.1"', one["text"])
        self.assertGreater(one["parts"], 1)
        self.assertIn("19.2.1", self.ask("fetch", url=url, find="version")[1]["text"])

    def test_what_is_not_read(self):
        self.site.addresses.update({"router.example": "192.168.1.1", "meta.example": "169.254.169.254", "six.example": ["93.184.216.34", "fe80::1"], "127.0.0.1": "127.0.0.1", "::1": "::1"})
        self.site.put("https://docs.example/away", status=302, location="https://router.example/admin")
        self.site.put("https://docs.example/robots.txt", "User-agent: *\nDisallow: /private", type="text/plain")
        self.site.put("https://docs.example/data", "PK", type="application/zip")
        self.site.put("https://docs.example/broken", "{", type="application/json")
        for url, code, why in (("http://docs.example/", 502, "https"), ("https://127.0.0.1/", 502, "not a public"), ("https://router.example/", 502, "not a public"), ("https://meta.example/latest", 502, "not a public"),
                               ("https://six.example/", 502, "not a public"), ("https://[::1]/", 502, "not a public"), ("https://docs.example/away", 502, "not a public"), ("https://docs.example/private/x", 502, "robots.txt"),
                               ("https://docs.example/none", 502, "HTTP 404"), ("https://docs.example/data", 400, "not a page of text"), ("https://docs.example/broken", 400, "JSON"), ("https://nowhere.example/", 502, "was not found"),
                               ("https://docs.example:8443/", 502, "port"), (None, 400, "url")):
            got = self.ask("fetch", url=url)
            self.assertIn(why, got[1]["error"]["message"], url)
            self.assertEqual(got[0], code, url)
        self.assertFalse([a for _, _, a in self.site.asked if not web.public(a)])       # nothing was sent to such an address

    def test_a_page_that_comes_too_late_is_there_the_next_time(self):
        self.site.put("https://docs.example/", PAGE)
        go, plain = threading.Event(), self.site.transport
        self.site.transport = lambda host, address, target, *a: (target == "/robots.txt" or go.wait(5)) and plain(host, address, target, *a)
        with mock.patch.object(web_tools, "PAGE_S", 0.3):
            self.assertIn("within 0.3 s", self.ask("fetch", url="https://docs.example/")[1]["error"]["message"])
        go.set()
        for _ in range(100):
            if self.tools.kept:
                break
            time.sleep(0.05)
        self.assertEqual((self.ask("fetch", url="https://docs.example/")[0], self.site.urls()), (200, ["https://docs.example/"]))

    def test_a_text_without_paragraphs_is_cut_too(self):
        for text in ("x" * 50_000, "đường " * 9_000, "line\n" * 9_000, "字" * 20_000):
            bits = web_tools.passages(text)
            self.assertLessEqual(max(len(b.encode()) for b in bits), web_tools.PIECE + 2)
            self.assertEqual("".join("".join(bits).split()), "".join(text.split()))


class Routes(Base):
    def test_only_with_the_key_and_from_the_own_page(self):
        svc, _ = service([""])
        svc.web_tools = self.tools
        self.site.addresses["127.0.0.1"] = "127.0.0.1"
        router = Router([svc])
        router.shared.api_key = "key"
        httpd = serve(router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def ask(method, path, key="key", **headers):
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            conn.request(method, path, b'{"url": "https://127.0.0.1/"}' if method == "POST" else None, {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {}), **headers})
            reply = conn.getresponse()
            return reply.status, reply.read().decode()
        self.assertEqual((ask("GET", "/v1/web", None)[0], ask("POST", "/v1/web/fetch", None)[0]), (401, 401))
        self.assertEqual(ask("GET", "/v1/web"), (200, '{"search": null}'))
        self.assertEqual((ask("POST", "/v1/web/fetch", Origin="https://evil.example")[0], ask("POST", "/v1/web/fetch", **{"Content-Type": "text/plain"})[0]), (403, 415))
        code, said = ask("POST", "/v1/web/fetch")
        self.assertEqual((code, "not a public internet address" in said), (502, True))
        self.assertEqual(ask("POST", "/v1/web/none")[0], 404)


if __name__ == "__main__":
    unittest.main()
