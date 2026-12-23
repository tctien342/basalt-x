"""Knowledge sources (serve/knowledge) against sites that live in memory: what may be read, what a page's text is, which pages
belong to a link, and what a second check does."""
import gzip
import json
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

from serve.knowledge import center as kc
from serve.knowledge import listing, pages, web
from serve.tests.test_train import Base, until
from serve.train.manager import Conflict
from serve.train.store import Invalid

COMMIT = "a" * 40
LONG = " It is written here at some length so that there is a text to keep."


class Site:
    """The internet of a test: {url: (status, headers, body)} or a callable; `asked` is every request."""

    def __init__(self, **hosts):
        self.at, self.asked, self.addresses = {}, [], {"docs.example": "93.184.216.34", "github.com": "140.82.121.4", "api.github.com": "140.82.121.6",
                                                       "raw.githubusercontent.com": "185.199.108.133", **hosts}

    def put(self, url, body="", status=200, type="text/html", **headers):
        self.at[url] = (status, {"content-type": type, **{k.replace("_", "-"): v for k, v in headers.items()}}, body.encode() if isinstance(body, str) else body)

    def transport(self, host, address, target, headers, limit):
        url = f"https://{host}{target}"
        self.asked.append((url, headers, address))
        status, got, body = self.at.get(url, (404, {}, b""))
        if got.get("etag") and headers.get("If-None-Match") == got["etag"]:
            return 304, got, b""
        return status, got, body if status == 200 else b""

    def resolve(self, host, port, **_):
        if host not in self.addresses:
            raise OSError("no such host")
        found = self.addresses[host]
        return [(2, 1, 6, "", (a, port)) for a in ([found] if isinstance(found, str) else found)]

    def web(self, **kw):
        return web.Web(**kw, transport=self.transport, resolve=self.resolve, pause=lambda s: None)

    def urls(self):
        return [u for u, _, _ in self.asked if not u.endswith("/robots.txt")]


class Reading(unittest.TestCase):
    def test_only_public_https_addresses(self):
        for bad in ("http://docs.example/", "ftp://docs.example/", "https://u:p@docs.example/", "https://docs.example:8443/", "https:///x", "file:///etc/passwd", ""):
            with self.assertRaises(web.Refused, msg=bad):
                web.clean_url(bad)
        for ip in ("127.0.0.1", "10.0.0.8", "192.168.14.30", "172.16.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1", "::1", "fe80::1%eth0", "fd00::1",
                   "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"):
            self.assertFalse(web.public(ip), ip)
        self.assertTrue(web.public("93.184.216.34") and web.public("2606:2800:220:1:248:1893:25c8:1946"))
        site = Site(**{"inside.example": "10.0.0.5", "both.example": ["93.184.216.34", "127.0.0.1"], "192.168.14.30": "192.168.14.30"})
        for host in ("inside.example", "both.example", "192.168.14.30"):
            with self.assertRaises(web.Refused):
                site.web().get(f"https://{host}/")
        self.assertEqual(site.asked, [])

    def test_a_redirect_is_checked_like_the_link(self):
        site = Site(**{"inside.example": "127.0.0.1"})
        for n, to in enumerate(("https://inside.example/", "http://docs.example/x", "https://docs.example:1/")):
            site.put(f"https://docs.example/{n}", status=302, location=to)
            with self.assertRaises(web.Refused):
                site.web().get(f"https://docs.example/{n}")
        site.put("https://docs.example/loop", status=302, location="/loop")
        with self.assertRaises(web.WebError):
            site.web().get("https://docs.example/loop")
        self.assertEqual({a for _, _, a in site.asked}, {"93.184.216.34"})

    def test_a_request_says_nothing_about_us(self):
        site = Site()
        site.put("https://docs.example/a", "x")
        site.web().get("https://docs.example/a")
        for _, headers, _ in site.asked:
            self.assertEqual(headers, {"User-Agent": "docs-reader/1.0", "Accept-Encoding": "gzip"})

    def test_robots(self):
        rules = web.Robots("User-agent: other\nDisallow: /\n\nUser-agent: *\nCrawl-delay: 500\nDisallow: /private\nAllow: /private/open\nDisallow: /*.pdf$\nDisallow: /a*b*c\nSitemap: https://x/s.xml\n")
        got = {t: rules.allows(t) for t in ("/", "/private/x", "/private/open/x", "/f.pdf", "/f.pdf?x", "/a1b2c3", "/a1c")}
        self.assertEqual(got, {"/": True, "/private/x": False, "/private/open/x": True, "/f.pdf": False, "/f.pdf?x": True, "/a1b2c3": False, "/a1c": True})
        self.assertEqual((rules.delay, rules.sitemaps), (10.0, ["https://x/s.xml"]))
        self.assertFalse(web.Robots("User-agent: a\nUser-agent: docs-reader\nDisallow: /\nUser-agent: *\nAllow: /").allows("/x"))
        began = time.monotonic()
        web.Robots("User-agent: *\nDisallow: /" + "*a" * 500 + "b").allows("/" + "a" * 2000)
        self.assertLess(time.monotonic() - began, 0.5)
        site = Site()
        site.put("https://docs.example/robots.txt", status=503)
        with self.assertRaisesRegex(web.WebError, "robots.txt could not be read"):
            site.web().get("https://docs.example/")

    def test_limits_of_the_transport(self):
        class Reply:
            status, body = 200, gzip.compress(b"x" * (5 << 20))
            def getheaders(self): return [("Content-Encoding", "gzip")]
            def read1(self, n): got, self.body = self.body[:n], self.body[n:]; return got
        with mock.patch.object(web, "_Pinned") as conn:
            conn.return_value.getresponse.return_value = Reply()
            with self.assertRaisesRegex(web.WebError, "larger than 4 MiB"):
                web.https_get("h", "93.184.216.34", "/", {}, 4 << 20)
            conn.return_value.getresponse.return_value = Reply()
            self.assertEqual(len(web.https_get("h", "93.184.216.34", "/", {}, 6 << 20)[2]), 5 << 20)

    def test_page_texts(self):
        html = f"""<html><head><title>Fonts | Docs</title><style>x</style></head><body><nav><a href="/docs/b">B</a>menu</nav><main><header><h1>Fonts</h1></header>
          <p>Use   <code>next/font</code>.{LONG * 4}</p><pre>const a = 1\n  b</pre><ul><li>one</li></ul><script>evil()</script></main><footer>foot</footer></body></html>"""
        got = pages.extract("html", html.encode(), "https://docs.example/docs/a")
        self.assertEqual((got["title"], got["links"]), ("Fonts | Docs", ["https://docs.example/docs/b"]))
        for part in ("# Fonts", "Use `next/font`.", "```\nconst a = 1\n  b\n```", "- one"):
            self.assertIn(part, got["text"])
        for part in ("menu", "foot", "evil"):
            self.assertNotIn(part, got["text"])
        mdx = f"---\ntitle: 'Install'\nlastUpdated: 2026\n---\nimport X from 'x'\n<AppOnly>\n\nRun it.{LONG}\n\n</AppOnly>\n```js\nimport a from 'a'\n<App>\n```\n"
        got = pages.extract("markdown", mdx.encode())
        self.assertEqual(got["title"], "Install")
        self.assertEqual(got["text"], f"Run it.{LONG}\n\n```js\nimport a from 'a'\n<App>\n```")
        got = pages.extract("markdown", f"# [Run](#run) {{/*run*/}}\n[a](./a) [b](/b#x) [c](http://c.example/)\n{LONG}".encode(), "https://docs.example/docs/x")
        self.assertEqual((got["title"], got["links"]), ("Run", ["https://docs.example/docs/a", "https://docs.example/b#x"]))
        for kind, body in (("html", b"<html><body><div id=root></div></body></html>"), ("text", b" "), (None, b"x"), ("pdf", b"not a pdf at all")):
            with self.assertRaises(pages.Unreadable):
                pages.extract(kind, body)
        with mock.patch.object(pages, "READ_S", 1), self.assertRaisesRegex(pages.Unreadable, "too long"):
            with mock.patch.object(pages.sys, "executable", self.slow()):
                pages.extract("text", b"x")

    def slow(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        file = os.path.join(folder, "slow")
        with open(file, "w") as f:
            f.write("#!/bin/sh\nexec sleep 20\n")
        os.chmod(file, 0o700)
        return file

    @unittest.skipUnless(pages.reads_pdf(), "no pdftotext here")
    def test_a_pdf(self):
        line = "Knowledge from a small PDF file, long enough to be kept."
        stream = f"BT /F1 12 Tf 20 100 Td ({line}) Tj ET"
        objects = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
                   "<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
                   f"<</Length {len(stream)}>>stream\n{stream}\nendstream", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
        body = "%PDF-1.4\n" + "".join(f"{i} 0 obj{o}endobj\n" for i, o in enumerate(objects, 1)) + "trailer<</Root 1 0 R>>\n%%EOF"
        self.assertEqual(pages.extract("pdf", body.encode())["text"], line)


class Listing(unittest.TestCase):
    def setUp(self):
        self.site = Site()

    def look(self, link, commit=None):
        return listing.look(self.site.web(), link, commit)[0]

    def test_llms_txt_of_the_nearest_folder(self):
        self.site.put("https://docs.example/docs/app", "<main>x</main>")
        self.site.put("https://docs.example/docs/llms.txt", "# The Docs\n- [A](https://docs.example/docs/app/a.md): x\n- [B](/docs/app/b)\n- [A again](/docs/app/a#x)\n"
                      "- [Other part](/docs/pages/c)\n- [Elsewhere](https://other.example/docs/app/d)\n- [Logo](/docs/app/logo.png)", type="text/plain")
        got = self.look("https://docs.example/docs/app")
        self.assertEqual((got.kind, got.title, [e.key for e in got.entries]), ("llms", "The Docs", ["https://docs.example/docs/app/a", "https://docs.example/docs/app/b"]))
        self.assertEqual(got.entries[0].url, "https://docs.example/docs/app/a.md")
        self.assertEqual(len(self.look("https://docs.example/docs/llms.txt").entries), 3)
        self.site.addresses["old.example"] = "93.184.216.35"                         # an old name of the site
        self.site.put("https://old.example/docs", "<main>x</main>")
        self.site.put("https://old.example/llms.txt", "- [A](https://docs.example/docs/a)\n- [B](https://docs.example/docs/b)\n- [C](https://x.example/docs/c)", type="text/plain")
        self.assertEqual([e.key for e in self.look("https://old.example/docs").entries], ["https://docs.example/docs/a", "https://docs.example/docs/b"])

    def test_sitemap_then_links(self):
        self.site.put("https://docs.example/guide/", "<main><a href='/guide/a'>a</a></main>")
        self.site.put("https://docs.example/md", "---\ntitle: M\n---\n[a](/md/a)", type="text/plain")
        self.assertEqual(self.look("https://docs.example/md").kind, "crawl")
        self.assertEqual((self.look("https://docs.example/guide/").kind, self.look("https://docs.example/guide/").crawl), ("crawl", "/guide/"))
        self.site.put("https://docs.example/robots.txt", "Sitemap: https://docs.example/maps.xml", type="text/plain")
        self.site.put("https://docs.example/maps.xml", "<sitemapindex><sitemap><loc>https://docs.example/m1.xml</loc></sitemap><sitemap><loc>https://10.0.0.1/x</loc></sitemap></sitemapindex>")
        self.site.put("https://docs.example/m1.xml", "<urlset><url><loc>https://docs.example/guide/a</loc><lastmod>2026-12-01</lastmod></url><url><loc>https://docs.example/guide/b</loc></url>"
                      "<url><loc>https://docs.example/blog/c</loc></url></urlset>")
        self.site.put("https://docs.example/guide/index.html", "<main>x</main>")
        got = self.look("https://docs.example/guide/index.html")
        self.assertEqual((got.kind, [(e.key[-1], e.tag) for e in got.entries]), ("sitemap", [("a", "2026-12-01"), ("b", None)]))

    def test_github(self):
        api = "https://api.github.com/repos/o/r"
        self.site.put(f"{api}/commits/main", COMMIT, type="text/plain")
        self.site.put(f"{api}/git/trees/{COMMIT}:docs?recursive=1", json.dumps({"tree": [
            {"path": "a.mdx", "type": "blob", "sha": "1", "size": 10}, {"path": "in/b c.md", "type": "blob", "sha": "2", "size": 10}, {"path": "x.png", "type": "blob", "sha": "3"},
            {"path": ".github/x.md", "type": "blob", "sha": "4"}, {"path": "in", "type": "tree", "sha": "5"}]}))
        self.site.put(f"{api}/license", json.dumps({"license": {"spdx_id": "MIT"}}))
        got = self.look("https://github.com/o/r/tree/main/docs")
        self.assertEqual((got.kind, got.licence, got.commit), ("github", "MIT", COMMIT))
        self.assertEqual([(e.key, e.tag, e.url) for e in got.entries], [("docs/a.mdx", "1", f"https://raw.githubusercontent.com/o/r/{COMMIT}/docs/a.mdx"),
                                                                       ("docs/in/b c.md", "2", f"https://raw.githubusercontent.com/o/r/{COMMIT}/docs/in/b%20c.md")])
        self.site.asked.clear()
        self.assertEqual(self.look("https://github.com/o/r/tree/main/docs", COMMIT).entries, [])
        self.assertEqual(len(self.site.urls()), 1)
        self.site.put(f"{api}/commits/HEAD", status=403)
        with self.assertRaisesRegex(web.WebError, "hourly limit"):
            self.look("https://github.com/o/r")
        for bad in ("https://github.com/o", "https://github.com/o/r/issues/1"):
            with self.assertRaises(web.WebError):
                self.look(bad)


class Refresh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.now, self.site = 1_800_000_000.0, Site()
        self.center = kc.KnowledgeCenter(self.tmp, clock=lambda: self.now, web=self.site.web)
        self.site.put("https://docs.example/docs", "<title>Docs</title><main>x</main>")
        self.pages("a", "b", "c")

    def pages(self, *names):
        self.site.put("https://docs.example/docs/llms.txt", "# Docs\n" + "\n".join(f"- [{n}](/docs/{n})" for n in names), type="text/plain")
        for n in names:
            if f"https://docs.example/docs/{n}" not in self.site.at:
                self.page(n, f"Page {n}.")

    def page(self, name, text, etag=None):
        self.site.put(f"https://docs.example/docs/{name}", f"# {name}\n{text}{LONG}", type="text/markdown", **({"etag": etag} if etag else {}))

    def make(self, **spec):
        doc = self.center.create({"link": "https://docs.example/docs", **spec})
        self.assertEqual(self.center._due(), doc["id"])
        return doc["id"], self.center.refresh(doc["id"])

    def last(self, ident):
        return {k: self.center.detail(ident)["checks"][0].get(k) for k in ("ok", "new", "changed", "removed", "failed")}

    def test_only_what_changed_makes_a_version(self):
        self.page("a", "One.", etag='"1"')
        ident, _ = self.make()
        got = self.center.detail(ident)
        self.assertEqual((got["name"], got["kind"], got["version"], got["pages"], [p["title"] for p in got["page_list"]]), ("Docs", "link", 1, 3, ["a", "b", "c"]))
        self.assertEqual(self.last(ident), {"ok": True, "new": 3, "changed": 0, "removed": 0, "failed": 0})
        self.center.refresh(ident)
        self.assertEqual((self.center.detail(ident)["version"], len(self.center.detail(ident)["checks"])), (1, 2))
        self.assertIn('"1"', [h.get("If-None-Match") for _, h, _ in self.site.asked])

        old = self.center.store.version(ident, 1)["pages"]["https://docs.example/docs/a"]["sha"]
        self.page("a", "Two.", etag='"2"')
        self.pages("a", "b", "d")
        self.center.refresh(ident)
        self.assertEqual(self.last(ident), {"ok": True, "new": 1, "changed": 1, "removed": 1, "failed": 0})
        got = self.center.detail(ident)
        self.assertEqual((got["version"], [p["title"] for p in got["page_list"]]), (2, ["a", "b", "d"]))
        self.assertIn("Two.", self.center.page(ident, got["page_list"][0]["sha"])["text"])
        self.assertIn("One.", self.center.page(ident, old)["text"])                  # the version before is still whole

    def test_what_cannot_be_read_keeps_its_text(self):
        ident, _ = self.make()
        self.site.put("https://docs.example/docs/a", status=500)
        self.site.put("https://docs.example/docs/b", status=410)
        self.center.refresh(ident)
        self.assertEqual(self.last(ident), {"ok": True, "new": 0, "changed": 0, "removed": 1, "failed": 1})
        self.assertEqual([(p["title"], p["error"]) for p in self.center.detail(ident)["page_list"]], [("a", "the site answered 500"), ("c", None)])
        self.assertIn("Page a.", self.center.page(ident, self.center.detail(ident)["page_list"][0]["sha"])["text"])

    def test_a_site_that_is_down_changes_nothing_and_is_asked_again_sooner(self):
        ident, _ = self.make()
        for at in list(self.site.at):
            self.site.put(at, status=503)
        waits = []
        for _ in range(6):
            self.center.refresh(ident)
            waits.append((self.center.summary(self.center.store.get(ident))["next"] - self.now) / 3600)
        self.assertEqual(waits, [1, 2, 4, 8, 16, 24])
        got = self.center.detail(ident)
        self.assertEqual((got["version"], got["pages"], got["checks"][0]["ok"]), (1, 3, False))
        self.assertEqual("the site answered 503", got["checks"][0]["error"])

    def test_due_by_interval(self):
        ident, _ = self.make(every_h=6)
        self.assertIsNone(self.center._due())
        self.now += 6 * 3600
        self.assertEqual(self.center._due(), ident)
        self.center.edit(ident, {"every_h": 0})
        self.assertIsNone(self.center._due())
        self.center.check(ident)
        self.assertEqual(self.center._due(), ident)

    def test_github_asks_only_for_changed_files(self):
        api, tree = "https://api.github.com/repos/o/r", lambda c: f"https://api.github.com/repos/o/r/git/trees/{c}:docs?recursive=1"
        def commit(c, **blobs):
            self.site.put(f"{api}/commits/main", c, type="text/plain")
            self.site.put(tree(c), json.dumps({"tree": [{"path": f"{n}.md", "type": "blob", "sha": s, "size": 9} for n, s in blobs.items()]}))
            for n, s in blobs.items():
                self.site.put(f"https://raw.githubusercontent.com/o/r/{c}/docs/{n}.md", f"# {n}\n{s}{LONG}", type="text/plain")
        commit(COMMIT, a="1", b="1")
        ident = self.center.create({"link": "https://github.com/o/r/tree/main/docs"})["id"]
        self.center.refresh(ident)
        self.site.asked.clear()
        self.center.refresh(ident)
        self.assertEqual(self.site.urls(), [f"{api}/commits/main"])
        commit("b" * 40, a="1", b="2")
        self.site.asked.clear()
        self.center.refresh(ident)
        self.assertEqual([u for u in self.site.urls() if "raw." in u], [f"https://raw.githubusercontent.com/o/r/{'b' * 40}/docs/b.md"])
        self.assertEqual((self.last(ident)["changed"], self.center.detail(ident)["commit"]), (1, "b" * 40))
        self.assertTrue(all("Authorization" not in h for _, h, _ in self.site.asked))

    def test_following_links_stays_in_the_folder(self):
        for at in list(self.site.at):
            del self.site.at[at]
        def html(name, *links):
            self.site.put(f"https://docs.example{name}", f"<title>{name}</title><nav>{''.join(f'<a href={u!r}>x</a>' for u in links)}</nav><main>{name}{LONG * 4}</main>", etag=f'"{name}"')
        html("/g/", "/g/a", "/g/a#x", "/other", "https://evil.example/g/b", "/g/pic.png")
        html("/g/a", "/g/b/", "/g/")
        html("/g/b/")
        html("/other")
        ident = self.center.create({"link": "https://docs.example/g/"})["id"]
        self.center.refresh(ident)
        keys = [p["key"].removeprefix("https://docs.example") for p in self.center.detail(ident)["page_list"]]
        self.assertEqual(keys, ["/g", "/g/a", "/g/b"])
        self.center.refresh(ident)                                                  # every page answers 304: the links are remembered
        self.assertEqual((self.center.detail(ident)["pages"], self.last(ident)["removed"]), (3, 0))

    def test_a_stopped_first_check_goes_on(self):
        ident = self.center.create({"link": "https://docs.example/docs"})["id"]
        real = self.site.transport
        def stop_at_b(host, address, target, headers, limit):
            if target == "/docs/b":
                self.center.stop(ident)
            return real(host, address, target, headers, limit)
        with mock.patch.object(self.site, "transport", stop_at_b):
            self.center.refresh(ident)
        got = self.center.detail(ident)
        self.assertEqual((got["version"], got["checks"][0]["ok"], got["state"]), (0, False, "idle"))
        self.center.refresh(ident)
        self.assertEqual((self.center.detail(ident)["version"], self.last(ident)["new"]), (1, 3))

    def test_one_link_one_source_and_deleting_it(self):
        ident, _ = self.make(name="My docs")
        self.assertEqual(self.center.detail(ident)["name"], "My docs")
        with self.assertRaises(Conflict):
            self.center.create({"link": "https://docs.example/docs"})
        for bad in ({"link": "http://docs.example"}, {"link": 7}, {"every_h": 1.5, "name": "x"}, {}, {"name": ""}, {"link": "https://docs.example/z", "x": 1}):
            with self.assertRaises(Invalid, msg=bad):
                self.center.create(bad)
        self.center.delete(ident)
        self.assertEqual(self.center.overview()["sources"], [])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, ident)))

    def test_looking_keeps_nothing(self):
        got = self.center.look({"link": "https://docs.example/docs"})
        self.assertEqual((got["kind"], got["name"], got["pages"], got["sample"], got["same"]), ("llms", "Docs", 3, ["a", "b", "c"], None))
        self.assertEqual(self.center.overview()["sources"], [])
        with self.assertRaisesRegex(web.WebError, "no such page"):
            self.center.look({"link": "https://docs.example/nothing"})


class Http(Base):
    def setUp(self):
        super().setUp()
        self.site = Site()
        self.svc.knowledge = kc.KnowledgeCenter(os.path.join(self.tmp, "knowledge"), web=self.site.web)
        self.svc.knowledge.start()
        self.addCleanup(self.svc.knowledge.close)

    def test_a_link_and_files(self):
        self.site.put("https://docs.example/one.md", f"# One\nText.{LONG}", type="text/markdown")
        status, got = self.request("POST", "/v1/knowledge/sources", {"link": "https://docs.example/one.md"})
        self.assertEqual(status, 202, got)
        got = until(lambda: (d := self.request("GET", f"/v1/knowledge/sources/{got['id']}")[1])["version"] and d, "the first check")
        self.assertEqual((got["pages"], got["page_list"][0]["title"], got["last"]["ok"]), (1, "One", True))
        sha = got["page_list"][0]["sha"]
        self.assertIn("Text.", self.request("GET", f"/v1/knowledge/sources/{got['id']}/page?sha={sha}")[1]["text"])
        self.assertEqual(self.request("GET", f"/v1/knowledge/sources/{got['id']}/page?sha=../../x")[0], 404)
        self.assertEqual(self.request("POST", "/v1/knowledge/look", {"link": "https://127.0.0.1/"})[0], 502)

        files = self.request("POST", "/v1/knowledge/sources", {"name": "My files"})[1]["id"]
        own = {"Content-Type": "application/octet-stream", "Origin": f"http://127.0.0.1:{self.port}"}
        path = f"/v1/knowledge/sources/{files}/upload?name=a.txt"
        for text, version in ((b"First text of the file." * 3, 1), (b"First text of the file." * 3, 1), (b"Second text of the file." * 3, 2)):
            status, got = self.request("POST", path, text, own)
            self.assertEqual((status, got.get("version"), got.get("pages")), (200, version, 1), got)
        self.assertEqual(self.request("POST", path, b"x" * 99, {**own, "Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("POST", path.replace("a.txt", "a.exe"), b"x" * 99, own)[0], 400)
        self.assertEqual(self.request("POST", f"/v1/knowledge/sources/{files}/check", {})[0], 409)
        got = self.request("POST", f"/v1/knowledge/sources/{files}/remove", {"file": "a.txt"})[1]
        self.assertEqual((got["pages"], got["version"]), (0, 3))
        self.assertEqual(self.request("GET", "/v1/knowledge/sources/nothing")[0], 404)

    def test_off(self):
        center, self.svc.knowledge = self.svc.knowledge, None
        self.assertEqual(self.request("GET", "/v1/knowledge")[1]["available"], False)
        self.assertEqual(self.request("POST", "/v1/knowledge/sources", {"name": "x"})[0], 404)
        self.svc.knowledge = center


if __name__ == "__main__":
    unittest.main()
