"""Knowledge sources that are read side by side (serve/knowledge/center.py, web.py) from sites that live in memory: who is asked at the same time and how fast, and that what is kept is
the same as with one page after the other."""
import contextlib
import http.client
import os
import random
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from serve.knowledge import center as kc
from serve.knowledge import web
from serve.tests.test_knowledge import LONG, Site
from serve.tests.test_train import until


class Timed(Site):
    """A site whose answers take time: `log` has (host, target, begin, end, status) of every request, `most` the requests to a host at the same time."""

    def __init__(self, **hosts):
        super().__init__(**hosts)
        self.takes, self.hook = lambda target: 0.03, lambda host, target: None
        self.guard, self.running, self.most, self.log = threading.Lock(), {}, {}, []

    def transport(self, host, address, target, headers, limit):
        began = time.monotonic()
        with self.guard:
            self.running[host] = self.running.get(host, 0) + 1
            self.most[host] = max(self.most.get(host, 0), self.running[host])
        try:
            time.sleep(self.takes(target))
            got = self.hook(host, target) or super().transport(host, address, target, headers, limit)
        finally:
            with self.guard:
                self.running[host] -= 1
        self.log.append((host, target, began, time.monotonic(), got[0]))
        return got

    def docs(self, host, pages, robots=""):
        self.addresses.setdefault(host, "93.184.216.34")
        self.put(f"https://{host}/robots.txt", robots, type="text/plain")
        self.put(f"https://{host}/docs", "<title>Docs</title><main>x</main>")
        self.put(f"https://{host}/docs/llms.txt", "# Docs\n" + "\n".join(f"- [{n}](/docs/{n})" for n in range(pages)), type="text/plain")
        for n in range(pages):
            self.put(f"https://{host}/docs/{n}", f"# {n}\nPage {n} of {host}.{LONG}", type="text/markdown")

    def begins(self, host):
        return sorted(row[2] for row in self.log if row[0] == host)


class Sites(unittest.TestCase):
    def setUp(self):
        self.site, self.tmp = Timed(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.center = self.make()

    def make(self, name="a"):
        center = kc.KnowledgeCenter(os.path.join(self.tmp, name), web=self.site.web)
        self.addCleanup(center.close)
        return center

    def add(self, link, center=None):
        return (center or self.center).create({"link": link})["id"]

    def read(self, *idents, center=None):
        center = center or self.center
        return until(lambda: (docs := [center.detail(i) for i in idents]) and all(d["checks"] and d["state"] == "idle" for d in docs) and docs, "the checks")

    def gaps(self, host):
        at = self.site.begins(host)
        return [b - a for a, b in zip(at, at[1:])]


class SideBySide(Sites):
    def test_two_sites_at_once_and_each_tells_how_far_it_is(self):
        both, seen = threading.Barrier(2, timeout=10), []
        self.site.docs("a.example", 3), self.site.docs("b.example", 5)

        def meet(host, target):
            if target == "/docs/1":
                both.wait()                             # broken when one site is read after the other
                seen.append({s["id"]: (s["state"], s["progress"]["total"]) for s in self.center.overview()["sources"]})
                both.wait()
        self.site.hook = meet
        self.center.start()
        got = self.read(self.add("https://a.example/docs"), self.add("https://b.example/docs"))
        self.assertEqual([(d["pages"], d["version"], d["last"]["failed"]) for d in got], [(3, 1, 0), (5, 1, 0)])
        self.assertEqual(seen[0], {"a-example": ("checking", 3), "b-example": ("checking", 5)})

    def test_as_many_as_there_are_places(self):
        hosts = [f"h{n}.example" for n in range(kc.SOURCES_AT_ONCE + 1)]
        for host in hosts:
            self.site.docs(host, 2)
        first, others = threading.Event(), threading.Event()

        def hold(host, target):
            if target == "/docs/0":
                (first if host == hosts[0] else others).wait(10)
        self.site.hook = hold
        self.center.start()
        idents = [self.add(f"https://{h}/docs") for h in hosts]
        states = lambda: [self.center.detail(i)["state"] for i in idents]
        until(lambda: states().count("checking") == kc.SOURCES_AT_ONCE and self.site.running.get("h0.example"), "the places")
        self.assertEqual(states()[-1], "waiting")
        first.set()
        until(lambda: states()[0] == "idle" and states()[-1] == "checking", "the place that was free", 2.0)
        others.set()
        self.assertEqual([d["pages"] for d in self.read(*idents)], [2] * len(hosts))

    def test_scripts_run_one_at_a_time(self):
        self.center.doing["a"] = {"cancel": threading.Event(), "script": True}
        self.addCleanup(self.center.doing.clear)
        self.assertEqual([self.center._free(d) for d in ({"id": "b", "script": {"text": ""}}, {"id": "b"}, {"id": "a"})], [False, True, False])

    def test_two_sources_of_one_site_share_its_limits(self):
        self.site.docs("a.example", 12)
        self.site.put("https://a.example/more", "<title>More</title><main>x</main>")
        self.site.put("https://a.example/more/llms.txt", "# More\n" + "\n".join(f"- [{n}](/more/{n})" for n in range(12)), type="text/plain")
        for n in range(12):
            self.site.put(f"https://a.example/more/{n}", f"# {n}\nMore {n}.{LONG}", type="text/markdown")
        self.site.takes = lambda target: 0.15
        with mock.patch.object(web, "PACE_S", 0.02):
            self.center.start()
            got = self.read(self.add("https://a.example/docs"), self.add("https://a.example/more"))
        self.assertEqual([(d["pages"], d["last"]["failed"]) for d in got], [(12, 0), (12, 0)])
        self.assertEqual(self.site.most["a.example"], web.HOST_AT_ONCE)
        self.assertGreaterEqual(min(self.gaps("a.example")), 0.018)

    def test_a_crawl_delay_means_one_at_a_time(self):
        self.site.docs("a.example", 5, "User-agent: *\nCrawl-delay: 0.2")
        self.center.refresh(ident := self.add("https://a.example/docs"))
        self.assertEqual((self.center.detail(ident)["pages"], self.site.most["a.example"]), (5, 1))
        self.assertGreaterEqual(min(self.gaps("a.example")), 0.19)

    def test_a_busy_site_gets_its_rest(self):
        for status in web.BUSY:
            with self.subTest(status):
                self.site = Timed()
                self.site.docs("a.example", 10)
                refused = []

                def busy(host, target):
                    if target in ("/docs/2", "/docs/3") and target not in refused:
                        refused.append(target)
                        return status, {"retry-after": "1"}, b""
                self.site.hook = busy
                center = self.make(str(status))
                center.refresh(ident := self.add("https://a.example/docs", center))
                got = center.detail(ident)
                self.assertEqual((got["pages"], got["last"]["failed"], [p["title"] for p in got["page_list"]]), (10, 0, [str(n) for n in range(10)]))
                first = min(end for *_, end, s in self.site.log if s == status)
                after = sorted((a, b) for _, _, a, b, _ in self.site.log if a > first + 0.02)
                self.assertGreaterEqual(after[0][0] - first, 0.98)
                self.assertTrue(all(b <= c + 0.001 for (_, b), (c, _) in zip(after, after[1:])), "one at a time from then on")

    def test_a_rest_that_is_too_long_is_not_waited_for(self):
        self.site.docs("a.example", 40)
        self.site.hook = lambda host, target: (429, {"retry-after": "3600"}, b"") if target.startswith("/docs/") and target[6:].isdigit() else None
        began = time.monotonic()
        self.center.refresh(ident := self.add("https://a.example/docs"))
        got = self.center.detail(ident)
        self.assertEqual((got["version"], got["last"]["ok"]), (0, False))
        self.assertIn("asks not to be read for another", got["last"]["error"])
        self.assertLess(time.monotonic() - began, 3)
        self.assertLessEqual(sum(row[4] == 429 for row in self.site.log), web.HOST_AT_ONCE)

    def test_retry_after(self):
        host = web.Host()
        for value, least, most in (("7", 7, 7), ("Wed, 01 Jan 2020 00:00:00 GMT", 0, 0), ("soon", 0, 0), ("", 0, 0), (time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(time.time() + 30)), 28, 30)):
            self.assertTrue(least <= web._rest({"retry-after": value}) <= most, value)
        for n, rest in enumerate((1, 2, 4)):                    # without one: twice as long each time
            host.answered(now := time.monotonic(), 429, {})
            self.assertAlmostEqual(host.rest - now, rest, 1)
            host.answered(host.refused - 1, 429, {})            # was under way with it: counts once
            self.assertEqual(host.refusals, n + 1)
        host.answered(time.monotonic(), 200, {})
        self.assertEqual((host.refusals, host.refused is None), (0, False))

    def test_a_stop_does_not_wait_for_the_site(self):
        hang = threading.Event()
        self.addCleanup(hang.set)
        self.site.docs("a.example", 20)
        self.site.hook = lambda host, target: hang.wait(20) and None if target in ("/docs/3", "/docs/5") else None
        self.center.start()
        ident = self.add("https://a.example/docs")
        until(lambda: self.site.running.get("a.example") == 2 and (self.center.detail(ident)["progress"] or {}).get("done") == 3, "the pages before it")
        began = time.monotonic()
        self.center.stop(ident)
        until(lambda: self.center.detail(ident)["state"] == "idle", "the end", 1.0)
        self.assertLess(time.monotonic() - began, 1.0)
        got = self.center.detail(ident)
        self.assertEqual((got["version"], got["last"]["ok"], [p["title"] for p in got["page_list"]]), (0, False, ["0", "1", "2"]))
        hang.set()
        self.center.check(ident)
        until(lambda: self.center.detail(ident)["version"] == 1, "the next check")
        self.assertEqual(self.center.detail(ident)["pages"], 20)

    def test_deleted_while_it_is_read(self):
        hang = threading.Event()
        self.addCleanup(hang.set)
        self.site.docs("a.example", 20)
        self.site.hook = lambda host, target: hang.wait(20) and None if target == "/docs/5" else None
        self.center.start()
        ident = self.add("https://a.example/docs")
        until(lambda: self.center.store.pages(ident), "some pages")
        self.center.delete(ident)
        again = self.add("https://a.example/docs")              # the same name, while the old check may still go on
        hang.set()
        got = self.read(again)[0]
        self.assertEqual((again, got["version"], got["pages"], got["last"]["ok"]), (ident, 1, 20, True))
        self.center.delete(again)
        until(lambda: not self.center.doing, "the end")
        self.assertEqual((self.center.store.pages(ident), os.path.exists(os.path.join(self.tmp, "a", ident))), ({}, False))

    def test_followed_links_end_the_same_as_one_at_a_time(self):
        dice, names = random.Random(7), [f"/g/p{n}" for n in range(60)]
        links = {"/g/": names[:3], **{n: [f"/g/p{min(i * 3 + k, 59)}" for k in (0, 1, 2)] + dice.sample(names, 3) + ["/g/", "/other"] for i, n in enumerate(names, 1)}}
        self.site.addresses["a.example"] = "93.184.216.34"
        for name, to in links.items():
            self.site.put(f"https://a.example{name}", f"<title>{name}</title><nav>{''.join(f'<a href={u!r}>x</a>' for u in to)}</nav><main>{name}{LONG * 4}</main>")
        self.site.put("https://a.example/g/p9", status=500), self.site.put("https://a.example/g/p11", status=404)
        slow = {n: dice.random() * 0.06 for n in names}
        self.site.takes = lambda target: slow.get(target, 0.0)

        def kept(name):
            center, self.site.asked = self.make(name), []
            center.refresh(ident := self.add("https://a.example/g/", center))
            pages = [r for r in self.site.urls() if "/g/p" in r]
            self.assertEqual(len(pages), len(set(pages)), "a page was asked for twice")
            drop = lambda rows, *keys: [{k: v for k, v in r.items() if k not in keys} for r in rows]
            return drop(center.store.pages(ident).values(), "fetched"), drop(center.detail(ident)["checks"], "at", "seconds"), sorted(pages)
        with mock.patch.object(kc.ls, "CRAWL_MAX", 40):
            together = kept("together")
            with mock.patch.object(kc, "PAGES_AHEAD", 1), mock.patch.object(web, "HOST_AT_ONCE", 1):
                alone = kept("alone")
        self.assertEqual(together, alone)
        self.assertEqual((len(alone[2]), max(p["at"] for p in alone[0])), (39, 40))       # and the page of the link

    def test_a_full_source_ends_the_same(self):
        self.site.docs("a.example", 30)
        with mock.patch.object(kc, "SOURCE_CHARS", 1000):
            self.center.refresh(ident := self.add("https://a.example/docs"))
        errors = [p["error"] for p in self.center.store.pages(ident).values()]
        full = errors.index("the source is full: link to a part of it")
        self.assertEqual((set(errors[:full]), set(errors[full:])), ({None}, {"the source is full: link to a part of it"}))
        self.assertLess(len([r for r in self.site.log if r[1][6:].isdigit()]), full + kc.PAGES_AHEAD + 1)


class Kept(unittest.TestCase):
    """The connections, with a server on this machine in place of port 443."""

    def setUp(self):
        outer, self.opened, self.end_after = self, [], None

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                status = {"/no": 404, "/same": 304}.get(self.path, 200)
                self.send_response(status)
                if status != 304:
                    self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok" if status != 304 else b"")
                self.close_connection = self.path == outer.end_after            # without a word about it

            def log_message(self, *_):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close), self.addCleanup(self.server.shutdown)

        class Plain(http.client.HTTPConnection):
            def __init__(self, host, address):
                super().__init__(host, timeout=5)
                self.address = address

            def connect(self):
                outer.opened.append((self.host, self.address))
                self.sock = web.socket.create_connection(("127.0.0.1", outer.server.server_port), 5)
        patch = mock.patch.object(web, "_Pinned", Plain)
        patch.start(), self.addCleanup(patch.stop)
        self.at = {"a.example": "93.184.216.34", "b.example": "93.184.216.35"}
        self.web = web.Web(resolve=lambda host, port, **_: [(2, 1, 6, "", (self.at[host], port))])
        self.addCleanup(self.web.close)

    def get(self, *paths, host="a.example"):
        return [self.web.get(f"https://{host}{p}", robots=False).status for p in paths]

    def test_a_connection_is_used_again(self):
        self.assertEqual(self.get("/a", "/b", "/same", "/c"), [200, 200, 304, 200])
        self.assertEqual(self.opened, [("a.example", "93.184.216.34")])
        self.assertEqual(self.get("/a", host="b.example"), [200])                       # another host never gets it
        self.assertEqual(self.opened[1:], [("b.example", "93.184.216.35")])
        self.assertEqual(self.get("/no", "/a"), [404, 200])                              # its body was not read
        self.assertEqual(len(self.opened), 3)

    def test_one_that_the_site_ended_is_replaced(self):
        self.end_after = "/last"
        self.assertEqual(self.get("/a", "/last"), [200, 200])
        time.sleep(0.1)
        self.assertEqual(self.get("/b"), [200])
        self.assertEqual(self.opened, [("a.example", "93.184.216.34")] * 2)              # the address that was checked
        with mock.patch.object(web, "IDLE_S", 0.0):
            self.assertEqual(self.get("/c"), [200])
        self.assertEqual(len(self.opened), 3)
        self.web.close()
        self.assertEqual([c for idle in self.web.idle.values() for c in idle], [])


class Ahead(Sites):
    """Vectors of a source whose check still runs."""
    def setUp(self):
        super().setUp()
        self.index, self.asked = self.center.index, []

        def embed(texts, passages=False):
            self.asked.extend(texts if passages else [])
            return [[1.0, len(t)] for t in texts], "m"
        self.index.embed, self.index.busy, self.index.space = embed, lambda: None, lambda: None

    def held(self):
        """The check stands at the page 2 of 4 until the event is set."""
        go = threading.Event()
        self.addCleanup(go.set)
        self.site.hook = lambda host, target: go.wait(10) and None if target == "/docs/2" else None
        return go

    def state(self, ident):
        return self.index.states()[ident]

    def rows(self, sql):
        with contextlib.closing(self.index._db()) as db:
            return db.execute(sql).fetchall()

    def test_made_while_it_reads_and_used_once_it_is_over(self):
        self.site.docs("a.example", 4)
        go = self.held()
        self.center.start()
        ident = self.add("https://a.example/docs")
        until(lambda: len(self.asked) >= 2 and self.index.now is None, "the first two pages")
        self.assertEqual((self.state(ident)["state"], self.state(ident)["passages"], len(self.asked)), ("none", 0, 2))
        self.assertEqual(self.center.search({"query": "page"})["passages"], [])          # nothing of half a source
        go.set()
        self.read(ident)
        until(lambda: self.state(ident)["state"] == "ready" and not self.state(ident)["making"], "the index")
        self.assertEqual((self.state(ident)["passages"], self.state(ident)["vectors"], len(self.asked), len(set(self.asked))), (4, 4, 4, 4))     # none made twice
        self.assertEqual((self.index.pieces, len(self.rows("SELECT * FROM ahead"))), ({}, 0))

    def test_the_old_version_stays_until_then_and_only_the_new_text_is_asked_for(self):
        self.site.docs("a.example", 4)
        self.center.start()
        ident = self.add("https://a.example/docs")
        self.read(ident)
        until(lambda: self.state(ident)["vectors"] == 4, "the vectors")
        self.asked.clear()
        self.site.put("https://a.example/docs/0", f"# 0\nChanged since.{LONG}", type="text/markdown")
        go = self.held()
        self.center.check(ident)
        until(lambda: self.asked and self.index.now is None, "the changed page")
        self.assertEqual((len(self.asked), "Changed since" in self.asked[0], self.state(ident)["vectors"]), (1, True, 4))
        self.assertFalse(any("Changed since" in p["text"] for p in self.center.search({"query": "changed since"})["passages"]))
        go.set()
        until(lambda: self.center.detail(ident)["version"] == 2 and self.state(ident)["state"] == "ready" and not self.state(ident)["making"], "the new version")
        self.assertEqual((len(self.asked), self.state(ident)["vectors"], len(self.rows("SELECT * FROM vectors"))), (1, 4, 4))      # the old page's is gone

    def test_deleted_while_it_reads(self):
        self.site.docs("a.example", 4)
        go = self.held()
        self.center.start()
        ident = self.add("https://a.example/docs")
        until(lambda: len(self.asked) >= 2 and self.index.now is None, "the first two pages")
        self.center.delete(ident)
        go.set()
        until(lambda: not self.rows("SELECT * FROM vectors") and not self.rows("SELECT * FROM ahead"), "the clean-up")
        self.assertEqual(self.index.pieces, {})

    def test_what_is_told_and_those_of_a_whole_source_go_first(self):
        b = self.center.create({"name": "B"})["id"]
        self.index.expect(b, "k", "", "# T\n" + LONG)
        self.index.busy = lambda: "a request is running"
        self.assertTrue(self.index.wake.is_set())
        self.index.wake.clear()
        self.assertTrue(self.index.vectorize())
        self.assertEqual({k: self.index.now[k] for k in ("source", "done", "total", "waits")}, {"source": b, "done": 0, "total": 1, "waits": "a request is running"})
        self.index.expect(b, "k2", "", "# T2\n" + LONG)
        self.assertFalse(self.index.wake.is_set())      # its thread is at them already
        docs = self.center.create({"name": "Files"})["id"]
        body = ("# File\n" + LONG).encode()
        self.center.upload(docs, "f.md", lambda n: body, len(body))
        self.index.catch_up()
        self.index.busy, group = lambda: None, []
        embed = self.index.embed
        self.index.embed = lambda texts, passages=False: (group.append(self.index.now["source"]), embed(texts))[1]
        self.index.wake.clear()
        self.assertFalse(self.index.vectorize())
        self.assertEqual(group, [docs, b])


if __name__ == "__main__":
    unittest.main()
