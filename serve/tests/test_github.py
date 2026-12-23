"""What the server asks GitHub (serve/github.py) and the owner's tokens (serve/tokens.py): where a token goes and where it never stands, the limit, and how many requests a check costs.
GitHub is a stand-in; no token here is a real one."""
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import github, skills, tokens
from serve.api import skills as skills_api
from serve.knowledge import center as kc
from serve.knowledge import web
from serve.tests.test_knowledge import COMMIT, LONG, Site
from serve.tests.test_train import Base

TOKEN = "github_pat_" + "Zq7" * 12
API = "https://api.github.com/repos/o/r"
NEXT = "b" * 40


def hub(site, commit=COMMIT, files=("SKILL.md",), refs=("HEAD", "main"), base=""):
    """A repository at `commit`; its head answers 304 to who names it, as GitHub does."""
    for ref in refs:
        site.put(f"{API}/commits/{ref}", commit, type="text/plain", etag=f'"{commit}"')
    site.put(f"{API}/git/trees/{commit}{base}?recursive=1", json.dumps({"tree": [{"path": f, "type": "blob", "sha": commit[0] + f, "size": 9} for f in files]}))
    for f in files:
        site.put(f"https://raw.githubusercontent.com/o/r/{commit}/{base[1:] + '/' if base else ''}{f}", f"---\nname: r\ndescription: x\n---\n# {f}{LONG}", type="text/plain")


def over(site, url, seconds=600):
    site.put(url, '{"message": "API rate limit exceeded for 1.2.3.4"}', status=403, type="application/json", x_ratelimit_remaining="0", x_ratelimit_reset=str(int(time.time()) + seconds))


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.site, self.token = Site(**{"evil.example": "93.184.216.34"}), None
        for p in (mock.patch.object(github, "_source", lambda: self.token), mock.patch.dict(github._over, clear=True), mock.patch.object(github, "Web", self.site.web)):
            p.start()
            self.addCleanup(p.stop)

    def api_calls(self):
        """The requests that count for GitHub's limit: robots.txt of its API would be one too."""
        got = [u.removeprefix("https://api.github.com/") for u, _, _ in self.site.asked if "//api.github.com/" in u]
        self.site.asked.clear()
        return got


class Requests(Case):
    def test_the_token_goes_to_the_api_only(self):
        self.token = TOKEN
        hub(self.site)
        self.site.put(f"{API}/commits/moved", status=301, location=f"{API}/commits/main")
        self.site.put(f"{API}/commits/away", status=302, location="https://evil.example/x")
        self.site.put("https://evil.example/x", status=302, location=f"{API}/commits/main")
        w = self.site.web()
        self.assertEqual(github.head(w, "o/r", "moved"), COMMIT)
        github.head(w, "o/r", "away")
        github.raw(w, github.raw_url("o/r", COMMIT, "SKILL.md"))
        sent = [(u, h.get("Authorization")) for u, h, _ in self.site.asked if not u.endswith("robots.txt")]
        self.assertEqual([a is not None for _, a in sent], [True, True, True, False, False, False])     # after the way over another host it is gone for good
        self.assertTrue(all(u.startswith("https://api.github.com/") for u, a in sent if a))
        self.site.put(f"{API}/commits/main", status=302, location="http://api.github.com/x")
        with self.assertRaises(web.Refused):
            github.head(w, "o/r", "main")

    def test_a_private_file_comes_from_the_api(self):
        url = github.raw_url("o/r", COMMIT, "docs/a b.md")
        self.site.put(f"{API}/contents/docs/a%20b.md?ref={COMMIT}", "private", type="text/plain")
        self.assertEqual((github.raw(self.site.web(), url).status, self.api_calls()), (404, []))
        self.token = TOKEN
        got = github.raw(self.site.web(), url)
        self.assertEqual((got.status, got.text(), got.url), (200, "private", url))

    def test_nothing_is_asked_until_the_limit_is_over(self):
        over(self.site, f"{API}/commits/HEAD")
        for _ in range(3):
            with self.assertRaisesRegex(github.Limited, r"^GitHub's limit is reached, again at \d\d:\d\d UTC; a token raises it \(Engine page, Access\)$") as got:
                github.head(self.site.web(), "o/r")
        self.assertEqual(len(self.api_calls()), 1)
        self.assertGreater(github.again(got.exception.limit), time.time() + 500)
        self.token = TOKEN                          # it has a limit of its own
        self.assertEqual(github.again(got.exception.limit), 0)
        hub(self.site)
        self.assertEqual(github.head(self.site.web(), "o/r"), COMMIT)
        self.site.put(f"{API}/commits/HEAD", status=403, retry_after="30")      # the second kind of limit
        with self.assertRaisesRegex(github.Limited, "UTC$") as got:
            github.head(self.site.web(), "o/r")
        self.assertLess(got.exception.limit["until"], time.time() + 40)

    def test_other_refusals(self):
        for status, why in ((403, "GitHub answered 403"), (404, "or it is private and needs a token"), (401, "refused the token")):
            self.site.put(f"{API}/commits/HEAD", '{"message": "raw"}', status=status)
            with self.assertRaisesRegex(web.WebError, why):
                github.head(self.site.web(), "o/r")


class Skills(Case):
    def setUp(self):
        super().setUp()
        hub(self.site)
        self.now = time.time()
        self.lib = self.library()
        self.lib.add("https://github.com/o/r")

    def library(self):
        return skills.SkillsLibrary(Path(self.tmp) / "skills", web=self.site.web, clock=lambda: self.now)

    def test_one_request_a_repository_and_none_before_its_time(self):
        self.assertEqual(self.api_calls(), ["repos/o/r/commits/HEAD", f"repos/o/r/git/trees/{COMMIT}?recursive=1"])
        lib = json.loads(self.lib.library_path.read_text())
        lib["skills"]["again"] = {**lib["skills"]["r"], "id": "again"}                  # two skills of one repository
        self.lib.library_path.write_text(json.dumps(lib))
        self.lib.check()
        self.assertEqual((self.site.asked[0][1]["If-None-Match"], self.api_calls()), (f'"{COMMIT}"', ["repos/o/r/commits/HEAD"]))
        self.library().check(skills.CHECK_EVERY_S)                                      # the server was started again
        self.assertEqual(self.api_calls(), [])
        self.now += skills.CHECK_EVERY_S + 1
        hub(self.site, NEXT)
        self.library().check(skills.CHECK_EVERY_S)
        self.assertEqual((self.api_calls(), self.lib.get("r")["update"]["available"], self.lib.get("again")["update"]["latest"]), (["repos/o/r/commits/HEAD"], True, NEXT))

    def test_the_limit(self):
        over(self.site, f"{API}/commits/HEAD")
        self.lib.check()
        upd = self.lib.get("r")["update"]
        self.assertEqual((upd["limit"]["named"], upd["latest"], "rate limit" in upd["error"], "1.2.3.4" in json.dumps(upd)), (False, COMMIT, False, False))
        self.api_calls()
        self.lib.check(skills.CHECK_EVERY_S)
        self.assertEqual(self.api_calls(), [])
        github._over.clear()
        hub(self.site)
        self.now = upd["limit"]["until"] + 1
        self.lib.check(skills.CHECK_EVERY_S)
        self.assertEqual((self.lib.get("r")["update"]["error"], "limit" in self.lib.get("r")["update"]), (None, False))
        over(self.site, f"{API}/commits/HEAD")
        code, got = skills_api.post(mock.Mock(skills=self.lib), "/v1/skills", {"source": "https://github.com/o/r"})
        self.assertEqual((code, got["error"]["limit"]["named"]), (502, False))


class Knowledge(Case):
    def test_requests_of_a_check_and_the_wait(self):
        now = [time.time()]
        center = kc.KnowledgeCenter(self.tmp, clock=lambda: now[0], web=self.site.web)
        hub(self.site, files=("a.md",), base=":docs")
        self.site.put(f"https://raw.githubusercontent.com/o/r/{COMMIT}/README.md", "# Tool", type="text/plain")
        ident = center.create({"link": "https://github.com/o/r/tree/main/docs"})["id"]
        center.asked.clear()
        center.refresh(ident)
        self.assertEqual([u.split("?")[0].split("/")[3] for u in self.api_calls()], ["commits", "git", "license"])
        self.assertEqual(center.detail(ident)["subject"], "Tool")
        center.refresh(ident)
        self.assertEqual(self.api_calls(), ["repos/o/r/commits/main"])
        over(self.site, f"{API}/commits/main")
        center.refresh(ident)
        last, due = center.detail(ident)["last"], center.detail(ident)["next"]
        self.assertEqual((last["ok"], due, center._due()), (False, last["limit"]["until"], None))
        now[0] = due
        self.assertEqual(center._due(), ident)
        now[0] -= 100
        self.token = TOKEN
        self.assertEqual(center._due(), ident)


class Tokens(Base):
    def setUp(self):
        super().setUp()
        self.site = Site()
        for p in (mock.patch.object(github, "Web", self.site.web), mock.patch.dict(github._over, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(github.set_token_source, lambda: None)

    def test_set_tried_replaced_and_deleted_and_never_shown(self):
        path, file, out = "/v1/engine/secrets", os.path.join(self.tmp, "train", "secrets.json"), io.StringIO()
        rate = {"resources": {"core": {"limit": 5000, "remaining": 4987, "reset": 1_800_000_000}}}
        self.site.put("https://api.github.com/rate_limit", json.dumps(rate), type="application/json")
        said = []
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            said.append(self.request("POST", path, {"hf-token": "hf_abcdefgh1234"}))
            said.append(self.request("POST", path, {"github-token": TOKEN}))
            self.assertEqual((github._source(), os.stat(file).st_mode & 0o777), (TOKEN, 0o600))
            said.append(self.request("POST", path + "/check", {"name": "github-token"}))
            self.assertEqual(said[-1][1]["github-token"] | {"checked": 0}, {"set": True, "hint": TOKEN[-4:], "checked": 0, "user_ok": True, "left": 4987, "limit": 5000, "reset": 1_800_000_000})
            self.assertEqual(said[-1][1]["hf-token"]["set"], True)
            self.site.put("https://api.github.com/rate_limit", status=401)
            said.append(self.request("POST", path + "/check", {"name": "github-token"}))
            self.assertEqual(said[-1][1]["github-token"]["user_ok"], False)
            for bad in ({"github-token": "a b" + TOKEN}, {"other": TOKEN}, {}):
                said.append(self.request("POST", path, bad))
                self.assertEqual(said[-1][0], 400)
            for url in (path, "/v1/train", "/v1/status", "/v1/skills", "/api/salty/config"):
                said.append(self.request("GET", url))
            said.append(self.request("POST", path, {"github-token": None}))
        self.assertEqual((said[-1][1]["github-token"]["set"], said[-1][1]["hf-token"]["set"], github._source()), (False, True, None))
        self.assertNotIn(TOKEN, json.dumps(said) + out.getvalue())
        self.assertNotIn(TOKEN, open(file).read())

    def test_a_file_of_the_older_server(self):
        file = Path(self.tmp) / "old.json"
        file.write_text(json.dumps({"hf-token": "hf_abcdefgh1234", "checked": 5, "user_ok": True}))
        got = tokens.Secrets(file)
        self.assertEqual(got.describe()["hf-token"], {"set": True, "hint": "1234", "checked": 5, "user_ok": True})
        self.assertEqual(got.set({"github-token": TOKEN})["hf-token"]["user_ok"], True)
        got.keep("search", {"url": "https://s.example", "value": "sesame"})                 # another part's own entry
        self.assertEqual((got.token("hf-token"), got.token("github-token"), got.set({"hf-token": None})["github-token"]["set"]), ("hf_abcdefgh1234", TOKEN, True))
        self.assertEqual((got.entry("search")["value"], got.entry("hf-token"), "search" in got.describe()), ("sesame", {}, False))
        with self.assertRaises(ValueError):
            got.set({"search": "sesame99"})
        got.keep("search", None)
        self.assertEqual((got.entry("search"), got.token("github-token"), os.stat(file).st_mode & 0o777), ({}, TOKEN, 0o600))


if __name__ == "__main__":
    unittest.main()
