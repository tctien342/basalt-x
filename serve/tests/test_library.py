"""From a library's name to its own documentation (serve/knowledge/library.py), against a Context7 and a GitHub that live in memory."""
import json
import tempfile
import unittest

from serve.knowledge import center as kc
from serve.knowledge import library, web
from serve.tests.test_knowledge import COMMIT, Site
from serve.train.store import Invalid

SEARCH = "https://context7.com/api/v2/libs/search?libraryName=next+js&query=next+js"


def page(settings) -> str:
    """The library's page as Context7 sends it: JSON in a string of a script, quotes in the values too."""
    data = "8:" + json.dumps(["$", None, {"username": "o", "initialLibraryData": {"settings": settings, "more": 1}}], separators=(",", ":"))
    return f"<html><script>self.__next_f.push([1,{json.dumps(data)}])</script></html>"


class Library(unittest.TestCase):
    def setUp(self):
        self.site = Site(**{"context7.com": "76.76.21.21"})
        self.site.put("https://context7.com/robots.txt", "User-agent: *\nDisallow: /api/", type="text/plain")

    def tree(self, *paths, repo="o/n", ref="main", **more):
        self.site.put(f"https://api.github.com/repos/{repo}/commits/{ref}", COMMIT)
        self.site.put(f"https://api.github.com/repos/{repo}/git/trees/{COMMIT}?recursive=1",
                      json.dumps({"tree": [{"type": "blob", "path": p, "size": 10, "sha": "1"} for p in paths], **more}), type="application/json")

    def origin(self, ident="o/n", **settings):
        self.site.put(f"https://context7.com/{ident}", page({"title": 'The "N"', "docsRepoUrl": "https://github.com/o/n", "folders": [], "branch": "main", **settings}))
        got = library.origin(self.site.web(), ident)
        return got["name"], [(r["link"], r["files"]) for r in got["links"]]

    def test_search(self):
        self.site.put(SEARCH, json.dumps({"results": [
            {"id": "/vercel/next.js", "title": "Next.js", "description": "A  React\nframework", "stars": 5}, {"id": "/websites/nextjs", "title": "Next.js", "stars": -1}, {"id": "/a/../../b/c"}, 7]}))
        self.assertEqual(library.search(self.site.web(), "next js"), [
            {"id": "vercel/next.js", "name": "Next.js", "about": "A React framework", "stars": 5, "site": False},
            {"id": "websites/nextjs", "name": "Next.js", "about": "", "stars": None, "site": True}])

    def test_search_that_fails_says_what_to_do(self):
        for status, body in ((429, ""), (500, ""), (200, "<html>"), (200, '{"results": {}}'), (200, "[]")):
            self.site.put(SEARCH, body, status)
            with self.assertRaisesRegex(web.WebError, "paste the link"):
                library.search(self.site.web(), "next js")

    def test_the_folders_it_names(self):
        self.assertEqual(self.origin(folders=["docs", "../x", "/guide/", "*"], branch="feat/x"),
                         ('The "N"', [("https://github.com/o/n/tree/feat%2Fx/docs", None), ("https://github.com/o/n/tree/feat%2Fx/guide", None)]))

    def test_without_folders_the_repository_is_looked_at(self):
        """As in tailwindcss.com: the blog is not the documentation, so both are offered."""
        self.tree("README.md", "src/app/x.tsx", ".github/a.md", *(f"src/docs/{i}.mdx" for i in range(9)), *(f"src/blog/{i}/index.mdx" for i in range(4)), "src/one/a.md")
        self.assertEqual(self.origin()[1], [("https://github.com/o/n/tree/main/src/docs", 9), ("https://github.com/o/n/tree/main/src/blog", 4), ("https://github.com/o/n/tree/main/src", 14)])

    def test_one_folder_or_the_whole_repository(self):
        self.tree(*(f"docs/{i}.md" for i in range(5)))
        self.assertEqual(self.origin()[1], [("https://github.com/o/n/tree/main/docs", 5)])
        self.tree("README.md", "CHANGES.md")
        self.assertEqual(self.origin()[1], [("https://github.com/o/n/tree/main", 2)])
        self.tree(truncated=True)
        self.assertEqual(self.origin()[1], [("https://github.com/o/n/tree/main", None)])
        self.tree("a.c")
        with self.assertRaisesRegex(web.WebError, "no Markdown"):
            self.origin()

    def test_a_site(self):
        self.assertEqual(self.origin("websites/n", docsRepoUrl="https://n.example/docs")[1], [("https://n.example/docs", None)])

    def test_a_page_that_says_nothing(self):
        for settings in ({"docsRepoUrl": "http://n.example/"}, {"docsRepoUrl": None}, {"docsRepoUrl": "https://github.com/only-an-owner"}):
            with self.assertRaisesRegex(web.WebError, "paste the link"):
                self.origin(**settings)
        for body in ("<html>", 'initialLibraryData\\":{\\"other\\":1}"', 'initialLibraryData\\":{\\"settings\\":{\\"title', 'initialLibraryData\\":{\\"settings\\":[]}"'):
            self.site.put("https://context7.com/o/n", body)
            with self.assertRaisesRegex(web.WebError, "paste the link"):
                library.origin(self.site.web(), "o/n")
        with self.assertRaisesRegex(web.WebError, "no library"):
            library.origin(self.site.web(), "no/thing")
        with self.assertRaises(web.WebError):
            library.origin(self.site.web(), "https://x.example/a")

    def test_the_verb(self):
        with tempfile.TemporaryDirectory() as tmp:
            center = kc.KnowledgeCenter(tmp, web=self.site.web)
            self.site.put("https://context7.com/o/n", page({"title": "N", "docsRepoUrl": "https://github.com/o/n", "folders": ["docs"], "branch": "main"}))
            for ident in ("o/n", "/o/n", "https://context7.com/o/n/llms.txt?tokens=5"):
                self.assertEqual(center.find({"library": ident})["links"][0]["link"], "https://github.com/o/n/tree/main/docs")
            for bad in ({}, {"name": ""}, {"name": 3}, {"name": "a", "library": "b"}, {"q": "a"}, {"name": "a" * 301}):
                with self.assertRaises(Invalid, msg=bad):
                    center.find(bad)
            for verb in (center.look, center.create):          # its excerpts never become a source
                with self.assertRaises(Invalid) as at:
                    verb({"link": "https://context7.com/o/n/llms.txt"})
                self.assertIn("by its name", at.exception.errors["link"])


if __name__ == "__main__":
    unittest.main()
