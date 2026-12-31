"""The check of an HTML or SVG answer (serve/compare/check.py). Its text always; with a browser the pages of compare_pages.py too: BASALT_BROWSER=/path/to/lightpanda (or
chrome-headless-shell), as root on a machine with the sandbox (tools/sandbox/install.sh)."""
import argparse
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from serve.compare import check
from serve.compare.check import Checker, file_of, mending
from serve.compare.gaps import Gaps, difference
from serve.config import mini_python
from serve.tests import compare_pages

BROWSER, VENV = os.environ.get("BASALT_BROWSER"), os.environ.get("BASALT_SANDBOX_VENV", "/opt/basalt-sandbox/venv")
NS = 'xmlns="http://www.w3.org/2000/svg"'
fenced = lambda text, lang="html": f"Here it is:\n\n```{lang}\n{text}\n```\nEnjoy."      # noqa: E731


class Text(unittest.TestCase):
    def setUp(self):
        self.check = Checker(None)

    def kinds(self, answer, kind="html", finish="stop"):
        got = self.check(answer, kind, finish)
        self.assertEqual((got["sound"], got["browser"]), (not got["errors"], False))
        return [e["kind"] for e in got["errors"]]

    def test_which_part_of_the_answer_is_the_file(self):
        page = "<!doctype html>\n<p>hi</p>"
        self.assertEqual(file_of(fenced("npm i", "sh") + fenced(page), "html"), (page, True))
        self.assertEqual(file_of(fenced("<p>a</p>") + fenced(page), "html"), (page, True))
        self.assertEqual(file_of("Sure!\n<html><p>a</p></html>\nDone", "html"), ("<html><p>a</p></html>", True))
        self.assertEqual(file_of("```html\n<html><p>a", "html"), ("<html><p>a", False))
        self.assertEqual(file_of("~~~~\n<p>\n```\n</p>\n~~~~", "html"), ("<p>\n```\n</p>", True))
        self.assertEqual(file_of(fenced(page) + fenced(f"<svg {NS}/>", "svg"), "svg"), (f"<svg {NS}/>", True))
        self.assertEqual(file_of("I cannot do that.", "html"), (None, True))

    def test_html(self):
        self.assertEqual(self.kinds(fenced("<!doctype html><title>t</title><script>if (a < b) x('</p>')</script><p>hi")), [])
        self.assertEqual(self.kinds("No."), ["none"])
        for cut in ("<p>a</p><script>let a = 1", "<style>p{", "<p>a</p><!-- so", "<p>a</p><div cla", "<svg viewBox='0 0 1 1'><path d='M0 0'/>"):
            self.assertEqual(self.kinds("```html\n" + cut), ["cut"], cut)
        self.assertEqual((self.kinds("```html\n<html><body><p>a"), self.kinds("```html\n<html><p>a</p></html>\n"), self.kinds(fenced("<p>a</p>"), finish="length")), (["cut"], [], ["cut"]))
        got = self.check(fenced("<p>\n<script>\nlet a"), "html")["errors"][0]
        self.assertEqual((got["line"], got["source"]), (2, "<script>"))

    def test_what_html_asks_for(self):
        asks = ('<img src="a.png">', '<script src="https://cdn.example/x.js"></script>', '<link rel="stylesheet" href="//fonts.example/a.css">', "<style>@import 'x.css';</style>", '<style>p{background:url("b.jpg")}</style>',
                '<p style="background:url(c.jpg)">', '<img srcset="a.png 1x, data:image/png;base64,aa 2x">', '<video poster="p.jpg"></video>', '<svg><image href="i.png"/></svg>')
        for text in asks:
            self.assertEqual(self.kinds(fenced(text)), ["outside"], text)
        for text in ('<a href="https://x.example">x</a>', '<img src="data:image/png;base64,aa">', '<link rel="canonical" href="https://x.example">', '<template><img src="{{x}}"></template>', '<svg><use href="#a"/></svg>', "<style>/* url(x.png) */p{fill:url(#g)}</style>", "<script>const s='<img src=\"x.png\">'</script>"):
            self.assertEqual(self.kinds(fenced(text)), [], text)

    def test_an_address_inside_another_is_none(self):
        noise = """data:image/svg+xml,%3Csvg viewBox='0 0 9 9' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence/%3E%3C/filter%3E%3Crect filter='url(%23n)'/%3E%3C/svg%3E"""
        raw = noise.replace("%3C", "<").replace("%3E", ">")
        for css in (f'background-image:url("{noise}")', f'background:url("{raw}")', f"background:url({noise})", f"""background:url('{noise.replace("'", '"')}')""", "content:'url(x.png)'", "fill:url(%23a)"):
            self.assertEqual(self.kinds(fenced(f"<style>p{{{css}}}</style><p>a")), [], css)
            self.assertEqual(self.kinds(fenced(f"<svg {NS} viewBox='0 0 9 9'><style><![CDATA[p{{{css}}}]]></style><path/></svg>", "svg"), "svg"), [], css)
        self.assertEqual(self.kinds(fenced(f"<p style=\"background:url(&quot;{noise}&quot;)\">a")), [])
        self.assertEqual(self.kinds(fenced(f'<style>p{{background:url("{raw}"),url(b.png)}}</style><p>a')), ["outside"])

    def test_a_style_sheet_that_is_made_to_be_slow(self):
        began = time.monotonic()
        for css in ("/*" * 200_000, '"\\' * 200_000, "\'\\" * 200_000, "url('\\'" * 60_000, "url( " * 100_000):
            check.addresses(css)
        self.assertLess(time.monotonic() - began, 5)

    def test_a_font_is_a_note(self):
        asks = ('<link rel="preconnect" href="https://fonts.gstatic.com"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap" rel="stylesheet">', "<style>@import url('https://fonts.bunny.net/css?family=inter');</style>",
                '<style>@import "https://use.typekit.net/abc.css";</style>', "<style>@font-face{font-family:x;src:url(https://x.example/font?id=1) format('woff2')}</style>", '<link rel="preload" as="font" href="https://x.example/f">', "<style>@font-face{src:url('a.woff2')}</style>")
        for text in asks:
            got = self.check(fenced(text + "<p>a"), "html")
            self.assertEqual((got["sound"], got["errors"], got["notes"]), (True, [], [check.FONT]), text)
        self.assertEqual(self.check(fenced('<link rel="preconnect" href="https://fonts.gstatic.com"><p>a'), "html")["notes"], [])
        got = self.check(fenced("<style>@font-face{src:url(a.woff2)} p{background:url(b.png)}</style>"), "html")
        self.assertEqual(([e["kind"] for e in got["errors"]], got["notes"]), (["outside"], [check.FONT]))
        got = self.check(fenced(f"<svg {NS} viewBox='0 0 9 9'><style>@import url('https://fonts.googleapis.com/css2?family=Inter');</style><text>a</text></svg>", "svg"), "svg")
        self.assertEqual((got["sound"], got["notes"]), (True, [check.FONT]))
        for text in ('<link rel="stylesheet" href="https://cdn.example/all.min.css">', '<script src="https://fonts.example/a.js"></script>'):
            self.assertEqual(self.kinds(fenced(text)), ["outside"], text)

    def test_svg(self):
        svg = lambda inside, attrs='viewBox="0 0 9 9"': self.kinds(fenced(f"<svg {NS} {attrs}>{inside}</svg>", "svg"), "svg")       # noqa: E731
        self.assertEqual([svg("<path d='M0 0'/>"), svg("<g><text>a</text></g>", 'width="10" height="5cm"'), svg("<rect/>", 'width="100%" height="auto" viewBox="0,0,1 1"')], [[], [], []])
        self.assertEqual([svg("<path/>", ""), svg("<path/>", 'viewBox="0 0 0 9"'), svg("<path/>", 'width="0" height="9"'), svg("<defs><path/></defs>"), svg("<g/>"), svg("<path></g>"), svg("<p>&nbsp;</p>")], [["form"]] * 7)
        self.assertEqual([svg('<image href="https://x.example/a.png"/>'), svg('<rect fill="url(http://x.example/#a)"/>'), svg("<style>@import 'a.css';</style><rect/>")], [["outside"]] * 3)
        self.assertEqual([svg('<a href="https://x.example"><path/></a>'), svg('<rect fill="url(#g)"/>')], [[], []])
        self.assertEqual((self.kinds("```svg\n<svg " + NS + ' viewBox="0 0 9 9"><path d="M0', "svg"), self.kinds("<svg viewBox='0 0 1 1'><path/></svg>", "svg"), self.kinds(fenced("<p>a</p>"), "svg")), (["cut"], ["form"], ["none"]))

    def test_xml_of_a_stranger_opens_nothing(self):
        bomb = '<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY a "' + "x" * 1000 + '">' + "".join(f'<!ENTITY {c} "{("&" + p + ";") * 20}">' for p, c in zip("abcdefg", "bcdefgh")) + f"]><svg {NS} viewBox='0 0 1 1'><text>&h;</text></svg>"
        began = time.monotonic()
        for text in (bomb, f'<!DOCTYPE svg [<!ENTITY a SYSTEM "file:///etc/passwd">]><svg {NS} viewBox="0 0 1 1"><text>&a;</text></svg>'):
            got = self.check(text if text.startswith("<?xml") is False else fenced(text, "svg"), "svg")
            self.assertEqual([e["kind"] for e in got["errors"]], ["form"])
        self.assertEqual(self.kinds(fenced(f'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://127.0.0.1:1/svg11.dtd"><svg {NS} viewBox="0 0 1 1"><path/></svg>', "svg"), "svg"), [])
        self.assertEqual(self.kinds(fenced(f"<svg {NS} viewBox='0 0 1 1'>" + "<g>" * 100_000, "svg"), "svg"), ["form"])
        self.assertLess(time.monotonic() - began, 5)

    def test_the_words_of_a_page_are_short_and_plain(self):
        e = check.error("script", "a\x1b[31m\n\u202eb" + "x" * 999, 1, ["y" * 5000 + "HERE" + "y" * 5000], 5000)
        self.assertTrue(len(e["text"]) == check.TEXT_MAX and "\x1b" not in e["text"] and "\u202e" not in e["text"] and "HERE" in e["source"] and len(e["source"]) == check.SOURCE_MAX)
        said = mending({"errors": [e] * check.ERRORS})
        self.assertLess(len(said), 6000)


class Gapped(unittest.TestCase):
    """What the browser said, judged: with no browser here."""

    def judge(self, *touched, program="Lightpanda/1.0", **seen):
        """`touched`: what the page used of the things that are watched; None: the second look failed."""
        checker, looks = Checker(None), []

        def run(text, kind, stop=None, watch=None):
            looks.append(watch)
            return None if touched == (None,) and watch else {"program": program, "errors": [], "asks": [], "empty": False, "hangs": False, "notes": 0, "touched": list(touched) if watch else [], **seen}
        checker.run = run
        got = checker(fenced("<p>a</p>"), "html")
        self.looks = len(looks)
        return got["sound"], [e["kind"] for e in got["errors"]], got["gaps"]

    @staticmethod
    def threw(text, compile=False):
        return {"errors": [{"text": text, "line": 1, "column": 0, "compile": compile}]}

    def test_an_error_counts_unless_the_page_used_what_the_browser_has_not(self):
        null = self.threw("Uncaught TypeError: Cannot read properties of null (reading 'createShader')")
        self.assertEqual((self.judge(**null), self.looks), ((False, ["script"], []), 2))
        self.assertEqual(self.judge("getContext webgl", **null), (None, [], ["WebGL"]))
        self.assertEqual(self.judge("AudioContext createAnalyser", " print", **null), (None, [], ["Web Audio", "print"]))
        self.assertEqual((self.judge("getContext webgl"), self.looks), ((True, [], []), 1))
        self.assertEqual((self.judge("getContext webgl", program="HeadlessChrome/156", **null), self.looks), ((False, ["script"], []), 1))
        self.assertEqual((self.judge("getContext webgl", **self.threw("Uncaught SyntaxError: Unexpected token ')'", True)), self.looks), ((False, ["script"], []), 1))
        self.assertEqual(self.judge(None, **null), (True, [], []))

    def test_measures_that_are_not_real(self):
        wide = "Element clientWidth"
        self.assertEqual((self.judge(hangs=True), self.judge(wide, hangs=True)), ((False, ["endless"], []), (None, [], ["page layout"])))
        self.assertEqual((self.judge(empty=True), self.judge(wide, empty=True)), ((False, ["empty"], []), (None, [], ["page layout"])))
        self.assertEqual(self.judge(" Worker", empty=True), (None, [], ["background scripts (Worker)"]))
        self.assertEqual(self.judge(wide, **self.threw("Uncaught TypeError: Cannot read properties of undefined (reading 'c')"))[0], False)
        self.assertEqual(self.judge(wide, **self.threw("Uncaught RangeError: Invalid array length"))[0], None)

    def test_an_address_outside_is_certain(self):
        self.assertEqual(self.judge("getContext webgl", asks=["a.json", "/a.json"], **self.threw("Uncaught TypeError: x is null")), (False, ["outside"], []))
        self.assertEqual(self.judge(asks=["https://fonts.googleapis.com/css2?family=Inter", "%23n"]), (True, [], []))

    def test_the_list(self):
        light = {"globals": ["Node", "Element", "Canvas", "find"], "members": {"Node": ["closest"], "Element": ["animate", "closest"], "Canvas": ["animate", "closest", "fill"]}, "parents": {"Node": "", "Element": "Node", "Canvas": "Element"}}
        full = {"globals": ["Node", "Element", "Canvas", "GPU", "moveTo", "find"],
                "members": {"Node": ["closest", "root"], "Element": ["animate", "closest", "pseudo", "a-b", "root"], "Canvas": ["animate", "fill", "closest", "reset", "pseudo", "root"], "GPU": ["x"]}}
        self.assertEqual(difference(light, full), {"": ["GPU", "moveTo"], "Canvas": ["reset"], "Element": ["pseudo"], "Node": ["root"]})
        self.assertGreater(len(Gaps().missing[""]), 300)

    def test_the_setting(self):
        self.assertEqual(mini_python('{"venv": "/v", "browser": "/b/lightpanda"}')["browser"], "/b/lightpanda")
        self.assertNotIn("browser", mini_python('{"venv": "/v"}'))
        self.assertRaises(argparse.ArgumentTypeError, mini_python, '{"venv": "/v", "browser": 1}')

    def test_a_check_that_fails_is_not_the_answers_fault(self):
        with tempfile.NamedTemporaryFile(suffix="lightpanda") as program:
            os.chmod(program.name, 0o755)
            for said in ({"ok": False, "stdout": ""}, {"ok": True, "stdout": "{"}, {"ok": True, "stdout": "[]"}):
                checker = Checker("/venv", program.name)
                checker.sandbox = type("Jail", (), {"there": "/opt/browser", "problem": lambda self: None, "run": lambda self, code, stop=None: said})()
                got = checker(fenced("<p>a</p>"), "html")
                self.assertEqual((got["sound"], got["browser"], got["errors"], got["gaps"]), (True, False, [], []))
        self.assertEqual(Checker("/venv", "/nowhere/lightpanda")(fenced("<p>a</p>"), "html")["browser"], False)


@unittest.skipUnless(BROWSER, "BASALT_BROWSER is not set")
class Browser(unittest.TestCase):
    def test_every_faulty_page_is_found_and_no_sound_one_is_blamed(self):
        def one(item):
            return item[0], Checker(VENV, BROWSER)(fenced(item[1]), item[0].rpartition(".")[2])
        with ThreadPoolExecutor(8) as pool:
            got = dict(pool.map(one, compare_pages.ALL.items()))
        self.assertEqual([n for n, g in got.items() if not g["browser"]], [])
        self.assertEqual({n: g["errors"] for n, g in got.items() if n.startswith("good") and g["sound"] is False}, {})
        self.assertEqual({n: g for n, g in got.items() if n.startswith("bad") and g["sound"] is not False}, {})
        self.assertEqual((got["bad-tetris.html"]["errors"][0]["text"], got["bad-tetris.html"]["gaps"]), ("Uncaught TypeError: Cannot read properties of undefined (reading 'color')", []))
        self.assertEqual((got["bad-snake.html"]["errors"][0]["line"], json.dumps(got["good-fetchguard.html"]["notes"])), (13, '["console: 1 items"]'))

    def test_a_browser_that_does_not_run(self):
        with tempfile.TemporaryDirectory() as folder:
            os.chmod(folder, 0o755)
            path = os.path.join(folder, "lightpanda")
            with open(path, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")
            os.chmod(path, 0o755)
            self.assertEqual((Checker(VENV, path)(fenced("<p>a</p>"), "html")["browser"], Checker(VENV, path)(fenced("<p>a</p>"), "html")["sound"]), (False, True))


if __name__ == "__main__":
    unittest.main()
