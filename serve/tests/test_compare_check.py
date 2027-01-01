"""The check of an HTML or SVG answer (serve/compare/check.py). Its text always; with a browser the pages of compare_pages.py too: BASALT_BROWSER=/path/to/chrome-headless-shell (or
lightpanda), as root on a machine with the sandbox (tools/sandbox/install.sh). BASALT_BROWSER_CHECKS: how many checks in a row the test of what is left behind makes."""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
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

    def test_what_the_shell_cannot_do_is_not_the_pages_fault(self):
        chrome, null = {"program": "HeadlessChrome/159", "where": [], "said": [], "remarks": []}, self.threw("Uncaught TypeError: Cannot read properties of null (reading 'requestDevice')")
        self.assertEqual(self.judge(**chrome, lacks=["WebGPU"], **null), (None, [], ["WebGPU"]))
        self.assertEqual(self.judge(**chrome, lacks=[], **null), (False, ["script"], []))
        self.assertEqual(self.judge(**chrome, lacks=["WebGPU"]), (True, [], []))                       # it did without
        self.assertEqual(self.judge(**chrome, lacks=["WebGPU"], **self.threw("Uncaught SyntaxError: Unexpected token ')'", True)), (False, ["script"], []))
        self.assertEqual(self.judge(**chrome, slow="drawing", empty=True), (None, [], ["3D drawing that is too slow without a graphics card"]))
        self.assertEqual(self.judge(**chrome, slow="workers"), (None, [], ["background scripts that take all the time"]))
        self.assertEqual(self.judge(**chrome, slow="drawing", **null)[:2], (False, ["script"]))         # what it threw before that counts
        link = {"text": "The shader program does not link: too many varyings", "line": 1, "column": 0, "compile": False, "limit": True}
        self.assertEqual(self.judge(**chrome, errors=[link]), (None, [], ["WebGL"]))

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
        with ThreadPoolExecutor(6) as pool:            # about 100 threads each, and the jail's user may have 1024 (sandbox.NPROC)
            got = dict(pool.map(one, compare_pages.ALL.items()))
        self.assertEqual([n for n, g in got.items() if not g["browser"]], [])
        self.assertEqual({n: g["errors"] for n, g in got.items() if n.startswith("good") and g["sound"] is False}, {})
        self.assertEqual({n: g for n, g in got.items() if n.startswith("bad") and g["sound"] is not False}, {})
        self.assertEqual((got["bad-tetris.html"]["errors"][0]["text"], got["bad-tetris.html"]["gaps"]), ("Uncaught TypeError: Cannot read properties of undefined (reading 'color')", []))
        self.assertEqual((got["bad-snake.html"]["errors"][0]["line"], got["good-fetchguard.html"]["notes"][0]), (13, "console: 1 items"))

    def test_a_browser_that_does_not_run(self):
        with tempfile.TemporaryDirectory() as folder:
            os.chmod(folder, 0o755)
            path = os.path.join(folder, "lightpanda")
            with open(path, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")
            os.chmod(path, 0o755)
            self.assertEqual((Checker(VENV, path)(fenced("<p>a</p>"), "html")["browser"], Checker(VENV, path)(fenced("<p>a</p>"), "html")["sound"]), (False, True))


TO_CHROME = BROWSER is not None and "lightpanda" not in os.path.basename(BROWSER).lower()
page = lambda script, body="<p>x</p>": compare_pages.SHELL % ("", body, script)      # noqa: E731
EATS = page("const a=[];setInterval(()=>{for(let i=0;i<4;i++)a.push(new Uint8Array(3e7).fill(1))},5)")
TRIES = page("""const say=(...x)=>console.error(...x), read=(name,u)=>fetch(u).then(r=>r.text()).then(t=>say('READ',name,t.length)).catch(()=>{});
read('file','file:///etc/passwd');read('own','file:///opt/main.py');read('host','http://127.0.0.1:%d/');
const f=document.createElement('iframe');f.src='file:///etc/passwd';f.onload=()=>{try{say('READ frame',f.contentDocument.body.textContent.length)}catch{}};document.body.append(f);
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['x'.repeat(9e6)]));a.download='left.bin';document.body.append(a);for(let i=0;i<5;i++)a.click();
for(let i=0;i<50;i++)if(window.open('about:blank'))say('OPENED');
try{new SharedArrayBuffer(8)}catch{}""")


@unittest.skipUnless(TO_CHROME, "BASALT_BROWSER is not chrome-headless-shell")
class Shell(unittest.TestCase):
    """What only a full browser can say, and what keeps its pages in."""
    THERE = f"/opt/browser-of-{os.getpid()}"           # where the jail of these tests has it: so its processes are told from those of others

    def ours(self):
        from serve.sandbox import BrowserSandbox
        self.addCleanup(setattr, BrowserSandbox, "there", BrowserSandbox.there)
        BrowserSandbox.there = self.THERE
        checker = Checker(VENV, BROWSER)
        self.assertIsNotNone(checker.run("<p>a</p>", "html"))
        self.assertEqual(checker.sandbox.confinement, "systemd-run")
        return checker

    def test_what_a_full_browser_says(self):
        def one(item):
            name, (text, want) = item
            got = Checker(VENV, BROWSER)(fenced(text), "html")
            first = (got["errors"] or [{"kind": None, "line": None, "text": ""}])[0]
            return name, (got["sound"], first["kind"], first["line"], want[3] in first["text"], want[4] in json.dumps(got["gaps"] + got["notes"])), (*want[:3], True, True)
        heavy = "good-scene.html"
        with ThreadPoolExecutor(6) as pool:            # a small page uses a fifth of one CPU
            rows = list(pool.map(one, [x for x in compare_pages.FULL_ALL.items() if x[0] != heavy]))
        for name, got, want in [*rows, one((heavy, compare_pages.FULL_ALL[heavy]))]:
            with self.subTest(page=name):
                self.assertEqual(got, want)

    def test_who_called_it_is_said(self):
        got = Checker(VENV, BROWSER)(fenced(compare_pages.FULL_ALL["bad-stack.html"][0]), "html")
        self.assertEqual(got["errors"][0]["stack"], [["inner", 12], ["outer", 14], ["", 15]])
        self.assertIn("(line 12: return x.y.z}); called from outer (line 14), line 15", mending(got))

    def test_a_page_gets_nowhere(self):
        seen = []
        with socket.create_server(("127.0.0.1", 0)) as server:
            server.settimeout(0.2)

            def serve():
                while not over.is_set():
                    try:
                        seen.append(server.accept())
                    except OSError:
                        pass
            over = threading.Event()
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                got = Checker(VENV, BROWSER)(fenced(TRIES % server.getsockname()[1]), "html")
            finally:
                over.set()
                thread.join()
        said = " ".join(got["notes"])
        self.assertEqual((got["browser"], "READ" in said, "OPENED" in said, seen), (True, False, False, []), got)
        self.assertTrue(any("127.0.0.1" in e["text"] for e in got["errors"]), got)

    def test_whoever_breaks_out_of_the_browser_is_still_in_the_jail(self):
        """The same jail with a program of its own in the browser's place, as if the page had taken the browser over."""
        checker = self.ours()
        code = """import os, socket
def can(f):
    try: f(); return True
    except OSError: return False
net = lambda host, port: can(lambda: socket.create_connection((host, port), 2))
print(dict(uid=os.getuid() == 0, root=can(lambda: os.listdir("/root")), passwd=os.path.exists("/etc/passwd"), cards=[x for x in os.listdir("/dev") if "nvidia" in x or x == "dri"],
  lan=net("192.168.14.30", 8080), here=net("127.0.0.1", 8080), nets=[n for _, n in socket.if_nameindex()], writes=[p for p in ("/opt/x", "/usr/x", "/etc/x", "/x", "/opt/browser/x") if can(lambda: open(p, "w"))],
  others=len([p for p in os.listdir("/proc") if p.isdigit()]) > 5, idle=os.sched_getscheduler(0) == os.SCHED_IDLE, nice=os.nice(0)))"""
        got = checker.sandbox.run(code)
        self.assertEqual(eval(got["stdout"] or "None"), dict(uid=False, root=False, passwd=False, cards=[], lan=False, here=False, nets=["lo"], writes=[], others=False, idle=True, nice=19), got)

    @staticmethod
    def left():
        """What a check could leave behind on the machine."""
        shells = [pid for pid in os.listdir("/proc") if pid.isdigit() and Shell.runs(pid)]
        return {"processes": shells, "fds": len(os.listdir("/proc/self/fd")), "threads": threading.active_count(),
                **{folder: sorted(n for n in os.listdir(folder) if any(w in n.lower() for w in ("chrom", "profile", "left.bin", ".org.", "scoped_dir", "swift"))) for folder in ("/tmp", "/dev/shm", "/var/tmp")}}

    @staticmethod
    def runs(pid):
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                return Shell.THERE in f.read()
        except OSError:
            return False

    def gone(self, before):
        until = time.monotonic() + 5                   # the kernel takes a moment to put a namespace away
        while (now := self.left()) != before and time.monotonic() < until:
            time.sleep(0.05)
        self.assertEqual(now, before)

    def test_nothing_is_left(self):
        checks = int(os.environ.get("BASALT_BROWSER_CHECKS", "10"))
        checker = self.ours()
        before, ends = self.left(), []
        self.assertEqual(before["processes"], [])
        for i in range(checks):
            way, stop = ("good", "faulty", "eats", "webgl", "stopped")[i % 5], threading.Event()
            if way == "stopped":                       # while it hangs, as when a comparison is stopped
                threading.Timer(2, stop.set).start()
            text = {"good": compare_pages.ALL["good-snake.html"], "faulty": compare_pages.ALL["bad-tetris.html"], "eats": EATS, "webgl": compare_pages.ALL["good-cube.html"], "stopped": compare_pages.FULL_ALL["bad-loop.html"][0]}[way]
            got = checker(fenced(text), "html", stop=stop)
            ends.append((way, got["browser"], got["sound"]))
        self.assertEqual(set(ends), {("good", True, True), ("faulty", True, False), ("eats", False, True), ("webgl", True, True), ("stopped", False, True)})      # cut short or out of memory: the check's failure, not the answer's
        self.gone(before)

    def test_it_ends_with_the_time_and_with_its_caller(self):
        checker = self.ours()
        before = self.left()
        checker.sandbox.wall_s = 2
        self.assertIsNone(checker.run(compare_pages.FULL_ALL["bad-loop.html"][0], "html"))
        self.gone(before)
        code = f"from serve.compare.check import Checker\nfrom serve.sandbox import BrowserSandbox\nfrom serve.tests import compare_pages as p\nBrowserSandbox.there = {self.THERE!r}\nChecker({VENV!r}, {BROWSER!r}).run(p.FULL_ALL['bad-loop.html'][0], 'html')"
        caller = subprocess.Popen([sys.executable, "-c", code])
        try:
            until = time.monotonic() + 20
            while len(self.left()["processes"]) < 4 and time.monotonic() < until:
                time.sleep(0.05)
            self.assertGreater(len(self.left()["processes"]), 3)
        finally:
            os.kill(caller.pid, signal.SIGKILL)        # as when the bridge is killed
            caller.wait()
        self.gone(before)


if __name__ == "__main__":
    unittest.main()
