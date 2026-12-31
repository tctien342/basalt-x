"""The owner's backgrounds (serve/grounds, serve/api/grounds.py): what the model is asked, versions, mending, what the page sends back, a restart, the setting of the comparisons and the check.
The engine is the scripted server of test_compare; the check runs in the real browser when there is one (BASALT_BROWSER, BASALT_SANDBOX_VENV)."""
import os
import re
import threading
import types
import unittest

from serve.api import grounds as api
from serve.compare import patch as patches
from serve.grounds import check as checks
from serve.grounds import grounds as module
from serve.grounds.grounds import GUIDE, Grounds
from serve.grounds.store import Store
from serve.helper import Helper
from serve.tests.test_compare import Held, Scripted, change

CODE = "// Quiet harbour\nfunction ground(x, at) {\n  x.fillRect(0, 0, at.w, at.h)\n  x.stroke()\n}"
ANSWER = f"```js\n{CODE}\n```"


class Written(Scripted):
    def setUp(self):
        super().setUp()
        for name, value in (("AGAIN_S", 0.02), ("LOOK_S", 0.02)):
            self.addCleanup(setattr, module, name, getattr(module, name))
            setattr(module, name, value)
        self.httpd.say = lambda body: ("hmm", ANSWER, "stop")
        self.grounds, self.helper = None, Helper()
        self.helper.services.append(self.svc)
        self.job = self.helper.job("compare-backgrounds", lambda: self.svc.model)
        self.fresh()
        self.addCleanup(lambda: self.grounds.close())

    def fresh(self, start=True):
        """As after a restart of the server."""
        if self.grounds is not None:
            self.grounds.close()
        self.center.followers.clear()
        self.grounds = Grounds(Store(self.tmp), self.center, self.look, self.job)
        if start:
            self.grounds.start()

    def look(self, code, stop=None):
        return (False, [checks.fault("script", "foo is not defined", 4)]) if "foo" in code else (True, [])

    def over(self, ident, *states):
        self.until(lambda: self.grounds.get(ident)["state"] in (states or ("done", "failed", "stopped")))
        return self.grounds.get(ident)

    def says(self, *answers):
        """One after the other."""
        left = list(answers)
        self.httpd.say = lambda body: ("", left.pop(0), "stop")

    def test_one_is_written(self):
        got = self.grounds.add({"prompt": " a harbour at dusk "})
        self.assertEqual((got["state"], got["name"], got["version"], got["look"]), ("waiting", "a harbour at dusk", None, False))
        got = self.over(got["id"])
        self.assertEqual((got["state"], got["name"], got["code"], got["look"], got["version"], got["mended"], got["written"], got["text"]), ("done", "Quiet harbour", CODE, True, 1, 0, 0, ""))
        self.assertEqual({k: v for k, v in got["versions"][0].items() if k != "at"}, {"number": 1, "by": "model", "alias": "flash", "on": None, "asked": "a harbour at dusk", "sound": True, "faults": [], "seen": False})
        body = self.httpd.asked[0]
        self.assertEqual(sorted(body), ["messages", "model", "stream", "stream_options"])       # all else is the alias's own
        self.assertEqual((body["model"], body["messages"]), ("flash", [{"role": "system", "content": GUIDE.read_text()}, {"role": "user", "content": "a harbour at dusk"}]))
        got = self.over(self.grounds.add({"prompt": "x", "alias": "b", "name": "Mine"})["id"])
        self.assertEqual((got["name"], self.httpd.asked[1]["model"]), ("Mine", "b"))
        rows = self.grounds.list()
        self.assertEqual([r["name"] for r in rows["grounds"]], ["Mine", "Quiet harbour"])
        self.assertEqual(self.grounds.list()["seq"], rows["seq"])
        self.grounds.save(got["id"], {"name": "Yours"})
        self.assertEqual((self.grounds.list()["seq"], self.grounds.get(got["id"])["versions"][1:]), (rows["seq"] + 1, []))

    def test_the_chosen_alias_writes(self):
        self.helper.save({"jobs": {"compare-backgrounds": "a"}})
        self.assertEqual(self.grounds.list()["setting"], {"alias": "a", "writer": "a", "gone": False, "tries": 5})
        one = self.over(self.grounds.add({"prompt": "x"})["id"])
        self.assertEqual((one["alias"], one["writer"], one["versions"][0]["alias"], self.helper.shown()["jobs"][0]["last"]["by"]), (None, "a", "a", "a"))
        self.grounds.save(one["id"], {"alias": "b"})
        self.grounds.change(one["id"], {"prompt": "y"})
        self.assertEqual((self.over(one["id"])["versions"][1]["alias"], self.httpd.asked[-1]["model"]), ("b", "b"))
        del self.names["a"], self.names["b"]                                    # both are gone: the base model, and it is said
        self.assertEqual([self.grounds.get(one["id"])[k] for k in ("alias", "writer", "missing")], ["b", "flash", "b"])
        self.assertEqual(self.grounds.list()["setting"], {"alias": "a", "writer": "flash", "gone": True, "tries": 5})
        self.grounds.change(one["id"], {"prompt": "z"})
        self.assertEqual((self.over(one["id"])["state"], self.httpd.asked[-1]["model"]), ("done", "flash"))
        self.assertEqual(self.grounds.set({"alias": None, "tries": 2}), {"alias": None, "writer": "flash", "gone": False, "tries": 2})
        self.fresh()
        self.assertEqual((self.job.choice(), self.grounds.list()["setting"]["tries"]), (None, 2))
        for wrong in ({}, {"tries": None}, {"tries": 11}, {"tries": True}, {"alias": "@helper"}, {"alias": 3}):
            self.assertRaises(module.Invalid, self.grounds.set, wrong)

    def test_a_change_is_asked_for_as_a_patch(self):
        ident = self.over(self.grounds.add({"prompt": "a harbour"})["id"])["id"]
        self.says(change("  x.stroke()", "  x.fill()"))
        self.grounds.change(ident, {"prompt": "no lines"})
        got = self.over(ident)
        self.assertEqual((got["code"], got["prompt"], got["wish"], got["version"], got["name"]), (CODE.replace("stroke", "fill"), "a harbour", "no lines", 2, "Quiet harbour"))
        asked = self.httpd.asked[-1]["messages"]
        self.assertEqual([m["role"] for m in asked], ["system", "user", "assistant", "user"])
        self.assertEqual((asked[2]["content"], "no lines" in asked[3]["content"], patches.FORM in asked[3]["content"]), (ANSWER, True, True))
        self.says(change("  x.nowhere()", "  x.fill()"), ANSWER)            # it does not fit: the whole code
        self.grounds.change(ident, {"prompt": "lines again", "code": CODE + "\n// by hand"})
        got = self.over(ident)
        self.assertEqual([(v["by"], v["asked"]) for v in got["versions"]], [("model", "a harbour"), ("model", "no lines"), ("hand", ""), ("model", "lines again")])
        self.assertIn(module.WHOLE, self.httpd.asked[-1]["messages"][3]["content"])
        self.assertIn("// by hand", self.httpd.asked[-1]["messages"][2]["content"])
        self.assertEqual((got["code"], got["mended"]), (CODE, 0))

    def test_faults_are_mended(self):
        bad = ANSWER.replace("x.stroke()", "foo()")
        self.says(bad, change("  foo()", "  foo(1)"), ANSWER.replace("stroke", "fill"))
        got = self.over(self.grounds.add({"prompt": "a"})["id"])
        self.assertEqual((got["state"], got["mended"], [(v["sound"], v["asked"]) for v in got["versions"]]), ("done", 2, [(False, "a"), (False, "Mending"), (True, "Mending")]))
        self.assertIn("- foo is not defined (line 4: foo(1))", self.httpd.asked[-1]["messages"][-1]["content"])
        self.assertIn(module.WHOLE, self.httpd.asked[-1]["messages"][-1]["content"])                  # the patch left the fault as it was
        self.says(change("  x.fill()", "  foo()"), change("  foo()", "  foo(1)"), bad)
        self.grounds.set({"tries": 2})
        self.grounds.change(got["id"], {"prompt": "b"})
        got = self.over(got["id"])
        self.assertEqual((got["state"], got["why"], got["version"], len(got["versions"]), got["error"]), ("failed", "faulty", 3, 6, "Still faulty after 2 mendings: foo is not defined"))   # the good one stays the current one

    def test_a_mending_begins_from_the_best_so_far(self):
        kinds = {"x.one()": ["empty", "holes"], "x.two()": ["empty"], "x.three()": ["script"], "x.stroke()": []}
        self.look = lambda code, stop=None: next((not k, [checks.fault(x, f"It is {x}") for x in k]) for c, k in kinds.items() if c in code)
        self.fresh()
        write = lambda what: ANSWER.replace("x.stroke()", what)      # noqa: E731
        self.says(write("x.one()"), change("  x.one()", "  x.two()"), write("x.three()"), write("x.stroke()"))
        self.grounds.set({"tries": 2})
        got = self.over(self.grounds.add({"prompt": "a"})["id"])
        self.assertEqual((got["state"], got["mended"], got["tries"], got["version"], got["error"]), ("failed", 2, 2, 2, "Still faulty after 2 mendings: It is empty"))       # the best is the current one
        got = self.over(self.grounds.mend(got["id"], {"tries": 1})["id"])
        self.assertEqual((got["state"], got["mended"], got["tries"], [v["on"] for v in got["versions"]]), ("done", 1, 1, [None, 1, 2, 2]))
        asked = self.httpd.asked[-1]["messages"]
        self.assertIn("x.two()", asked[2]["content"])
        for said in ("It is empty", "keep clear of them too:\n- It is script\n- It is holes\n", module.WHOLE):
            self.assertIn(said, asked[-1]["content"])
        self.assertRaises(module.Conflict, self.grounds.mend, got["id"], {})

    def test_no_tries_and_going_on(self):
        self.says(ANSWER.replace("x.stroke()", "foo()"), ANSWER)
        got = self.over(self.grounds.add({"prompt": "a", "tries": 0})["id"])
        self.assertEqual((got["state"], got["mended"], got["version"], got["error"]), ("failed", 0, 1, "Faulty: foo is not defined"))
        self.grounds.save(got["id"], {"tries": None})
        self.assertEqual(self.grounds.mend(got["id"], {})["tries"], 5)
        self.assertEqual(self.over(got["id"])["state"], "done")
        self.httpd.say = lambda body: 400                                                   # an engine that refused
        ident = self.over(self.grounds.add({"prompt": "a"})["id"])["id"]
        self.httpd.say = lambda body: ("", ANSWER, "stop")
        self.grounds.mend(ident, {})
        self.assertEqual((self.over(ident)["state"], self.grounds.get(ident)["mended"]), ("done", 0))
        self.grounds.save(ident, {"code": CODE + "\nfoo()"})                                 # by hand: when it is asked for
        self.over(ident)
        self.says(ANSWER)
        self.grounds.mend(ident, {})
        self.assertEqual((self.over(ident)["version"], self.grounds.get(ident)["code"]), (3, CODE))

    def test_an_answer_without_code(self):
        self.says("I cannot.", "```js\n" + CODE, ANSWER)
        got = self.over(self.grounds.add({"prompt": "a"})["id"])
        self.assertEqual((got["state"], got["mended"], len(got["versions"])), ("done", 2, 1))
        self.says(*["no"] * 6)
        got = self.over(self.grounds.add({"prompt": "a"})["id"])
        self.assertEqual((got["state"], got["version"], got["code"]), ("failed", None, None))
        self.httpd.say = lambda body: ("", ANSWER, "stop")
        self.grounds.change(got["id"], {"prompt": "better"})
        got = self.over(got["id"])
        self.assertEqual((got["state"], got["prompt"], got["version"]), ("done", "better", 1))

    def test_what_the_page_saw(self):
        ident = self.over(self.grounds.add({"prompt": "a"})["id"])["id"]
        self.says(change("  x.stroke()", "  x.fill()"))
        dim = {"version": 1, "faults": [{"kind": "contrast", "text": "The words cannot be read"}]}
        self.assertEqual(self.grounds.seen(ident, dim)["state"], "mending")
        got = self.over(ident)
        self.assertEqual((got["version"], got["versions"][0]["sound"], got["mended"], got["look"]), (2, False, 1, True))
        self.assertIn("- The words cannot be read", self.httpd.asked[-1]["messages"][-1]["content"])
        self.assertEqual(self.grounds.seen(ident, dim)["state"], "done")                    # of an older version: nothing
        self.assertEqual(self.grounds.seen(ident, {"version": 2, "faults": []})["look"], False)
        self.assertEqual(self.grounds.seen(ident, {**dim, "version": 2})["state"], "done")  # another page was first
        self.grounds.save(ident, {"code": CODE})
        got = self.over(ident)
        self.assertEqual((got["versions"][2]["by"], got["versions"][2]["sound"], got["look"]), ("hand", True, False))
        got = self.grounds.seen(ident, {**dim, "version": 3})                               # by hand: kept, not mended
        self.assertEqual((got["state"], got["version"], got["versions"][2]["faults"][0]["kind"], len(self.httpd.asked)), ("done", 3, "contrast", 2))

    def test_versions_and_code_by_hand(self):
        ident = self.over(self.grounds.add({"prompt": "a"})["id"])["id"]
        self.grounds.save(ident, {"code": CODE + "\nfoo()"})
        got = self.over(ident)
        self.assertEqual((got["state"], got["version"], got["versions"][1]["sound"], len(self.httpd.asked)), ("done", 2, False, 1))    # what the owner wrote is the current one, faults and all
        got = self.grounds.back(ident, {"version": 1})
        self.assertEqual((got["code"], got["version"], got["versions"][2]["asked"], got["look"]), (CODE, 3, "Version 1", False))
        self.assertEqual(self.grounds.version(ident, 2)["code"], CODE + "\nfoo()")
        self.assertEqual(len(self.grounds.save(ident, {"code": CODE})["versions"]), 3)      # the same code: nothing new

    def test_stop_delete_and_one_at_a_time(self):
        self.httpd.gate.clear()
        a, b = (self.grounds.add({"prompt": p})["id"] for p in "ab")
        self.over(a, "writing")
        self.until(lambda: self.grounds.get(b)["why"] == "queue")
        for do in (lambda: self.grounds.change(a, {"prompt": "x"}), lambda: self.grounds.save(a, {"code": "x"}), lambda: self.grounds.back(a, {"version": 1})):
            self.assertRaises(module.Conflict, do)
        self.assertEqual(self.grounds.save(a, {"name": "Now"})["name"], "Now")
        self.assertEqual(self.grounds.stop(a)["state"], "stopped")
        self.assertRaises(module.Conflict, self.grounds.stop, a)
        self.httpd.gate.set()
        self.assertEqual((self.over(b)["state"], self.grounds.get(a)["state"], self.grounds.get(a)["version"]), ("done", "stopped", None))
        self.grounds.delete(b)
        self.fresh()
        self.assertEqual([g["id"] for g in self.grounds.list()["grounds"]], [a])

    def test_it_goes_on_after_a_restart(self):
        self.httpd.gate.clear()
        ident = self.grounds.add({"prompt": "a"})["id"]
        self.until(lambda: self.httpd.asked)                                    # it is "writing" a moment before the request is there
        old = self.grounds.threads
        self.fresh(start=False)
        self.assertFalse([t for t in old if t.is_alive()])                      # an answer that has begun and says nothing is hung up too
        self.assertEqual(self.grounds.get(ident)["state"], "waiting")
        self.httpd.gate.set()
        self.grounds.start()
        self.assertEqual((self.over(ident)["state"], len(self.httpd.asked)), ("done", 2))
        self.look = lambda code, stop=None: (False, [checks.fault("script", "no")])
        self.grounds.save(ident, {"code": "// new\nfoo"})
        self.over(ident)
        self.assertEqual(self.grounds.get(ident)["version"], 2)

    def test_an_engine_that_does_not_answer(self):
        said = [500, 500, ("", ANSWER, "stop")]
        self.httpd.say = lambda body: said.pop(0)
        self.assertEqual(self.over(self.grounds.add({"prompt": "a"})["id"])["state"], "done")
        self.httpd.say = lambda body: 500
        got = self.over(self.grounds.add({"prompt": "a"})["id"])
        self.assertEqual((got["state"], got["why"], got["mended"]), ("failed", "engine", 0))
        self.httpd.say = lambda body: 400
        self.assertIn("no, 400", self.over(self.grounds.add({"prompt": "a"})["id"])["error"])

    def test_it_follows_the_comparisons(self):
        self.httpd.gate.clear()
        ident = self.grounds.add({"prompt": "a"})["id"]
        self.until(lambda: self.grounds.run is not None and self.grounds.run.call is not None)
        call = self.grounds.run.call
        self.assertEqual((call.share, call.by_hand), (True, False))
        self.center.set_all({"when_busy": "pause"})
        self.assertFalse(call.share)
        self.center.pause(True)
        self.assertTrue(call.by_hand)
        self.httpd.gate.set()
        self.until(lambda: self.grounds.get(ident)["why"] == "hand")
        other = self.grounds.add({"prompt": "b"})["id"]
        self.center.pause(False)
        self.assertEqual((self.over(ident)["state"], self.over(other)["state"]), ("done", "done"))
        self.center.measures = lambda: True
        third = self.grounds.add({"prompt": "c"})["id"]
        self.assertEqual((self.grounds.get(third)["state"], self.grounds.get(third)["why"], len(self.httpd.asked)), ("waiting", "queue", 2))
        self.center.measures = lambda: False
        self.over(third)

    def test_the_api(self):
        svc = types.SimpleNamespace(grounds=self.grounds)
        post = lambda path, **body: api.post(svc, "/v1/grounds" + path, body)        # noqa: E731
        for body, field in (({}, "prompt"), ({"prompt": " "}, "prompt"), ({"prompt": "a", "alias": "zz"}, "alias"), ({"prompt": "a", "alias": 3}, "alias"), ({"prompt": "a", "name": ""}, "name"), ({"prompt": "a", "x": 1}, "x"), ({"prompt": "a", "tries": 1.5}, "tries")):
            status, got = post("", **body)
            self.assertEqual((status, list(got["error"]["fields"])), (400, [field]))
        ident = post("", prompt="a")[1]["id"]
        self.over(ident)
        self.assertEqual(api.get(svc, f"/v1/grounds/{ident}")[1]["code"], CODE)
        self.assertEqual(api.get(svc, f"/v1/grounds/{ident}/versions/1")[1]["code"], CODE)
        self.assertEqual([api.get(svc, "/v1/grounds" + p)[0] for p in ("", "/x", "/" + "0" * 12, f"/{ident}/versions/9")], [200, 404, 404, 404])
        self.assertEqual([post(f"/{ident}/{x}", **b)[0] for x, b in (("back", {"version": 7}), ("save", {}), ("save", {"code": ""}), ("seen", {"version": 1, "faults": [{"kind": "A B", "text": "x"}]}), ("stop", {}), ("mend", {}), ("nothing", {}))], [400, 400, 400, 400, 409, 409, 404])
        self.assertEqual(post(f"/{ident}/delete"), (200, {"id": ident, "deleted": True}))
        self.assertEqual(api.get(types.SimpleNamespace(grounds=None), "/v1/grounds")[0], 404)


class Over(Held):
    """The routes of the real server: a key, the console's page, what comes out."""

    def test_over_http(self):
        self.begin(2)
        self.svc.grounds = types.SimpleNamespace(list=lambda: {"grounds": [], "seq": 1}, add=lambda req: {"id": "0" * 12, **req})
        import http.client
        import json

        def ask(method, body=None, **headers):
            conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
            conn.request(method, "/v1/grounds", body and json.dumps(body), {"Content-Type": "application/json", **headers})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        self.assertEqual(ask("GET"), (200, {"grounds": [], "seq": 1}))
        self.assertEqual(ask("POST", {"prompt": "a"}), (200, {"id": "0" * 12, "prompt": "a"}))
        self.assertEqual(ask("POST", {"prompt": "a"}, Origin="https://evil.example", **{"Sec-Fetch-Site": "cross-site"})[0], 403)


class Answers(unittest.TestCase):
    def test_the_code_of_an_answer(self):
        for answer, finish, want in ((ANSWER, "stop", CODE), ("Here:\n```\nx\n```\n" + ANSWER + "\nDone.", "stop", CODE), (CODE, "stop", CODE), ("```js\n" + CODE, "stop", "cut"), (ANSWER[:40], "length", "cut"), ("no", "stop", "none"), ("```js\nlet a\n```", "stop", "none")):
            code, wrong = checks.code_of(answer, finish)
            self.assertEqual(code or wrong["kind"], want)

    def test_a_gap_is_no_fault(self):
        check = checks.Check(types.SimpleNamespace(gaps=types.SimpleNamespace(missing={"": ["createImageBitmap"]})))
        run = {"w": 1, "h": 1, "read": False}
        self.assertEqual(check.judge([{**run, "error": "ReferenceError: createImageBitmap is not defined", "line": 2}]), (None, []))
        self.assertEqual(check.judge([{**run, "error": "TypeError: x is null", "line": 2, "read": True}]), (None, []))
        self.assertEqual(check.judge([{**run, "error": "TypeError: x is null", "line": 5}])[1][0]["line"], 4)
        self.assertIn("where at.cards is empty", check.judge([{**run, "error": "TypeError: x is null", "line": 5, "cards": 0}])[1][0]["text"])
        self.assertEqual(check.judge([{**run, "hash": "a", "paints": 2, "flat": False, "words": 0, "corners": [True] * 4}]), (None, []))         # not all of them came


@unittest.skipUnless(os.environ.get("BASALT_BROWSER") and os.environ.get("BASALT_SANDBOX_VENV"), "needs the browser of the check")
class Browser(unittest.TestCase):
    BASE = 'x.fillStyle = "#123"; x.fillRect(0, 0, at.w, at.h); x.beginPath(); x.arc(50, 50, 20, 0, 7); x.stroke()\n'
    CASES = {
        "let a = ;": ("script", 3), "\nfoo(1)": ("script", 4), 'document.createElement("canvas")': ("script", 3), "x.arc(1, 1, -3, 0, 7)": ("script", 3), "x.fillRect(at.cards[0].x, 0, 5, 5)": ("script", 3), "while (true) {}": ("time", None),
        "x.fillRect(Date.now() % 100, 0, 5, 5)": ("same", None), 'x.fillText("hi", 5, 5)': ("text", None),
        "x.fillRect(Math.random() * 100, 0, 5, 5)": None, 'const s = "</script><!--"; x.fillRect(s.length, 0, 5, 5)': None,
        "const p = new Path2D(); p.rect(0, 0, 9, 9); x.save(); x.rotate(1); x.fill(p); x.restore()": None,
        'const c = new OffscreenCanvas(40, 30), y = c.getContext("2d"), d = y.createImageData(40, 30); d.data[3] = at.random() * 255; y.putImageData(d, 0, 0); x.drawImage(c, 0, 0, at.w, at.h)': None,
    }

    def test_in_the_browser(self):
        from serve.compare.check import Checker
        check, function = checks.Check(Checker(os.environ["BASALT_SANDBOX_VENV"], os.environ["BASALT_BROWSER"])), "function ground(x, at) {{\n{}\n}}".format
        cases = {function(self.BASE + k): v for k, v in self.CASES.items()}
        cases |= {function(""): ("empty", None), function('x.fillStyle = "#123"; x.fillRect(0, 0, at.w, at.h)'): ("empty", None), function("x.fillRect(0, 0, 1600, 1000); x.fillRect(5, 5, 5, 5)"): ("holes", None), "let other": ("none", None)}
        cases |= dict.fromkeys(re.findall(r"```js\n(.*?)```", GUIDE.read_text(), re.S))      # the guide's examples keep its rules
        self.assertEqual(len(cases), len(self.CASES) + 6)
        got, left = {}, list(cases)

        def work():
            while left:
                code = left.pop()
                got[code] = check(code)
        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for code, want in cases.items():
            with self.subTest(code=code[:200]):
                self.assertEqual(got[code] if want is None else (got[code][0], got[code][1][0]["kind"], got[code][1][0]["line"]), (True, []) if want is None else (False, *want))


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in (Answers, Browser))
    suite.addTests(c(name) for c in (Written, Over) for name in vars(c) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
