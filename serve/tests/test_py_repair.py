"""serve/py_repair.py: compile-check and conservative syntax repair of model-written Python. repair() is pure and
in-process; check() runs the same thing in a child process with the sandbox interpreter (skipped when it is absent)."""
import json
import os
import stat
import statistics
import tempfile
import time
import unittest

from serve import py_repair
from serve.py_repair import check, message, repair

SBX = "/opt/basalt-sandbox/venv/bin/python"
need_sbx = unittest.skipUnless(os.path.exists(SBX), "sandbox venv not installed")

LONG_SCRIPT = "\n".join(
    ["import sys", "n = 4", "forbid = [[0] * n for _ in range(n)]", "forbid[1][2] = 1", "total = 0"]
    + [f"# step {i}" for i in range(6, 21)]
    + ["M=[[1-if forbid[i][j] else 0 for j in range(n)] for i in range(n)]", "print(M)", "print(total)", "sys.exit(0)"])

# (name, input, expected fixed code, label fragment)
FIXED = [
    ("fence python", "```python\nimport math\nprint(math.pi)\n```", "import math\nprint(math.pi)\n", "fence"),
    ("fence plain, text after", "```\nprint(1)\n```\n", "print(1)\n", "fence"),
    ("prose before fence", "Here is the code:\n```python\nprint(1)\n```", "print(1)\n", "fence"),
    ("prose both sides", "Here is the code:\n```python\nprint(1)\n```\nThis prints one.", "print(1)\n", "fence"),
    ("trailing fence only", "x = 6 * 7\nprint(x)\n```", "x = 6 * 7\nprint(x)\n", "fence"),
    ("leading fence only", "```python\nx = 6 * 7\nprint(x)", "x = 6 * 7\nprint(x)\n", "fence"),
    ("trailing prose", "x = 6 * 7\nprint(x)\nThis prints the answer.", "x = 6 * 7\nprint(x)\n", "trailing"),
    ("trailing prose + blank", "x = 6 * 7\nprint(x)\nThis prints the answer.\n\n", "x = 6 * 7\nprint(x)\n", "trailing"),
    ("escaped newlines", "import math\\nprint(math.pi)", "import math\nprint(math.pi)", "\\n"),
    ("escaped with inner \\\\n", 'print(\\"a\\\\nb\\")\\nprint(1)', 'print("a\\nb")\nprint(1)', "\\n"),
    ("escaped tabs and quotes", "def f():\\n\\treturn \\'x\\'\\nprint(f())", "def f():\n\treturn 'x'\nprint(f())", "\\n"),
    ("escaped inside fence", "```python\\nimport math\\nprint(1)\\n```", "import math\nprint(1)\n", "fence"),
    ("indented 4", "    import math\n    print(math.pi)\n", "import math\nprint(math.pi)\n", "indent"),
    ("indented + leading blank", "\n\n    x = 1\n    if x:\n        print(x)", "x = 1\nif x:\n    print(x)", "indent"),
    ("tab space mix", "def f():\n    x = 1\n\treturn x\nprint(f())", "def f():\n    x = 1\n    return x\nprint(f())", "tab"),
    ("smart quotes", "print(\u201chi\u201d)", 'print("hi")', "quote"),
    ("smart single quotes", "print(\u2018hi\u2019, \u201ee\u201d)", "print('hi', \"e\")", "quote"),
    ("nbsp indentation", "def f():\n\u00a0\u00a0\u00a0\u00a0return 1\nprint(f())", "def f():\n    return 1\nprint(f())", "space"),
    ("nbsp many lines", "def f():\n" + "".join(f"\u00a0\u00a0x{i} = {i}\n" for i in range(30)) + "\u00a0\u00a0return x1\nprint(f())",
     "def f():\n" + "".join(f"  x{i} = {i}\n" for i in range(30)) + "  return x1\nprint(f())", "space"),
    ("zero-width after name", "x\u200b = 1\nprint(x)", "x = 1\nprint(x)", "zero-width"),
    ("BOM mid-text", "x = 1\n\ufeffprint(x)", "x = 1\nprint(x)", "zero-width"),
    ("unicode minus", "x = 5 \u2212 3\nprint(x)", "x = 5 - 3\nprint(x)", "minus"),
    ("print x", "x = 1\nprint x", "x = 1\nprint(x)", "print"),
    ("print str, b", 'b = 2\nprint "a", b', 'b = 2\nprint("a", b)', "print"),
    ("print in def", "def f():\n    print 'x'\nf()", "def f():\n    print('x')\nf()", "print"),
    ("missing ) at EOF", "print(sum(range(10))", "print(sum(range(10)))", "closed"),
    ("missing ]] at EOF", "M = [[1, 2", "M = [[1, 2]]", "closed"),
    ("missing ) before comment", "print(len([1, 2]  # count", "print(len([1, 2]))  # count", "closed"),
    ("unterminated quote", "x = 1\nprint('hello", "x = 1\nprint('hello')", "closed"),
    ("unterminated quote in call", 'print(f("a", "b)', 'print(f("a", "b"))', "closed"),
]

# (name, input, error type, line, message fragment, repaired labels expected empty?)
ERRORS = [
    ("real A/B failure", LONG_SCRIPT, "SyntaxError", 21, "invalid syntax", True),
    ("missing colon", "x = 5\nif x > 1\n    print(x)", "SyntaxError", 2, "':'", True),
    ("missing colon last line", "x = 5\nif x > 1", "SyntaxError", 2, "':'", True),
    ("def f(:", "def f(:\n    pass", "SyntaxError", 1, "", True),
    ("unbalanced in the middle", "x = (1 + 2\ny = 3\nprint(x, y)", "SyntaxError", None, "", True),
    ("unexpected indent", "x = 1\n    y = 2\nprint(y)", "IndentationError", 2, "unexpected indent", True),
    ("x ==== 1", "x ==== 1", "SyntaxError", 1, "", True),
    ("f-string", 'x = 1\nprint(f"{x +}")', "SyntaxError", 2, "", True),
    ("no colon, body kept", "for i in range(3)\n    print(i)", "SyntaxError", 1, "':'", True),
    ("triple quote never closed", 'x = """abc\nprint(x)', "SyntaxError", 1, "", True),
    ("fixed fence, error inside", "```python\nx = 1\nif x\n    print(x)\n```", "SyntaxError", 2, "':'", False),
    ("print with trailing comma left alone", "print 'a',", "SyntaxError", 1, "", True),
    ("closer cannot fix", "print(1 +", "SyntaxError", 1, "", True),
    ("nested opener on earlier line", "x = [1,\n     (2", "SyntaxError", None, "", True),
    ("stray prose mid-file", "x = 1\nthis is not python at all\nprint(x)", "SyntaxError", 2, "", True),
    ("prose ending in a colon", "x = 1\nprint(x)\nfinish it now:", "SyntaxError", 3, "", True),
    ("null byte", "x = 1\n\x00print(x)", "SyntaxError", None, "null", True),
    ("lone surrogate", "print(1)\ud800", "SyntaxError", None, "", True),
]

VALID = [
    "x = 1\n",
    "print('```')\n",
    'print("""\n```\nx\n```\n""")\n',
    'print("\u201chi\u201d \u2212 \u00a0 x\u200b")\n',
    "def f():\n\treturn 1\nprint(f())\n",
    "    ".join(["x = 1"]),
    "```".join(["s = '", "'\nprint(s)"]),
]


class RepairTable(unittest.TestCase):
    def test_valid_untouched(self):
        for code in VALID:
            with self.subTest(code=code):
                self.assertEqual(repair(code), {"code": code, "repaired": []})

    def test_fixed(self):
        for name, src, want, label in FIXED:
            with self.subTest(name):
                r = repair(src)
                self.assertNotIn("error", r, r)
                self.assertEqual(r["code"], want)
                compile(r["code"], "x", "exec")
                self.assertTrue(r["repaired"], r)
                self.assertTrue(any(label in s for s in r["repaired"]), (label, r["repaired"]))
                self.assertTrue(all(isinstance(s, str) and 0 < len(s) <= 80 for s in r["repaired"]))

    def test_errors(self):
        for name, src, typ, line, frag, plain in ERRORS:
            with self.subTest(name):
                r = repair(src)
                self.assertIn("error", r, r)
                self.assertNotIn("code", r)
                e = r["error"]
                self.assertEqual(e["type"], typ if line is not None else e["type"])
                self.assertIn(frag, e["msg"])
                if line is not None:
                    self.assertEqual(e["line"], line, e)
                if plain:
                    self.assertEqual(r["repaired"], [])

    def test_real_failure_report(self):
        e = repair(LONG_SCRIPT)["error"]
        self.assertEqual((e["type"], e["line"], e["col"]), ("SyntaxError", 21, 7))
        self.assertEqual(e["text"], "M=[[1-if forbid[i][j] else 0 for j in range(n)] for i in range(n)]")
        self.assertEqual(message(e).splitlines()[0], "SyntaxError: invalid syntax (line 21, column 7); not run")

    def test_error_after_fence_is_in_unfenced_lines(self):
        r = repair("```python\nx = 1\nif x\n    print(x)\n```")
        self.assertEqual(r["error"]["line"], 2)
        self.assertEqual(r["error"]["text"], "if x")
        self.assertTrue(any("fence" in s for s in r["repaired"]))

    def test_error_directed_edits_are_all_or_nothing(self):
        # the closer step would make `print(1 +)`: the report is about the original problem, nothing is claimed
        r = repair("print(1 +")
        self.assertEqual(r["repaired"], [])
        self.assertIn("never closed", r["error"]["msg"])

    def test_code_lines_never_dropped(self):
        for src in ("x = 1\nprint(x\ny = 2", "x = 1\nreturn value now", "x = 1\nprint hello world"):
            with self.subTest(src):
                r = repair(src)
                self.assertNotIn("code", r)
                self.assertEqual(r["repaired"], [])

    def test_idempotent_on_fixed(self):
        for name, src, want, label in FIXED:
            with self.subTest(name):
                self.assertEqual(repair(repair(src)["code"]), {"code": want, "repaired": []})

    def test_crlf_and_cr(self):
        r = repair("```python\r\nprint(1)\r\n```\r\n")
        self.assertEqual(r["code"], "print(1)\n")

    def test_main_prints_json(self):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, "-I", "-S", py_repair.__file__], input="```\nprint(1)\n```",
                             capture_output=True, text=True, timeout=20)
        self.assertEqual(json.loads(out.stdout), {"code": "print(1)\n", "repaired": ["removed the markdown fence"]})

    def test_no_exec_no_eval(self):
        import ast
        with open(py_repair.__file__, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertFalse(names & {"exec", "eval"}, names)
        self.assertFalse(any(isinstance(n, (ast.Import, ast.ImportFrom)) and any(
            (a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0] == "serve" for a in n.names)
            for n in ast.walk(tree)))


@need_sbx
class CheckChild(unittest.TestCase):
    def test_same_as_repair(self):
        cases = [src for _, src, _, _ in FIXED] + [src for _, src, *_ in ERRORS if "\x00" not in src and "\ud800" not in src] + VALID
        for src in cases:
            with self.subTest(src=src[:40]):
                self.assertEqual(check(src, SBX), repair(src))

    def test_fixed_compile_with_sandbox_python(self):
        import subprocess
        for name, src, want, label in FIXED:
            with self.subTest(name):
                got = check(src, SBX)
                self.assertNotIn("unchecked", got)
                p = subprocess.run([SBX, "-I", "-S", "-c", "import sys; compile(sys.stdin.read(), 'x', 'exec')"],
                                   input=got["code"], capture_output=True, text=True, timeout=20)
                self.assertEqual(p.returncode, 0, p.stderr)

    def test_null_and_surrogate(self):
        self.assertIn("error", check("x = 1\n\x00print(x)", SBX))
        r = check("print(1)\ud800", SBX)
        self.assertIn("error", r, r)

    def test_hostile_inputs(self):
        nested_lambdas = "".join("lambda: " for _ in range(3000)) + "1"
        nested_if = "".join(" " * i + "if 1:\n" for i in range(150)) + " " * 150 + "pass\n"
        hostile = {
            "parens": "(" * 8000,
            "minus": "-" * 8000 + "1",
            "not": "not " * 2000 + "x",
            "brackets": "[" * 4000 + "]" * 4000,
            "plus": "1+" * 4000 + "1",
            "lambdas": nested_lambdas,
            "nested if": nested_if,
            "big string": "x = '" + "a" * 8192 + "'\n",
            "null": "x = 1\x00",
            "power": "x = 9**9**9**9\nprint(x)",
            "surrogates": "x = '\ud800\udfff'",
            "unicode soup": "".join(chr(0x2000 + i) for i in range(200)),
        }
        for name, src in hostile.items():
            with self.subTest(name):
                t0 = time.monotonic()
                r = check(src, SBX, timeout=5.0)
                self.assertLess(time.monotonic() - t0, 6.5)
                self.assertTrue(set(r) & {"code", "error", "unchecked"}, r)
                if "error" in r:
                    self.assertEqual(set(r["error"]) - {"type", "msg", "line", "col", "text"}, set())
                    self.assertLessEqual(len(message(r["error"])), 450)

    def test_checker_failures_are_unchecked(self):
        for python in ("/bin/false", "/nonexistent/python", "/bin/true", "/bin/cat"):
            with self.subTest(python):
                t0 = time.monotonic()
                r = check("print(1)", python)
                self.assertEqual(list(r), ["unchecked"], r)
                self.assertTrue(r["unchecked"] and "\n" not in r["unchecked"])
                self.assertLess(time.monotonic() - t0, 2)

    def test_sleeper_is_killed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sleeper")
            with open(path, "w") as fh:
                fh.write("#!/bin/sh\nsleep 30 &\nsleep 30\n")
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
            t0 = time.monotonic()
            r = check("print(1)", path, timeout=0.5)
            self.assertLess(time.monotonic() - t0, 3)
            self.assertIn("timed out", r["unchecked"])
            import subprocess
            time.sleep(0.2)
            left = subprocess.run(["pgrep", "-f", "sleep 30"], capture_output=True, text=True).stdout.split()
            self.assertEqual(left, [])

    def test_latency(self):
        code = LONG_SCRIPT
        times = []
        for _ in range(20):
            t0 = time.monotonic()
            check(code, SBX)
            times.append((time.monotonic() - t0) * 1000)
        print(f"\ncheck() latency over 20 runs: p50 {statistics.median(times):.1f} ms, max {max(times):.1f} ms")
        self.assertLess(statistics.median(times), 500)


class Message(unittest.TestCase):
    def err(self, **kw):
        return {"type": "SyntaxError", "msg": "invalid syntax", "line": 21, "col": 9, "text": "x = 1", **kw}

    def test_shape(self):
        text = "M=[[1-if forbid[i][j] else 0 for j in range(n)]]"
        col = text.index("if") + 1
        m = message({"type": "SyntaxError", "msg": "invalid syntax", "line": 21, "col": col, "text": text})
        head, src, caret = m.split("\n")
        self.assertEqual(head, f"SyntaxError: invalid syntax (line 21, column {col}); not run")
        self.assertEqual(src, "    " + text)
        self.assertEqual(caret, " " * (4 + col - 1) + "^")
        self.assertEqual(src[4 + col - 1], "i")

    def test_tabs(self):
        m = message(self.err(text="\tfoo(1 2)", col=8))
        src, caret = m.split("\n")[1:]
        self.assertNotIn("\t", m)
        self.assertEqual(caret.index("^"), src.index("2"))

    def test_wide_chars(self):
        m = message(self.err(text="print('\u4e2d\u6587' 1)", col=12))
        src, caret = m.split("\n")[1:]
        pre = src[:src.index("1)")]
        width = sum(2 if ord(c) > 0x2e80 else 1 for c in pre)
        self.assertEqual(caret.index("^"), width)

    def test_long_line_trimmed(self):
        text = "x = [" + "1, " * 200 + "2 3" + ", 1" * 200 + "]"
        col = text.index("2 3") + 3
        m = message(self.err(text=text, col=col))
        head, src, caret = m.split("\n")
        self.assertLessEqual(len(m), 400)
        self.assertIn("\u2026", src)
        self.assertEqual(src[caret.index("^")], "3")

    def test_trim_one_side(self):
        text = "x = 1 +" + " " * 300 + "?"
        m = message(self.err(text=text, col=6))
        src = m.split("\n")[1]
        self.assertTrue(src.rstrip().endswith("\u2026"))
        self.assertFalse(src[4:].startswith("\u2026"))

    def test_missing_pieces(self):
        self.assertEqual(message({"type": "SyntaxError", "msg": "too deeply nested or too large to compile"}),
                         "SyntaxError: too deeply nested or too large to compile; not run")
        m = message({"type": "IndentationError", "msg": "unexpected indent", "line": 3})
        self.assertEqual(m, "IndentationError: unexpected indent (line 3); not run")
        self.assertEqual(message(self.err(text="")).count("\n"), 0)

    def test_control_chars_and_size(self):
        m = message(self.err(text="a\x1b[31m\x00b" + "z" * 500, msg="m" * 500, col=3))
        self.assertLessEqual(len(m), 450)
        self.assertNotIn("\x1b", m)
        self.assertNotIn("\x00", m)


if __name__ == "__main__":
    unittest.main()
