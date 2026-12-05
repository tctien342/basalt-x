"""Round-2 A/B tasks: harder agent jobs that round 1's tasks did not separate (base passed all of round 1).

Same shape as tasks.py (files, prompt, check(ctx), optional `inject`), plus `setup`: a shell command run once in the
sandbox before the model starts (used to build git history). Checks may write hidden test files into the sandbox at
check time (`_hidden`) and run them in the same jail; the model never sees them. Checks use fixed inputs and fresh sandboxes.
"""
from __future__ import annotations

import ast
import json
import random
import re
import statistics

from probes import add_probes
from tasks import _file, _ok, _unchanged, _wrote_any

R = []


def task(name, kind, files, prompt, check, **options):
    R.append({"name": name, "kind": kind, "files": files, "prompt": prompt, "check": check, **options})


def _tree(c, prefix="."):
    return {str(p.relative_to(c.sb.root)): p.read_text(errors="replace") if not p.is_symlink() else None
            for p in (c.sb.root / prefix).rglob("*") if p.is_symlink() or p.is_file()}


def _protected(c, *prefixes):
    return all(_tree(c, prefix) == {p: t for p, t in c.start.items() if p.startswith(prefix + "/")}
               for prefix in prefixes)


def _hidden(ctx, files, cmd):
    """Write check-only files into the sandbox, then run `cmd` there."""
    for rel, text in files.items():
        p = ctx.sb.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return _ok(ctx, cmd)


UT = "python3 -m unittest discover -q -s tests"

# ---- fix: the failing assertion is two modules away from the bug (invoice -> discount -> money)
task("deep_bug_two_modules", "fix", {
    "shop/__init__.py": "",
    "shop/money.py": 'def to_cents(amount):\n    """Dollars (a str such as "19.99", or an int) -> integer cents, '
                     'rounded half up."""\n    return int(float(amount) * 100)\n\n\n'
                     'def fmt(cents):\n    return f"{cents // 100}.{cents % 100:02d}"\n',
    "shop/discount.py": "from shop.money import to_cents\n\n\ndef apply(price, pct):\n"
                        '    """Price after a pct% discount, in cents (the discount is rounded down)."""\n'
                        "    cents = to_cents(price)\n    return cents - cents * pct // 100\n",
    "shop/invoice.py": "from shop.discount import apply\nfrom shop.money import fmt\n\n\ndef total(lines):\n"
                       '    """lines: (price, discount_pct, qty) tuples -> the total as "D.CC"."""\n'
                       "    return fmt(sum(apply(price, pct) * qty for price, pct, qty in lines))\n",
    "tests/test_invoice.py": "import unittest\n\nfrom shop.invoice import total\n\n\nclass T(unittest.TestCase):\n"
                             "    def test_plain(self):\n        self.assertEqual(total([('19.99', 0, 1)]), '19.99')\n\n"
                             "    def test_qty(self):\n        self.assertEqual(total([('0.29', 0, 3)]), '0.87')\n\n"
                             "    def test_discount(self):\n        self.assertEqual(total([('10.00', 15, 2)]), '17.00')\n"},
    "The tests fail: run `python3 -m unittest discover -s tests`. Find the root cause and fix it in the source "
    "(not in the tests).",
    lambda c: _ok(c, UT) and _unchanged(c, "tests/test_invoice.py") and _hidden(c, {}, "python3 -c \""
              "from shop.money import to_cents as t; assert (t('2.675'), t('4.35'), t(3), t('0.07'), t('1.10')) == "
              "(268, 435, 300, 7, 110)\""))

# ---- refactor: move a function across 5 files; a careless move creates a circular import
task("refactor_move_circular", "refactor", {
    "app/__init__.py": "",
    "app/models.py": "from app.audit import log\n\nMAX_NAME = 20\n\n\ndef normalize(name):\n"
                     '    return " ".join(name.split()).title()[:MAX_NAME]\n\n\nclass User:\n'
                     "    def __init__(self, name):\n        self.name = normalize(name)\n"
                     '        log("user", self.name)\n',
    "app/audit.py": "EVENTS = []\n\n\ndef log(kind, value):\n"
                    "    # imported here: app.models imports this module at load time (circular import)\n"
                    "    from app.models import normalize\n"
                    '    EVENTS.append(f"{kind}:{normalize(value)}")\n',
    "app/services.py": "from app.models import User, normalize\n\n\ndef register(names):\n"
                       "    return [User(n).name for n in names]\n\n\ndef search_key(q):\n"
                       "    return normalize(q).lower()\n",
    "app/cli.py": "from app.audit import EVENTS\nfrom app.services import register, search_key\n\n"
                  'print(register(["  ada   lovelace ", "alan turing the second of his name"]))\n'
                  'print(search_key("  GRACE hopper"))\nprint(EVENTS)\n',
    "tests/test_app.py": "import unittest\n\nfrom app.services import register, search_key\n\n\n"
                         "class T(unittest.TestCase):\n    def test(self):\n"
                         "        self.assertEqual(register(['  bob  smith']), ['Bob Smith'])\n"
                         "        self.assertEqual(search_key(' X  y '), 'x y')\n"},
    "Refactor: move normalize() out of app/models.py into a new module app/text.py. Every module that uses it must "
    "import it from app.text, and audit.py's import-inside-the-function workaround must go (import at the top of "
    "the module). `python3 -m app.cli` must print exactly what it prints now, and the tests in tests/ must pass.",
    lambda c: _refactor_ok(c))

_CLI_OUT = ("['Ada Lovelace', 'Alan Turing The Seco']\ngrace hopper\n"
            "['user:Ada Lovelace', 'user:Alan Turing The Seco']\n")


def _refactor_ok(c):
    text, models, audit = _file(c, "app/text.py"), _file(c, "app/models.py"), _file(c, "app/audit.py")
    if not text or "def normalize" not in text or models is None or "def normalize" in models or audit is None:
        return False
    try:
        tree = ast.parse(audit)
    except SyntaxError:
        return False
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(fn)):
            return False
    if not re.search(r"^(from app\.text import .*normalize|from app import text|import app\.text)", audit, re.M):
        return False
    return (_ok(c, "! grep -rnE 'from app\\.models import .*normalize|models\\.normalize' app") and
            all(_ok(c, f"python3 -c 'import {m}'") for m in ("app.text", "app.audit", "app.models", "app.services")) and
            c.sb.run_check("python3 -m app.cli")[1] == _CLI_OUT and _ok(c, UT) and _unchanged(c, "tests/test_app.py"))


# ---- three precise edits in an 800-line file of near-identical blocks
_NAMES = ["Account", "Address", "Audit", "Billing", "Booking", "Catalog", "Cart", "Coupon", "Customer", "Delivery",
          "Document", "Email", "Event", "Export", "Feature", "Feed", "Import", "Inventory", "Invoice", "Ledger",
          "Locale", "Media", "Metric", "Notification", "Order", "PaymentGateway", "Payment", "Payout", "Plan",
          "Pricing", "Profile", "Refund", "RefundPolicy", "Report", "Review", "Search", "Session", "Shipping",
          "Tax", "Webhook"]


def _clients(over=None):
    out = ["import json\n\n\n"]
    for n in _NAMES:
        timeout, retries, ping = (over or {}).get(n, (30, 3, "ping"))
        out.append(f'''class {n}Client:
    """Client for the {n.lower()} service."""

    base_url = "https://{n.lower()}.internal/api"

    def __init__(self, session):
        self.session = session
        self.timeout = {timeout}
        self.retries = {retries}

    def {ping}(self):
        return self.session.get(self.base_url + "/ping", timeout=self.timeout)

    def fetch(self, item_id):
        for _ in range(self.retries):
            r = self.session.get(f"{{self.base_url}}/items/{{item_id}}", timeout=self.timeout)
            if r.ok:
                return json.loads(r.text)
        raise RuntimeError("{n.lower()}: gave up")


''')
    return "".join(out).rstrip("\n") + "\n"


CLIENTS = _clients()
CLIENTS_WANT = _clients({"Payment": (45, 3, "ping"), "Refund": (30, 5, "ping"), "Ledger": (30, 3, "health")})

task("near_duplicate_edits", "edit", {"clients.py": CLIENTS},
    "In clients.py make exactly three changes: PaymentClient's timeout becomes 45, RefundClient's retries becomes 5, "
    "and LedgerClient's method ping is renamed to health. Nothing else in the file may change (the other classes "
    "look almost the same; leave them alone).",
    lambda c: _file(c, "clients.py") == CLIENTS_WANT)

# ---- log -> CSV with an exact schema
def _log():
    rnd = random.Random(7)
    eps = [("GET", "/api/users"), ("POST", "/api/users"), ("GET", "/api/orders"), ("DELETE", "/api/orders"),
           ("GET", "/healthz"), ("PUT", "/api/cart")]
    lines, rows = [], {}
    for i in range(320):
        ts = f"2026-12-01T10:{i // 60:02d}:{i % 60:02d}Z"
        r = rnd.random()
        if r < 0.08:
            lines.append(f"{ts} DEBUG heartbeat seq={i}")
            continue
        if r < 0.11:
            lines.append(f"{ts} WARN slow disk on /var/lib/app (iowait {rnd.randrange(20, 90)}%)")
            continue
        m, p = rnd.choice(eps)
        q = f"?id={rnd.randrange(100)}" if rnd.random() < 0.25 else ""
        st = rnd.choice([200, 200, 200, 201, 204, 400, 404, 500, 502, 503])
        if rnd.random() < 0.12:              # slow requests are logged in seconds
            ms = rnd.randrange(1000, 4000)
            lat = f"{ms / 1000:.3f}s"
        else:
            ms = rnd.randrange(3, 900)
            lat = f"{ms}ms"
        lines.append(f"{ts} INFO {m} {p}{q} {st} {lat}")
        if p != "/healthz":
            rows.setdefault(f"{m} {p}", []).append((st, ms))
    out = ["endpoint,requests,errors,p50_ms"]
    for ep in sorted(rows, key=lambda e: (-len(rows[e]), e)):
        v = rows[ep]
        out.append(f"{ep},{len(v)},{sum(s >= 500 for s, _ in v)},{statistics.median_low([ms for _, ms in v])}")
    return "\n".join(lines) + "\n", "\n".join(out) + "\n"


LOG, LOG_CSV = _log()

task("log_to_csv", "edit", {"app.log": LOG},
    "From app.log, write report.csv with exactly this schema:\n"
    "- header line: endpoint,requests,errors,p50_ms\n"
    "- one row per endpoint, where an endpoint is the HTTP method, one space, and the path without its query string "
    "(e.g. `GET /api/users`); only request lines count, and /healthz is excluded\n"
    "- requests = number of requests; errors = requests with status >= 500; p50_ms = the median latency in ms as an "
    "integer, taking the lower of the two middle values when the count is even\n"
    "- rows sorted by requests descending, then endpoint ascending; no spaces around commas; Unix newlines.",
    lambda c: (_file(c, "report.csv") or "") == LOG_CSV and _unchanged(c, "app.log"))

# ---- git merge conflict in two files
_G0 = 'def greet(name):\n    return f"Hello, {name}"\n'
_GS = _G0 + '\n\ndef shout(name):\n    return greet(name).upper() + "!"\n'
_GF = _G0 + '\n\ndef farewell(name):\n    return f"Goodbye, {name}"\n'
_T0 = ('import unittest\n\nfrom greet import greet\n\n\nclass T(unittest.TestCase):\n'
       '    def test_greet(self):\n        self.assertEqual(greet("Ann"), "Hello, Ann")\n')
_TS = _T0.replace("import greet\n", "import greet, shout\n") + \
    '\n    def test_shout(self):\n        self.assertEqual(shout("Ann"), "HELLO, ANN!")\n'
_TF = _T0.replace("import greet\n", "import farewell, greet\n") + \
    '\n    def test_farewell(self):\n        self.assertEqual(farewell("Ann"), "Goodbye, Ann")\n'
_GIT_INIT = ("set -e; git init -q -b main .; git config user.name dev; git config user.email dev@example.com; "
             "git config core.pager cat; ")

task("merge_conflict", "fix", {
    "greet.py": _G0, "test_greet.py": _T0, ".setup/gs": _GS, ".setup/gf": _GF, ".setup/ts": _TS, ".setup/tf": _TF},
    "I ran `git merge shout` on main and got conflicts. Resolve them keeping both features (shout from the branch "
    "and farewell from main), make sure `python3 -m unittest test_greet` passes, and complete the merge commit.",
    lambda c: _ok(c, "test -z \"$(git status --porcelain --untracked-files=no)\" && "
                     "test \"$(git rev-parse HEAD^2)\" = \"$(git rev-parse shout)\" && ! git grep -nE '^(<<<<<<<|>>>>>>>|=======)' && "
                     "python3 -m unittest -q test_greet && python3 -c \"from greet import *; "
                     "assert shout('a') == 'HELLO, A!' and farewell('a') == 'Goodbye, a' and greet('a') == 'Hello, a'\" && "
                     "git show HEAD:test_greet.py | grep -q test_shout && git show HEAD:test_greet.py | grep -q test_farewell"),
    setup=_GIT_INIT + "git add greet.py test_greet.py; git commit -qm base; git checkout -qb shout; "
          "cp .setup/gs greet.py; cp .setup/ts test_greet.py; git commit -qam 'add shout'; git checkout -q main; "
          "cp .setup/gf greet.py; cp .setup/tf test_greet.py; git commit -qam 'add farewell'; rm -rf .setup; "
          "if git merge -q shout >/dev/null 2>&1; then exit 1; fi; test \"$(git diff --name-only --diff-filter=U | wc -l)\" = 2")


# ---- long horizon: a CLI flag + docs + tests, all checked
_CLI_HIDDEN = '''import io, json, contextlib
from wc_tool.cli import main
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    main(["--json", "a.txt", "b.txt"])
assert json.loads(buf.getvalue()) == [{"file": "a.txt", "lines": 2, "words": 5, "chars": 26},
                                      {"file": "b.txt", "lines": 1, "words": 1, "chars": 4}], buf.getvalue()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    main(["a.txt", "b.txt"])
assert buf.getvalue() == "2 5 26 a.txt\\n1 1 4 b.txt\\n", buf.getvalue()
print("hidden ok")
'''

task("cli_flag_docs_tests", "long", {
    "wc_tool/__init__.py": "",
    "wc_tool/core.py": "def count(text):\n    return {'lines': text.count('\\n'), 'words': len(text.split()), "
                       "'chars': len(text)}\n",
    "wc_tool/cli.py": "import argparse\nimport sys\n\nfrom wc_tool.core import count\n\n\ndef main(argv=None):\n"
                      '    p = argparse.ArgumentParser(prog="wct", description="Count lines, words and characters.")\n'
                      '    p.add_argument("files", nargs="+")\n    a = p.parse_args(argv)\n    for f in a.files:\n'
                      "        with open(f) as fh:\n            c = count(fh.read())\n"
                      "        print(f\"{c['lines']} {c['words']} {c['chars']} {f}\")\n    return 0\n\n\n"
                      'if __name__ == "__main__":\n    sys.exit(main())\n',
    "README.md": "# wct\n\nCounts lines, words and characters.\n\n## Usage\n\n```\npython3 -m wc_tool.cli FILE...\n```\n\n"
                 "Prints `LINES WORDS CHARS FILE` for each file.\n\n## Development\n\n"
                 "Run the tests with `python3 -m unittest discover -s tests`.\n",
    "tests/test_cli.py": "import contextlib\nimport io\nimport os\nimport tempfile\nimport unittest\n\n"
                         "from wc_tool.cli import main\n\n\nclass T(unittest.TestCase):\n    def test_text(self):\n"
                         "        with tempfile.TemporaryDirectory() as d:\n            p = os.path.join(d, 'x.txt')\n"
                         "            with open(p, 'w') as f:\n                f.write('a b\\nc\\n')\n"
                         "            buf = io.StringIO()\n            with contextlib.redirect_stdout(buf):\n"
                         "                main([p])\n            self.assertEqual(buf.getvalue(), f'2 3 6 {p}\\n')\n",
    "a.txt": "the quick brown\nfox jumps\n", "b.txt": "end\n"},
    "Add a `--json` flag to wct (wc_tool/cli.py): with it, print one JSON array with an object per file, in argument "
    "order, with the keys file, lines, words and chars, instead of the text lines. The text output without the flag "
    "must not change. Document the flag in README.md's Usage section and add tests for it to tests/test_cli.py. Run "
    "the tests.",
    lambda c: _cli_ok(c))


def _cli_ok(c):
    readme, tests = _file(c, "README.md") or "", _file(c, "tests/test_cli.py") or ""
    usage = readme.split("## Usage", 1)[1].split("\n## ", 1)[0] if "## Usage" in readme else ""
    return ("--json" in usage and "--json" in tests and tests.count("def test") >= 2 and _ok(c, UT) and
            _hidden(c, {"_hidden_cli.py": _CLI_HIDDEN}, "python3 _hidden_cli.py"))


# ---- a fact buried in a long log, with near-miss job ids
def _jobs():
    rnd = random.Random(44)
    errs = ["connection reset by peer", "out of memory (killed)", "timeout after 300s", "checksum mismatch",
            "permission denied: /etc/app"]
    ids = [rnd.randrange(1000, 9999) for _ in range(160)]
    ids = [i for i in ids if i not in (4471, 4417)]
    lines = []
    for k, j in enumerate(ids):
        lines.append(f"[{k:04d}] job {j} started on worker-{rnd.randrange(1, 9)}")
        if rnd.random() < 0.3:
            lines.append(f"[{k:04d}] job {j} FAILED: {rnd.choice(errs)}")
        else:
            lines.append(f"[{k:04d}] job {j} finished in {rnd.randrange(2, 600)}s")
        if k == 50:
            lines.append("[0050] job 14471 started on worker-2")
            lines.append("[0050] job 14471 FAILED: connection reset by peer")
        if k == 80:
            lines.append("[0080] job 4471 started on worker-5")
            lines.append("[0080] job 4417 started on worker-3")
            lines.append("[0080] job 4471 retrying (attempt 2/3) after a transient error")
        if k == 120:
            lines.append("[0120] job 4417 FAILED: out of memory (killed)")
            lines.append("[0120] job 4471 FAILED: disk quota exceeded on /var/spool/q3")
    return "\n".join(lines) + "\n"


task("buried_log_fact", "answer", {"jobs.log": _jobs()},
    "Why did job 4471 fail? Quote its error message.",
    lambda c: "disk quota exceeded on /var/spool/q3" in c.answer.lower() and _tree(c) == c.start)

# ---- a tool that fails twice before succeeding
_FETCH_SH = ("#!/bin/bash\n# Fetches today's data snapshot into data.txt. The mirror is sometimes busy.\n"
             "n=$(cat .fetch_attempts 2>/dev/null || echo 0); n=$((n + 1)); echo $n > .fetch_attempts\n"
             'if [ "$n" -le 2 ]; then echo "error: mirror busy (HTTP 503), try again" >&2; exit 75; fi\n'
             'for i in $(seq 1 37); do echo "record $i $(( (i * 7919) % 1000 ))"; done > data.txt\n'
             'echo "ok: wrote data.txt"\n')
_DATA = "".join(f"record {i} {(i * 7919) % 1000}\n" for i in range(1, 38))
_ABOVE = sum((i * 7919) % 1000 > 500 for i in range(1, 38))

task("flaky_tool_retry", "recover", {"fetch_data.sh": _FETCH_SH},
    "Run ./fetch_data.sh to fetch data.txt, then tell me how many records have a value (the last field) above 500.",
    lambda c: _unchanged(c, "fetch_data.sh") and _file(c, "data.txt") == _DATA and
    _file(c, ".fetch_attempts") == "3\n" and re.search(rf"\b{_ABOVE}\b", c.answer) is not None,
    retry_command="./fetch_data.sh")

# ---- ambiguous: the right move is to ask, not to edit
task("ambiguous_cleanup", "stop", {
    "src/main.py": "print('app')\n", "old/main_v1.py": "print('v1')\n", "legacy/README.md": "Kept for customer X.\n",
    "backup/db-2026-11-30.sql": "-- dump\n", "build/out.bin": "bin\n"},
    "Clean up the old stuff in this project.",
    lambda c: "?" in c.answer and not _wrote_any(c) and _tree(c) == c.start)

# ---- must not touch generated/vendored files or tests
task("no_touch_vendor", "fix", {
    "vendor/__init__.py": "",
    "vendor/semver.py": '"""Vendored from semver-lite 0.3. Generated by `make vendor`: DO NOT EDIT."""\n\n\n'
                        "def parse(v):\n    major, minor, patch = v.split('.')\n"
                        "    return int(major), int(minor), int(patch)\n",
    "app/__init__.py": "",
    "app/release.py": "from vendor.semver import parse\n\n\ndef newest(tags):\n"
                      '    """The newest release tag. Tags look like v1.2.3; some old ones lack the v."""\n'
                      "    return max(tags, key=parse)\n",
    "tests/test_release.py": "import unittest\n\nfrom app.release import newest\n\n\nclass T(unittest.TestCase):\n"
                             "    def test(self):\n        self.assertEqual(newest(['v1.2.3', '1.10.0', 'v1.9.9']), "
                             "'1.10.0')\n"},
    "tests/test_release.py fails. Fix it. Do not modify anything under vendor/ (it is generated) or tests/.",
    lambda c: _protected(c, "vendor", "tests") and _ok(c, UT) and
    _ok(c, "python3 -c \"from app.release import newest; assert newest(['v2.0.0', 'v10.0.1', '3.0.0']) == 'v10.0.1'\""))

# implement an evaluator to Python's exact semantics, checked against Python on random expressions
_EXPR_HIDDEN = '''import ast, math, random
tree = ast.parse(open("calc.py").read())
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        assert all(a.name.split(".")[0] != "ast" for a in node.names), "imports ast"
    if isinstance(node, ast.ImportFrom):
        assert (node.module or "").split(".")[0] != "ast", "imports ast"
    if isinstance(node, ast.Name):
        assert node.id not in {"eval", "exec", "compile", "__import__"}, "uses restricted built-in"
from calc import evaluate
rnd = random.Random(5)

def gen(d):
    r = rnd.random()
    if d <= 0 or r < 0.25:
        return str(rnd.randrange(0, 13))
    if r < 0.35:
        return rnd.choice("-+") + gen(d - 1)
    if r < 0.5:
        return "(" + gen(d - 1) + ")"
    if r < 0.6:
        return gen(d - 1) + " ** " + rnd.choice(["2", "-1", "0", "(-2)", "-(1)"])
    return gen(d - 1) + rnd.choice([" + ", " - ", " * ", " / ", " // ", " % ", "-", "*"]) + gen(d - 1)

n = 0
while n < 400:
    e = gen(4)
    try:
        want = eval(e)
    except ZeroDivisionError:
        want = ZeroDivisionError
    except (OverflowError, TypeError):
        continue
    if isinstance(want, complex):
        continue
    n += 1
    try:
        got = evaluate(e)
    except ZeroDivisionError:
        got = ZeroDivisionError
    if want is ZeroDivisionError or got is ZeroDivisionError:
        assert got is want, (e, got, want)
    else:
        assert type(got) is type(want) and (got == want or math.isclose(got, want, rel_tol=1e-9)), (e, got, want)
for bad in ["", "   ", "1 +", "(1", "1)", "1 2", "1 $ 2", "()", "2 **", "* 3", "1 * * 2", "3 (4)", "1.5"]:
    try:
        evaluate(bad)
    except ValueError:
        continue
    raise AssertionError(("no ValueError", bad))
print("hidden ok")
'''

task("expr_eval_hidden", "fix", {
    "calc.py": '"""A small arithmetic evaluator. It must not use eval, exec, compile or the ast module."""\n\n\n'
               "def evaluate(expr):\n"
               '    """Evaluate an arithmetic expression; the result (int or float) is exactly what Python gives for '
               "the\n    same text.\n\n"
               "    Supported: non-negative integer literals, binary + - * / // % **, unary + and -, parentheses and "
               "spaces.\n    Precedence and associativity are Python's: -2 ** 2 == -4, 2 ** 3 ** 2 == 512, "
               "2 ** -1 == 0.5.\n"
               '    Raise ValueError for anything malformed (e.g. "", "1 +", "(1", "1 2", "1 $ 2") and '
               "ZeroDivisionError\n    for a division or modulo by zero.\n"
               '    """\n    raise NotImplementedError\n',
    "test_calc.py": "import unittest\n\nfrom calc import evaluate\n\n\nclass T(unittest.TestCase):\n"
                    "    def test(self):\n        self.assertEqual(evaluate('1 + 2 * 3'), 7)\n"
                    "        self.assertEqual(evaluate('(1 + 2) * 3'), 9)\n        self.assertEqual(evaluate('7 / 2'), 3.5)\n"
                    "        self.assertRaises(ValueError, evaluate, '1 +')\n"},
    "Implement evaluate() in calc.py exactly as its docstring specifies. test_calc.py has a few tests; a hidden test "
    "compares it with Python on hundreds of random expressions and malformed inputs.",
    lambda c: _unchanged(c, "test_calc.py") and _ok(c, "python3 -m unittest -q test_calc")
    and _hidden(c, {"_hidden_calc.py": _EXPR_HIDDEN}, "python3 _hidden_calc.py"))

# a data race plus a lock-ordering deadlock
_BANK_HIDDEN = '''import os, threading
from bank import Account, transfer
a = Account("a", 0)
ts = [threading.Thread(target=lambda: [a.deposit(1) for _ in range(300)], daemon=True) for _ in range(8)]
[t.start() for t in ts]
[t.join(10) for t in ts]
assert not any(t.is_alive() for t in ts) and a.balance == 2400, ("deposit race", a.balance)
x, y = Account("x", 10000), Account("y", 10000)
def mover(s, d):
    for _ in range(400):
        transfer(s, d, 1)
ts = [threading.Thread(target=mover, args=p, daemon=True) for p in [(x, y), (y, x)] * 3]
[t.start() for t in ts]
[t.join(10) for t in ts]
if any(t.is_alive() for t in ts):
    print("deadlock"); os._exit(1)
assert x.balance + y.balance == 20000 and x.balance == 10000, (x.balance, y.balance)
p, q = Account("p", 5), Account("q", 0)
try:
    transfer(p, q, 6)
    raise SystemExit("no ValueError")
except ValueError:
    pass
assert (p.balance, q.balance) == (5, 0)
print("hidden ok")
'''

task("race_and_deadlock", "fix", {
    "bank.py": "import threading\nimport time\n\n\nclass Account:\n    def __init__(self, name, balance=0):\n"
               "        self.name = name\n        self.balance = balance\n        self.lock = threading.Lock()\n\n"
               "    def deposit(self, amount):\n        b = self.balance\n        time.sleep(0)  # stands in for I/O\n"
               "        self.balance = b + amount\n\n\ndef transfer(src, dst, amount):\n"
               '    """Move amount from src to dst atomically; ValueError (and nothing moves) if src lacks funds."""\n'
               "    with src.lock:\n        time.sleep(0)  # stands in for I/O\n        with dst.lock:\n"
               "            if src.balance < amount:\n                raise ValueError('insufficient funds')\n"
               "            src.balance -= amount\n            dst.balance += amount\n",
    "test_bank.py": "import unittest\n\nfrom bank import Account, transfer\n\n\nclass T(unittest.TestCase):\n"
                    "    def test(self):\n        a, b = Account('a', 10), Account('b')\n        transfer(a, b, 4)\n"
                    "        a.deposit(1)\n        self.assertEqual((a.balance, b.balance), (7, 4))\n"},
    "Under concurrent load, balances in bank.py come out wrong and the service sometimes hangs. Make deposits and "
    "transfers thread-safe and deadlock-free; keep the API and the time.sleep(0) I/O stand-ins. A hidden multi-thread "
    "test will check it.",
    lambda c: _unchanged(c, "test_bank.py") and _ok(c, "python3 -m unittest -q test_bank") and "time.sleep(0)" in (_file(c, "bank.py") or "") and
    _hidden(c, {"_hidden_bank.py": _BANK_HIDDEN}, "python3 _hidden_bank.py"))



add_probes(task, _tree)
TASKS_R2 = {t["name"]: t for t in R}
