"""Pure tests of the private `engine_mini_batch` helper tools (serve/mini_batch.py): no engine, no service."""
import json
import time
import unittest
from fractions import Fraction

from serve import mini_batch

# Characters of INSTRUCTIONS + json.dumps(TOOL), which every thinking prompt carries (2209 before the audit).
PROMPT_BUDGET = 2209


def batch(*calls):
    return json.dumps({"calls": calls})


def calc(name, expr, **extra):
    return {"id": name, "tool": "calculate", "expr": expr, **extra}


def run(*calls, source=""):
    return mini_batch.execute(batch(*calls), source, 1)


def one(call, source=""):
    return run(call, source=source)[0]


class BatchTests(unittest.TestCase):
    """Ported from the Basalt-X suite (test_thinking_batch.py)."""

    def test_exact_order_and_errors(self):
        rows = mini_batch.execute(batch(calc("a", "comb(60, 30)"), calc("b", "a/3"),
                                        calc("bad", "1/0"), calc("miss", "bad+1"),
                                        calc("a", "0"), calc("c", "b*3")), "", 1)
        self.assertEqual(rows[0]["value"], "118264581564861424")
        self.assertEqual(rows[1]["value"], "118264581564861424/3")
        self.assertIn("error", rows[2])
        self.assertIn("missing earlier", rows[3]["error"])
        self.assertIn("duplicate", rows[4]["error"])
        self.assertEqual(rows[5]["value"], rows[0]["value"])
        self.assertIn("error", mini_batch.execute(batch(calc("x", "a")), "", 2)[0])

    def test_limits_and_tools(self):
        self.assertEqual(mini_batch.calculate("+".join(["1"] * 48), {}), 48)
        for expr in ("2**99999", "1e1000000", "(1).__class__", "open('x')", "comb(999999,4)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                mini_batch.calculate(expr, {})
        self.assertEqual(mini_batch.calculate("0.1+0.2", {}), Fraction(3, 10))
        rows = mini_batch.execute(batch(
            {"id": "hits", "tool": "regex", "operation": "count", "pattern": r"ORD-\d+"},
            {"id": "time", "tool": "datetime", "operation": "convert", "timezone": "Asia/Ho_Chi_Minh",
             "value": "2026-11-12T09:30:00+00:00"}), "ORD-17 ORD-35", 1)
        self.assertEqual(rows[0]["value"], 2)
        self.assertEqual(rows[1]["value"], "2026-11-12T16:30:00+07:00")
        self.assertNotIn("</think>", mini_batch.packed([{"value": "</think>"}]))

    def test_datetime_difference_units_and_iso_forms(self):
        pairs = [
            ("2026-11-03", "2026-11-12", "UTC", 9),
            ("2026-11-03T16:53:55Z", "2026-11-03T16:54:00Z", "UTC", 5),
            ("2026-11-03T16:53:55+00:00", "2026-11-03T23:53:55+07:00", "UTC", 0),
            ("2026-11-03 16:53:55", "2026-11-03T09:53:54.75Z", "Asia/Ho_Chi_Minh", -0.25),
            ("2026-03-08T01:30:00", "2026-03-08T03:30:00", "America/New_York", 3600),
        ]
        for start, end, timezone, expected in pairs:
            with self.subTest(start=start, end=end):
                rows = mini_batch.execute(batch({"id": "diff", "tool": "datetime",
                    "operation": "difference", "start": start, "end": end, "timezone": timezone}), "", 1)
                self.assertEqual(rows[0].get("value"), expected, rows)

        now = mini_batch.date_result("now", timezone="Asia/Ho_Chi_Minh")
        self.assertEqual(mini_batch.date_result("difference", start=now, end=now), 0)
        self.assertEqual(mini_batch.date_result("convert", value="2026-11-12T10:16:47Z",
                                               timezone="Asia/Ho_Chi_Minh"), "2026-11-12T17:16:47+07:00")
        self.assertEqual(mini_batch.date_result("add_days", value="2026-11-03", days=9), "2026-11-12")
        with self.assertRaisesRegex(ValueError, "two dates or two timestamps"):
            mini_batch.date_result("difference", start="2026-11-03", end=now)


class CalculatorTests(unittest.TestCase):
    def test_division_by_zero_is_plain(self):
        for expr in ("1/0", "1%0", "1//0", "0**-1", "5/(2-2)"):
            with self.subTest(expr=expr):
                self.assertIn("division by zero", one(calc("z", expr))["error"])

    def test_fractions_get_a_decimal_approximation(self):
        row = one(calc("a", "118264581564861424/3"))
        self.assertEqual(row["value"], "118264581564861424/3")
        self.assertEqual(row["approx"], "39421527188287141.333")
        self.assertEqual(one(calc("b", "1/3"))["approx"], "0.33333333333333333333")
        self.assertEqual(one(calc("c", "1/1000"))["approx"], "0.001")
        self.assertEqual(one(calc("d", "-7/8"))["approx"], "-0.875")
        self.assertEqual(one(calc("e", "1/10**30"))["approx"], "1E-30")
        self.assertNotIn("approx", one(calc("f", "6/3")))
        self.assertNotIn("approx", mini_batch.packed([one(calc("g", "7"))]))

    def test_notation_and_precedence(self):
        calculate = mini_batch.calculate
        for expr, expected in (("1e3", 1000), ("1E3", 1000), ("1.5e2", 150), ("1e-3", Fraction(1, 1000)),
                               ("-2**2", -4), ("(-2)**2", 4), ("2**3**2", 512), ("2**-2", Fraction(1, 4)),
                               ("-7%3", 2), ("7%-3", -2), ("5.5%2", Fraction(3, 2)), ("0**0", 1),
                               ("7//2", 3), ("-7//2", -4), ("7.5//2", 3), ("0x1F+0b101+0o17", 51),
                               ("0.1*3", Fraction(3, 10)), ("2**1e1", 1024)):
            with self.subTest(expr=expr):
                self.assertEqual(calculate(expr, {}), expected)

    def test_functions(self):
        calculate = mini_batch.calculate
        for expr, expected in (("abs(-3/2)", Fraction(3, 2)), ("min(3, 1, 2)", 1), ("max(1/2, 1/3)", Fraction(1, 2)),
                               ("floor(-7/2)", -4), ("ceil(-7/2)", -3), ("floor(7)", 7),
                               ("round(5/2)", 3), ("round(-5/2)", -3), ("round(7/2)", 4), ("round(2.675, 2)", Fraction(268, 100)),
                               ("round(1/3, 3)", Fraction(333, 1000)), ("isqrt(99)", 9), ("isqrt(100)", 10),
                               ("gcd(12, 18, 30)", 6), ("lcm(4, 6, 10)", 60), ("comb(5,2)+perm(5,2)", 30)):
            with self.subTest(expr=expr):
                self.assertEqual(calculate(expr, {}), expected)
        for expr in ("isqrt(-1)", "isqrt(1/2)", "round(1/3, 99)", "round(1/3, 1/2)", "min()", "abs(1, 2)",
                     "floor(1, 2)", "max(" + ",".join(["1"] * 9) + ")"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                mini_batch.calculate(expr, {})

    def test_base_output(self):
        rows = run(calc("a", "255", base=16), calc("b", "0xFF+1", base=2), calc("c", "-10", base=36),
                   calc("d", "0", base=8), calc("e", "1/2", base=2), calc("f", "5", base=37), calc("g", "5", base=True))
        self.assertEqual([r.get("digits") for r in rows], ["ff", "100000000", "-a", "0", None, None, None])
        self.assertEqual(rows[1]["value"], "256")
        for row in rows[4:]:
            self.assertIn("base", row["error"])

    def test_numeric_budget_and_exponents(self):
        for expr in ("2**513", "2**-513", "(2**512)**8", "10**4096", "1e1025", "1/3**5000", "2**0.5",
                     "perm(4096, 2048)", "lcm(2**4000, 3**2000)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                mini_batch.calculate(expr, {})
        self.assertEqual(mini_batch.calculate("2**512", {}), 2 ** 512)
        self.assertEqual(mini_batch.calculate("(2/3)**512", {}), Fraction(2, 3) ** 512)
        with self.assertRaisesRegex(ValueError, "256 syntax nodes"):
            mini_batch.calculate("+".join(["1"] * 200), {})

    def test_deep_and_odd_input_stays_an_error(self):
        for expr in ("-" * 3000 + "1", "(" * 500 + "1" + ")" * 500, "1" + "+1" * 600, "1\x00", "1+\n1"):
            with self.subTest(expr=expr[:20]):
                self.assertIn("error", one(calc("deep", expr)))

    def test_errors_say_what_to_change(self):
        cases = {
            "1_000": "no underscores",
            "01": "leading zeros",
            "1 +": "syntax",
            "3 ** ": "syntax",
            "sqrt(4)": "unknown function sqrt",
            "abs": "missing earlier",
            "1 < 2": "unsupported",
            "'a'": "unsupported",
            "2**0.5": "integer exponent",
            "gcd(1.5, 3)": "integer arguments",
            "gcd(1)": "arguments",
            "comb(3, 5)": "0 <= k <= n",
        }
        for expr, hint in cases.items():
            with self.subTest(expr=expr):
                error = one(calc("e", expr))["error"]
                self.assertIn(hint, error)
        self.assertIn("isqrt", one(calc("e", "sqrt(4)"))["error"])
        self.assertNotIn("Fraction(", one(calc("e", "1/0"))["error"])
        self.assertNotIn("<unknown>", one(calc("e", "1 +"))["error"])


class DatetimeTests(unittest.TestCase):
    def test_iso_forms_and_offsets(self):
        convert = lambda value, tz="UTC": mini_batch.date_result("convert", value=value, timezone=tz)
        self.assertEqual(convert("2026-11-12T10:16:47Z", "Asia/Ho_Chi_Minh"), "2026-11-12T17:16:47+07:00")
        self.assertEqual(convert("2026-11-12T10:16:47+05:30"), "2026-11-12T04:46:47+00:00")
        self.assertEqual(convert("2026-11-12 10:16:47.5-02:00", "UTC"), "2026-11-12T12:16:47.500000+00:00")
        self.assertEqual(convert("2026-07-01T12:00:00Z", "America/New_York"), "2026-07-01T08:00:00-04:00")
        self.assertEqual(convert("2026-12-01T12:00:00Z", "America/New_York"), "2026-12-01T07:00:00-05:00")
        self.assertEqual(convert("9999-12-31T23:59:59Z", "UTC"), "9999-12-31T23:59:59+00:00")

    def test_difference_seconds_are_integers_when_whole(self):
        value = one({"id": "d", "tool": "datetime", "operation": "difference",
                     "start": "2026-11-03T16:53:55Z", "end": "2026-11-03T16:54:00Z"})["value"]
        self.assertEqual(value, 5)
        self.assertIs(type(value), int)
        self.assertEqual(mini_batch.date_result("difference", start="2026-11-03T00:00:00Z",
                                                end="2026-11-03T00:00:00.5Z"), 0.5)
        self.assertEqual(mini_batch.date_result("difference", start="2026-11-12", end="2026-11-03"), -9)

    def test_dst_gap_and_fold_need_an_offset(self):
        for kwargs in ({"start": "2026-03-08T02:30:00", "end": "2026-03-08T03:30:00"},   # does not exist
                       {"start": "2026-11-01T01:30:00", "end": "2026-11-01T03:30:00"}):  # happens twice
            with self.subTest(kwargs=kwargs):
                error = one({"id": "d", "tool": "datetime", "operation": "difference",
                             "timezone": "America/New_York", **kwargs})["error"]
                self.assertIn("offset", error)
        self.assertEqual(mini_batch.date_result("difference", start="2026-11-01T01:30:00-04:00",
                                                end="2026-11-01T01:30:00-05:00"), 3600)
        self.assertEqual(mini_batch.date_result("difference", start="2026-03-08T02:30:00", end="2026-03-08T03:30:00",
                                                timezone="UTC"), 3600)

    def test_add_days(self):
        add = lambda value, days: mini_batch.date_result("add_days", value=value, days=days)
        self.assertEqual(add("2026-02-27", 2), "2026-03-01")
        self.assertEqual(add("2028-02-28", 1), "2028-02-29")
        self.assertEqual(add("2026-01-01", -1), "2025-12-31")
        self.assertEqual(add("2026-01-01", 366000)[:2], "30")
        for value, days in (("2026-01-01", 366001), ("2026-01-01", True), ("2026-01-01", 1.5), ("2026-01-01", "3"),
                            ("9999-12-31", 1), ("0001-01-01", -1)):
            with self.subTest(value=value, days=days), self.assertRaises(ValueError):
                add(value, days)

    def test_errors_say_what_to_change(self):
        cases = [
            ({"operation": "convert", "value": "2026-11-12T10:00:00"}, "offset"),
            ({"operation": "convert", "value": "2026-11-12"}, "offset"),
            ({"operation": "add_days", "value": "2026-11-12T10:00:00Z", "days": 1}, "ISO date"),
            ({"operation": "add_days", "value": "2026-11-12"}, "add_days takes value and days"),
            ({"operation": "now", "value": "2026-11-12"}, "now takes only timezone"),
            ({"operation": "difference", "start": "2026-11-12"}, "difference takes start and end"),
            ({"operation": "diff", "start": "a", "end": "b"}, "now, convert, add_days or difference"),
            ({"operation": "difference", "start": "last week", "end": "2026-11-12"}, "ISO"),
            ({"operation": "now", "timezone": "Asia/Saigon "}, "IANA"),
            ({"operation": "now", "timezone": "utc"}, "case"),
            ({"operation": "now", "timezone": "zone.tab"}, "IANA"),
            ({"operation": "now", "timezone": "../../etc/passwd"}, "IANA"),
            ({"operation": "now", "timezone": ""}, "IANA"),
            ({"operation": "now", "timezone": 5}, "IANA"),
        ]
        for args, hint in cases:
            with self.subTest(args=args):
                error = one({"id": "t", "tool": "datetime", **args})["error"]
                self.assertIn(hint, error)

    def test_now_default_and_zone(self):
        rows = run({"id": "n", "tool": "datetime"}, {"id": "m", "tool": "datetime", "operation": "now",
                                                      "timezone": "Asia/Ho_Chi_Minh"})
        self.assertTrue(rows[0]["value"].endswith("+00:00"), rows)
        self.assertTrue(rows[1]["value"].endswith("+07:00"), rows)


class RegexTests(unittest.TestCase):
    def count(self, pattern, text, flags=""):
        return one({"id": "r", "tool": "regex", "operation": "count", "pattern": pattern, "text": text,
                    "flags": flags})

    def test_counting_letters_and_words(self):
        self.assertEqual(self.count("r", "strawberry")["value"], 3)
        self.assertEqual(self.count("s", "Mississippi", "i")["value"], 4)
        self.assertEqual(self.count(r"\w+", "one two  three\nfour")["value"], 4)
        self.assertEqual(self.count(".", "héllo\nwörld", "s")["value"], 11)
        self.assertEqual(self.count("aa", "aaaa")["value"], 2)
        self.assertEqual(self.count(r"^\w", "ab\ncd", "m")["value"], 2)

    def test_default_text_is_the_user_text(self):
        row = one({"id": "r", "tool": "regex", "operation": "count", "pattern": "a"}, source="banana")
        self.assertEqual(row["value"], 3)
        found = one({"id": "r", "tool": "regex", "pattern": r"b\w"}, source="banana")["value"]
        self.assertEqual(found, {"matches": [{"span": [0, 2], "text": "ba"}], "truncated": False})

    def test_find_output_is_bounded(self):
        value = one({"id": "r", "tool": "regex", "pattern": r"a+", "text": "a b " * 100})["value"]
        self.assertEqual(len(value["matches"]), 8)
        self.assertTrue(value["truncated"])
        value = one({"id": "r", "tool": "regex", "pattern": r"x+", "text": "x" * 5000})["value"]
        self.assertEqual(len(value["matches"][0]["text"]), 128)
        self.assertEqual(value["matches"][0]["span"], [0, 5000])

    def test_catastrophic_patterns_time_out_quickly_with_an_actionable_error(self):
        slow = [(r"(a+)+$", "a" * 5000 + "b"), (r"(?:a|aa)+b", "a" * 200 + "c"), (r"(x+x+)+y", "x" * 100000),
                (r"(?:a{1,9999}){1,9999}b", "a" * 100000), (r"(?:abcdefgh){e<=8}", "a" * (4 * 1024 * 1024)),
                (r"(.*)*\d", "z" * 200000), ("a", "a" * (4 * 1024 * 1024 - 1))]
        for pattern, text in slow:
            for operation in ("count", "find"):
                with self.subTest(pattern=pattern, operation=operation):
                    started = time.monotonic()
                    row = one({"id": "r", "tool": "regex", "operation": operation, "pattern": pattern, "text": text})
                    self.assertLess(time.monotonic() - started, 1.0)
                    if "error" in row:
                        self.assertIn("timed out", row["error"])
                        self.assertIn("simpler pattern or shorter text", row["error"])

    def test_limits_and_errors(self):
        cases = [
            ({"pattern": "a" * 257, "text": "a"}, "256"),
            ({"pattern": "", "text": "a"}, "pattern"),
            ({"pattern": "a{12345}", "text": "a"}, "repeat"),
            ({"pattern": "(", "text": "a"}, "invalid regex"),
            ({"pattern": "a", "text": "a", "flags": "x"}, "i, m or s"),
            ({"pattern": "a", "text": "a" * (4 * 1024 * 1024 + 1)}, "4 MiB"),
            ({"pattern": "a", "text": "é" * (2 * 1024 * 1024 + 1)}, "4 MiB"),
            ({"pattern": "a", "text": "a", "operation": "replace"}, "find or count"),
            ({"pattern": "a", "text": 5}, "text"),
            ({"pattern": 5, "text": "a"}, "pattern"),
        ]
        for args, hint in cases:
            with self.subTest(args={k: str(v)[:20] for k, v in args.items()}):
                error = one({"id": "r", "tool": "regex", **args})["error"]
                self.assertIn(hint, error)
        self.assertEqual(self.count("a", "a" * 20000)["value"], 20000)


class BatchSemanticsTests(unittest.TestCase):
    def test_variables_only_from_earlier_successful_calculator_items(self):
        rows = run(calc("late", "early+1"), calc("early", "2"), calc("bad", "1/0"), calc("use", "bad+1"),
                   {"id": "d", "tool": "datetime", "operation": "now"}, calc("dt", "d+1"), calc("ok", "early*early"))
        self.assertIn("missing earlier calculator result: early", rows[0]["error"])
        self.assertEqual(rows[1]["value"], "2")
        self.assertIn("error", rows[2])
        self.assertIn("missing earlier calculator result: bad", rows[3]["error"])
        self.assertIn("missing earlier calculator result: d", rows[5]["error"])
        self.assertEqual(rows[6]["value"], "4")

    def test_ids(self):
        rows = run(calc("a", "1"), calc("a", "2"), calc("b", "a"), calc("a", "3"))
        self.assertEqual([r.get("value") for r in rows], ["1", None, "1", None])
        self.assertTrue(all("duplicate" in r["error"] for r in (rows[1], rows[3])))
        for bad in ("1a", "", "a b", "a" * 33, "é", "in", "lambda", "None", "True", "not", 5, None, ["a"]):
            with self.subTest(bad=bad):
                row = one({"id": bad, "tool": "calculate", "expr": "1"})
                self.assertIn("id must be", row["error"])
        self.assertEqual(one(calc("_a1", "1"))["value"], "1")
        self.assertEqual(one(calc("a" * 32, "1"))["value"], "1")
        self.assertEqual(one(calc("min", "1"))["value"], "1")
        self.assertEqual(run(calc("max", "4"), calc("c", "max*2"))[1]["value"], "8")

    def test_bad_items_are_answered_in_place(self):
        rows = run(5, "text", None, [1], {"tool": "calculate", "expr": "1"}, calc("ok", "1"))
        self.assertEqual(len(rows), 6)
        for row in rows[:4]:
            self.assertIn("each call must be an object", row["error"])
        self.assertIn("id must be", rows[4]["error"])
        self.assertEqual(rows[5]["value"], "1")

    def test_unknown_tool_and_fields_are_actionable(self):
        row = one({"id": "a", "tool": "bash", "expr": "1"})
        self.assertIn("calculate, datetime or regex", row["error"])
        self.assertIn("calculate, datetime or regex", one({"id": "a"})["error"])
        row = one({"id": "a", "tool": "calculate", "expression": "1+1"})
        self.assertIn("expression", row["error"])
        self.assertIn("expr", row["error"])
        self.assertNotIn("calculate()", row["error"])
        self.assertIn("expr", one({"id": "a", "tool": "calculate"})["error"])
        for expr in (5, None, "", "1" * 2049, ["1"]):
            with self.subTest(expr=str(expr)[:10]):
                self.assertIn("expr must be", one(calc("a", expr))["error"])
        row = one({"id": "a", "tool": "regex", "expr": "1", "pattern": "a", "text": "a"})
        self.assertIn("expr", row["error"])
        self.assertIn("pattern", row["error"])
        row = one({"id": "a", "tool": "datetime", "operation": "now", "pattern": "x"})
        self.assertIn("pattern", row["error"])

    def test_batch_envelope_errors(self):
        def error(body, number=1):
            rows = mini_batch.execute(body, "", number)
            self.assertEqual(len(rows), 1, rows)
            return rows[0]["error"]
        self.assertIn(str(mini_batch.MAX_BODY), error(None))
        self.assertIn("batch limit", error(batch(calc("a", "1")), mini_batch.MAX_BATCHES + 1))
        self.assertIn("calls", error("[1, 2]"))
        self.assertIn("calls", error("5"))
        self.assertIn("calls", error('{"call": []}'))
        self.assertIn("calls", error('{"calls": [], "extra": 1}'))
        self.assertIn("1-8", error('{"calls": []}'))
        self.assertIn("1-8", error(batch(*[calc(f"a{i}", "1") for i in range(9)])))
        self.assertIn("1-8", error('{"calls": {"id": "a"}}'))
        self.assertIn("1-8", error('{"calls": 5}'))
        self.assertIn("invalid JSON", error("{not json"))
        self.assertIn("invalid JSON", error(""))
        self.assertLessEqual(len(error('{"calls": "' + "x" * 1000 + '"}')), 400)
        self.assertEqual(len(mini_batch.execute(batch(*[calc(f"a{i}", "1") for i in range(8)]), "", 4)), 8)

    def test_calls_arriving_as_a_string_is_actionable(self):
        # The parser hands over the raw text when the model's JSON inside `calls` is invalid, or when the call's
        # XML could not be read.
        for raw in ('[{"id":"a","tool":"calculate","expr":"1+1"},]', "[{'id': 'a'}]",
                    "<function=engine_mini_batch>\n<parameter=calls>\n[", ""):
            with self.subTest(raw=raw):
                rows = mini_batch.execute(json.dumps({"calls": raw}), "", 1)
                self.assertEqual(len(rows), 1)
                error = rows[0]["error"]
                self.assertIn("calls must be a JSON array of objects", error)
                self.assertIn("not valid JSON", error)
                self.assertLessEqual(len(error), 200)
        error = mini_batch.execute(json.dumps({"calls": json.dumps([calc("a", "1")])}), "", 1)[0]["error"]
        self.assertIn("calls must be a JSON array of objects", error)
        self.assertIn("string", error)

    def test_rows_and_notice(self):
        rows = run(calc("a", "1/3"), calc("bad", "1/0"), {"id": "r", "tool": "regex", "pattern": "a", "text": "aa"},
                   {"id": "d", "tool": "datetime", "operation": "add_days", "value": "2026-01-01", "days": 1})
        text = mini_batch.notice(rows)
        self.assertIn("Tool batch", text)
        self.assertIn("3/4 succeeded", text)
        self.assertIn("`a · 1/3` → `1/3 ≈ 0.33333333333333333333`", text)
        self.assertIn("2 matches", text)
        self.assertNotIn("<", mini_batch.notice([{"id": "x", "error": "<b>`x`</b>\n"}]).split("succeeded", 1)[1])

    def test_packed_is_compact_json_without_raw_angle_brackets(self):
        text = mini_batch.packed([{"id": "a", "value": "</think><|im_end|>", "expr": "hidden"}])
        self.assertNotIn("<", text)
        self.assertNotIn(">", text)
        self.assertNotIn("hidden", text)
        self.assertEqual(json.loads(text), [{"id": "a", "value": "</think><|im_end|>"}])
        self.assertNotIn(" ", mini_batch.packed([{"id": "a", "value": 1}]))
        self.assertEqual(mini_batch.packed([{"id": "a", "value": "é"}]), '[{"id":"a","value":"é"}]')

    def test_user_text(self):
        messages = [{"role": "system", "content": "no"}, {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "no"},
                    {"role": "user", "content": [{"type": "text", "text": "two"}, {"type": "image"}, "x"]},
                    {"role": "user", "content": None}]
        self.assertEqual(mini_batch.user_text(messages), "one\ntwo")


class PromptSizeTests(unittest.TestCase):
    def test_injected_text_stays_within_budget_and_keeps_the_policy(self):
        size = len(mini_batch.INSTRUCTIONS) + len(json.dumps(mini_batch.TOOL))
        self.assertLessEqual(size, PROMPT_BUDGET)
        text = mini_batch.INSTRUCTIONS + json.dumps(mini_batch.TOOL)
        for phrase in ("unverified until a successful calculator result", "including incidental totals, estimates and unit conversions",
                       "retry", "earlier successful calculator IDs", "Batch", "count"):
            self.assertIn(phrase.lower(), text.lower())
        enum = mini_batch.TOOL["parameters"]["properties"]["calls"]["items"]["properties"]["tool"]["enum"]
        self.assertEqual(enum, ["calculate", "datetime", "regex"])
        self.assertEqual(mini_batch.TOOL["name"], mini_batch.TOOL_NAME)
        json.dumps(mini_batch.TOOL)


if __name__ == "__main__":
    unittest.main()
