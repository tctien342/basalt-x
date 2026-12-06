"""Private, request-local helper tools a thinking Qwen4 reply may call (`--mini-tools-helper`).

The model calls `engine_mini_batch` in its ordinary tool-call format; the server runs the batch, appends a `tool` turn
with the results and a new assistant turn that opens thinking, and the reply goes on. The call and its results never
reach the client: the stream gets a short reasoning notice made from the results. Pure Python, no file, network or
code execution; every tool is bounded in input, time and output.
"""
from __future__ import annotations

import ast
import datetime as dt
import itertools
import json
import keyword
import math
import operator
import re
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import regex

MAX_BODY = 16384            # characters of one call's body; a longer call is answered with an error
MAX_BATCHES = 4             # batches per reply; later ones are answered with an error
MAX_ITEMS = 8
TOOL_NAME = "engine_mini_batch"
TOOL = {
    "name": TOOL_NAME,
    "description": "Server-internal helpers. Batch up to eight ordered calls; earlier successful calculator IDs are variables.",
    "parameters": {
        "type": "object",
        "properties": {"calls": {
            "type": "array", "minItems": 1, "maxItems": MAX_ITEMS,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "tool": {"type": "string", "enum": ["calculate", "datetime", "regex"]},
                    "expr": {"type": "string", "description": "Exact arithmetic: + - * / // % **, 0x/0b/0o "
                             "literals, abs, min, max, floor, ceil, round(x,n), isqrt, gcd, lcm, comb, perm."},
                    "operation": {"type": "string", "enum": ["now", "convert", "add_days", "difference", "find", "count"]},
                    **{key: {"type": "string"} for key in
                       ("timezone", "value", "start", "end", "pattern", "text", "flags")},
                    **{key: {"type": "integer"} for key in ("days", "base")},
                },
                "required": ["id", "tool"], "additionalProperties": False,
            },
        }},
        "required": ["calls"], "additionalProperties": False,
    },
}
INSTRUCTIONS = (
    'During thinking, use engine_mini_batch in the normal tool-call format to verify every quantity you calculate '
    'and report to the user, including incidental totals, estimates and unit conversions. '
    'Treat mental arithmetic as unverified until a successful calculator result. '
    'Do not use bash or Python as a substitute. Emit the call on its own line and wait for its result. '
    'For example, pass calls=[{"id":"a","tool":"calculate","expr":"3**2"},'
    '{"id":"b","tool":"calculate","expr":"a*12312/12"}]. '
    'calculate base (2-36) also shows an integer result in that base. '
    'Datetime: now (optional IANA timezone, default UTC); convert (value: ISO timestamp with offset; timezone); '
    'add_days (value: ISO date; integer days); difference (start, end: two ISO dates give days, two ISO timestamps '
    'give elapsed seconds; timestamps without an offset use timezone, default UTC). '
    'For regex use pattern, optional text and optional ims flags; count also counts letters or words. '
    'If a batch reports an error, correct the expression and retry, or state the uncertainty in the final answer. '
    'After a successful result, continue the answer or make the requested client tool call.'
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,31}")
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+")
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_FUNCTIONS = {"abs": (1, 1), "min": (1, 8), "max": (1, 8), "floor": (1, 1), "ceil": (1, 1), "round": (1, 2),
              "isqrt": (1, 1), "gcd": (2, 8), "lcm": (2, 8), "comb": (2, 2), "perm": (2, 2)}
_INTEGER_ARGS = {"isqrt", "gcd", "lcm", "comb", "perm"}
_SYNTAX = "use numbers, earlier ids, + - * / // % **, parentheses and the functions " + ", ".join(_FUNCTIONS)
MAX_BITS = 4096


def _function(name, args):
    if name in _INTEGER_ARGS:
        if any(a.denominator != 1 for a in args):
            raise ValueError(f"{name} needs integer arguments")
        ints = [int(a) for a in args]
        if name in ("comb", "perm") and not 0 <= ints[1] <= ints[0] <= 4096:
            raise ValueError("comb/perm require 0 <= k <= n <= 4096")
        return Fraction(getattr(math, name)(*ints))
    if name == "abs":
        return abs(args[0])
    if name in ("min", "max"):
        return (min if name == "min" else max)(args)
    if name == "floor":
        return Fraction(math.floor(args[0]))
    if name == "ceil":
        return Fraction(math.ceil(args[0]))
    x, digits = args[0], args[1] if len(args) == 2 else Fraction(0)    # round: half away from zero
    if digits.denominator != 1 or not 0 <= digits <= 30:
        raise ValueError("round digits must be an integer 0-30")
    scale = Fraction(10) ** int(digits)
    return (1 if x >= 0 else -1) * Fraction(math.floor(abs(x) * scale + Fraction(1, 2))) / scale


def calculate(expr: str, values: dict[str, Fraction]) -> Fraction:
    if not isinstance(expr, str) or not 1 <= len(expr) <= 2048:
        raise ValueError("expr must be a string of 1–2048 characters")
    expr = expr.strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression syntax ({exc.msg})") from None
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("expression exceeds 256 syntax nodes")

    def visit(node, depth=0):
        if depth > 64:
            raise ValueError("expression exceeds depth 64")
        def child(item):
            return visit(item, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expr, node)
            if literal is None or not _NUMBER.fullmatch(literal):
                raise ValueError("numbers must be plain decimals like 1000, 1.5 or 1e3 (no underscores) or 0x/0b/0o integers")
            if literal[1:2] in ("x", "X", "b", "B", "o", "O"):
                value = Fraction(int(literal, 0))
            else:
                decimal = Decimal(literal)
                if abs(decimal.as_tuple().exponent) > 1024 or abs(decimal.adjusted()) > 1024:
                    raise ValueError("decimal literal exceeds supported magnitude")
                value = Fraction(decimal)
        elif isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError(f"missing earlier calculator result: {node.id}")
            value = values[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = child(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp) and type(node.op) in (*_BINARY, ast.Pow):
            a, b = child(node.left), child(node.right)
            if isinstance(node.op, ast.Pow):
                if b.denominator != 1 or abs(b) > 512:
                    raise ValueError("power requires an integer exponent in -512..512")
                if abs(b) * (max(a.numerator.bit_length(), a.denominator.bit_length()) - 1) > MAX_BITS:
                    raise ValueError("power exceeds the numeric budget")
                if a == 0 and b < 0:
                    raise ValueError("division by zero")
                value = a ** int(b)
            else:
                if b == 0 and type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod):
                    raise ValueError("division by zero")
                value = Fraction(_BINARY[type(node.op)](a, b))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in _FUNCTIONS:
                raise ValueError(f"unknown function {name}; available: {', '.join(_FUNCTIONS)} (isqrt is the integer square root)")
            low, high = _FUNCTIONS[name]
            if node.keywords or not low <= len(node.args) <= high:
                raise ValueError(f"{name} takes {low}-{high} positional arguments" if low != high
                                 else f"{name} takes {low} positional arguments")
            value = _function(name, [child(arg) for arg in node.args])
        else:
            raise ValueError(f"unsupported syntax; {_SYNTAX}")
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
            raise ValueError("result exceeds the numeric budget")
        return value

    return visit(tree.body)


def _approx(value: Fraction) -> str:
    """A 20-digit decimal reading of a non-integer result, so the model need not interpret a long fraction."""
    with localcontext() as context:
        context.prec = 20
        number = Decimal(value.numerator) / Decimal(value.denominator)
    return format(number, "f") if Decimal("1e-6") <= abs(number) < Decimal("1e21") else str(number)


def _digits(number: int, base: int) -> str:
    out, rest = [], abs(number)
    while rest:
        rest, digit = divmod(rest, base)
        out.append("0123456789abcdefghijklmnopqrstuvwxyz"[digit])
    return "-" * (number < 0) + ("".join(reversed(out)) or "0")


_DATE_FIELDS = {"now": (), "convert": ("value",), "add_days": ("value", "days"), "difference": ("start", "end")}


def _zone(name):
    try:
        if isinstance(name, str) and name:
            return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        pass
    raise ValueError(f"unknown timezone {str(name)[:40]!r}; use a case-sensitive IANA name such as Asia/Ho_Chi_Minh or UTC")


def _parse(parser, value, field, kind):
    try:
        return parser(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO {kind}") from None


def _iso_date_or_timestamp(value):
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return dt.datetime.fromisoformat(value)


def _aware(value, zone):
    """A timestamp with its offset; a bare one takes `zone`, and a local time that does not exist or happens twice
    (daylight-saving gap or fold) needs an explicit offset."""
    if value.tzinfo is not None:
        return value
    local = value.replace(tzinfo=zone)
    if local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset():
        raise ValueError(f"{value.isoformat()} does not exist or happens twice in {zone.key} (daylight saving); "
                         "add an explicit UTC offset")
    return local


def date_result(operation="now", timezone="UTC", **args):
    zone = _zone(timezone)
    if not isinstance(operation, str) or operation not in _DATE_FIELDS:
        raise ValueError("datetime operation must be now, convert, add_days or difference")
    fields = _DATE_FIELDS[operation]
    if set(args) != set(fields):
        raise ValueError(f"{operation} takes " + (" and ".join(fields) + " (timezone optional)" if fields else "only timezone"))
    if operation == "now":
        return dt.datetime.now(zone).isoformat()
    if operation == "convert":
        value = _parse(dt.datetime.fromisoformat, args["value"], "value", "timestamp with an offset, like 2026-11-12T09:30:00Z")
        if value.tzinfo is None:
            raise ValueError("convert requires an ISO timestamp with an offset or Z, like 2026-11-12T09:30:00Z")
        return value.astimezone(zone).isoformat()
    if operation == "add_days":
        if type(args["days"]) is not int or abs(args["days"]) > 366000:
            raise ValueError("days must be an integer within -366000..366000")
        day = _parse(dt.date.fromisoformat, args["value"], "value", "date like 2026-11-12")
        try:
            return (day + dt.timedelta(days=args["days"])).isoformat()
        except OverflowError:
            raise ValueError("the result is outside the supported date range") from None
    start, end = (_parse(_iso_date_or_timestamp, args[key], key, "date or timestamp like 2026-11-12 or 2026-11-12T09:30:00Z")
                  for key in ("start", "end"))
    if type(start) is not type(end):
        raise ValueError("difference requires two dates or two timestamps")
    if isinstance(start, dt.datetime):
        seconds = (_aware(end, zone).astimezone(dt.timezone.utc) - _aware(start, zone).astimezone(dt.timezone.utc)).total_seconds()
        return int(seconds) if seconds == int(seconds) else seconds
    return (end - start).days


def regex_result(default_text, pattern, text=None, flags="", operation="find"):
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= 256:
        raise ValueError("pattern must be a string of 1–256 characters")
    if re.search(r"\{\d{5,}", pattern):
        raise ValueError("regex repeat counts may have at most 4 digits")
    if not isinstance(flags, str) or set(flags) - set("ims"):
        raise ValueError("regex flags must be i, m or s")
    if operation not in ("find", "count"):
        raise ValueError("regex operation must be find or count")
    text = default_text if text is None else text
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text.encode("utf-8")) > 4 * 1024 * 1024:
        raise ValueError("regex input must be at most 4 MiB")
    try:
        compiled = regex.compile(pattern, sum(bit for name, bit in (("i", regex.I), ("m", regex.M), ("s", regex.S)) if name in flags))
        matches = compiled.finditer(text, timeout=0.1)
        if operation == "count":
            return sum(1 for _ in matches)
        found = [{"span": list(m.span()), "text": m.group()[:128]} for m in itertools.islice(matches, 9)]
    except TimeoutError:
        raise ValueError("regex timed out; use a simpler pattern or shorter text") from None
    except regex.error as exc:
        raise ValueError(f"invalid regex: {exc}") from None
    return {"matches": found[:8], "truncated": len(found) > 8}


_FIELDS = {"calculate": ("expr", "base"),
           "datetime": ("operation", "timezone", "value", "start", "end", "days"),
           "regex": ("pattern", "text", "flags", "operation")}


def execute(body, source, batch_number):
    """Run one batch. `body`: the call's arguments as JSON text, or None for a call too long to read; `source`: the
    request's user text, the regex tool's default input. Returns one row per item: id plus value or error."""
    try:
        if batch_number > MAX_BATCHES:
            raise ValueError("batch limit reached; continue with the available results")
        if body is None:
            raise ValueError(f"the call exceeds {MAX_BODY} characters; split it")
        try:
            value = json.loads(body)
        except ValueError as exc:
            raise ValueError(f"invalid JSON in the call arguments: {exc}") from None
        if not isinstance(value, dict) or set(value) != {"calls"}:
            raise ValueError('the arguments must be an object {"calls": [...]}')
        calls = value["calls"]
        if isinstance(calls, str):    # the parser passes the raw text when the model's JSON was invalid
            try:
                json.loads(calls)
                why = "it was passed as a string; send the array itself, not quoted text"
            except ValueError as exc:
                why = f"the text is not valid JSON: {exc}"
            raise ValueError(f"calls must be a JSON array of objects; {why}")
        if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_ITEMS:
            raise ValueError("calls must be a JSON array of 1-8 objects")
    except (ValueError, RecursionError) as exc:
        return [{"error": str(exc)[:160]}]

    results, values, seen = [], {}, set()
    for call in calls:
        row = {}
        try:
            if not isinstance(call, dict):
                raise ValueError("each call must be an object with id and tool")
            args = dict(call)
            name, tool = args.pop("id", None), args.pop("tool", None)
            if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name) or keyword.iskeyword(name):
                raise ValueError("id must be 1-32 letters, digits or _, starting with a letter or _, and not a Python keyword")
            row["id"] = name
            if name in seen:
                raise ValueError("duplicate item ID")
            seen.add(name)
            if tool not in _FIELDS:
                raise ValueError("tool must be calculate, datetime or regex")
            if set(args) - set(_FIELDS[tool]):
                raise ValueError(f"{tool} has no field {', '.join(sorted(set(args) - set(_FIELDS[tool])))}; "
                                 f"its fields are {', '.join(_FIELDS[tool])}")
            if tool == "calculate":
                number = calculate(args.get("expr"), values)
                base = args.get("base")
                if base is not None:
                    if type(base) is not int or not 2 <= base <= 36:
                        raise ValueError("base must be an integer 2-36")
                    if number.denominator != 1:
                        raise ValueError("base needs an integer result")
                    row["digits"] = _digits(int(number), base)
                values[name] = number
                row["value"] = str(number)
                row["expr"] = args["expr"]
                if number.denominator != 1:
                    row["approx"] = _approx(number)
            elif tool == "datetime":
                row["value"] = date_result(**args)
            else:
                row["value"] = regex_result(source, **{"pattern": None, **args})
        except (TypeError, ValueError, ArithmeticError, DecimalException, TimeoutError, RecursionError) as exc:
            row["error"] = str(exc)[:160]
        results.append(row)
    return results


def packed(results) -> str:
    """The results as the tool turn's text: compact JSON, angle brackets escaped."""
    rows = [{k: v for k, v in row.items() if k != "expr"} for row in results]
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c").replace(">", r"\u003e")


# Qwen4's encoder (serve/models/qwen4_encoding.py): an assistant turn ends `<|im_end|>\n`, a tool turn is
# `<|im_start|>tool\n` + content + `\n<|im_end|>\n`, and the next reply opens `<|im_start|>assistant\n<think>`.
RESULT_OPEN = "<|im_end|>\n<|im_start|>tool\n"
RESULT_CLOSE = "\n<|im_end|>\n<|im_start|>assistant\n<think>"


def result_ids(tok, results, reasoning: bool) -> list[int]:
    """The tokens that follow the model's `</tool_call>`: the end of its turn (closing its thinking first when the
    call was written inside it), the results as a tool turn, and a new assistant turn that thinks."""
    before = ("</think>" if reasoning else "") + RESULT_OPEN
    return (tok.encode(before, parse_special=True) + tok.encode(packed(results), parse_special=False)
            + tok.encode(RESULT_CLOSE, parse_special=True))


def user_text(messages) -> str:
    """The request's user text, the regex tool's default input."""
    return "\n".join(
        value for m in messages if m.get("role") == "user"
        for value in ([m.get("content")] if isinstance(m.get("content"), str) else
                      [p.get("text") for p in (m.get("content") or []) if isinstance(p, dict)])
        if isinstance(value, str))


def notice(results) -> str:
    """The reasoning text the client sees for a batch."""
    ok = sum("value" in row for row in results)
    lines = [f"\n\n**🧮 Tool batch** · {ok}/{len(results)} succeeded\n"]
    for row in results:
        label = row.get("id", "batch")
        if "expr" in row:
            label = f"{label} · {row['expr']}"
        value = row.get("value", row.get("error"))
        if isinstance(value, dict):
            count = len(value["matches"])
            value = f"{count} " + ("match" if count == 1 else "matches") + (" (truncated)" if value["truncated"] else "")
        if "approx" in row:
            value = f"{value} ≈ {row['approx']}"
        if "digits" in row:
            value = f"{value} (digits {row['digits']})"
        clean = lambda x: str(x).replace("`", "′").replace("<", "‹").replace(">", "›").replace("\n", " ").replace("\r", " ")[:160]
        lines.append(f"- `{clean(label)}` → `{clean(value)}`\n")
    return "".join(lines) + "\n"
