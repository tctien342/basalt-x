"""serve/py_repair.py: compile-check and conservative syntax repair of model-written Python (stdlib only).

repair(code)  pure, in-process: compile() only (never executes). Compiles as is -> {"code", "repaired": []}; one of the
              repairs below makes it compile -> {"code": fixed, "repaired": [labels]}; nothing does -> {"error": {...},
              "repaired": [labels of the kept whole-text steps]}.
check(code, python)  the same answer computed in a child process of the sandbox's own interpreter (so the compiler of
              untrusted text cannot crash or stall the bridge); any failure of the checker -> {"unchecked": reason}.
message(error)  the model-facing text of an error.

The chain, each step only while the text still does not compile, never guessing identifiers, never reordering code,
never touching string contents:
  whole text:  markdown fence -> literal \\n escapes (JSON double-escaping) -> common indentation -> leading tabs
  at the spot compile() reports (all or nothing: dropped unless the text then compiles): typographic quotes / unicode
  spaces / zero-width characters / unicode minus, Python-2 `print x`, brackets or a quote left open on the last line,
  trailing prose lines.
"""
import json
import keyword
import os
import re
import sys
import textwrap
import unicodedata
import warnings

MAX_ROUNDS = 20           # error-directed rounds of every kind but a single-character fix
MAX_CHAR_ROUNDS = 400     # single-character fixes (a script indented with 60 NBSPs is 60 rounds)
LINE_WINDOW = 120         # characters of the offending line message() shows

_FENCE = re.compile(r"^\s*```[\w+-]*\s*$")
_PROSE_CHARS = re.compile(r"[A-Za-z0-9 ,.;:!?'’\"“”-]+")
_PAIR = {"(": ")", "[": "]", "{": "}"}
_UNESCAPE = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}
_QUOTES = {"“": '"', "”": '"', "„": '"', "‟": '"',
           "‘": "'", "’": "'", "‚": "'", "‛": "'"}
_DOUBLE, _SINGLE = "“”„‟", "‘’‚‛"
_ZERO_WIDTH = "​‌‍⁠﻿"
_MINUS = "−－"


# ---- compile -------------------------------------------------------------------------------------------------------

def _compile(code: str):
    """None when it compiles, else the error dict (no "line" key: the text cannot be compiled at all)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(code, "<script>", "exec", dont_inherit=True)
    except SyntaxError as exc:      # IndentationError and TabError are subclasses
        err = {"type": type(exc).__name__, "msg": str(exc.msg or "invalid syntax")[:200]}
        if isinstance(exc.lineno, int) and exc.lineno > 0:
            lines = code.split("\n")
            err["line"] = exc.lineno
            err["col"] = exc.offset if isinstance(exc.offset, int) and exc.offset > 0 else 1
            text = lines[exc.lineno - 1] if exc.lineno <= len(lines) else (exc.text or "")
            err["text"] = text.rstrip("\r\n")[:4000]
        return err
    except (RecursionError, MemoryError, OverflowError):
        return {"type": "SyntaxError", "msg": "too deeply nested or too large to compile"}
    except UnicodeEncodeError:
        return {"type": "SyntaxError", "msg": "the code has invalid characters (a lone surrogate)"}
    except ValueError as exc:
        return {"type": "SyntaxError", "msg": str(exc)[:120] or "the code cannot be compiled"}
    return None


# ---- prose ---------------------------------------------------------------------------------------------------------

def _prose(line: str, fenced: bool = False) -> bool:
    """Reads as a sentence, not code: letters, digits, spaces and punctuation only; with `fenced` (next to a fence
    line) one word is enough and a trailing colon is fine; otherwise at least 3 words, no trailing colon and it must
    not compile on its own. Never a line that starts like a statement."""
    s = line.strip()
    if not s or not _PROSE_CHARS.fullmatch(s):
        return False
    first = re.match(r"[A-Za-z_]\w*", s)
    if first and (keyword.iskeyword(first.group()) or first.group() in ("print", "exec")):
        return False
    if fenced:
        return True
    if len(re.findall(r"[A-Za-z][A-Za-z']*", s)) < 3 or s.endswith(":"):
        return False
    return _compile(s) is not None


# ---- whole-text steps (each: text, error -> new text or None) -------------------------------------------------------

def _fence(code, err=None):
    lines = code.split("\n")
    idx = [i for i, ln in enumerate(lines) if _FENCE.match(ln)]
    if not idx:
        return None

    def nonblank(a, b):
        return [ln for ln in lines[a:b] if ln.strip()]

    if len(idx) >= 2:                   # the first fenced block, with at most 2 prose lines on either side
        a, b = idx[0], idx[1]
        before, after = nonblank(0, a), nonblank(b + 1, len(lines))
        if len(before) > 2 or len(after) > 2 or not all(_prose(ln, True) for ln in before + after):
            return None
        body = lines[a + 1:b]
    else:                               # one stray fence: first or last thing, or opening/closing with prose beside it
        i = idx[0]
        before, after = nonblank(0, i), nonblank(i + 1, len(lines))
        if not before:
            body = lines[i + 1:]
        elif not after:
            body = lines[:i]
        elif len(before) <= 2 and all(_prose(ln, True) for ln in before):
            body = lines[i + 1:]
        elif len(after) <= 2 and all(_prose(ln, True) for ln in after):
            body = lines[:i]
        else:
            return None
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(body) + "\n"


def _unescape(code, err=None):
    """JSON double-escaping: one line with literal \\n and no real newline."""
    if "\n" in code.strip() or "\\n" not in code:
        return None
    return re.sub(r"""\\(["'\\nt])""", lambda m: _UNESCAPE[m.group(1)], code)


def _dedent(code, err=None):
    lead = [re.match(r"[ \t]*", ln).group() for ln in code.split("\n") if ln.strip()]
    if not lead or not os.path.commonprefix(lead):
        return None
    return textwrap.dedent(code).lstrip("\n")


def _tabs(code, err=None):
    if not err or err.get("type") not in ("TabError", "IndentationError"):
        return None
    return re.sub(r"^[ \t]+", lambda m: m.group().replace("\t", "    "), code, flags=re.M)


_WHOLE = ((_fence, "removed the markdown fence"),
          (_unescape, "turned literal \\n escapes into newlines"),
          (_fence, "removed the markdown fence"),
          (_dedent, "removed the common indentation"),
          (_tabs, "turned leading tabs into 4 spaces"))


# ---- error-directed steps (each: lines, error -> (new text, label) or None) ----------------------------------------

def _scan(text: str) -> dict:
    """Brackets still open at the end, a single-quoted string that ends at a newline or EOF, an unclosed triple quote,
    the last comment; line indexes are 0-based."""
    stack, i, n, line = [], 0, len(text), 0
    out = {"stack": stack, "string": None, "triple": False, "comment": None, "bad": False}
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
        elif c == "\\":
            line += text[i + 1:i + 2] == "\n"
            i += 1
        elif c == "#":
            j = text.find("\n", i)
            out["comment"] = (line, i)
            i = n if j < 0 else j - 1
        elif c in "'\"":
            triple = text[i:i + 3] == c * 3
            q = c * 3 if triple else c
            j = i + len(q)
            while j < n:
                if text[j] == "\\":
                    line += text[j + 1:j + 2] == "\n"
                    j += 2
                    continue
                if text.startswith(q, j) or (not triple and text[j] == "\n"):
                    break
                line += text[j] == "\n"
                j += 1
            if text.startswith(q, j):
                i = j + len(q) - 1
            elif triple:
                out["triple"] = True
                return out
            else:
                out["string"] = (i, line, c)
                return out
        elif c in _PAIR:
            stack.append((c, line))
        elif c in ")]}":
            if stack and _PAIR[stack[-1][0]] == c:
                stack.pop()
            else:
                out["bad"] = True
                return out
        i += 1
    return out


def _fix_indent_run(lines, line):
    """A line indented with unicode spaces or zero-width characters (the tokenizer reports the indentation first):
    only its leading run changes."""
    text = lines[line - 1]
    run = 0
    while run < len(text) and (text[run] in " \t\f" + _ZERO_WIDTH or unicodedata.category(text[run]) == "Zs"):
        run += 1
    new = "".join("" if c in _ZERO_WIDTH else " " if unicodedata.category(c) == "Zs" else c for c in text[:run])
    if new == text[:run]:
        return None
    wide = any(unicodedata.category(c) == "Zs" and c != " " for c in text[:run])
    label = "replaced a unicode space with a plain space" if wide else "removed a zero-width character"
    return lines[:line - 1] + [new + text[run:]] + lines[line:], label


def _fix_char(lines, err):
    msg = err["msg"]
    line, col = err["line"], err["col"]
    if line > len(lines):
        return None
    if err["type"] in ("IndentationError", "TabError"):
        return _fix_indent_run(lines, line)
    if not (msg.startswith("invalid character") or msg.startswith("invalid non-printable character")):
        return None
    code = re.search(r"U\+([0-9A-Fa-f]{4,6})", msg)
    if not code or col > len(lines[line - 1]):
        return None
    ch = lines[line - 1][col - 1]
    if ord(ch) != int(code.group(1), 16):
        return None
    text = lines[line - 1]
    if not text[:col - 1].strip(" \t") and (ch in _ZERO_WIDTH or unicodedata.category(ch) == "Zs"):
        return _fix_indent_run(lines, line)
    if ch in _QUOTES:           # a typographic quote opens a string: its partner on the line closes it
        family = _DOUBLE if ch in _DOUBLE else _SINGLE
        text = text[:col - 1] + _QUOTES[ch] + text[col:]
        for j in range(col, len(text)):
            if text[j] in family:
                text = text[:j] + _QUOTES[text[j]] + text[j + 1:]
                break
        label = "replaced typographic quotes with plain quotes"
    elif ch in _ZERO_WIDTH:
        text, label = text[:col - 1] + text[col:], "removed a zero-width character"
    elif ch in _MINUS:
        text, label = text[:col - 1] + "-" + text[col:], "replaced a unicode minus with '-'"
    elif unicodedata.category(ch) == "Zs":
        text, label = text[:col - 1] + " " + text[col:], "replaced a unicode space with a plain space"
    else:
        return None
    return lines[:line - 1] + [text] + lines[line:], label


def _fix_print(lines, err):
    if not err["msg"].startswith("Missing parentheses in call to 'print'") or err["line"] > len(lines):
        return None
    m = re.fullmatch(r"(\s*)print\s+(\S.*?)\s*", lines[err["line"] - 1])
    if not m:
        return None
    arg = m.group(2)
    if arg.endswith((",", "\\")) or arg.startswith(">>") or "#" in arg or ";" in arg:
        return None
    scan = _scan(arg)
    if scan["stack"] or scan["string"] or scan["triple"] or scan["bad"]:
        return None
    text = f"{m.group(1)}print({arg})"
    return lines[:err["line"] - 1] + [text] + lines[err["line"]:], "wrote print as a function call"


def _unclosed_tail(rest: str, stack) -> int:
    """Characters at the end of an unterminated string's `rest` that are really the closers of the open brackets
    (`print('hello)`): trailing closers that nothing inside the string opened."""
    j, stack = len(rest.rstrip()), list(stack)
    while stack and j > 0 and rest[j - 1] == _PAIR[stack[-1][0]]:
        closer = rest[j - 1]
        opener = stack[-1][0]
        if rest[:j].count(closer) <= rest[:j].count(opener):
            break
        stack.pop()
        j -= 1
    return j


def _fix_eof(lines, err):
    msg = err["msg"]
    if not (msg.endswith("was never closed") or msg.startswith("unterminated string literal")):
        return None
    last = max((i for i, ln in enumerate(lines) if ln.strip()), default=None)
    if last is None:
        return None
    text = "\n".join(lines)
    scan = _scan(text)
    if scan["bad"] or scan["triple"] or not (scan["stack"] or scan["string"]):
        return None
    if any(line != last for _, line in scan["stack"]) or (scan["string"] and scan["string"][1] != last):
        return None
    stack = list(scan["stack"])
    ln = lines[last]
    if scan["string"]:
        start, _, quote = scan["string"]
        start -= len("\n".join(lines[:last])) + (1 if last else 0)
        rest = ln[start + 1:]
        keep = _unclosed_tail(rest, stack)
        # closers reclaimed from the string's end stay where they are; the rest are appended after the quote
        reclaimed = len(rest.rstrip()) - keep
        for _ in range(reclaimed):
            stack.pop()
        new = ln[:start + 1] + rest[:keep] + quote + rest[keep:]
        new = new.rstrip() + "".join(_PAIR[c] for c, _ in reversed(stack))
    else:
        tail = ""
        code = ln.rstrip()
        if scan["comment"] and scan["comment"][0] == last:
            cut = scan["comment"][1] - (len("\n".join(lines[:last])) + (1 if last else 0))
            code, tail = ln[:cut].rstrip(), "  " + ln[cut:]
        new = code + "".join(_PAIR[c] for c, _ in reversed(stack)) + tail
    return lines[:last] + [new] + lines[last + 1:], "closed the brackets or quote left open at the end"


def _fix_prose(lines, err):
    nb = [i for i, ln in enumerate(lines) if ln.strip()]
    e = err["line"] - 1
    for k in (2, 1):
        if len(nb) <= k:
            continue
        tail = nb[-k:]
        if e == tail[0] and all(_prose(lines[i]) or _FENCE.match(lines[i]) for i in tail):
            return lines[:tail[0]], "dropped trailing text that is not code"
    return None


_DIRECTED = (_fix_char, _fix_print, _fix_eof, _fix_prose)


# ---- repair --------------------------------------------------------------------------------------------------------

def repair(code: str) -> dict:
    err = _compile(code)
    if err is None:
        return {"code": code, "repaired": []}
    if "line" not in err:
        return {"error": err, "repaired": []}
    cand, labels = code.replace("\r\n", "\n").replace("\r", "\n"), []
    for step, label in _WHOLE:
        err = _compile(cand)
        if err is None:
            return {"code": cand, "repaired": labels}
        if "line" not in err:
            return {"error": err, "repaired": labels}
        new = step(cand, err)
        if new is not None and new != cand:
            cand = new
            if label not in labels:
                labels.append(label)
    base = _compile(cand)
    if base is None:
        return {"code": cand, "repaired": labels}
    # error-directed: all or nothing, so an edit that does not end in compiling code is never reported on
    work, extra, rounds, char_rounds, err = cand, [], 0, 0, base
    while err is not None and "line" in err and rounds <= MAX_ROUNDS and char_rounds <= MAX_CHAR_ROUNDS:
        lines = work.split("\n")
        for fix in _DIRECTED:
            got = fix(lines, err)
            if got:
                break
        else:
            break
        new, label = got
        if fix is _fix_char:
            char_rounds += 1
        else:
            rounds += 1
        work = "\n".join(new) + ("\n" if fix is _fix_prose else "")
        if label not in extra:
            extra.append(label)
        err = _compile(work)
    if err is None:
        return {"code": work, "repaired": labels + extra}
    return {"error": base, "repaired": labels}


# ---- check: the same answer from a child process ------------------------------------------------------------------

def _limits():
    import resource
    for which, value in ((resource.RLIMIT_AS, 512 << 20), (resource.RLIMIT_CPU, 5), (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_NOFILE, 16), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(which, (value, value))


def check(code: str, python: str, timeout: float = 5.0) -> dict:
    """repair(code) computed by `python` in a child process; {"unchecked": reason} when that fails. Never raises."""
    try:
        return _check(code, python, timeout)
    except Exception as exc:
        return {"unchecked": f"the syntax checker failed ({type(exc).__name__})"}


def _check(code, python, timeout):
    import signal
    import subprocess
    try:
        proc = subprocess.Popen([python, "-I", "-S", os.path.abspath(__file__)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd="/", close_fds=True,
                                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, preexec_fn=_limits,
                                start_new_session=True)
    except OSError as exc:
        return {"unchecked": f"the syntax checker did not start ({type(exc).__name__})"}
    try:
        out, _ = proc.communicate(code.encode("utf-8", "surrogatepass"), timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return {"unchecked": f"the syntax checker timed out after {timeout:g} s"}
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    if proc.returncode != 0:
        how = f"signal {-proc.returncode}" if proc.returncode < 0 else f"status {proc.returncode}"
        return {"unchecked": f"the syntax checker ended with {how}"}
    try:
        res = json.loads(out.decode("utf-8"))
        ok = isinstance(res, dict) and isinstance(res.get("repaired"), list) and (
            isinstance(res.get("code"), str) != isinstance(res.get("error"), dict))
    except ValueError:
        ok = False
    return res if ok else {"unchecked": "the syntax checker gave an unreadable answer"}


# ---- message -------------------------------------------------------------------------------------------------------

def _cells(ch: str) -> int:
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def message(error: dict) -> str:
    """What the model reads: `SyntaxError: invalid syntax (line 21, column 7); not run`, the offending line (trimmed
    around the column, cuts marked …) and a caret under the column."""
    msg = re.sub(r"\s+", " ", str(error.get("msg") or "invalid syntax")).strip()[:160]
    head = f"{error.get('type') or 'SyntaxError'}: {msg}"
    line, col = error.get("line"), error.get("col")
    if isinstance(line, int) and line > 0:
        head += f" (line {line}" + (f", column {col}" if isinstance(col, int) and col > 0 else "") + ")"
    head += "; not run"
    text = str(error.get("text") or "").rstrip()
    if not text.strip():
        return head
    col0 = min(max((col if isinstance(col, int) else 1) - 1, 0), len(text))
    pieces = ["    " if c == "\t" else c if c.isprintable() else "?" for c in text]
    shown, pos = "".join(pieces), len("".join(pieces[:col0]))
    start = 0
    if len(shown) > LINE_WINDOW:
        start = max(0, min(pos - LINE_WINDOW // 2, len(shown) - LINE_WINDOW))
        end = start + LINE_WINDOW
        shown, pos = ("…" if start else "") + shown[start:end] + ("…" if end < len(shown) else ""), \
            pos - start + (1 if start else 0)
    caret = sum(_cells(c) for c in shown[:pos])
    return f"{head}\n    {shown}\n    {' ' * caret}^"


if __name__ == "__main__":
    data = sys.stdin.buffer.read()
    try:
        source = data.decode("utf-8", "surrogatepass")
    except UnicodeDecodeError:
        source = data.decode("utf-8", "replace")
    print(json.dumps(repair(source)))
