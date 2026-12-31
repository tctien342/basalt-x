"""Small faults in the text of a chat template, each with its place and mostly with what to put there (`hints`). The text is only read, by Jinja's lexer and parser: nothing
of it runs. A hint must be right nearly always, so there is none on the original, and a guess is only made of a word that is close to a known one."""
from __future__ import annotations

import bisect
import difflib
import re

import jinja2
from jinja2 import nodes

from serve import template_view, template_words
from serve.template_env import environment

TAG = re.compile(r"\{#.*?#\}|\{%[-+]?\s*(\w+)((?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|[^'\"])*?)[-+]?%\}", re.S)
OPENS = {"if", "for", "macro", "call", "filter", "with", "autoescape", "block", "generation"}
MESSAGE_FIELDS = {"reasoning": "reasoning_content", "thinking": "reasoning_content", "reasoning_text": "reasoning_content", "thought": "reasoning_content", "thoughts": "reasoning_content",
                  "text": "content", "tool_call": "tool_calls", "function_call": "tool_calls", "calls": "tool_calls"}
NOT_HERE = {"bos_token", "eos_token", "pad_token", "unk_token", "documents", "strftime_now", "date_string", "builtin_tools", "custom_tools"}      # other programs pass these
TOKENISH = re.compile(r"<\|?/?\|?[A-Za-z_]+\|?>|<\|[A-Za-z_]+\|?|\|?[A-Za-z_]+\|>")


class _Text:
    def __init__(self, source: str):
        self.source, self.starts = source, [0]
        for m in re.finditer("\n", source):
            self.starts.append(m.end())
        self.out: list[tuple[int, dict]] = []

    def place(self, at: int) -> list[int]:
        line = bisect.bisect_right(self.starts, at)
        return [line, at - self.starts[line - 1] + 1]

    def hint(self, a: int, b: int, message: str, label: str | None = None, insert: str | None = None, at: tuple[int, int] | None = None) -> None:
        (line, column), (end_line, end_column) = self.place(a), self.place(b)
        x, y = at or (a, b)
        fix = {"label": label, "insert": insert, "from": self.place(x), "to": self.place(y)} if insert is not None else None
        self.out.append((a, {"line": line, "column": column, "end_line": end_line, "end_column": end_column, "message": message, "fix": fix}))


def _close(word: str, known, cutoff: float = 0.75) -> str | None:
    return next(iter(difflib.get_close_matches(word, sorted(known), 1, cutoff)), None)


def _tokens(env, source: str) -> list[tuple[int, str, str]]:
    """(place, kind, text) of what Jinja reads; it leaves white space out, so each is looked for behind the one before. As far as it can read."""
    out, at = [], 0
    try:
        for _, kind, text in env.lex(source):
            found = source.find(text, at) if text else at
            if found >= 0:
                out.append((found, kind, text))
                at = found + len(text)
    except jinja2.TemplateSyntaxError:
        pass
    return [t for t in out if t[1] != "whitespace"]


def _blocks(text: _Text, statements: set[str]) -> None:
    """Statements that are not known, and blocks that nothing closes."""
    source, stack = text.source, []

    def closes(a: int, word: str, before: int) -> None:
        line = source[text.starts[text.place(before)[0] - 1]:before] if before < len(source) else ""
        own = line.strip() == ""
        insert = f"{{%- end{word} %}}" + ("\n" + line if before < len(source) and own else "")
        if before >= len(source) and source and not source.endswith("\n"):
            insert = "\n" + insert
        end = source.find("%}", a) + 2
        text.hint(a, end, f"This {word} is never closed.", f"Close it with end{word}", insert, (before, before))

    raw = None
    for m in TAG.finditer(source):
        word = m[1]
        if word is None or raw and word != "endraw":
            continue
        raw = word == "raw"
        if word in ("raw", "endraw"):
            continue
        at = m.start(1)
        if word not in statements:
            if near := _close(word, statements, 0.6):
                text.hint(at, at + len(word), f"There is no statement {word}.", f"Change to {near}", near)
                word = near
        if word in OPENS or word == "set" and "=" not in m[2]:
            stack.append((word, m.start()))
        elif word.startswith("end"):
            if any(w == word[3:] for w, _ in stack):
                while stack[-1][0] != word[3:]:
                    w, a = stack.pop()
                    closes(a, w, m.start())
                stack.pop()
    while stack:
        w, a = stack.pop()
        closes(a, w, len(source))


def _words(text: _Text, env, tokens: list, known: set[str]) -> None:
    """Filters and tests that there are none of."""
    for (_, _, before), (at, kind, word), *_ in zip(tokens, tokens[1:]):
        if kind == "name" and before == "|" and word not in env.filters:
            near = _close(word, env.filters, 0.6)
            text.hint(at, at + len(word), f"There is no filter {word}.", near and f"Change to {near}", near)
    for i, (at, kind, word) in enumerate(tokens):
        if kind == "name" and i and (tokens[i - 1][2] == "is" or tokens[i - 1][2] == "not" and i > 1 and tokens[i - 2][2] == "is") and word not in env.tests and word != "not":
            near = _close(word, env.tests, 0.6)
            text.hint(at, at + len(word), f"There is no test {word}.", near and f"Change to {near}", near)


def _loops(tree) -> tuple[set[str], set[str]]:
    """The names that stand for a message, and those for a tool."""
    out = {"messages": set(), "tools": set()}
    for loop in tree.find_all(nodes.For):
        over = loop.iter
        while isinstance(over, (nodes.Getitem, nodes.Filter)):
            over = over.node
        if isinstance(over, nodes.Name) and over.name in out and isinstance(loop.target, nodes.Name):
            out[over.name].add(loop.target.name)
    return out["messages"], out["tools"]


def _variables(text: _Text, env, tree, tokens: list, known: set[str]) -> None:
    given = {n.name for n in tree.find_all(nodes.Name) if n.ctx != "load"} | {m.name for m in tree.find_all((nodes.Macro, nodes.Block))}
    asked = {id(t.node) for t in tree.find_all(nodes.Test) if t.name in ("defined", "undefined")} | {id(f.node) for f in tree.find_all(nodes.Filter) if f.name in ("default", "d")}
    unsure = {n.name for n in tree.find_all(nodes.Name) if id(n) in asked}
    for word in {n.name for n in tree.find_all(nodes.Name) if n.ctx == "load"} - given - known:
        near = _close(word, known | {g for g in given if len(g) > 3}, 0.8)
        if word in unsure and word not in NOT_HERE and near not in known:
            continue                                            # it is asked for with care
        for i, (at, kind, said) in enumerate(tokens):
            if kind == "name" and said == word and (not i or tokens[i - 1][2] != ".") and not (i + 1 < len(tokens) and tokens[i + 1][2] == "=" and tokens[i - 1][2] in ("(", ",")):
                text.hint(at, at + len(word), f"The server passes no {word}." if near is None else f"There is no {word}.", near and f"Change to {near}", near)


def _fields(text: _Text, tree, tokens: list, original: str) -> None:
    messages, tools = _loops(tree)
    known = {f["name"] for f in template_words.MESSAGE}
    read = {g.attr for g in tree.find_all(nodes.Getattr)}
    asked = {t.node.attr for t in tree.find_all(nodes.Test) if t.name == "defined" and isinstance(t.node, nodes.Getattr)}
    for i, (at, kind, word) in enumerate(tokens):
        if kind != "name" or word not in messages or i and tokens[i - 1][2] == "." or i + 2 >= len(tokens):
            continue
        dot, (place, what, field) = tokens[i + 1][2], tokens[i + 2]
        if dot == "[" and what == "string":
            place, field = place + 1, field[1:-1]
        elif dot != "." or what != "name":
            continue
        if field in known or field in ("get", "items", "keys", "values") or re.search(rf"(\.|\[['\"]){re.escape(field)}\b", original):
            continue                                            # (what the model's own template asks for is no mistake)
        near = MESSAGE_FIELDS.get(field) or _close(field, known)
        if field in asked and near in read:
            continue                                            # another name for it, asked for with care
        text.hint(place, place + len(field), f"A message has no {field}.", near and f"Change to {near}", near)
    # an object that is written as it is comes out as Python shows it
    for i, (at, kind, _) in enumerate(tokens):
        if kind != "variable_begin":
            continue
        end = next((k for k in range(i, len(tokens)) if tokens[k][1] == "variable_end"), None)
        inside = [t[2] for t in tokens[i + 1:end]] if end else []
        if len(inside) == 1 and inside[0] in tools or len(inside) >= 3 and inside[-2:] == [".", "arguments"] and all(re.fullmatch(r"\w+|\.", x) for x in inside):
            a, b = tokens[i + 1][0], tokens[end - 1][0] + len(tokens[end - 1][2])
            text.hint(a, b, "This is an object. Without tojson it is not written as JSON.", "Add tojson", " | tojson", (b, b))


def _markers(text: _Text, svc, tokens: list) -> None:
    known = [m for m in template_view._markers(svc) if len(m) > 5]
    for at, kind, said in tokens:
        if kind not in ("string", "data"):
            continue
        for m in TOKENISH.finditer(said):
            word = m[0]
            if word in known or len(word) < 5 or any((by := k.find(word)) >= 0 and m.start() >= by and said.startswith(k, m.start() - by) for k in known):
                continue
            if near := _close(word, known, 0.86):
                text.hint(at + m.start(), at + m.end(), f"{word} is no marker of this model.", f"Change to {near}", near)


def _lines(text: _Text, tokens: list) -> None:
    """White space between two tags that has a line break, and that goes into the prompt."""
    begins = {"variable_begin": "{{", "block_begin": "{%", "comment_begin": "{#"}
    for i, (at, kind, said) in enumerate(tokens):
        if kind != "data" or "\n" not in said or said.strip() or not i or i + 1 >= len(tokens) or tokens[i + 1][1] not in begins:
            continue
        behind = tokens[i + 1][0]
        text.hint(at, at + len(said), "This line break goes into the prompt.", "Leave it out with a -", begins[tokens[i + 1][1]] + "-", (behind, behind + 2))


def _lost(text: _Text, tree, tokens: list) -> None:
    """A value set inside a loop, of a name from outside, and read behind the loop."""
    body = tree.body
    for i, node in enumerate(body):
        if not isinstance(node, nodes.For):
            continue
        before = {n.name for x in body[:i] for n in ([x] if isinstance(x, nodes.Assign) else x.find_all(nodes.Assign)) for n in n.find_all(nodes.Name) if n.ctx == "store"}
        behind = {n.name for x in body[i + 1:] for n in x.find_all(nodes.Name) if n.ctx == "load"}
        for a in node.find_all(nodes.Assign):
            if isinstance(a.target, nodes.Name) and a.target.name in before & behind:
                at = next((p for k, (p, kind, w) in enumerate(tokens) if k and kind == "name" and w == a.target.name and tokens[k - 1][2] == "set" and text.place(p)[0] == a.lineno), None)
                if at is not None:
                    text.hint(at, at + len(a.target.name), f"The loop forgets {a.target.name} when it ends. Keep it in a namespace.")


def hints(svc, source: str) -> list[dict]:
    env, text = environment(), _Text(source)
    _blocks(text, set(template_words.statements_of(env)) | set(template_words.INSIDE) | {"raw", "endraw", *template_words.NEED_OTHER_FILES, "pluralize", "trans"})
    known = {*env.globals, *template_words.VARIABLES, *template_words.settings_of(svc.template.source), "loop", "caller", "varargs", "kwargs", "self", "true", "false", "none", "True", "False", "None"}
    tokens = _tokens(env, source)
    _words(text, env, tokens, known)
    _markers(text, svc, tokens)
    _lines(text, tokens)
    try:
        tree = env.parse(source)
    except (jinja2.TemplateSyntaxError, RecursionError):
        tree = None
    if tree is not None:
        _variables(text, env, tree, tokens, known)
        _fields(text, tree, tokens, svc.template.source)
        _lost(text, tree, tokens)
    return [h for _, h in sorted(text.out, key=lambda x: x[0])][:100]
