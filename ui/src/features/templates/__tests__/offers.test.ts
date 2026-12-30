import { expect, test } from "bun:test"

import { SOURCE, WORDS } from "../../../../dev/templates-server"
import { read } from "../jinja"
import { aboutAt, offersAt } from "../offers"

/** What is offered at the ^ in a text. */
const at = (marked: string, asked = false) => { const pos = marked.indexOf("^"); return offersAt(read(marked.replace("^", "")), pos, WORDS, asked) }
const names = (marked: string, asked = false) => at(marked, asked)?.options.map((o) => o.name) ?? null

test("each place has its own words", () => {
  expect(names("{% ^")).toEqual(WORDS.statements.map((w) => w.name))
  expect(names("{{ ^ }}")).toEqual(expect.arrayContaining(["messages", "tools", "enable_thinking", "raise_exception"]))
  expect(names("{{ messages|^ }}")).toEqual(WORDS.filters.map((w) => w.name))
  expect(names("{% if x is ^ %}")).toEqual([...WORDS.tests.map((w) => w.name), "not"])
  expect(names("{{- '<|im^' }}")).toEqual(WORDS.markers.map((w) => w.name))
  expect(names("<^")).toEqual(WORDS.markers.map((w) => w.name))
  expect(names("loo^")).toEqual(WORDS.snippets.map((w) => w.name))
  expect(names("{# mes^ #}")).toBeNull()
})

test("without a letter nothing is offered in a text or behind a finished word, unless it is asked for", () => {
  expect(names("hello ^")).toBeNull()
  expect(names("hello ^", true)).toEqual(expect.arrayContaining(["loop over messages", "<|im_start|>"]))
  expect(names("{% if messages ^ %}")).toBeNull()
  expect(names("{% if messages ^ %}", true)).toContain("messages")
  expect(names("{% if ^ %}")).toContain("messages")
})

test("fields follow a loop, a list inside a message, a name of the template's own and a name alone", () => {
  expect(names("{% for m in messages[::-1] %}{{ m.^ }}{% endfor %}")).toEqual(["role", "content", "reasoning_content", "tool_calls"])
  expect(names("{% for m in messages %}{% for c in m.tool_calls %}{% set f = c.function %}{{ f.^ }}{% endfor %}{% endfor %}")).toEqual(["name", "arguments"])
  expect(names("{{ messages[0].tool_calls[0].function.^ }}")).toEqual(["name", "arguments"])
  expect(names("{% macro x(tool_call) %}{{ tool_call.^ }}{% endmacro %}")).toEqual(["id", "function"])
  expect(names("{{ tool.function.^ }}")).toEqual(["name", "description", "parameters"])
  expect(names("{% set ns = namespace(last=1, text='') %}{{ ns.^ }}")).toEqual(["last", "text"])
  expect(names("{% for a in tools %}{{ loop.^ }}{% endfor %}")).toEqual(["index0", "first", "last"])
  expect(names("{{ messages.^ }}")).toBeNull()          // a list has none
  expect(names("{{ nobody.^ }}")).toBeNull()
})

test("names the template sets come first, only where they hold", () => {
  const got = at("{% macro show(big) %}{% endmacro %}{% for m in messages %}{% set k = 1 %}{{ x^ }}{% endfor %}")!.options
  expect(got.filter((o) => o.kind === "here").map((o) => o.name).sort()).toEqual(["k", "loop", "m", "show"])
  expect(got.find((o) => o.name === "show")).toMatchObject({ insert: "show(${})", type: "macro(big)" })
  expect(names("{% for m in messages %}{% endfor %}{{ x^ }}")).not.toContain("m")
})

test("a closing tag is offered for what is open, the innermost first, and none that nothing waits for", () => {
  const got = at("{% for m in messages %}\n  {% if m %}\n  {% ^ %}")!.options
  expect(got.slice(0, 2).map((o) => o.name)).toEqual(["endif", "endfor"])
  expect(got[0].doc).toBe("Closes the if of line 2.")
  expect(got.find((o) => o.name === "else")?.closes?.open.word).toBe("if")
  expect(names("{% if a %}{% endif %}{% ^ %}")!.some((n) => n.startsWith("end"))).toBe(false)
})

test("what is said about a word", () => {
  const r = read(SOURCE), of = (part: string, n = 0) => aboutAt(r, SOURCE.indexOf(part) + n, WORDS)
  expect(of("reasoning_content|default", 3)).toMatchObject({ kind: "field", word: { type: "string" } })
  expect(of("|trim %}", 2)).toMatchObject({ kind: "filter", word: { name: "trim" } })
  expect(of("<|im_start|>", 4)).toMatchObject({ kind: "marker" })
  expect(of("ns.system + '<", 1)).toMatchObject({ kind: "here", word: { doc: "Set in line 1 of this template." } })
  expect(of("' + message.role", 1)).toBeNull()
})
