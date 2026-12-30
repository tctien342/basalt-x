import { expect, test } from "bun:test"

import { around, kept, locals, localsAt, partners, placeAt, read, unclosed, type Place } from "../jinja"

/** The place at the | in a text; a real bar is written ¦. */
const at = (marked: string): Place => { const pos = marked.indexOf("|"); return placeAt(read((marked.slice(0, pos) + marked.slice(pos + 1)).replaceAll("¦", "|")), pos) }

test("tags, words and what each name is", () => {
  const r = read(`{%- if message.content is not string and x|trim(1) -%}\n<|im_start|>{{- 'a %} b' ~ render(m) }}{# {{ no }} #}{%- endif %}`)
  expect(r.tags.map((t) => [t.kind, t.word, t.closed])).toEqual([["statement", "if", true], ["expression", "", true], ["comment", "", true], ["statement", "endif", true]])
  expect(r.tags[0].tokens.filter((t) => t.kind !== "op").map((t) => `${t.text}:${t.kind}`)).toEqual(["if:keyword", "message:name", "content:field", "is:keyword", "not:keyword", "string:test", "and:keyword", "x:name", "trim:filter", "1:number"])
  expect(r.tags[1].tokens.map((t) => t.kind)).toEqual(["string", "op", "call", "op", "name", "op"])
  expect(r.blocks).toHaveLength(1)
  expect(r.blocks[0].close).toBe(r.tags[3])
})

test("a dict in an expression does not end it, and a forgotten end does not turn the rest over", () => {
  expect(read("{{ {'a': {'b': 1}} }}x").tags).toMatchObject([{ closed: true, to: 21 }])
  const r = read("{% if a \n{% endif %}{{ b }}")
  expect(r.tags.map((t) => t.closed)).toEqual([false, true, true])
  expect(read("{% raw %}{{ x {% endraw %}{{ y }}").tags.map((t) => t.word || t.kind)).toEqual(["raw", "endraw", "expression"])
})

test("blocks: the middle ones, one that is not closed, one too many", () => {
  const r = read("{% for m in ms %}{% if a %}1{% elif b %}2{% else %}3{% endif %}{% if c %}{% endfor %}{% endif %}")
  expect(r.blocks.map((b) => [b.open.word, b.mids.length, !!b.close])).toEqual([["for", 0, true], ["if", 2, true], ["if", 0, false]])
  expect(r.stray).toHaveLength(1)
  expect(partners(r, r.blocks[1].mids[0].from + 3).map((t) => t.word)).toEqual(["if", "elif", "else", "endif"])
  expect(around(r, r.text.indexOf("2")).map((b) => b.open.word)).toEqual(["for", "if"])
  expect(unclosed(r, r.text.length).map((b) => b.open.word)).toEqual(["if"])
  expect(read("{% set a = 1 %}{% set b %}x{% endset %}").blocks).toHaveLength(1)
})

test("what stands at a place", () => {
  expect(at("{%- |")).toMatchObject({ in: "statement", word: "" })
  expect(at("{%- fo| %}")).toMatchObject({ in: "statement", word: "fo", from: 4 })
  expect(at("{{ mes| }}")).toMatchObject({ in: "expression", word: "mes" })
  expect(at("{% if a and | %}")).toMatchObject({ in: "expression" })
  expect(at("{{ x ¦ tr| }}")).toMatchObject({ in: "filter", word: "tr" })
  expect(at("{% if x is not de| %}")).toMatchObject({ in: "test", word: "de" })
  expect(at("{% if x is | %}")).toMatchObject({ in: "test" })
  expect(at("{{ message.| }}")).toMatchObject({ in: "field", word: "", of: { name: "message", steps: [] } })
  expect(at("{{ messages[0].tool_calls[i].fu| }}")).toMatchObject({ in: "field", word: "fu", of: { name: "messages", steps: [{ item: true }, { field: "tool_calls" }, { item: true }] } })
  expect(at("{{ f(x).| }}")).toMatchObject({ in: "field", of: null })
  expect(at("a <¦im|")).toMatchObject({ in: "text", word: "<|im", quoted: false })
  expect(at("{{- '<thi|' }}")).toMatchObject({ in: "text", word: "<thi", quoted: true })
  expect(at("{{- 'plain|' }}")).toMatchObject({ in: "text", word: "", quoted: true })
  expect(at("{% if a %}\n  tur|")).toMatchObject({ in: "text", word: "tur" })
  for (const none of ["{% for | %}", "{% macro na| %}", "{# a| #}", "{{ 12| }}"]) expect(at(none)).toEqual({ in: "nothing" })
})

test("the names a template sets, where they hold and what they were made from", () => {
  const r = read("{% set ns = namespace(last=0, text='') %}{% macro show(content, big=false) %}{{ content }}{% endmacro %}{% for m in messages[::-1] %}{% set calls = m.tool_calls %}{% for k, v in x|items %}Q{% endfor %}{% set ns.last = 1 %}{% endfor %}Z")
  const all = locals(r), names = (pos: number) => localsAt(all, pos).map((l) => l.name).sort()
  expect(names(r.text.length)).toEqual(["ns", "show"])
  expect(names(r.text.indexOf("Q"))).toEqual(["calls", "k", "loop", "m", "ns", "show", "v"])
  expect(names(r.text.indexOf("{{ content") + 3)).toEqual(["big", "content", "ns", "show"])
  const by = (n: string) => all.find((l) => l.name === n)!
  expect(by("ns").fields).toEqual(["last", "text"])
  expect(by("show").args).toEqual(["content", "big"])
  expect(by("m").of).toEqual({ name: "messages", steps: [{ item: true }] })
  expect(by("calls").of).toEqual({ name: "m", steps: [{ field: "tool_calls" }] })
  expect(by("k").of).toBeUndefined()
})

test("which text outside the tags reaches the model", () => {
  const said = (t: string) => { const r = read(t); return kept(r).map(([a, b]) => t.slice(a, b)) }
  expect(said("{%- if a %}\n    x\n{%- endif %}\n")).toEqual(["    x"])
  expect(said("a\n  {% if b %}\n y{% endif +%}\nz\n")).toEqual(["a\n", " y", "\nz"])
  expect(said("a \n {{- b -}} \n c")).toEqual(["a", "c"])
  expect(said("a {{ b }}\nc {# d #} e")).toEqual(["a ", "\nc ", " e"])
})
