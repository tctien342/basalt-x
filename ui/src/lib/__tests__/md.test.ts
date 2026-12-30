// Port of serve/tests/test_web_md.cjs against the real DOM (happy-dom globals
// from src/test-setup.ts): DOM-only building, link rules, images → links,
// fences + Copy, nested lists, tables, the EVIL safety set, and the streaming
// view that keeps unchanged blocks.
import { expect, test } from "bun:test"
import * as fs from "node:fs"
import { join } from "node:path"

import { createView, inline, parse, render, renderMarkdown, safeUrl } from "@/lib/md"

const html = (text: unknown) => renderMarkdown(String(text ?? ""), document)
const all = (root: Element) => [root, ...Array.from(root.querySelectorAll("*"))]
const tags = (root: Element, tag: string) => all(root).filter((e) => e.tagName === tag.toUpperCase())
const one = (root: Element, tag: string) => {
  const r = tags(root, tag)
  expect(r.length).toBe(1)
  return r[0]
}

test("the source never parses HTML", () => {
  const src = fs.readFileSync(join(import.meta.dir, "../../lib/md.ts"), "utf8")
  for (const bad of ["innerHTML", "insertAdjacentHTML", "outerHTML", "document.write", "DOMParser", "createContextualFragment", "srcdoc"])
    expect(src.includes(bad)).toBe(false)
})

test("the public API", () => {
  const api = { createView, inline, parse, renderMarkdown, safeUrl }
  expect(Object.keys(api).sort()).toEqual(["createView", "inline", "parse", "renderMarkdown", "safeUrl"])
})

test("headings, emphasis, inline code, strike", () => {
  const r = html("# One\n## Two\n###### Six\n\nplain **bold** and *it* and _it2_ and ~~gone~~ and `a<b` ok")
  expect(["H1", "H2", "H6"].map((tag) => one(r, tag.toLowerCase()).textContent)).toEqual(["One", "Two", "Six"])
  expect(one(r, "strong").textContent).toBe("bold")
  expect(tags(r, "em").map((e) => e.textContent)).toEqual(["it", "it2"])
  expect(one(r, "del").textContent).toBe("gone")
  expect(one(r, "code").textContent).toBe("a<b")
  expect(one(r, "code").className).toBe("md-ic")
  expect(html("snake_case_name and 2 * 3 * 4 and a*b").textContent).toBe("snake_case_name and 2 * 3 * 4 and a*b")
  expect(tags(html("***both***"), "strong").length).toBe(1)
  expect(html("**not closed yet").textContent).toBe("**not closed yet") // an unclosed marker stays literal while streaming
})

test("fenced code: verbatim text, Copy button, lang label", () => {
  const r = html("before\n```js\nlet a = 1 < 2;\n  <b>x</b>\n```\nafter")
  const code = one(r, "pre")
  expect(code.textContent).toBe("let a = 1 < 2;\n  <b>x</b>")
  expect(one(r, "code").textContent).toBe(code.textContent)
  const copy = tags(r, "button").find((b) => b.textContent === "Copy")
  expect(copy).toBeTruthy()
  expect(copy!.getAttribute("type")).toBe("button")
  expect(copy!.getAttribute("aria-label")).toBe("Copy code")
  expect(all(r).some((e) => e.className === "md-lang" && e.textContent === "js")).toBe(true)
  expect(tags(r, "p").map((e) => e.textContent)).toEqual(["before", "after"])
  expect(tags(html("~~~\ninside ``` here\n~~~"), "pre")[0].textContent).toBe("inside ``` here")
  expect(html("````\n```\nx\n```\n````").textContent.includes("```")).toBe(true)
})

test("an unclosed fence while streaming renders as code, and closing it keeps it one block", () => {
  const text = "intro\n\n```python\nprint(1)"
  expect(parse(text).at(-1)).toMatchObject({ t: "code", open: true })
  const r = html(text)
  expect(one(r, "pre").textContent).toBe("print(1)")
  expect(tags(html("```\nonly a fence"), "pre")[0].textContent).toBe("only a fence")
  expect(parse(text + "\n```").at(-1)).toMatchObject({ t: "code", open: false })
})

test("lists: ordered, unordered, nested, start numbers, code inside an item", () => {
  const r = html("- a\n- b\n  - b1\n  - b2\n    1. deep\n- c")
  expect(tags(r, "ul").length).toBe(2)
  expect(tags(r, "ol").length).toBe(1)
  expect(one(tags(r, "ul")[0].children[1], "ul").children.length).toBe(2)
  expect(tags(r, "li").map((e) => e.children[0].textContent)).toEqual(["a", "b", "b1", "b2", "deep", "c"])
  expect(tags(r, "li")[1].textContent).toBe("bb1b2deep")

  const o = html("3. three\n4. four\n\nbreak\n\n1. one\n2. two")
  expect(tags(o, "ol")[0].getAttribute("start")).toBe("3")
  expect(tags(o, "ol")[1].getAttribute("start")).toBe(null)

  const n = html("1. step\n    - sub (4 spaces)\n2. next\n   - sub (3 spaces)")
  expect(tags(n, "ol").length).toBe(1)
  expect(tags(n, "ul").length).toBe(2)

  const c = html("- item\n  ```sh\n  ls -l\n  ```\n- last")
  expect(tags(c, "ul").length).toBe(1)
  expect(one(c, "pre").textContent).toBe("ls -l")
  expect(tags(html("- a\n\n- b\n\ntext"), "li").length).toBe(2)
  expect(tags(html("-not a list\n-- nor this"), "li").length).toBe(0)
})

test("blockquote, hr, soft line breaks", () => {
  const r = html("> quoted **x**\n> second\n>\n> - in list\n\n---\n\nline1\nline2\n***\n___")
  const q = one(r, "blockquote")
  expect(q.textContent.includes("quoted")).toBe(true)
  expect(q.textContent.includes("in list")).toBe(true)
  expect(tags(q, "ul").length).toBe(1)
  expect(tags(r, "hr").length).toBe(3)
  expect(tags(r, "br").length).toBe(2) // a newline inside a paragraph is a line break (the quote has one too)
})

test("GFM table: header, rows, alignment, pipes in code/escaped, padding", () => {
  const r = html("| Name | Qty | Note |\n|:-----|----:|:----:|\n| a | 1 | `x|y` |\n| b \\| c | 2 |\n\nafter")
  const table = one(r, "table")
  expect(tags(table, "th").map((e) => e.textContent)).toEqual(["Name", "Qty", "Note"])
  expect(tags(table, "th").map((e) => e.getAttribute("data-align"))).toEqual(["left", "right", "center"])
  const rows = tags(table, "tr").map((tr) => Array.from(tr.children).map((c) => c.textContent))
  expect(rows).toEqual([
    ["Name", "Qty", "Note"],
    ["a", "1", "x|y"],
    ["b | c", "2", ""],
  ])
  expect(tags(table, "code").length).toBe(1)
  expect(one(r, "p").textContent).toBe("after")
  expect(tags(html("a | b\n--|--\n1 | 2"), "table").length).toBe(1) // no outer pipes
  expect(tags(html("| only | a header |\n"), "table").length).toBe(0) // no delimiter row
  expect(tags(html("| a | b |\n|---|\n| 1 | 2 |"), "table").length).toBe(0) // column counts differ
  expect(tags(html("| a |\n|---|\n| <b>x</b> |"), "b").length).toBe(0)
})

test("links: allowed schemes get target/rel; others are plain text", () => {
  const r = html('[ok](https://example.com/a_(b)?q=1 "title") [mail](mailto:a@b.co) <https://auto.link/x> see https://bare.url/p, and (https://in.paren/x).')
  const links = tags(r, "a")
  expect(links.map((a) => a.getAttribute("href"))).toEqual([
    "https://example.com/a_(b)?q=1",
    "mailto:a@b.co",
    "https://auto.link/x",
    "https://bare.url/p",
    "https://in.paren/x",
  ])
  for (const a of links) {
    expect(a.getAttribute("target")).toBe("_blank")
    expect(a.getAttribute("rel")).toBe("noopener noreferrer")
  }
  expect(links[0].textContent).toBe("ok")
  expect(r.textContent.endsWith("(https://in.paren/x).")).toBe(true)
  expect(html("[**b** x](https://e.co)").children[0].children[0].children[0].tagName).toBe("STRONG")
})

const EVIL = [
  "<script>alert(1)</script>",
  "<img src=x onerror=alert(1)>",
  "<b onclick=alert(1)>x</b>",
  "<iframe src=//evil></iframe>",
  "[x](javascript:alert(1))",
  "[x](JaVaScRiPt:alert(1))",
  "[x](java\tscript:alert(1))",
  "[x](data:text/html,<script>alert(1)</script>)",
  "[x](vbscript:msgbox(1))",
  "[x](//evil.example/x)",
  "[x](/relative)",
  "[x](#frag)",
  "[x]( javascript:alert(1))",
  "[x](<javascript:alert(1)>)",
  "![a](https://evil/x.png)",
  "![a](javascript:alert(1))",
  "![](https://evil/y.png)",
  '<a href="javascript:alert(1)">x</a>',
  "<javascript:alert(1)>",
  "[a](http:javascript:alert(1))",
  "[x](https://)",
  "&lt;script&gt;",
]

test("safety: raw HTML, javascript: links and images stay inert", () => {
  const r = html(EVIL.join("\n\n"))
  const bad = all(r).filter((e) => ["SCRIPT", "IMG", "IFRAME", "OBJECT", "EMBED", "FORM", "STYLE", "SVG", "B"].includes(e.tagName))
  expect(bad.map((e) => e.tagName)).toEqual([])
  for (const e of all(r)) for (const k of Array.from(e.attributes).map((a) => a.name)) expect(/^on/i.test(k)).toBe(false)
  for (const a of tags(r, "a")) expect(a.getAttribute("href")).toMatch(/^(https?:\/\/[^\s/?#]+|mailto:\S+)/)
  expect(tags(r, "a").map((a) => a.getAttribute("href"))).toEqual(["https://evil/x.png", "https://evil/y.png"]) // an image is at most a link, labelled with its alt text
  expect(tags(r, "a")[0].textContent).toBe("a")
  expect(r.textContent.includes("<script>alert(1)</script>")).toBe(true)
  expect(r.textContent.includes("<img src=x onerror=alert(1)>")).toBe(true)
  expect(html("[x](javascript:alert(1))").textContent).toBe("x")
  expect(html("![alt text](javascript:alert(1))").textContent).toBe("alt text")

  // the same inside every container
  const inside = html("> <script>x</script> [j](javascript:1)\n\n- <img src=x onerror=1> [j](javascript:1)\n\n| h |\n|---|\n| <img src=x> [j](javascript:1) |\n\n# <script>h</script> **<img src=x onerror=1>**")
  expect(all(inside).filter((e) => ["SCRIPT", "IMG", "A"].includes(e.tagName)).map((e) => e.tagName)).toEqual([])
})

test("safeUrl", () => {
  expect(safeUrl("javascript:alert(1)")).toBe(null)
  expect(safeUrl("java\u0000script:alert(1)")).toBe(null)
  expect(safeUrl("https://ok.example/x")).toBe("https://ok.example/x")
  expect(safeUrl("HTTPS://OK.example")).toBe("HTTPS://OK.example")
  expect(safeUrl("mailto:me@x.y")).toBe("mailto:me@x.y")
  expect(safeUrl("ftp://x")).toBe(null)
})

test("streaming: a growing message re-renders only its tail; every prefix renders", () => {
  const full = "# T\n\nFirst para with `code`.\n\n- a\n- b\n\n| h | i |\n|---|---|\n| 1 | 2 |\n\n```js\nx()\n```\n\nlast **bold** [l](https://x.y)"
  const host = document.createElement("div")
  const v = createView(host, document)
  let seen: Element | null = null
  for (let n = 0; n <= full.length; n++) {
    v.update(full.slice(0, n))
    if (n === full.indexOf("- a")) seen = host.children[1]
  }
  expect(host.children[1]).toBe(seen!) // an unchanged block is the same element across updates
  expect(host.children.length).toBe(parse(full).length)
  expect(host.textContent).toBe(render(full, document).textContent)
  v.update("")
  expect(host.children.length).toBe(0)
})

test("robustness: pathological input does not hang or throw", () => {
  const t0 = Date.now()
  for (const s of ["*".repeat(5000), "_a".repeat(5000), "[".repeat(3000), "`".repeat(4000), "- ".repeat(2000), "> ".repeat(500) + "x", "|".repeat(3000), "**a *b **c *d ".repeat(300), "[a](" + "(".repeat(2000), "<".repeat(3000), "![".repeat(2000), "# ".repeat(1000), "\n".repeat(5000) + "x"]) html(s)
  expect(Date.now() - t0).toBeLessThan(5000)
  expect(html(null).children.length).toBe(0)
  expect(html("a\r\nb").textContent).toBe("ab")
})

test("the id of a training job is a link to its page, in this tab", () => {
  const r = html("Job `t-20261224-9d62` waits, t-20261224-9d62. Not at-20261224-9d62, `t-20261224-9d62x` or t-20261224-9d62-x")
  const links = tags(r, "a")
  expect(links.map((a) => a.getAttribute("href"))).toEqual(Array(2).fill("#/models/training/t-20261224-9d62"))
  expect(links.map((a) => a.getAttribute("target"))).toEqual([null, null])
  expect(tags(links[0], "code")[0].textContent).toBe("t-20261224-9d62")
  expect(tags(html("[t-20261224-9d62](https://x.example/)"), "a").map((a) => a.getAttribute("href"))).toEqual(["https://x.example/"])
})

test("a place of one's own for a code block is kept while the reply grows, and told when it is whole", () => {
  const box = document.createElement("div"), calls: string[] = []
  let made = 0
  const view = createView(box, document, (b, settled) => {
    const el = document.createElement("section")
    made++; calls.push(`${b.text.length} ${settled}`)
    return { el, update: (now, whole) => { calls.push(`${now.text.length} ${whole}`) } }
  })
  view.update("Hi\n```js\na")
  const first = box.querySelector("section")
  view.update("Hi\n```js\nabc")
  view.update("Hi\n```js\nabc\n```\nthen")
  expect([made, box.querySelector("section") === first, calls.at(0), calls.at(-1)]).toEqual([1, true, "1 false", "3 true"])
  view.update("Hi\n```js\nabc\n```\nthen", true)
  expect(box.querySelector("section")).toBe(first)
})

test("a picture in the text itself is shown, one from an address is not loaded", () => {
  const root = html("![/tmp/a.png](data:image/png;base64,iVBORw0KGgo=)\n\n![x](https://evil.example/a.png?q=chat) ![y](data:image/svg+xml;base64,PHN2Zz4=) ![z](data:text/html;base64,PHN2Zz4=)")
  expect(tags(root, "img").map((e) => [e.getAttribute("src"), e.getAttribute("alt")])).toEqual([[null, "a.png"]])      // not before it is near
})

test("a picture that is still coming is a word, then the picture", () => {
  const box = document.createElement("div"), view = createView(box), start = "Here.\n\n![/tmp/a.png](data:image/png;base64,iVBO"
  view.update(start)
  expect(box.textContent).toContain("Loading a picture")
  expect(box.textContent).not.toContain("iVBO")
  view.update(start + "Rw0KGgo=)", true)
  expect([box.textContent, box.querySelector("img")?.getAttribute("alt")]).toEqual(["Here.", "a.png"])
})
