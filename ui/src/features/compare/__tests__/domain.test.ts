import { expect, test } from "bun:test"

import { made } from "../../../../dev/compare-outputs"
import { changesOf, codeOf, firstPicks, shuffled } from "../domain"

const PAGE = "<!DOCTYPE html>\n<html><body><p>a</p></body></html>"

test("a page is found in a fence, without one, and between words", () => {
  for (const said of [`\`\`\`html\n${PAGE}\n\`\`\``, PAGE, `Here it is:\n\n\`\`\`\n${PAGE}\n\`\`\`\n\nEnjoy.`, `Sure.\n${PAGE}\nThat is all.`]) expect(codeOf(said, "html", false)).toBe(PAGE)
  expect(codeOf("```html\n<h1>only a part</h1>\n```", "html", false)).toBe("<h1>only a part</h1>")
  expect(codeOf("```css\nbody{}\n```\nUse `<html>` for it.", "html", false)).toBe("")
  expect(codeOf(`\`\`\`html\n${PAGE.slice(0, -14)}`, "html", false)).toBe(PAGE.slice(0, -14))         // cut off at the limit
})
test("a fence inside a page does not end it, and of two pages the longer one counts", () => {
  const inside = "<!doctype html>\n<html><script>const md = `\n```\ncode\n```\n`</script></html>"
  expect(codeOf(`\`\`\`html\n${inside}\n\`\`\`\nDone.`, "html", false)).toBe(inside)
  expect(codeOf(`\`\`\`html\n<html>a</html>\n\`\`\`\nBetter:\n\`\`\`html\n${PAGE}\n\`\`\``, "html", false)).toBe(PAGE)
})
test("a drawing: nested ones, a page around it, and a word about it", () => {
  const svg = '<svg viewBox="0 0 9 9"><svg x="1"><path d="M0 0"/></svg><g/></svg>'
  for (const said of [svg, `\`\`\`svg\n${svg}\n\`\`\``, `\`\`\`html\n<html><body>${svg}</body></html>\n\`\`\``, `The \`<svg>\` element:\n${svg} and more`]) expect(codeOf(said, "svg", false)).toBe(svg)
  expect(codeOf("I would use an <svg> here.", "svg", false)).toBe("")
})
test("while it is written, what was drawn is never taken back", () => {
  for (const kind of ["html", "svg"] as const) for (const hand of [0, 1, 2]) {
    const { text } = made(kind, hand), said = `Here:\n\n${text}\n\nThe end \`\`\`.`
    let was = ""
    for (let i = 0; i <= said.length; i += 3) {
      const now = codeOf(said.slice(0, i), kind, true)
      expect(now.startsWith(was)).toBe(true)
      was = now
    }
    expect(codeOf(said, kind, false).startsWith(was.trimEnd())).toBe(true)
    expect(was).not.toContain("```")
  }
})
test("columns are mixed, never left as they were", () => {
  for (let i = 0; i < 50; i++) { const now = shuffled([0, 1, 2]); expect(now.toString()).not.toBe("0,1,2"); expect([...now].sort()).toEqual([0, 1, 2]) }
  expect(shuffled([0, 1], () => 0.99)).toEqual([1, 0])
})
test("one alias alone is compared with and without thinking", () => {
  expect(firstPicks([{ id: "a" }, { id: "b" }, { id: "c" }])).toEqual([{ model: "a", effort: "" }, { model: "b", effort: "" }])
  expect(firstPicks([{ id: "a" }])).toEqual([{ model: "a", effort: "" }, { model: "a", effort: "none" }])
})
test("changes read while they are written: what goes and what comes, several places, a line of ======= in the new text, a mark that is only half there", () => {
  const all = "Here:\n<<<<<<< SEARCH\na\n=======\nb\n=======\n>>>>>>> REPLACE\n<<<<<<< SEARCH\nc\n=======\n>>>>>>> REPLACE", said = (t: string) => changesOf(t).map((l) => l.mark + l.text)
  expect(said(all)).toEqual(["-a", "+b", "+=======", " …", "-c"])
  expect(["<<<<<<< SEARCH\na\n===", "<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REP", "<<<<<<< SEA", ""].map(said)).toEqual([["-a"], ["-a", "+b"], [], []])
})
