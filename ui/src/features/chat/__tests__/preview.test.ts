// A page that a reply wrote: what goes into its frame. That it cannot get out is tried in a browser (README).
import { expect, test } from "bun:test"
import * as fs from "node:fs"
import { join } from "node:path"

import { frameDoc, growingDoc, hosts, isPage, readable, wholeDoc } from "../preview"

const rules = (net: boolean) => /Content-Security-Policy" content="([^"]*)"/.exec(frameDoc("<p>x", net))![1]

test("the rules stand before the page's own text, and the network is shut until it is allowed", () => {
  const doc = frameDoc("<!DOCTYPE html>\n<html><script>1</script>", false)
  expect(doc.indexOf("Content-Security-Policy")).toBeLessThan(doc.indexOf("<html>"))
  expect([doc.match(/<!doctype/gi)!.length, doc.split("\n").length]).toEqual([1, 2])
  expect([rules(false).startsWith("default-src 'none'"), /https?:|\*|connect-src/.test(rules(false)), rules(true).includes("https:")]).toEqual([true, false, true])
  for (const net of [true, false]) expect(rules(net)).toContain("form-action 'none'")
})
test("this page allows no frame to go anywhere, and the frame has no origin", () => {
  expect(fs.readFileSync(join(import.meta.dir, "../../../../index.html"), "utf8")).toContain("frame-src 'none'")
  for (const file of ["page-view.tsx", "live-page.ts"]) {
    const view = fs.readFileSync(join(import.meta.dir, "..", file), "utf8")
    expect([/sandbox(?:=|", )"[^"]*allow-scripts/.test(view), /allow-same-origin|allow-top-navigation|allow-popups/.test(view)]).toEqual([true, false])
  }
})
test("which hosts a page wants, and what is a page", () => {
  expect(hosts(`<script src="https://cdn.x.com/a.js"></script><a href="https://no.com">l</a><style>@import url(//fonts.y.com/c)</style><script>fetch('https://api.z.com/1')</script>`)).toEqual(["cdn.x.com", "fonts.y.com", "api.z.com"])
  const map = (json: string) => hosts(`<script type="importmap">${json}</script><script type="module">import * as T from "three"</script>`)
  expect([map(`{"imports":{"three":"https://cdn.x.com/three@1/build/three.module.js","three/addons/":"https://cdn.x.com/three@1/examples/jsm/"}}`), map(`{"imports":{"a":"./a.js","b":"data:text/javascript,1"},"scopes":{"/":{"c":"//d.y.com/c.js"}}}`)]).toEqual([["cdn.x.com"], ["d.y.com"]])
  expect([isPage("<!doctype html><p>"), isPage("<svg/>"), isPage("<div>hi</div>")]).toEqual([true, true, false])
})
const of = (doc: string) => [...doc.matchAll(/Content-Security-Policy\\?" content=\\?"([^"\\]*)/g)].map((m) => m[1])
test("a whole page has the same rules as the chat's", () => {
  expect([of(wholeDoc("<p>x", false, false)), of(wholeDoc("<p>x", true, false))]).toEqual([[rules(false)], [rules(true)]])
  expect(wholeDoc('<?xml version="1.0"?>\n<!DOCTYPE svg PUBLIC "a" "b"><svg/>', false, true).endsWith("</style><svg/>")).toBe(true)
})
test("of a page that is still written only our own script may run, and it has no network", () => {
  for (const picture of [false, true]) {
    const doc = growingDoc(picture), [own, again] = of(doc), word = /<script nonce="([0-9a-f]{24})">/.exec(doc)![1]
    // for its own document, and once more in front of the first piece
    expect(again).toBe(own)
    expect([own.startsWith("default-src 'none'"), /script-src ([^;]*)/.exec(own)![1], /https?:|\*|connect-src|media-src/.test(own)]).toEqual([true, `'nonce-${word}'`, false])
    // inside its script nothing may end that script
    expect(doc.match(/<\/script>/g)!.length).toBe(1)
  }
  expect(of(growingDoc(false))[0]).not.toBe(of(growingDoc(false))[0])
})
test("the script that describes a page for a picture ends no script and holds the rules back by nothing", async () => {
  const { still } = await import("../still"), doc = wholeDoc("<p>x", false, false, `const a="</script><!--";(${still.toString()})`)
  expect(doc.match(/<\/script>/g)!.length).toBe(1)
  expect(doc.indexOf("Content-Security-Policy")).toBeLessThan(doc.indexOf("<script>"))
})
const script = (tag: string) => new TextDecoder().decode(Uint8Array.from(atob(/;base64,([^"]*)"/.exec(tag)![1]), (c) => c.charCodeAt(0)))
test("where the browser would hide what an error says, each script comes from an address of its own, its lines and its order as they were", () => {
  const page = '<html>\n<script>\nlet a = "<script>Việt"\n</script>\n<p>x</p><script defer type=module data-a="a>b">b()</script>', [one, two] = readable(page).match(/<script[^]*?<\/script>/g)!
  expect([script(one), script(two)]).toEqual(['\n\nlet a = "<script>Việt"\n', "\n\n\n\nb()"])
  expect([one.startsWith('<script src="data:text/javascript'), two.startsWith('<script defer type=module data-a="a>b" src="data:')]).toEqual([true, true])
  expect(readable(page).replace(/<script[^]*?<\/script>/g, "")).toBe("<html>\n\n<p>x</p>")
  // late is only one with an address: this one had none, and was not
  expect(readable('<script async id="a" defer="defer">1</script>')).toStartWith('<script id="a" src="data:')
  for (const same of ['<script type="x-shader/x-vertex">void main(){}</script>', '<script type=importmap>{}</script>', '<script src="data:,1">2</script>', "<script> </script>", "<p>x"]) expect(readable(same)).toBe(same)
  for (const [about, runs] of [["type=''", true], ['type="text/javascript"', true], ["type=application/json", false], ['type="modules"', false]] as const) expect(readable(`<script ${about}>1</script>`).includes("base64")).toBe(runs)
  expect([wholeDoc(page, false, false, "", true).includes("base64"), wholeDoc(page, false, false, "", false).includes("base64"), wholeDoc("<svg><script>1</script></svg>", false, true, "", true).includes("base64")]).toEqual([true, false, false])
})
test("an error is told with its lines, and its own ones only", () => {
  const made = /const lines=(.*?);addEventListener/s.exec(wholeDoc("", false, false))![1], lines = new Function(`return ${made}`)() as (e: unknown, at?: number) => number[]
  expect(lines({ stack: "Error: x\n    at f (about:srcdoc:303:13)\n    at about:srcdoc:1:900\n    at about:srcdoc:531:23" }, 303)).toEqual([303, 531])
  expect(lines({ stack: "f@data:text/javascript;charset=utf-8;base64,CgpsZXQ=:16:31\nglobal code@data:text/javascript;charset=utf-8;base64,CgpsZXQ=:18:3" })).toEqual([16, 18])
  expect([lines(null, 4), lines("no", 0), lines(undefined)]).toEqual([[4], [], []])
})
