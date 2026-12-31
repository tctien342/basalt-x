// A page that a reply wrote: what goes into its frame. That it cannot get out is tried in a browser (README).
import { expect, test } from "bun:test"
import * as fs from "node:fs"
import { join } from "node:path"

import { frameDoc, growingDoc, hosts, isPage, wholeDoc } from "../preview"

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
