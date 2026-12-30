// Files of the owner's storage in a reply: which links become badges, what is asked of the server and when, and the download buttons.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, render } from "@testing-library/react"
import * as fs from "node:fs"
import { join } from "node:path"

import { TooltipProvider } from "@/components/ui/tooltip"
import { parse } from "@/lib/md"
import { pictureHome } from "@/lib/picture"
import { Files } from "../files"
import { Markdown } from "../markdown"
import { csvRows } from "../csv"

const HOME = "https://files.example/box/", KEY = "0123456789abcdef".repeat(2), at = (name: string) => `${HOME}engine/20261230/${KEY}/${name}`
const PDF = `[Bao-cao-ETH-2026-12-30.pdf](${at("Bao-cao-ETH-2026-12-30.pdf")})`
const realFetch = globalThis.fetch, realSeen = globalThis.IntersectionObserver, realOpen = window.open
let asked: { url: string; body: any }[] = [], saved: { name: string; href: string }[] = [], went: string[] = []
const answer = (body: BodyInit | object, status = 200) => (typeof body === "string" || body instanceof Uint8Array ? new Response(body as BodyInit, { status, headers: { "Content-Length": String(body.length) } }) : new Response(JSON.stringify(body), { status }))
let net: (url: string, body: any) => Response = () => answer({}, 404)
const click = HTMLAnchorElement.prototype.click
beforeEach(() => {
  asked = []; saved = []; went = []; net = () => answer({}, 404)
  pictureHome.set(HOME)
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => { const body = init.body ? JSON.parse(init.body as string) : null; if (url.startsWith("/v1/tools/storage/")) asked.push({ url, body }); return net(url, body) }) as typeof fetch
  window.open = ((url: string) => { went.push(url); return null }) as typeof window.open
  // a link made for a download is in no page
  HTMLAnchorElement.prototype.click = function () { if (!this.isConnected) saved.push({ name: this.download, href: this.href }); else click.call(this) }
})
afterEach(() => { cleanup(); pictureHome.set(""); globalThis.fetch = realFetch; globalThis.IntersectionObserver = realSeen; window.open = realOpen; HTMLAnchorElement.prototype.click = click })

const show = (text: string) => render(<TooltipProvider><Markdown text={text} /></TooltipProvider>).container
const press = (el: Element | null | undefined) => act(async () => { (el as HTMLElement).click(); await new Promise((r) => setTimeout(r, 60)) })
const box = () => document.querySelector('[role="dialog"]')!
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 250)) })
const badges = (text: string) => JSON.stringify(parse(text)).match(/"t":"file"/g)?.length ?? 0

test("a link into the storage is a badge, every other link stays a link", () => {
  expect(parse(PDF)).toEqual([{ t: "p", c: [{ t: "file", href: at("Bao-cao-ETH-2026-12-30.pdf"), name: "Bao-cao-ETH-2026-12-30.pdf", file: "Bao-cao-ETH-2026-12-30.pdf", size: "" }] }])
  for (const yes of [at("a.zip"), `<${at("a.zip")}>`, `[x](${at("a.zip")}?X-Amz-Expires=9&X-Amz-Signature=ab%2F)`, `- one ${PDF}\n- two`, `| f |\n|---|\n| ${PDF} |`, `![report](${at("a.pdf")})`, `[Makefile](${at("Makefile")})`]) expect([yes, badges(yes)]).toEqual([yes, 1])
  for (const no of [PDF.replace("files.example", "files.example.evil"), PDF.replace("https://", "https://evil.example/?"), PDF.replace("/box/", "/other/"), PDF.replace("/engine/", "/../"), at(".."), at("..?a"), `${HOME}a.pdf`, at("a/b.pdf"), at("a%2f.pdf"), `\`${at("a.pdf")}\``, `![p](${at("p.png")})`, `[x](javascript:alert(1))`]) expect([no, badges(no)]).toEqual([no, 0])
  pictureHome.set("")
  expect(badges(PDF)).toBe(0)
})

test("the server's own line becomes the badge with its size, and a name without ending is saved as the file it is", () => {
  const line = (size: string, end: string) => parse(`📎 [b\u00e1o c\u00e1o.zip](${at("b_o_c_o.zip")}) (${size}, the link ${end})`)
  for (const [size, end] of [["1.2 MB", "does not end"], ["12 KB", "works for 7 days"], ["1 KB", "works for 1 day"]]) expect(line(size, end)).toEqual([{ t: "p", c: [{ t: "file", href: at("b_o_c_o.zip"), name: "b\u00e1o c\u00e1o.zip", file: "b\u00e1o c\u00e1o.zip", size }] }])
  expect(parse(`[T\u1ea3i b\u00e1o c\u00e1o](${at("r.pdf")}) (see page 2)`)).toEqual([{ t: "p", c: [{ t: "file", href: at("r.pdf"), name: "T\u1ea3i b\u00e1o c\u00e1o", file: "r.pdf", size: "" }, { t: "text", v: " (see page 2)" }] }])
})

test("nothing is asked for before a file is opened; a PDF then comes page by page as it is reached", async () => {
  const tell: ((e: object[]) => void)[] = [], roots = new Set<unknown>()
  globalThis.IntersectionObserver = class { constructor(f: (e: object[]) => void, o: { root: unknown }) { tell.push(f); roots.add(o.root) } observe() {} disconnect() {} unobserve() {} } as never
  net = (url, body) => answer(url.endsWith("/page") ? { pages: 40, image: `data:image/jpeg;base64,${btoa(`p${body.page}`)}` } : {}, 200)
  const page = show(`${PDF}\n\n${PDF}`)
  expect([asked.length, page.querySelectorAll(".md-file").length]).toEqual([0, 2])
  await press(page.querySelector(".md-file-see"))
  await settle()
  expect(asked).toEqual([{ url: "/v1/tools/storage/page", body: { link: at("Bao-cao-ETH-2026-12-30.pdf"), page: 1 } }])
  expect(box().textContent).toContain("40 pages")
  expect(box().querySelectorAll("img").length).toBe(1)
  expect(tell.length).toBe(39)
  expect([...roots]).toEqual([box().querySelector('[aria-label="Pages"]')])          // the box that scrolls: any other sees every page at once
  await act(async () => { tell[4]([{ isIntersecting: true }]); tell[7]([{ isIntersecting: true }]); tell[7]([{ isIntersecting: false }]) })       // 8 was only passed
  await settle()
  expect(asked.map((a) => a.body.page)).toEqual([1, 6])
})

test("text, code and Markdown are shown, HTML only in its sealed frame", async () => {
  const open = async (name: string, body: BodyInit) => { cleanup(); net = () => answer(body); await press(show(`[${name}](${at(name)})`).querySelector(".md-file-name")); await settle(); return box() }
  expect((await open("a.txt", "xin ch\u00e0o"))?.textContent).toContain("xin")
  expect((await open("a.md", "# Title\n\n<b>raw</b>")).querySelector("h1")?.textContent).toBe("Title")
  expect(box().querySelector("b")).toBeNull()
  const table = (await open("a.csv", 'name;note\nA;"x;""y"""\n')).querySelectorAll("td")
  expect([...table].map((c) => c.textContent)).toEqual(["A", 'x;"y"'])
  await open("a.html", "<!doctype html><script>parent.document</script><p>hi")
  expect(box().querySelector("p b, script")).toBeNull()
  for (const f of box().querySelectorAll("iframe")) expect(f.getAttribute("sandbox")).toBe("allow-scripts allow-forms")
  expect(box().textContent).toContain("Preview")
  expect((await open("a.bin", new Uint8Array([1, 0, 2]))).textContent).toContain("cannot be shown here")
  expect([...box().querySelectorAll("button")].some((b) => b.textContent === "Download")).toBe(true)
})

test("what is too large, gone or not to be read says so", async () => {
  net = () => new Response("x", { headers: { "Content-Length": String(50 << 20) } })
  await press(show(`[a.log](${at("a.log")})`).querySelector(".md-file-see"))
  await settle()
  expect(box().textContent).toContain("too large to show here")
  cleanup()
  net = () => answer({ error: { message: "the file is not in the storage any more" } }, 404)
  await press(show(`[a.docx](${at("a.docx")})`).querySelector(".md-file-see"))
  await settle()
  expect([asked.at(-1)!.url, box().textContent!.includes("not in the storage any more")]).toEqual(["/v1/tools/storage/text", true])
})

test("Download saves under the file's name and opens nothing; a large one goes to the browser", async () => {
  net = () => answer("%PDF")
  const page = show(PDF)
  await press(page.querySelector(".md-get"))
  expect([asked[0].url, saved.map((s) => [s.name, s.href.startsWith("blob:")]), box()]).toEqual(["/v1/tools/storage/file", [["Bao-cao-ETH-2026-12-30.pdf", true]], null as never])
  net = () => new Response("x", { headers: { "Content-Length": String(50 << 20) } })
  await press(page.querySelector(".md-get"))
  net = () => answer({}, 404)                                            // a server from before this
  await press(page.querySelector(".md-get"))
  expect([saved.length, went]).toEqual([1, [at("Bao-cao-ETH-2026-12-30.pdf"), at("Bao-cao-ETH-2026-12-30.pdf")]])
})

test("every picture of a reply has a download that does not open it, and so have those of a question", async () => {
  const pic = (n: number) => `![/tmp/p${n}.png](${at(`p${n}.png`)}#40x30)`
  net = () => answer("png")
  const page = show(`${pic(1)}\n\nText\n\n${pic(2)}\n\n${pic(3)}`), all = [...page.querySelectorAll<HTMLAnchorElement>(".md-fig > .md-get")]
  expect(all.map((a) => a.getAttribute("aria-label"))).toEqual(["Download p1.png", "Download p2.png", "Download p3.png"])
  expect(all.every((a) => a.tagName === "A" && !!a.getAttribute("href") && !a.closest(".md-pic"))).toBe(true)                 // reached by Tab, and not a link in a link
  await press(all[2])
  expect([saved.map((s) => s.name), box()]).toEqual([["p3.png"], null as never])
  cleanup()
  const mine = { name: "me.png", type: "image/png", size: 3, url: "data:image/png;base64,AAAA" }
  const q = render(<TooltipProvider><Files files={[mine]} /></TooltipProvider>)
  await press(q.getByLabelText("Download me.png"))
  expect([saved.at(-1)!.name, box()]).toEqual(["me.png", null as never])
  cleanup()
  expect(render(<TooltipProvider><Files files={[mine]} onRemove={() => {}} /></TooltipProvider>).queryByLabelText("Download me.png")).toBeNull()
})

test("the corner button shows for the pointer, the keyboard and on touch", () => {
  const css = fs.readFileSync(join(import.meta.dir, "../chat.css"), "utf8")
  expect(css).toMatch(/\.md-fig:hover > \.md-get, \.md \.md-fig > \.md-get:focus-visible[^{]*\{ opacity: 1; \}/)
  expect(css).toMatch(/@media \(pointer: coarse\) \{\s*\.md \.md-fig > \.md-get \{[^}]*opacity: 1;/)
})

test("rows of a CSV", () => {
  expect(csvRows('a,b\r\n"1\n2","x ""y"""\r\n,\n3,4')).toEqual({ rows: [["a", "b"], ["1\n2", 'x "y"'], ["3", "4"]], more: false })
  expect(csvRows("a\tb;c\n1\t2").rows[0]).toEqual(["a\tb", "c"])
  const long = csvRows("a,b\n" + "1,2\n".repeat(2000))
  expect([long.rows.length, long.more]).toEqual([501, true])
  expect(csvRows("a,b\n" + "1,2\n".repeat(500)).more).toBe(false)
})
