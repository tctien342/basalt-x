/** "Ask for a fix": what goes to the server for a page, diagram or chart that fails, what the user sees of it, and that nothing is written over or read again. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render } from "@testing-library/react"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { pictureHome } from "@/lib/picture"
import { textOf } from "../attach"
import { Conversation } from "../conversation"
import { fixOf, pathOf } from "../fix"
import { Markdown } from "../markdown"
import { Stacks } from "../stacks"
import { chat, threads } from "../threads"

const real = globalThis.fetch, seen = globalThis.IntersectionObserver
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const say = (t: string) => ({ choices: [{ delta: { content: t } }] }), stop = { choices: [{ delta: {}, finish_reason: "stop" }] }
const fence = (lang: string, text: string) => `\`\`\`${lang}\n${text}\n\`\`\``
const BAD = '{"type":"bar","data":', WORSE = '{"type":"pie","data":'
interface Reply { body: any; end(...list: object[]): void }
let replies: Reply[], folder: boolean, stored: string
beforeEach(() => {
  localStorage.clear(); threads.fresh()
  replies = []; folder = true; stored = ""
  globalThis.IntersectionObserver = class { f: (e: object[]) => void; constructor(f: (e: object[]) => void) { this.f = f } observe() { this.f([{ isIntersecting: true }]) } disconnect() {} unobserve() {} } as never
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if (url === "/v1/models") return json({ data: [{ id: "worker", working_folder: folder, reasoning: { supported_efforts: ["high", "none"], default_effort: "high" } }] })
    if (url === "/v1/tools/storage/file") return new Response(stored, { headers: { "Content-Length": String(stored.length) } })
    if (url !== "/v1/chat/completions") return json({}, 404)
    return new Response(new ReadableStream({ start(c) {
      const give = (o: object | string) => c.enqueue(new TextEncoder().encode(`data: ${typeof o === "string" ? o : JSON.stringify(o)}\n\n`))
      replies.push({ body: JSON.parse(init.body as string), end(...list) { list.forEach(give); give(stop); give("[DONE]"); c.close() } })
    } }))
  }) as typeof fetch
})
afterEach(async () => { cleanup(); chat().stop(); threads.fresh(); pictureHome.set(""); await new Promise((r) => setTimeout(r, 10)); globalThis.fetch = real; globalThis.IntersectionObserver = seen })

const until = async (f: () => unknown) => { for (let i = 0; i < 300 && !f(); i++) await act(async () => { await new Promise((r) => setTimeout(r, 3)) }); expect(!!f()).toBe(true) }
const buttons = (name = "Ask for a fix") => [...document.querySelectorAll<HTMLButtonElement>("button")].filter((b) => b.textContent === name)
const idle = () => until(() => !chat().get().busy)
/** The last message of the user as the engine got it. */
const got = (i = -1) => replies.at(i)!.body.messages.findLast((m: any) => m.role === "user").content
const raw = (part: any) => atob(part.file.file_data.split(",")[1])
/** The open chat with a reply. */
async function talk(...content: string[]) {
  render(<EngineProvider><TooltipProvider><Stacks onEdit={() => {}} /><Conversation /></TooltipProvider></EngineProvider>)
  await act(() => chat().loadModels())       // as the page does when it opens; fresh() keeps an empty chat, with the models of another test file
  void chat().send("draw", [])
  await until(() => replies.length === 1)
  replies[0].end(...content.map(say))
  await idle()
}
async function answer(...content: string[]) { const n = replies.length; await act(async () => { replies[n - 1].end(...content.map(say)) }) }

test("the text goes into the chat's /tmp beside the prompt; the user sees a badge with the path and few words", async () => {
  await talk(`Here.\n\n${fence("chart", BAD)}`)
  await until(() => buttons().length === 1)
  fireEvent.click(buttons()[0])
  await until(() => replies.length === 2)
  const [part, said] = got(), path = pathOf({ kind: "chart", lang: "chart", text: BAD, why: "" })
  expect(path).toMatch(/^\/tmp\/upload\/chart-[0-9a-f]{8}\.chart$/)
  expect([part.type, part.file.filename, part.file.in_prompt, raw(part)]).toEqual(["file", path, false, BAD])
  const why = chat().get().messages[2].files![0].fix!.why
  for (const w of [path, why, "internal_edit", "internal_send_file", "Do not write it out again"]) expect(said.text).toContain(w)
  expect(said.text).not.toContain(BAD)
  const mine = chat().get().messages[2]
  expect([mine.content, mine.files!.length]).toEqual(["Fix this chart.", 1])
  const page = document.body.textContent!
  expect([page.includes("Fix this chart."), page.includes(path), page.includes("internal_edit")]).toEqual([true, true, false])
  expect(buttons("Asked for a fix")).toHaveLength(1)            // while the reply to it runs
  await answer("Done.")
  await idle()
  void chat().send("thanks", [])
  await until(() => replies.length === 3)
  expect(replies[2].body.messages.slice(0, 4)).toEqual(replies[1].body.messages)        // word for word, or the engine reads it again
})

test("a second fix is of the file that was sent back, by its path; two blocks of one reply are two files", async () => {
  await talk(`${fence("chart", BAD)}\n\nand\n\n${fence("chart", WORSE)}`)
  await until(() => buttons().length === 2)
  fireEvent.click(buttons()[0])
  await until(() => replies.length === 2)
  const first = got()[0].file.filename
  await until(() => buttons().length === 1)
  fireEvent.click(buttons()[0])                                  // the other one, while that reply runs
  await until(() => chat().get().waiting.length === 1)
  await answer(`Mended.\n\n📄 \`${first}\`\n\n${fence("chart", '{"type":"line",')}\n`)
  await until(() => replies.length === 3)
  const second = got()[0]
  expect([second.file.filename === first, raw(second)]).toEqual([false, WORSE])
  await answer("Yes.")
  await idle()
  await until(() => buttons().length === 3)
  fireEvent.click(buttons()[2])
  await until(() => replies.length === 4)
  expect([got()[0].file.filename, raw(got()[0])]).toEqual([first, '{"type":"line",'])
})

test("while a reply runs the button sends in the three ways, next by default", async () => {
  await talk(fence("chart", BAD))
  await until(() => buttons().length === 1)
  void chat().send("go on", [])
  await until(() => replies.length === 2)
  for (const [mode, keys] of [["next", {}], ["instant", { ctrlKey: true }], ["queue", { shiftKey: true }]] as const) {
    await until(() => buttons().length === 1)
    fireEvent.click(buttons()[0], keys)
    await until(() => chat().get().waiting.length === 1)
    const w = chat().get().waiting[0]
    expect([w.mode, w.text, w.files![0].fix!.kind]).toEqual([mode, "Fix this chart.", "chart"])
    expect([buttons().length, buttons("Asked for a fix").length]).toEqual([0, 1])       // not twice
    if (mode !== "queue") await act(async () => { await chat().take(w.id) })
  }
  await answer("ok")
  await until(() => replies.length === 3)
  expect(got()[0].file.in_prompt).toBe(false)
  expect(chat().get().messages.at(-1)!.meta).toMatchObject({ waited: true })
})

test("without the working folder, and without thinking, it is as before", async () => {
  folder = false
  await talk(fence("chart", BAD))
  await until(() => buttons().length === 1)
  fireEvent.click(buttons()[0])
  await until(() => replies.length === 2)
  expect(got()).toStartWith("The chart in your reply cannot be drawn. Send it again, corrected.\n\n")
  const s = { ...chat().get(), models: [{ id: "worker", folder: true }], model: "worker" }, b = { kind: "page" as const, lang: "html", text: "<p>", why: "x (line 2)" }
  expect((await fixOf({ ...s, effort: "none" }, b)).files).toEqual([])
  expect((await fixOf({ ...s, effort: "high" }, b)).files).toHaveLength(1)
})

test("a page: the error of its frame, with the line, and the file of it", async () => {
  await talk(fence("html", "<!doctype html>\n<script>x.y</script>"))
  await until(() => document.querySelector("iframe"))
  const source = document.querySelector("iframe")!.contentWindow
  await act(async () => { window.dispatchEvent(new MessageEvent("message", { data: { basaltPreview: 1, error: "x is not defined (line 2)" }, source: source as never })) })
  await until(() => buttons().length === 1)
  fireEvent.click(buttons()[0])
  await until(() => replies.length === 2)
  expect(got()[0].file.filename).toMatch(/^\/tmp\/upload\/page-[0-9a-f]{8}\.html$/)
  expect(got()[1].text).toContain("reports an error: x is not defined (line 2)\n")
  expect(pathOf({ kind: "page", lang: "svg", text: "", why: "" })).toEndWith(".svg")
})

test("a file in its window: by the path that the link has, and the window closes; without the folder no button", async () => {
  const HOME = "https://files.example/box/", link = (label: string) => `📎 [${label}](${HOME}engine/20261230/${"0123456789abcdef".repeat(2)}/sold.chart) (300 KB, the link does not end)`
  pictureHome.set(HOME)
  stored = BAD
  await chat().loadModels()
  for (const [label, path] of [["/tmp/site/sold.chart", "/tmp/site/sold.chart"], ["sold.chart", pathOf({ kind: "chart", lang: "chart", text: BAD, why: "" })]]) {
    render(<TooltipProvider><Markdown text={link(label)} /></TooltipProvider>)
    fireEvent.click(document.querySelector(".md-file-see")!)
    await until(() => buttons().length === 1)
    const n = replies.length
    fireEvent.click(buttons()[0])
    await until(() => replies.length === n + 1)
    expect([got()[0].file.filename, textOf(chat().get().messages.at(-1)!.files![0])]).toEqual([path, BAD])
    await until(() => !document.querySelector('[role="dialog"]'))
    await answer("ok")
    await idle()
    cleanup()
  }
  folder = false
  await chat().loadModels()
  render(<TooltipProvider><Markdown text={link("sold.chart")} /></TooltipProvider>)
  fireEvent.click(document.querySelector(".md-file-see")!)
  await until(() => document.querySelector('[role="dialog"] pre'))
  await until(() => document.querySelector('[role="dialog"] [role="status"]'))
  expect(buttons()).toHaveLength(0)
})
