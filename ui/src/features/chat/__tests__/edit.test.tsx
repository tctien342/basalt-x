/** "Ask to edit": where a shown file lies for the model, what goes to the server with the question, and that nothing goes by itself. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render } from "@testing-library/react"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { pictureHome } from "@/lib/picture"
import { textOf } from "../attach"
import { Composer } from "../composer"
import { Conversation } from "../conversation"
import { referTo } from "../edit"
import { pathOf } from "../fix"
import { chat, threads } from "../threads"

const real = globalThis.fetch, seen = globalThis.IntersectionObserver
const HOME = "https://files.example/box/", link = (label: string, n = 0) => `📎 [${label}](${HOME}engine/20270102/${String(n).repeat(32)}/${label.split("/").at(-1)}) (12 KB, the link does not end)`
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const say = (t: string) => ({ choices: [{ delta: { content: t } }] }), stop = { choices: [{ delta: {}, finish_reason: "stop" }] }
const fence = (lang: string, text: string) => `\`\`\`${lang}\n${text}\n\`\`\``, sent = (path: string, lang: string, text: string) => `Done.\n\n📄 \`${path}\`\n\n${fence(lang, text)}\n`
const PAGE = "<!doctype html>\n<h1>Tea shop</h1>", NEWER = "<!doctype html>\n<h1>Coffee shop</h1>"
interface Reply { body: any; end(...list: object[]): void }
let replies: Reply[], row: object, asked: string[]
beforeEach(() => {
  localStorage.clear(); threads.fresh(); pictureHome.set(HOME)
  replies = []; asked = []; row = { working_folder: false, working_folder_on_request: true }
  globalThis.IntersectionObserver = class { f: (e: object[]) => void; constructor(f: (e: object[]) => void) { this.f = f } observe() { this.f([{ isIntersecting: true }]) } disconnect() {} unobserve() {} } as never
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if (url === "/v1/models") return json({ data: [{ id: "worker", ...row, reasoning: { supported_efforts: ["high", "none"], default_effort: "high" } }] })
    if (url === "/v1/tools/storage/file") { asked.push(JSON.parse(init.body as string).link); return new Response("%PDF-1.4") }
    if (url === "/v1/tools/storage/page") return json({ pages: 1, image: "data:image/png;base64,AAAA" })
    if (url !== "/v1/chat/completions") return json({}, 404)
    return new Response(new ReadableStream({ start(c) {
      const give = (o: object | string) => c.enqueue(new TextEncoder().encode(`data: ${typeof o === "string" ? o : JSON.stringify(o)}\n\n`))
      replies.push({ body: JSON.parse(init.body as string), end(...list) { list.forEach(give); give(stop); give("[DONE]"); c.close() } })
    } }))
  }) as typeof fetch
})
afterEach(async () => { cleanup(); chat().stop(); threads.fresh(); pictureHome.set(""); await new Promise((r) => setTimeout(r, 10)); globalThis.fetch = real; globalThis.IntersectionObserver = seen })

const until = async (f: () => unknown) => { for (let i = 0; i < 300 && !f(); i++) await act(async () => { await new Promise((r) => setTimeout(r, 3)) }); expect(!!f()).toBe(true) }
const buttons = () => [...document.querySelectorAll<HTMLButtonElement>('button[aria-label="Ask to edit"]')]
const idle = () => until(() => !chat().get().busy)
const got = () => replies.at(-1)!.body.messages.findLast((m: any) => m.role === "user").content
const files = () => chat().get().files
const field = () => document.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')!
async function talk(content: string) {
  render(<EngineProvider><TooltipProvider><Conversation /><Composer /></TooltipProvider></EngineProvider>)
  await act(() => chat().loadModels())
  void chat().send("make it", [])
  await until(() => replies.length === 1)
  await answer(content)
}
async function answer(content: string) { await act(async () => { replies.at(-1)!.end(say(content)) }); await idle() }
async function ask(text: string) { const n = replies.length; fireEvent.change(field(), { target: { value: text } }); fireEvent.keyDown(field(), { key: "Enter" }); await until(() => replies.length === n + 1) }

test("the page of a reply goes into the field as @file, and with the question into the chat's folder; the model has the tools for it", async () => {
  await talk(`Here.\n\n${fence("html", PAGE)}`)
  expect(replies[0].body.working_folder).toBeUndefined()
  await until(() => buttons().length === 1)
  fireEvent.click(buttons()[0])
  await until(() => files().length === 1)
  const path = pathOf({ kind: "page", lang: "html", text: PAGE, why: "" }), name = path.split("/").at(-1)!
  expect([files()[0].edit, textOf(files()[0]), replies.length, document.activeElement === field()]).toEqual([{ path }, PAGE, 1, true])
  expect(document.body.textContent).toContain(`@${name}`)
  expect(document.querySelector<HTMLButtonElement>('button[aria-label="Send"]')!.disabled).toBe(true)        // without words there is nothing to change
  fireEvent.click(buttons()[0])
  await act(async () => { await new Promise((r) => setTimeout(r, 20)) })
  expect(files()).toHaveLength(1)
  await ask("Make the title blue")
  const [part, said] = got()
  expect([part.file.filename, part.file.in_prompt, atob(part.file.file_data.split(",")[1]), replies[1].body.working_folder]).toEqual([path, false, PAGE, true])
  for (const w of ["Make the title blue", `@${name}`, path, "internal_edit", "internal_send_file"]) expect(said.text).toContain(w)
  expect([said.text.includes("Tea shop"), files().length]).toEqual([false, 0])
  await answer(sent(path, "html", NEWER))
  await ask("thanks")
  expect([replies[2].body.working_folder, JSON.stringify(replies[2].body.messages.slice(0, 4))]).toEqual([true, JSON.stringify(replies[1].body.messages)])       // the head of the prompt stays as it was
})

test("the newest version is that file, an older one a file of its own, and the same again the same file", async () => {
  const at = "/tmp/site/index.html", live = null, waiting: never[] = [], none: never[] = []
  const messages = [PAGE, NEWER].map((t) => ({ role: "assistant" as const, content: sent(at, "html", t) })), s = { messages, live, waiting, files: none }
  const place = async (text: string, of = s, path = at) => (await referTo(of, { name: path.split("/").at(-1)!, text, path })).edit!.path
  expect(await place(NEWER)).toBe(at)
  const old = await place(PAGE)
  expect(old).toMatch(/^\/tmp\/upload\/index-[0-9a-f]{8}\.html$/)
  expect(await place(PAGE)).toBe(old)
  // that one was changed and sent as well: the first version again is a third file
  const more = { ...s, messages: [...messages, { role: "assistant" as const, content: sent(old, "html", "<p>third</p>") }] }
  const third = await place(PAGE, more)
  expect([third === old, third === at, await place("<p>third</p>", more, old)]).toEqual([false, false, old])
  // a reply that is still written counts too
  expect(await place(NEWER, { ...s, live: { content: sent(at, "html", PAGE), reasoning: "" } as never })).not.toBe(at)
})

test("a PDF in its window: by the path in the folder, where the server has it from the reply; an older one is brought along", async () => {
  const at = "/tmp/report.pdf"
  await talk(link(at))
  const open = async (n: number) => {
    fireEvent.click([...document.querySelectorAll(".md-file-see")][n])
    await until(() => document.querySelector('[role="dialog"]') && buttons().length === 1)
    fireEvent.click(buttons()[0])
    await until(() => !document.querySelector('[role="dialog"]') && document.activeElement === field())
  }
  await open(0)
  expect([files()[0].edit, files()[0].url, asked]).toEqual([{ path: at }, "", []])
  await ask("Add a page")
  expect([typeof got(), got().includes(at)]).toEqual(["string", true])
  await answer(link(at, 1))
  await open(0)
  expect([files()[0].edit!.path, atob(files()[0].url.split(",")[1]), asked.length]).toEqual([expect.stringMatching(/^\/tmp\/upload\/report-[0-9a-f]{8}\.pdf$/), "%PDF-1.4", 1])
})

test("a file that lies in the folder is only named; the button is there only for a model that can, and on nothing but files and previews", async () => {
  const s = { messages: [], live: null, waiting: [], files: [] }
  expect(await referTo(s, { name: "a.csv", path: "/tmp/a.csv", inFolder: true })).toMatchObject({ url: "", edit: { path: "/tmp/a.csv" } })
  await talk(`${fence("python", "print(1)")}\n\n${sent("/tmp/a.py", "python", "print(2)")}\n\n${fence("html", PAGE)}`)
  await until(() => buttons().length === 2)
  row = { working_folder: false }
  await act(() => chat().loadModels())
  expect(buttons()).toHaveLength(0)
  row = { working_folder: true }
  await act(() => chat().loadModels())
  fireEvent.click(buttons()[0])
  await until(() => files().length === 1)
  await ask("Print 3")
  expect("working_folder" in replies.at(-1)!.body).toBe(false)        // the alias has it
})

test("a Markdown text or table that was sent as a file is shown as it reads; in a reply's own words it stays code", async () => {
  await talk(`${fence("csv", "a,b\n1,2")}\n\n${sent("/tmp/sold.csv", "csv", "tea,cups\ngreen,7")}\n\n${sent("/tmp/plan.md", "markdown", "# Plan\n\n- one\n\n<b>raw</b>")}`)
  await until(() => document.querySelector(".md-own table") && document.querySelector(".md-own h1"))
  expect([document.querySelectorAll(".md-own table").length, document.querySelector(".md-own h1")!.textContent, document.querySelector(".md-own b")]).toEqual([1, "Plan", null])
  expect(buttons()).toHaveLength(2)
})
