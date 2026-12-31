// The agent's web tools against a fake server: which addresses may be read, when the tools are there, their limits, and the links in the chat.
import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { cleanup, render, screen } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import { Conversation } from "../conversation"
import { createChat } from "../store"
import { chat as open, threads } from "../threads"
import { runTool, webTools } from "../tools"
import { known, NOT_READ, reading, same, written, type Said } from "../web"
import { changedSomething, toolLine } from "../words"

type Sent = { url: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const serve = (net: (r: Sent) => Response | Promise<Response>) => {
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => { const r = { url, body: init.body ? JSON.parse(init.body as string) : null }; seen.push(r); return net(r) }) as typeof fetch
}
beforeEach(() => { seen = []; localStorage.clear() })
afterEach(() => { cleanup(); threads.fresh(); globalThis.fetch = real })

const user = (content: string): Said => ({ role: "user", content })
const answered = (name: string, result: unknown, id = "c1"): Said[] => [{ role: "assistant", content: "", tool_calls: [{ id, function: { name } }] }, { role: "tool", tool_call_id: id, content: JSON.stringify(result) }]
const PAGE = { url: "https://docs.example/a", title: "A", parts: 3, part: 1, text: "See [life](https://docs.example/life) and https://docs.example/x_(y).", links: ["https://docs.example/next/"] }

describe("which addresses may be read", () => {
  test("those of the user, of a search and of a page", () => {
    expect(written("Look at (https://a.example/x), nextjs.org/docs. And **https://b.example/p?q=1**!", true)).toEqual(["https://a.example/x", "nextjs.org/docs", "https://b.example/p?q=1"])
    const all = known([user("read nextjs.org/docs, please"), ...answered("web_search", { results: [{ url: "https://found.example/1", excerpt: "not https://excerpt.example/" }] }), ...answered("web_fetch", PAGE)])
    expect([...all.values()]).toEqual(["nextjs.org/docs", "https://found.example/1", "https://docs.example/a", "https://docs.example/next/", "https://docs.example/life", "https://docs.example/x_(y)"])
    expect(same("HTTP://Docs.Example/next#part")).toBe(same("https://docs.example/next/"))
  })
  test("not what the model or another tool wrote", () => {
    const said = [{ role: "assistant", content: "https://made.example/up" }, ...answered("note_read", { text: "https://note.example/" }), ...answered("web_fetch", { error: "https://error.example/" }), ...answered("web_search", null)]
    expect(known(said).size).toBe(0)
  })
  test("any public one before a stranger's text; the seen spelling goes out, else the model's without name and fragment", () => {
    const said = [user("read http://docs.example/a?x=1")]
    expect(reading("https://me:pw@docs.example/a?x=1#secret", said)).toEqual({ url: "https://docs.example/a?x=1", ask: false })
    expect(reading("https://me:pw@registry.npmjs.org/react/latest#x", said)).toEqual({ url: "https://registry.npmjs.org/react/latest", ask: false })
    expect(reading("", said)).toBeNull()
  })
  test("after a stranger's text the owner is asked for one that the model put together", async () => {
    serve(() => json(PAGE))
    const said = [user("compare with nextjs.org please"), ...answered("web_fetch", PAGE)]
    const ask = (url: string) => reading(url, said)?.ask
    expect(["https://docs.example/life", "https://react.dev/", "www.vuejs.org", "https://nextjs.org/blog/next-17", "https://github.com/facebook/react/releases"].map(ask)).toEqual([false, false, false, false, false])
    const failed = answered("web_fetch", { error: "the site answers HTTP 404", note: NOT_READ })
    expect([reading("https://react.dev/versions", failed)?.ask, reading("https://react.dev/versions", answered("web_fetch", { ...PAGE, error: "x" }))?.ask]).toEqual([false, true])
    expect(["https://docs.example/a?x=the-secret", "https://react.dev/the-secret", "https://the-secret.evil.example/", "https://evil.example/?q=secret", "https://nextjs.org.evil.example/"].map(ask)).toEqual([true, true, true, true, true])
    const cards: string[] = [], call = (yes: boolean) => runTool("web_fetch", '{"url":"https://react.dev/versions"}', { said, approve: async (c) => { cards.push(c.what); return yes } })
    expect(await call(false)).toMatchObject({ declined: true })
    expect(seen).toEqual([])
    expect(await call(true)).toEqual(PAGE)
    expect([cards, seen[0].body.url]).toEqual([["Read https://react.dev/versions?", "Read https://react.dev/versions?"], "https://react.dev/versions"])
  })
})

test("two pages of one round that need a yes ask one after the other, and Stop answers both", async () => {
  const two = () => calls(["web_fetch", { url: "https://a.example/one" }], ["web_fetch", { url: "https://b.example/two" }])
  let replies: Response[] = []
  serve((r) => (r.url === "/v1/chat/completions" ? replies.shift()! : r.url === "/v1/web" ? json({ search: null }) : r.url === "/v1/web/fetch" ? json({ ...PAGE, url: r.body.url }) : json({}, 404)))
  const until = async (ok: () => boolean) => { for (let i = 0; i < 200 && !ok(); i++) await new Promise((go) => setTimeout(go, 5)); expect(ok()).toBe(true) }
  for (const stop of [false, true]) {
    seen = []
    localStorage.clear()     // the first talk is kept there
    replies = [calls(["web_fetch", { url: "https://react.dev/" }]), two(), sse(d({ content: "Done" }), d({}, "stop"))]
    const talk = createChat(), done = talk.send("versions?")
    await until(() => /a\.example/.test(talk.get().cards[0]?.change?.what ?? ""))
    if (stop) talk.stop()
    else {
      talk.decide(true)
      await until(() => /b\.example/.test(talk.get().cards[0]?.change?.what ?? ""))
      talk.decide(false)
    }
    await done
    expect([talk.get().cards.length, talk.get().busy]).toEqual([0, false])
    expect(seen.filter((r) => r.url === "/v1/web/fetch").map((r) => r.body.url)).toEqual(stop ? ["https://react.dev/"] : ["https://react.dev/", "https://a.example/one"])
  }
})

test("at most ten searches and pages for one answer", async () => {
  serve(() => json({ results: [], note: "" }))
  const tries = new Map<string, number>(), ctx = { tries, approve: async () => true }
  const got = await Promise.all(Array.from({ length: 12 }, () => runTool("web_search", '{"query":"a","max_results":99}', ctx))) as object[]
  expect([seen.length, seen[0].body, got.filter((r) => "error" in r).length]).toEqual([10, { query: "a", max_results: 8 }, 2])
})

test("the sources offered are the server's, the first is the default, and only known ones have a hint", () => {
  const search = webTools(["keenable-search", "codex-search", "zeta-search"])[0].function as any
  expect(search.parameters.properties.source.enum).toEqual(["keenable-search", "codex-search", "zeta-search"])
  expect(search.parameters.properties.source.description).toMatch(/^default keenable-search; codex-search: slow/)
  expect((webTools([])[0].function as any).parameters.properties.source).toBeUndefined()
  expect(webTools(null).map((t) => t.function.name)).toEqual(["web_fetch"])
})

const d = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const calls = (...list: [string, object][]) => sse(d({ tool_calls: list.map(([name, args], index) => ({ index, id: `c${index}`, function: { name, arguments: JSON.stringify(args) } })) }), d({}, "tool_calls"))

test("a turn: the tools the server has, calls of one round side by side, answers in order, a found page may be read next", async () => {
  const replies = [calls(["web_search", { query: "a" }], ["web_search", { query: "b" }], ["web_fetch", { url: "https://found.example/a" }]), calls(["web_fetch", { url: "https://found.example/b" }]), sse(d({ content: "Done" }), d({}, "stop"))]
  let n = 0, open = 0, most = 0
  serve(async (r) => {
    if (r.url === "/v1/chat/completions") return replies[n++]
    if (r.url === "/v1/web") return json({ search: { url: "https://r.example/v1", sources: ["one", "two"] } })
    if (r.url === "/v1/web/search") {
      most = Math.max(most, ++open)
      await new Promise((ok) => setTimeout(ok, r.body.query === "a" ? 30 : 5))
      open--
      return json({ results: [{ title: r.body.query, url: `https://found.example/${r.body.query}` }], source: "one" })
    }
    return r.url === "/v1/web/fetch" ? json({ ...PAGE, url: r.body.url }) : json({}, 404)
  })
  const talk = createChat()
  await talk.send("find it")
  const asked = seen.filter((r) => r.url === "/v1/chat/completions")
  expect(asked[0].body.tools.slice(-2).map((t: any) => t.function.name)).toEqual(["web_search", "web_fetch"])
  const results = asked[2].body.messages.filter((m: any) => m.role === "tool").map((m: any) => JSON.parse(m.content))
  expect([most, results[0].results[0].title, results[1].results[0].title, results[2].url, results[3].url]).toEqual([2, "a", "b", "https://found.example/a", "https://found.example/b"])
  expect(talk.get().messages.at(-1)!.content).toBe("Done")
})

test("a page that was not read says so to the model, whoever refused it", async () => {
  const at = "https://docs.example/a", owner = [{ role: "user", content: `read ${at}` }], tries = new Map<string, number>()
  const ask = (url: string) => runTool("web_fetch", JSON.stringify({ url }), { said: owner, tries, approve: async () => true }) as Promise<any>
  serve(() => json({ error: { message: "the site answered 401" } }, 502))
  const site = await ask(at), own = await ask("https://")
  serve(() => json(PAGE))
  const good = await ask(at)
  tries.set("web", 10)
  const over = await ask(at)
  expect([site, own, over].map((r) => /was not read: do not name it/.test(r.note))).toEqual([true, true, true])
  expect([/do not name it/.test(good.note ?? ""), good.url]).toEqual([false, PAGE.url])
})

test("without a search address only pages are read, and an older server has neither", async () => {
  for (const [reply, names] of [[json({ search: null }), ["search_skills", "web_fetch"]], [json({}, 404), ["add_skill", "search_skills"]]] as const) {
    seen = []
    serve((r) => (r.url === "/v1/chat/completions" ? sse(d({ content: "Hi" }), d({}, "stop")) : r.url === "/v1/web" ? reply : json({}, 404)))
    await createChat().send("hello")
    expect(seen.find((r) => r.url === "/v1/chat/completions")!.body.tools.slice(-2).map((t: any) => t.function.name)).toEqual([...names])
  }
})

test("the chat shows what was searched and read, as links", () => {
  const found = { results: [{ title: "Next.js docs", url: "https://nextjs.org/docs" }, { title: "<img src=x>", url: "https://b.example/" }, { title: "bad", url: "javascript:alert(1)" }], source: "one" }
  expect(toolLine("web_search", '{"query":"next"}', found).text).toBe("Searched the web for “next”, found 3 pages with one")
  expect(toolLine("web_fetch", "{}", PAGE).text).toBe("Read docs.example/a, part 1 of 3")
  expect(changedSomething("web_fetch", JSON.stringify(PAGE))).toBe(false)
  open().restore([{ role: "user", content: "q" }, ...answered("web_search", found), ...answered("web_fetch", PAGE, "c2")].map((m) => (m.tool_calls ? { ...m, tool_calls: m.tool_calls.map((c) => ({ ...c, type: "function", function: { ...c.function, arguments: "{}" } })) } : m)) as never)
  render(<TooltipProvider><Conversation /></TooltipProvider>)
  const links = screen.getAllByRole("link") as HTMLAnchorElement[]
  expect(links.map((a) => [a.textContent, a.getAttribute("href"), a.rel])).toEqual([["Next.js docs", "https://nextjs.org/docs", "noreferrer noopener"], ["<img src=x>", "https://b.example/", "noreferrer noopener"], ["A", "https://docs.example/a", "noreferrer noopener"]])
  cleanup()     // an empty chat shows the engine, which is not here
  open().restore([])
})

test("the chat shows passages as a list, those of its own search and those that the model looked up while it thought", () => {
  const found = { passages: [{ source: "gdb", source_name: "GDB", title: "W", heading: "Set **Watchpoints**", link: "https://g.example/w", date: "2026-12-24", text: "Stops **at once**." }], notice: "data" }
  const thought = "Hm.\n\n**📚 Knowledge** · 1 passage · 3 ms\nSearched “x” in Ours\n1. Our page · Ours\n   > Text of ours\n\nSo."
  open().restore([{ role: "user", content: "q" }, ...answered("search_knowledge", found).map((m) => (m.tool_calls ? { ...m, tool_calls: m.tool_calls.map((c) => ({ ...c, type: "function", function: { ...c.function, arguments: "{}" } })) } : m)), { role: "assistant", content: "Done", reasoning_content: thought }] as never)
  render(<TooltipProvider><Conversation /></TooltipProvider>)
  expect(screen.getByRole("link", { name: "Set **Watchpoints**" }).getAttribute("href")).toBe("https://g.example/w")
  expect(screen.getByText("Stops at once.")).toBeTruthy()
  expect(screen.getByText("Looked up “x” in Ours: 1 passage")).toBeTruthy()
  expect(screen.getByText("Our page")).toBeTruthy()
  expect(screen.queryByText(/📚/)).toBeNull()
})
