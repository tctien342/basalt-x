// The agent's web tools against a fake server: which addresses may be read, when the tools are there, their limits, and the links in the chat.
import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { cleanup, render, screen } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import { Conversation } from "../conversation"
import { chat, createChat } from "../store"
import { runTool, webTools } from "../tools"
import { known, same, written, type Said } from "../web"
import { changedSomething, toolLine } from "../words"

type Sent = { url: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const serve = (net: (r: Sent) => Response | Promise<Response>) => {
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => { const r = { url, body: init.body ? JSON.parse(init.body as string) : null }; seen.push(r); return net(r) }) as typeof fetch
}
beforeEach(() => { seen = []; localStorage.clear() })
afterEach(() => { cleanup(); globalThis.fetch = real })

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
  test("one that was changed is refused before anything is sent; else the address as it was seen goes out", async () => {
    serve(() => json(PAGE))
    const said = [user("read http://docs.example/a?x=1 and 192.168.1.1/admin")]
    for (const url of ["https://docs.example/a?x=the-secret", "https://docs.example/a", "https://evil.example/", "https://docs.example.evil.example/a?x=1", ""])
      expect((await runTool("web_fetch", JSON.stringify({ url }), { said, approve: async () => true })) as object).toHaveProperty("error")
    expect(seen).toEqual([])
    expect(await runTool("web_fetch", JSON.stringify({ url: "https://me:pw@docs.example/a?x=1#secret", find: "life", part: "2" }), { said, approve: async () => true })).toEqual(PAGE)
    expect(seen).toEqual([{ url: "/v1/web/fetch", body: { url: "https://docs.example/a?x=1", find: "life", part: 2 } }])
  })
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
  expect([most, results[0].results[0].title, results[1].results[0].title, /not read/.test(results[2].error), results[3].url]).toEqual([2, "a", "b", true, "https://found.example/b"])
  expect(talk.get().messages.at(-1)!.content).toBe("Done")
})

test("a page that was not read says so to the model, whoever refused it", async () => {
  const at = "https://docs.example/a", owner = [{ role: "user", content: `read ${at}` }], tries = new Map<string, number>()
  const ask = (url: string) => runTool("web_fetch", JSON.stringify({ url }), { said: owner, tries, approve: async () => true }) as Promise<any>
  serve(() => json({ error: { message: "the site answered 401" } }, 502))
  const site = await ask(at), own = await ask("https://other.example/")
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
  chat.restore([{ role: "user", content: "q" }, ...answered("web_search", found), ...answered("web_fetch", PAGE, "c2")].map((m) => (m.tool_calls ? { ...m, tool_calls: m.tool_calls.map((c) => ({ ...c, type: "function", function: { ...c.function, arguments: "{}" } })) } : m)) as never)
  render(<TooltipProvider><Conversation /></TooltipProvider>)
  const links = screen.getAllByRole("link") as HTMLAnchorElement[]
  expect(links.map((a) => [a.textContent, a.getAttribute("href"), a.rel])).toEqual([["Next.js docs", "https://nextjs.org/docs", "noreferrer noopener"], ["<img src=x>", "https://b.example/", "noreferrer noopener"], ["A", "https://docs.example/a", "noreferrer noopener"]])
  cleanup()     // an empty chat shows the engine, which is not here
  chat.restore([])
})
