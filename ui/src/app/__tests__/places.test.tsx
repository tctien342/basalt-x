/** The whole page with its real routes, on a server that knows nothing: where every address leads, and what the menu, the views, the phone bar and the title say there. */
import { afterAll, afterEach, beforeAll, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { Glob } from "bun"

const real = globalThis.fetch
let ROUTES: (typeof import("../../App"))["ROUTES"]
beforeAll(async () => {
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const path = String(input)
    if (path === "/v1/knowledge") return new Response(JSON.stringify({ available: true, sources: [], files: [], languages: {} }))
    if (path === "/v1/skills") return new Response(JSON.stringify({ skills: [] }))
    return new Response(JSON.stringify({ error: { message: "not found" } }), { status: 404 })
  }) as typeof fetch
  ROUTES = (await import("../../App")).ROUTES
})
afterEach(() => { cleanup(); sessionStorage.clear() })
afterAll(() => { globalThis.fetch = real })

const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 15)) })
const open = async (at: string) => {
  const router = createMemoryRouter(ROUTES, { initialEntries: [at] })
  render(<RouterProvider router={router} />)
  await settle()
  await waitFor(() => expect(document.querySelector("main h1")).toBeTruthy(), { timeout: 4000 })
  return { router, at: () => router.state.location.pathname + router.state.location.search }
}
const menu = () => within(screen.getAllByRole("navigation", { name: "Pages" })[0])
const lit = () => menu().getAllByRole("link").filter((l) => l.getAttribute("aria-current") === "page").map((l) => l.getAttribute("aria-label"))

/** Address, where it is now ("" = the same), the entry of the menu, the view; `one`: something opened from the view, with a head of its own. */
const PLACES: [string, string, string, string?, "one"?][] = [
  ["/", "", "Overview"],
  ["/chat", "", "Chat"], /* gone from this browser */ ["/chat/c1", "/chat", "Chat"], /* begun and taken out of the address */ ["/chat?new=1", "/chat", "Chat"], ["/compare", "", "Comparison"],
  ["/models", "", "Models", "Aliases"], ["/models/aliases", "", "Models", "Aliases"], ["/models/aliases/new", "", "Models", "Aliases", "one"], ["/models/aliases/new?from=m-coder", "", "Models", "Aliases", "one"], ["/models/aliases/m-coder?part=knowledge", "", "Models", "Aliases", "one"],
  ["/models/adapters", "", "Models", "Adapters"], ["/models/training", "", "Models", "Training"], ["/models/training/new", "", "Models", "Training", "one"], ["/models/training/t1?step=data", "", "Models", "Training", "one"],
  ["/models/knowledge", "/knowledge", "Knowledge", "Sources"], ["/models/knowledge?pack=react", "/knowledge?pack=react", "Knowledge", "Sources"], ["/models/knowledge?ask=stop", "/knowledge?ask=stop", "Knowledge", "Sources"],
  ["/models/knowledge/nextjs", "/knowledge/nextjs", "Knowledge", "Sources", "one"], ["/models/knowledge/next%2Fjs?page=3", "/knowledge/next%2Fjs?page=3", "Knowledge", "Sources", "one"],
  ["/models/skills", "/skills", "Tools", "Skills"], ["/models/skills/new", "/skills/new", "Tools", "Skills", "one"], ["/models/skills/x", "/skills/x", "Tools", "Skills", "one"],
  ["/thinking", "", "Prompting", "Thinking"], ["/thinking/new", "", "Prompting", "Thinking"], ["/thinking/short", "", "Prompting", "Thinking"],
  ["/templates", "", "Prompting", "Chat templates"], ["/templates?new=1", "", "Prompting", "Chat templates"], ["/templates/short-effort?side=try", "", "Prompting", "Chat templates"],
  ["/tools", "", "Tools", "Tools"], ["/tools/new", "", "Tools", "Tools", "one"], ["/tools/github_release", "", "Tools", "Tools", "one"], ["/tools/runs?name=web", "", "Tools", "Runs"], ["/tools/shared", "", "Tools", "Shared state"],
  ["/notes", "", "Knowledge", "Notes"], ["/notes/PROJECT/12", "", "Knowledge", "Notes"], ["/notes?q=cache", "", "Knowledge", "Notes"], ["/notes?new=1", "", "Knowledge", "Notes"],
  ["/requests", "", "Requests", "Requests"], ["/requests/r1", "", "Requests", "Requests"], ["/requests?show=failed", "", "Requests", "Requests"], ["/requests/sessions", "", "Requests", "Sessions"], ["/requests/sessions/s1", "", "Requests", "Sessions"],
  ["/engine", "", "Engine", "Control"], ["/engine/settings?open=access", "", "Engine", "Settings"], ["/engine/settings?q=fast-start", "", "Engine", "Settings"], ["/engine/benchmark", "", "Engine", "Benchmark"], ["/engine/profile", "", "Engine", "Profile"], ["/engine/log?show=err", "", "Engine", "Log"],
  ["/cache", "/engine/cache", "Engine", "Cache"],
  ["/overview", "/", "Overview"], ["/console", "/", "Overview"], ["/monitor", "/requests", "Requests", "Requests"], ["/api-monitor", "/requests", "Requests", "Requests"], ["/monitor.html", "/requests", "Requests", "Requests"],
  ["/lora", "/models/adapters", "Models", "Adapters"], ["/aliases", "/models", "Models", "Aliases"],
]
for (const [old, now, entry, view, one] of PLACES) test(`${old} opens ${entry}${view ? `, ${view}` : ""}`, async () => {
  const { at } = await open(old)
  expect(at()).toBe(now || old)
  expect(lit()).toEqual([entry])
  expect(document.title).toBe([view !== entry && view, entry, "Basalt-X"].filter(Boolean).join(" · "))
  const views = screen.queryByRole("navigation", { name: `${entry} views` })
  if (one) { expect(views).toBeNull(); return }
  if (!view || !views) return
  expect(screen.getByRole("heading", { level: 1, name: entry })).toBeTruthy()
  expect(within(views).getAllByRole("link").filter((l) => l.getAttribute("aria-current") === "page").map((l) => l.textContent!.replace(/\d+$/, ""))).toEqual([view])
})

test("an address that never was says so", async () => {
  await open("/nothing/here")
  expect(screen.getByText("There is no page here")).toBeTruthy()
  expect(lit()).toEqual([])
})

test("the head stays where it is while the view changes, and the view that comes puts its actions there", async () => {
  await open("/tools")
  const views = screen.getByRole("navigation", { name: "Tools views" }), title = screen.getByRole("heading", { level: 1 })
  expect(screen.getByRole("button", { name: "New tool" })).toBeTruthy()
  const skills = within(views).getByRole("link", { name: /Skills/ })
  skills.focus()
  fireEvent.click(skills); await settle()
  expect((await screen.findAllByRole("button", { name: "Add from skills.sh" })).length).toBeGreaterThan(0)
  expect(screen.queryByRole("button", { name: "New tool" })).toBeNull()
  expect(screen.getByRole("heading", { level: 1 })).toBe(title)
  expect(document.activeElement).toBe(skills)
})

test("the menu has its areas, and what is behind More on a phone is the rest of them", async () => {
  await open("/skills")
  expect(menu().getAllByRole("group").map((g) => [g.getAttribute("aria-label"), ...within(g).getAllByRole("link").map((l) => l.getAttribute("aria-label"))])).toEqual([
    ["Use", "Chat", "Comparison"], ["Build", "Models", "Prompting", "Tools", "Knowledge"], ["Run", "Requests", "Engine"]])
  const bar = within(screen.getAllByRole("navigation", { name: "Pages" })[1])
  expect(bar.getAllByRole("link").map((l) => l.textContent)).toEqual(["Overview", "Chat", "Requests", "Engine"])
  fireEvent.click(bar.getByRole("button", { name: "More pages, Tools is open" }))
  const more = within(screen.getByRole("dialog", { name: "More pages" }))
  expect(more.getAllByRole("region").map((r) => [r.getAttribute("aria-label"), ...within(r).getAllByRole("link").map((l) => l.getAttribute("href"))])).toEqual([["Use", "/compare"], ["Build", "/models", "/thinking", "/tools", "/notes"]])
  fireEvent.click(more.getByRole("link", { name: /^Models/ })); await settle()
  expect(screen.queryByRole("dialog")).toBeNull()
  expect(lit()).toEqual(["Models"])
})

const areaLink = (name: string) => menu().getByRole("link", { name })
test("the menu leads back to where one was in an area, and from within it to its first view", async () => {
  const { router, at } = await open("/tools/runs?name=web")
  expect(areaLink("Tools").getAttribute("href")).toBe("/tools")
  fireEvent.click(areaLink("Engine")); await settle()
  expect(at()).toBe("/engine")
  expect(areaLink("Tools").getAttribute("href")).toBe("/tools/runs?name=web")
  fireEvent.click(areaLink("Tools")); await settle()
  expect(at()).toBe("/tools/runs?name=web")
  fireEvent.click(areaLink("Tools")); await settle()
  expect(at()).toBe("/tools")
  // Back goes where the browser was, and an address that names a view always wins
  await act(async () => { await router.navigate(-1) }); expect(at()).toBe("/tools/runs?name=web")
  await act(async () => { await router.navigate("/tools/shared") }); expect(at()).toBe("/tools/shared")
})
test("a tab whose page was kept leads back to its filter; a click on the open tab takes it off", async () => {
  const { at } = await open("/tools/runs?name=web")
  const tab = (name: RegExp) => within(screen.getByRole("navigation", { name: "Tools views" })).getByRole("link", { name })
  fireEvent.click(tab(/Shared state/)); await settle()
  expect(at()).toBe("/tools/shared")
  fireEvent.click(tab(/Runs/)); await settle()
  expect(at()).toBe("/tools/runs?name=web")
  fireEvent.click(tab(/Runs/)); await settle()
  expect(at()).toBe("/tools/runs")
})
test("it is still known after a reload; what was only begun, or stands under no entry any more, is not", async () => {
  sessionStorage.setItem("basalt.places", JSON.stringify({ "/engine": "/engine/log?show=err", "/models": "/nowhere/else", "/notes": 7 }))
  const { router } = await open("/skills/new")
  expect(areaLink("Engine").getAttribute("href")).toBe("/engine/log?show=err")
  expect(areaLink("Models").getAttribute("href")).toBe("/models")
  expect(areaLink("Knowledge").getAttribute("href")).toBe("/notes")
  await act(async () => { await router.navigate("/") })
  expect(areaLink("Tools").getAttribute("href")).toBe("/skills")
})
test("whom the menu leads to something that is gone gets the list; whom a link leads there reads that it is gone", async () => {
  sessionStorage.setItem("basalt.places", JSON.stringify({ "/notes": "/knowledge/gone" }))
  const { at, router } = await open("/engine")
  fireEvent.click(areaLink("Knowledge"))
  await waitFor(() => expect(at()).toBe("/knowledge"), { timeout: 3000 })
  await act(async () => { await router.navigate("/knowledge/gone") })
  expect(await screen.findByText("There is no such source")).toBeTruthy()
  expect(at()).toBe("/knowledge/gone")
})

test("no link of the page leads through an address that has moved", async () => {
  const { MOVED } = await import("../routes"), src = `${import.meta.dir}/../..`, found: string[] = []
  for await (const f of new Glob("**/*.{ts,tsx}").scan(src)) {
    if (f.includes("__tests__") || f === "app/routes.tsx") continue
    const text = await Bun.file(`${src}/${f}`).text()
    for (const old of Object.keys(MOVED)) if (new RegExp(`["'\`#]${old}(?=["'\`/?])`).test(text)) found.push(`${f}: ${old}`)
  }
  expect(found).toEqual([])
})
