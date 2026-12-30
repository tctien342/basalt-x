import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "@/features/models"
import { replyTo, SOURCE, templatesServer } from "../../../../dev/templates-server"
import { optionsOf, pickOption } from "../../../test-select"
import { draftOf, keepDraft } from "../drafts"
import { clearRun } from "../runs"
import TemplatesPage from ".."

const real = globalThis.fetch, media = window.matchMedia
let server: ReturnType<typeof templatesServer>, sent: { method: string; path: string; body: any }[], older: boolean, supported: boolean, aliases: any[]
const alias = (name: string, defaults: object = {}, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, defaults, ...over })
beforeEach(() => {
  // a phone: one part at a time and the plain editor
  window.matchMedia = ((q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} })) as never
  sent = []; older = false; supported = true
  aliases = [alias("m-base", {}, { protected: "a base alias" }), alias("m-coder", { chat_template: "short-effort", temperature: 0.6 }), alias("m-writer")]
  server = templatesServer(() => aliases)
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}, method = init.method ?? "GET", json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (path === "/api/state/stream") return new Promise(() => {})
    if (method !== "GET" && path !== "/v1/lora/aliases/validate") sent.push({ method, path, body })
    if (path.startsWith("/v1/chat-templates")) {
      if (older) return json({}, 404)
      const got = server.answer(method, path, body)
      return json(path === "/v1/chat-templates" ? { ...(got.body as object), supported } : got.body, got.status)
    }
    if (path === "/v1/models") return json({ data: [{ id: "m-base", reasoning: { supported_efforts: ["max", "low", "none"], default_effort: "max" } }, { id: "m-coder" }] })
    if (path === "/v1/lora/aliases") return json({ base: "m-base", aliases })
    if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
    if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
    if (path === "/v1/skills") return json({ skills: [] })
    if (method === "POST" && path.startsWith("/v1/lora/aliases/")) { const a = aliases.find((x) => path.endsWith(x.name)); Object.assign(a, body); return json({ alias: a }) }
    if (path === "/v1/chat/completions") return new Response(replyTo(body).map((x) => `data: ${JSON.stringify(x)}\n\n`).join(""))
    return json({}, 404)
  }) as typeof fetch
})
afterEach(async () => { await act(async () => clearRun()); cleanup(); localStorage.clear(); for (const id of ["short-effort", "no-line-end"]) keepDraft(id, null); globalThis.fetch = real; window.matchMedia = media })

function open(at: string) {
  const router = createMemoryRouter([{ path: "/templates/:id?", element: <TemplatesPage /> }, { path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/other", element: <p>Elsewhere</p> }], { initialEntries: [at] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const type = async (el: Element, value: string) => { await act(async () => { fireEvent.change(el, { target: { value } }) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const writes = () => sent.filter((s) => ["PUT", "DELETE"].includes(s.method) || s.path.includes("/lora/"))
const text = async () => (await screen.findByRole("textbox", { name: "The template" })) as HTMLTextAreaElement
const saved = (id: string) => server.source(id)

test("a server without the routes and a model without a template: the page says so", async () => {
  older = true
  open("/templates")
  expect(await screen.findByText("This server has no templates to edit")).toBeTruthy()
  cleanup(); older = false; supported = false
  open("/templates")
  expect(await screen.findByText("This model has no template to edit")).toBeTruthy()
})

test("the library has the original first, then each with its state and its users", async () => {
  open("/templates")
  const items = (await screen.findAllByRole("listitem")).map((x) => x.textContent ?? "")
  expect(items[0]).toContain("Original"); expect(items[0]).toContain("Read only")
  expect(items.find((x) => x.startsWith("Shorter"))).toContain("Used by m-coder")
  expect(items.find((x) => x.startsWith("Without"))).toContain("Cannot be used")
})

test("the original cannot be changed; a copy gets a free id and opens", async () => {
  const router = open("/templates/original")
  const area = (await screen.findByRole("textbox", { name: "The original template" })) as HTMLTextAreaElement
  await type(area, "changed")
  expect(writes()).toHaveLength(0)
  await click(button("Make a copy"))
  await click(button("Create template"))
  expect(await screen.findByText("Give it a name: the lists show it.")).toBeTruthy()
  await type(screen.getByRole("textbox", { name: "Name" }), "Short effort")
  await click(button("Create template"))
  await waitFor(() => expect(router.state.location.pathname).toBe("/templates/short-effort-2"))
  expect(writes()[0]).toMatchObject({ method: "PUT", path: "/v1/chat-templates/short-effort-2", body: { name: "Short effort", source: SOURCE, rev: null } })
})

test("a draft outlives the page, a save sends it with its version and a note", async () => {
  open("/templates/short-effort")
  await type(await text(), `${SOURCE}{# mine #}`)
  expect(await screen.findByText("Unsaved changes")).toBeTruthy()
  cleanup()                                                                  // as after a crash
  open("/templates/short-effort")
  expect((await text()).value).toEndWith("{# mine #}")
  await type(screen.getByRole("textbox", { name: "Note for this version" }), "A remark")
  const area = await text()
  await click(button("Save template"))
  await waitFor(() => expect(writes()).toHaveLength(1))
  expect(writes()[0].body).toMatchObject({ rev: 2, note: "A remark", source: `${SOURCE}{# mine #}` })
  await waitFor(() => expect(draftOf("short-effort")).toBeUndefined())
  await waitFor(() => expect(screen.queryByText("Unsaved changes")).toBeNull())
  // the editor is still the same one, so its undo is too
  expect(await text()).toBe(area)
  expect(area.value).toEndWith("{# mine #}")
})

test("leaving with unsaved text asks, and the text can stay for later", async () => {
  const router = open("/templates/short-effort")
  await type(await text(), "{{ 1 }}")
  await act(async () => { await router.navigate("/other") })
  await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Leave, keep the text" }))
  expect(await screen.findByText("Elsewhere")).toBeTruthy()
  expect(draftOf("short-effort")?.source).toBe("{{ 1 }}")
})

test("one that was saved elsewhere: both texts are shown, and mine can go over it", async () => {
  open("/templates/no-line-end")
  await type(await text(), `${SOURCE}{# mine #}`)
  server.save("no-line-end", { name: "Without the line end", about: "", source: `{# theirs #}${SOURCE}` })
  await click(button("Save template"))
  const dialog = await screen.findByRole("dialog")
  await waitFor(() => { expect(dialog.textContent).toContain("{# mine #}"); expect(dialog.textContent).toContain("{# theirs #}") })
  expect(draftOf("no-line-end")?.source).toContain("mine")
  await click(within(dialog).getByRole("button", { name: "Save mine as the newest" }))
  await waitFor(() => expect(saved("no-line-end")).toBe(`${SOURCE}{# mine #}`))
  expect(writes().map((w) => w.body.rev)).toEqual([1, 2])
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
})

test("one in use with a text that a check stops is not saved, and the checks say why", async () => {
  open("/templates/short-effort")
  await type(await text(), server.source("no-line-end"))
  await click(button("Save template"))
  expect((await screen.findByText(/^Not saved: m-coder uses it/)).textContent).toContain("The thinking opens as the server expects")
  expect((await screen.findAllByText("Stops it")).length).toBeGreaterThan(0)
  expect(saved("short-effort")).not.toBe(server.source("no-line-end"))
})

test("a check says what was expected and what came, and goes to the line", async () => {
  open("/templates/no-line-end?side=checks")
  const list = await screen.findByRole("list", { name: "Checks that found something" })
  expect(within(list).getAllByLabelText("Expected")[0].textContent).toContain("↵")
  await click(within(list).getAllByRole("button", { name: /^Go to line/ })[0])
  expect(await text()).toBeTruthy()
})

test("the preview renders the text on screen, and a sample, its settings and an alias go along", async () => {
  open("/templates/short-effort?side=preview")
  await screen.findByText(/^28 tokens\./)
  await click(screen.getByRole("switch", { name: "Thinking" }))
  await waitFor(() => expect(sent.filter((s) => s.path.endsWith("/render")).at(-1)!.body.settings.thinking).toBe(false))
  await pickOption(screen.getByRole("combobox", { name: "As the server sends it" }), "m-writer")
  await waitFor(() => expect(sent.filter((s) => s.path.endsWith("/render")).at(-1)!.body).toMatchObject({ server_parts: true, alias: "m-writer", source: saved("short-effort") }))
  await act(async () => { await pickOption(screen.getByRole("combobox", { name: "Conversation" }), "own") })
  await waitFor(() => expect(sent.filter((s) => s.path.endsWith("/render")).at(-1)!.body.request.messages[1].content).toBe("How long does rice take?"))
  await pickOption(screen.getByRole("combobox", { name: "Conversation" }), "plain")
  await pickOption(screen.getByRole("combobox", { name: "As the server sends it" }), "")
})

test("a version is compared and comes back as a new one", async () => {
  open("/templates/short-effort?side=versions")
  await screen.findByRole("list", { name: "Versions, newest first" })
  await waitFor(() => expect(screen.getByLabelText("What differs between the two").textContent).toContain("Think it through first."))
  await click(button("Restore version 1"))
  await waitFor(() => expect(writes()).toHaveLength(1))
  expect(writes()[0].body).toMatchObject({ rev: 2, source: SOURCE, note: "Version 1 again" })
  expect(await screen.findByText("Version 3")).toBeTruthy()
})

test("an alias gets it with a switch and loses only it; one that is stopped cannot be given", async () => {
  open("/templates/short-effort?side=use")
  await click(await screen.findByRole("button", { name: "Back to the original" }))
  await waitFor(() => expect(writes()[0]).toMatchObject({ path: "/v1/lora/aliases/m-coder", body: { defaults: { temperature: 0.6 } } }))
  expect(writes()[0].body.defaults.chat_template).toBeUndefined()
  await click(await screen.findByRole("switch", { name: "Shorter words for the effort for m-writer" }))
  await waitFor(() => expect(aliases[2].defaults).toEqual({ chat_template: "short-effort" }))
  expect(screen.queryByRole("switch", { name: /m-base/ })).toBeNull()
  cleanup()
  open("/templates/no-line-end?side=use")
  expect(((await screen.findByRole("switch", { name: "Without the line end for m-writer" })) as HTMLButtonElement).disabled).toBe(true)
})

test("one in use is taken from its aliases before it is deleted", async () => {
  const router = open("/templates/short-effort")
  await text()
  await act(async () => { fireEvent.keyDown(button("More actions"), { key: "Enter" }) })
  await click(await screen.findByRole("menuitem", { name: "Delete template" }))
  await click(within(await screen.findByRole("alertdialog").catch(() => screen.findByRole("dialog"))).getByRole("button", { name: "Take it back and delete" }))
  await waitFor(() => expect(router.state.location.pathname).toBe("/templates"))
  expect(writes().map((s) => s.method)).toEqual(["POST", "DELETE"])
  expect(aliases[1].defaults).toEqual({ temperature: 0.6 })
})

test("a try asks the original and the unsaved text, shows both, and saves nothing", async () => {
  open("/templates/short-effort")
  await type(await text(), `${SOURCE}{# mine #}`)
  await click(screen.getByRole("tab", { name: /Try/ }))
  await waitFor(() => expect(button("Ask both").disabled).toBe(false))
  await click(button("Ask both"))
  await waitFor(() => expect(screen.getAllByText("Finished")).toHaveLength(2))
  const asked = sent.filter((s) => s.path === "/v1/chat/completions").map((s) => s.body)
  expect(asked.map((b) => b.chat_template ?? b.chat_template_source)).toEqual(["original", `${SOURCE}{# mine #}`])
  expect(asked[0].model).toBe("m-coder")
  expect(screen.getByRole("row", { name: /^Tokens of the prompt/ }).textContent).toContain("4831")
  expect(writes()).toHaveLength(0)
})

test("the docs open at what a check is about, and an example becomes a template", async () => {
  open("/templates/no-line-end?side=checks")
  await click((await screen.findAllByRole("button", { name: "How to mend it" }))[1])
  const docs = await screen.findByRole("region", { name: "Docs" })
  expect(within(docs).getByRole("region", { name: "The thinking" }).className).toContain("border-l-ember")
  expect(within(docs).getAllByRole("button", { name: "New template from this" })).toHaveLength(1)      // a part of a template is none to begin with
  await click(within(docs).getAllByRole("button", { name: "New template from this" }).at(-1)!)
  expect((screen.getByRole("combobox", { name: "Begin with" })).textContent).toContain("The example")
})

test("the alias form offers them, the stopped one greyed, and saves the choice beside the other defaults", async () => {
  open("/models/aliases/m-coder")
  await click(await screen.findByRole("tab", { name: "Model" }))
  const select = await screen.findByRole("combobox", { name: "Chat template" })
  expect((await optionsOf(select)).map((o) => [o.value, o.disabled])).toEqual([["", false], ["no-line-end", true], ["short-effort", false]].sort((a, b) => [...server.all.keys()].indexOf(a[0] as string) - [...server.all.keys()].indexOf(b[0] as string)))
  await pickOption(select, "")
  await click(button("Save alias"))
  await waitFor(() => expect(writes().at(-1)).toMatchObject({ path: "/v1/lora/aliases/m-coder", body: { defaults: { temperature: 0.6 } } }))
  expect(writes().at(-1)!.body.defaults.chat_template).toBeUndefined()
})
