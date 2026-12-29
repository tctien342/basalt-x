/** The Skill studio against a made-up server: what a save and a try send, and that no text is lost. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"
import { EditorView } from "@codemirror/view"

import { EngineProvider } from "@/app/engine"
import { Toaster } from "@/components/ui/toast"
import { TooltipProvider } from "@/components/ui/tooltip"
import { SkillStudio } from "../SkillStudio"
import { openPage } from "@/features/script/open"
import { withText } from "../skillDraft"
import type { AliasesData, SkillsData } from "../domain"

const real = globalThis.fetch
const own = { id: "report", name: "report", description: "Use it.", source: { own: true }, rev: 1, run: "system" as const, body: "text\n", texts: { "scripts/a.py": "print(1)\n" } }
const aliases = { base: "m", aliases: [{ name: "m-coder", display: "", skills: [{ id: "other", force: true }] }] } as unknown as AliasesData
let sent: { path: string; body: any }[], newest: typeof own
beforeEach(() => {
  sent = []; newest = own
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : undefined, say = (got: unknown, status = 200) => new Response(JSON.stringify(got), { status })
    if (path === "/v1/skills/tokens") return say({ body: 5, line: 3 })
    if (body) sent.push({ path, body })
    if (path === "/v1/skills/report") return say(newest)
    if (path === "/v1/skills/report/save") return body.rev === newest.rev ? say({ skill: (newest = { ...own, ...body, texts: body.files, rev: newest.rev + 1 }) }) : say({ error: "changed", skill: newest }, 409)
    if (path === "/v1/skills/own") return say({ errors: { name: "there is a skill with this name already" }, error: "name" }, 400)
    if (path === "/v1/skills/try") return say({ ok: false, exit: 3, output: "part\n", errors: "why\n", error: "exit code 3", ms: 12, cut: 0 })
    if (path === "/v1/lora/aliases/m-coder") return say({ alias: {} })
    return say({}, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

function open(id: string, skills: SkillsData["skills"] = [{ ...own, users: [] }]) {
  const router = createMemoryRouter([{ path: "/models/skills/:name", element: <SkillStudio id={id} data={{ skills, user: "basalt-tools", kinds: { sandbox: null, system: null } }} aliases={aliases} onChange={() => {}} /> }, { path: "*", element: <p>elsewhere</p> }], { initialEntries: [`/models/skills/${id}`] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider><Toaster /></TooltipProvider>)
  return router
}
const click = async (name: string | RegExp, role = "button") => { await act(async () => { fireEvent.click(screen.getByRole(role, { name })) }) }
const type = (label: string | RegExp, value: string) => fireEvent.change(screen.getByRole("textbox", { name: label }), { target: { value } })
const description = async () => (await screen.findByRole("textbox", { name: "Description" })) as HTMLTextAreaElement

test("a save sends all of the skill with the version it was made from, and one saved elsewhere is not overwritten", async () => {
  open("report")
  await description()
  expect((screen.getByRole("button", { name: "Save skill" }) as HTMLButtonElement).disabled).toBe(true)
  newest = { ...own, rev: 2, description: "Theirs." }
  type("Description", "Mine.")
  await click("Save skill")
  await screen.findByText("Saved somewhere else in the meantime")
  expect(sent.at(-1)!.body).toEqual({ name: "report", description: "Mine.", body: "text\n", files: { "scripts/a.py": "print(1)\n" }, run: "system", timeout_s: null, memory_mib: null, cpus: null, env: [], async: false, rev: 1 })
  expect((await description()).value).toBe("Mine.")
  await click("Save mine as the next version")
  await screen.findByText("Saved.", { exact: true })
  expect(sent.at(-1)!.body).toMatchObject({ description: "Mine.", rev: 2 })
})

test("the template is made by one button, and what the server refuses is said at its field with the text kept", async () => {
  open("new", [])
  await click("Create skill")
  await screen.findByText("there is a skill with this name already")
  expect(sent[0].body).toMatchObject({ name: "text-stats", run: "sandbox", files: { "scripts/stats.py": expect.any(String) } })
  expect(screen.getByRole("textbox", { name: "Name" }).getAttribute("aria-invalid")).toBe("true")
  type("Name", "other-name")
  expect(screen.queryByText("there is a skill with this name already")).toBeNull()
})

test("a try runs the files as they are on the page and saves nothing", async () => {
  open("report")
  await description()
  await click("scripts/a.py")
  // the real editor, once it has loaded
  const editor = await waitFor(() => { const at = EditorView.findFromDOM(document.querySelector<HTMLElement>(".cm-editor")!); expect(at?.contentDOM.getAttribute("aria-label")).toBe("scripts/a.py"); return at! })
  await act(async () => { editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: "print(2)\n" } }) })
  await click("SKILL.md")
  expect(editor.state.doc.toString()).toBe("text\n")
  await click("scripts/a.py")
  expect(editor.state.doc.toString()).toBe("print(2)\n")
  await click("Use in the try")
  expect((screen.getByRole("textbox", { name: "Command" }) as HTMLInputElement).value).toBe("python scripts/a.py ")
  type("Command", "python3 scripts/a.py")
  await click("Try it")
  await screen.findByText(/Failed, exit code 3/)
  expect(sent.at(-1)).toEqual({ path: "/v1/skills/try", body: expect.objectContaining({ command: "python3 scripts/a.py", files: { "scripts/a.py": "print(2)\n" } }) })
  expect(sent.map((s) => s.path)).not.toContain("/v1/skills/report/save")
  expect(screen.getByText("part", { exact: false })).toBeTruthy()
})

test("a deleted file comes back, an alias keeps its other skills, and leaving with changes asks", async () => {
  const router = open("report")
  await description()
  await click("scripts/a.py")
  await click("Delete file")
  expect(screen.queryByRole("button", { name: "scripts/a.py" })).toBeNull()
  await click("Undo")
  expect(screen.getByRole("button", { name: "scripts/a.py" })).toBeTruthy()
  await click("Give the skill to m-coder", "switch")
  expect(sent.at(-1)).toEqual({ path: "/v1/lora/aliases/m-coder", body: { skills: [{ id: "other", force: true }, "report"] } })
  type("Description", "Changed.")
  await act(async () => { void router.navigate("/elsewhere") })
  await waitFor(() => expect(screen.getByRole("dialog").textContent).toContain("Leave without saving?"))
})

test("a fetched skill is not edited here", async () => {
  newest = { ...own, source: {} as { own: true } }
  open("report")
  await screen.findByText("This skill was fetched")
  expect(screen.queryByRole("textbox", { name: "Description" })).toBeNull()
})

test("a change of the assistant's is shown line by line, cannot be saved before it is taken, and goes back with Undo", async () => {
  open("report")
  await description()
  const at = () => openPage()!.skill!
  await act(async () => { at().change(withText(at().draft, "scripts/a.py", "print(2)\n")) })
  await act(async () => { at().change({ ...at().draft, description: "Better." }) })          // two calls, one change to read
  expect(at().waits).toBe(true)
  expect(screen.getByLabelText("scripts/a.py: what changed").textContent).toContain("+ print(2)")
  expect(screen.getByLabelText("Description: what changed").textContent).toContain("+ Better.")
  expect((screen.getByRole("button", { name: "Save skill" }) as HTMLButtonElement).disabled).toBe(true)
  await click("Undo")
  expect((await description()).value).toBe("Use it.")
  await act(async () => { at().change({ ...at().draft, description: "Better." }) })
  await click("Accept")
  await click("Save skill")
  await screen.findByText("Saved.", { exact: true })
  expect(sent.at(-1)!.body.description).toBe("Better.")
})

test("the first draft of a new skill stands in the studio itself, and a try of the assistant's is shown", async () => {
  open("new", [])
  const at = () => openPage()!.skill!
  await act(async () => { at().change({ ...at().draft, name: "sales", run: "net" }) })
  screen.getByText("Written by the assistant")
  expect((screen.getByRole("textbox", { name: "Name" }) as HTMLInputElement).value).toBe("sales")
  await act(async () => { at().showTry(at().draft, "python x.py", { ok: false, exit: 2, output: "", errors: "no x.py", error: "exit code 2", ms: 5, cut: 0 }) })
  await screen.findByText(/Failed, exit code 2/)
  expect(at().tried?.command).toBe("python x.py")
  expect((screen.getByRole("textbox", { name: "Command" }) as HTMLInputElement).value).toBe("python x.py")
})
