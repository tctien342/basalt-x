/** A server whose sources cannot be looked up in: the knowledge view is as it was. A file of its own, as feeds are kept between tests. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "@/features/models"
import SourcesPage from "@/features/knowledge"
import SkillsPage from "@/features/models/SkillsPage"
import type { SourceDetail } from "../domain"

const NOW = Date.now() / 1000
const source = (over: Partial<SourceDetail> = {}): SourceDetail => ({
  id: "gdb", name: "GDB manual", kind: "link", link: "https://gdb.example/doc", how: "its links", licence: null, commit: null, every_h: 24, pages: 2, chars: 4000, version: 2, changed: NOW - 7200, note: "", created: NOW - 9000,
  state: "idle", progress: null, last: { at: NOW - 3600, ok: true }, next: NOW + 82_800, checks: [], versions: [], subject: "GDB", learn: null, learnt: null, writing: null, page_list: [], pack: { seconds: null, job: null, why: null },
  index: { state: "ready", passages: 40, vectors: 40, at: NOW, error: null }, about: "", trainable: true, why_not: null, origin_note: null, looked_up_by: ["m-coder"], ...over,
})
let writes: { path: string; body: any }[], reads: Record<string, unknown>, answers: Record<string, [unknown, number?]>
const real = globalThis.fetch
beforeEach(() => {
  writes = []; reads = {}; answers = {}
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status })
    if (init.method === "POST") { writes.push({ path, body: JSON.parse(String(init.body)) }); return json(...((answers[path] ?? [{}]) as [unknown, number?])) }
    return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
function open(path: string, sources: SourceDetail[]) {
  reads["/v1/knowledge"] = { available: true, reason: null, sources, files: [".md"], languages: { en: "English" }, trained: ["en"], who: {} }
  for (const s of sources) reads[`/v1/knowledge/sources/${s.id}`] = s
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/knowledge/:id?", element: <SourcesPage /> }, { path: "/skills/:id?", element: <SkillsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }

it("is as before on a server that looks nothing up", async () => {
  const { index: _, about: _a, trainable: _t, why_not: _w, origin_note: _o, looked_up_by: _l, ...old } = source()
  open("/knowledge/gdb", [old as SourceDetail])
  expect(await screen.findByRole("navigation", { name: "From the source to its use" })).toBeTruthy()
  for (const name of ["Look up", "Try a search", "Pack"]) expect(screen.queryByRole("heading", { name })).toBeNull()
  cleanup()
  open("/knowledge", [old as SourceDetail])
  expect(await screen.findByRole("img", { name: /^Stage \d of \d$/ })).toBeTruthy()
  await waitFor(() => expect((screen.getByRole("button", { name: "Add source" }) as HTMLButtonElement).disabled).toBe(false))
  await click(screen.getByRole("button", { name: "Add source" }))
  expect(screen.queryByText(/Text by Claude/)).toBeNull()
})
