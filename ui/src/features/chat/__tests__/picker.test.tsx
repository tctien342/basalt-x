// The model list of the composer: every model with its avatar (lib/avatar.ts).
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Composer } from "../composer"
import { modelLooks } from "../store"
import { threads } from "../threads"

const realFetch = globalThis.fetch, realMedia = globalThis.matchMedia
const ROWS = [{ id: "fam" }, { id: "fam-code", adapters: [], avatar: "sprout/pink" }, { id: "fam-code:looped", adapters: [], avatar: "sprout/pink" }, { id: "fam-writer", adapters: ["w"] }]
beforeEach(() => {
  localStorage.clear()
  globalThis.fetch = (async (url: string) => new Response(JSON.stringify(url === "/v1/models" ? { data: ROWS } : {}), { status: url === "/v1/models" ? 200 : 404 })) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch; globalThis.matchMedia = realMedia })
const lookIn = (el: Element) => el.querySelector("[data-look]")?.getAttribute("data-look")

for (const bare of [false, true]) test(`the button and every row show it${bare ? ", in the quick chat too" : ""}`, async () => {
  threads.fresh()
  render(<EngineProvider><TooltipProvider><Composer bare={bare} /></TooltipProvider></EngineProvider>)
  const want = modelLooks(ROWS.map(({ id, adapters, avatar }) => ({ id, alias: !!adapters, avatar })))
  const button = await screen.findByRole("button", { name: /^Model: / })
  await waitFor(() => expect(lookIn(button)).toBe(want.get("fam")!))
  await act(async () => { fireEvent.click(button) })
  const rows = await screen.findAllByRole("option")
  expect(rows.map(lookIn)).toEqual([want.get("fam"), "sprout/pink", "sprout/pink", want.get("fam-writer")])
  // the rows are stills; decoration does not come into a name
  await waitFor(() => expect(rows.every((r) => r.querySelector('[data-look] > img[alt=""]'))).toBe(true))
  expect(screen.getByRole("option", { name: "fam-writer" })).toBeTruthy()
})

test("with reduced motion the button has a still too", async () => {
  globalThis.matchMedia = ((q: string) => ({ matches: q.includes("reduced-motion"), addEventListener() {}, removeEventListener() {} })) as any
  threads.fresh()
  render(<EngineProvider><TooltipProvider><Composer /></TooltipProvider></EngineProvider>)
  const button = await screen.findByRole("button", { name: /^Model: / })
  await waitFor(() => expect(button.querySelector('[data-look] > img[alt=""]')).toBeTruthy())
})
