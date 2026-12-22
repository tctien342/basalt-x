/** The Settings panel against a fake /v1/engine/settings: what is drafted, sent, refused. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"

import type { EngineSetting } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { change, check, edits } from "@/lib/engineSettings"
import { Settings } from "../settings"

const base = { help: "What it does.", source: "engine" as const, hot: true, changed: false }
const list: EngineSetting[] = [
  { ...base, key: "spec", group: "draft", label: "Drafted tokens", type: "int", value: 3, default: 3, min: 0, max: 8, step: 1 },
  { ...base, key: "suffix-draft", group: "draft", label: "Suffix drafting", type: "bool", value: true, default: false, changed: true },
  { ...base, key: "cpu-decoded-mib", group: "cpu", label: "Decoded expert copy", type: "int", value: 4096, default: 4096, min: 0, max: 32768, unit: "MiB", note: "3,100 of 4,096 MiB, 81% hits" },
  { ...base, key: "ctx", group: "cache", label: "Context", type: "int", value: 524288, default: 524288, hot: false },
]

const realFetch = globalThis.fetch
let posted: unknown[] = [], reply: () => Response, read: () => Response
beforeEach(() => {
  posted = []
  read = () => Response.json({ settings: list })
  reply = () => Response.json({ applied: [], settings: list })
  globalThis.fetch = (async (_url: string, init?: RequestInit) => {
    if (init?.method !== "POST") return read()
    posted.push(JSON.parse(String(init.body)))
    return reply()
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

const tick = () => act(() => new Promise((r) => setTimeout(r, 5)))
const show = async () => { render(<TooltipProvider><Settings live /></TooltipProvider>); await tick() }
const click = async (name: string) => { await act(async () => { fireEvent.click(screen.getByRole("button", { name })) }) }
const type = (name: RegExp | string, value: string) => fireEvent.change(screen.getByRole("textbox", { name }), { target: { value } })
const pending = () => screen.queryByRole("group", { name: "Changes not applied" })

test("values are checked and compared with what runs", () => {
  expect(check(list[0], "9")).toEqual({ error: "a whole number from 0 to 8" })
  expect(check(list[0], "1.5")).toEqual({ error: "a whole number from 0 to 8" })
  expect(check(list[0], "")).toEqual({ error: "a whole number from 0 to 8" })
  expect(edits(list, { spec: "3", ctx: "1", "suffix-draft": null }).map(change)).toEqual(["On → default (Off)"])
})

test("edits are collected, shown old to new, and sent together; reset sends null", async () => {
  await show()
  expect(screen.getByText("3,100 of 4,096 MiB, 81% hits")).toBeTruthy()
  expect(screen.getByText("Needs a restart")).toBeTruthy()
  expect(pending()).toBeNull()
  type("Drafted tokens", "2")
  await click("Reset Suffix drafting to default")
  expect(within(pending()!).getByText("3 → 2")).toBeTruthy()
  expect(within(pending()!).getByText("On → default (Off)")).toBeTruthy()
  expect(posted).toEqual([])
  await click("Apply")
  expect(posted).toEqual([{ set: { spec: 2, "suffix-draft": null } }])
  expect(pending()).toBeNull()
})

test("a wrong value cannot be applied, and Discard drops the edits", async () => {
  await show()
  type("Drafted tokens", "99")
  expect(screen.getByRole("alert").textContent).toBe("Enter a whole number from 0 to 8.")
  expect((screen.getByRole("button", { name: "Apply" }) as HTMLButtonElement).disabled).toBe(true)
  await click("Discard")
  expect((screen.getByRole("textbox", { name: "Drafted tokens" }) as HTMLInputElement).value).toBe("3")
})

test("a refusal appears beside its setting and keeps the edit", async () => {
  reply = () => Response.json({ errors: { spec: "more than was captured" } }, { status: 400 })
  await show()
  type("Drafted tokens", "7")
  await click("Apply")
  const row = screen.getByRole("textbox", { name: "Drafted tokens" }).closest("li")!
  expect(within(row).getByRole("alert").textContent).toBe("more than was captured")
  expect(within(pending()!).getByText("3 → 7")).toBeTruthy()
  await click("Discard")
})

test("a server without the route is named, not failed", async () => {
  read = () => Response.json({ error: { message: "not found" } }, { status: 404 })
  await show()
  await tick()
  expect(screen.getByText("This server cannot change settings while it runs")).toBeTruthy()
})
