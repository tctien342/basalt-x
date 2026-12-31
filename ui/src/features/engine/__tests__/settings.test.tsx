/** The Settings view against a fake /v1/engine/settings: groups, search, and what is drafted, sent, refused. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"
import { MemoryRouter, useLocation } from "react-router"

import type { EngineSetting } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { change, check, edits, inLargerUnit, shown } from "@/lib/engineSettings"
import { pickOption } from "@/test-select"
import { guardedText, Settings } from "../settings"

const base = { help: "What it does.", source: "engine" as const, hot: true, changed: false }
const cache: EngineSetting = { ...base, key: "conversation-cache-mib", group: "cache", label: "x", type: "int", value: 32768, default: 32768, min: 512, max: 114688, step: 512, unit: "MiB", note: "3838 MiB in use" }
const list: EngineSetting[] = [
  { ...base, key: "mtp-max-t", group: "draft", label: "x", type: "int", value: 3, default: 3, min: 2, max: 8, step: 1 },
  { ...base, key: "suffix-draft", group: "draft", label: "x", type: "int", value: 5, default: 3, min: 0, max: 32, changed: true },
  cache,
  { ...base, key: "max-context", group: "cache", label: "max-context", type: "int", value: 524288, default: 524288, hot: false },
  { ...base, key: "exp", group: "prompt", label: "exp", type: "choice", value: "stage_cells=8192,brand_new=3", default: "", hot: false },
  { ...base, key: "newer-flag", group: "cpu", label: "newer-flag", type: "int", value: 7, default: 7, hot: false },
]

const realFetch = globalThis.fetch
let posted: unknown[] = [], reply: () => Response | Promise<Response>, read: () => Response
beforeEach(() => {
  posted = []
  read = () => Response.json({ settings: list })
  reply = () => Response.json({ applied: [], settings: list })
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    if (url.includes("/v1/engine/secrets")) return Response.json({ "hf-token": { set: true, hint: "…abcd", user_ok: true } })
    if (!url.includes("/v1/engine/settings")) return Response.json({ error: { message: "not found" } }, { status: 404 })
    if (init?.method !== "POST") return read()
    posted.push(JSON.parse(String(init.body)))
    return reply()
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

let address = ""
const Address = () => { address = useLocation().search; return null }
const tick = () => act(() => new Promise((r) => setTimeout(r, 5)))
const show = async (at = "/engine/settings") => { render(<MemoryRouter initialEntries={[at]}><TooltipProvider><Settings frame={null} live /><Address /></TooltipProvider></MemoryRouter>); await tick() }
const click = async (name: string | RegExp) => { await act(async () => { fireEvent.click(screen.getByRole("button", { name })) }) }
const type = (name: RegExp | string, value: string) => fireEvent.change(screen.getByRole("textbox", { name }), { target: { value } })
const pending = () => screen.queryByRole("group", { name: "Changes not applied" })
const box = (name: string) => screen.getByRole("textbox", { name }) as HTMLInputElement

test("values are checked, compared with what runs, and said in the units people read", () => {
  expect(check(list[0], "9")).toEqual({ error: "a whole number from 2 to 8" })
  expect(check(list[0], "")).toEqual({ error: "a whole number from 2 to 8" })
  expect(edits(list, { "mtp-max-t": "3", "max-context": "1", "suffix-draft": null }).map(change)).toEqual(["5 → default (3)"])
  expect(inLargerUnit(cache)).toMatchObject({ value: 32, default: 32, min: 0.5, max: 112, step: 0.5, unit: "GiB", per: 1024 })
  expect([shown(cache, 32768), shown(cache, 640), shown({ ...cache, unit: "s" }, 600), shown({ ...cache, unit: "windows" }, 1), shown({ ...cache, unit: "%" }, 15)])
    .toEqual(["32 GiB", "640 MiB", "10 min", "1 window", "15%"])
})

test("who makes quick decisions is chosen by name", async () => {
  const names = ["built-in", "assistant", "judge"]
  const who: EngineSetting = { ...base, key: "decision-alias", group: "cpu", label: "x", type: "choice", value: "built-in", default: "built-in", choices: names, source: "bridge" }
  read = () => Response.json({ settings: [who] })
  await show("/engine/settings?open=speed")
  const pick = screen.getByRole("combobox", { name: "Who makes quick decisions" })
  expect(pick.textContent).toBe("Built in")
  await pickOption(pick, "judge")
  expect(pending()?.textContent).toContain("built-in → judge")
  await click("Apply")
  expect(posted).toEqual([{ set: { "decision-alias": "judge" } }])
})

test("the loop guard has a group of its own, and says what it did", async () => {
  const guard: EngineSetting = { ...base, key: "loop-guard-mode", group: "loop-guard", label: "x", type: "choice", value: "observe", default: "full", changed: true, choices: ["full", "observe", "off"], source: "bridge", did: { thinking: 3, answers: 1, calls: 0 } }
  read = () => Response.json({ settings: [guard] })
  await show("/engine/settings?open=loopguard")
  const group = within(screen.getByRole("region", { name: "Loop guard" })), pick = group.getByRole("combobox", { name: "Loop guard mode" })
  expect(pick.textContent).toBe("Watch only")
  expect(group.getByText("Not default")).toBeTruthy()
  expect(group.getByText("Since the server started, it closed the thinking 3 times, ended 1 reply.")).toBeTruthy()
  await pickOption(pick, "off")
  await click("Apply")
  expect(posted).toEqual([{ set: { "loop-guard-mode": "off" } }])
  expect(guardedText({ thinking: 0, answers: 0, calls: 0 })).toBe("Since the server started, it has not stepped in.")
  expect(guardedText({ thinking: 1, answers: 2, calls: 5 })).toBe("Since the server started, it closed the thinking once, ended 2 replies, dropped 5 calls that repeated themselves.")
})

test("what a knowledge search compares and what the model gets of it", async () => {
  const k = (key: string, value: number, max: number): EngineSetting => ({ ...base, key, group: "knowledge", label: "x", type: "int", value, default: value, min: 1, max, step: 1, source: "bridge" })
  read = () => Response.json({ settings: [k("knowledge-candidates", 10, 50), k("knowledge-passages", 5, 10)] })
  await show()
  await click(/^Knowledge Best 5 of 10 compared/)
  type("Passages compared", "51")
  expect(screen.getByRole("alert").textContent).toBe("Enter a whole number from 1 to 50.")
  type("Passages compared", "5")
  const after = [k("knowledge-candidates", 5, 50), k("knowledge-passages", 5, 10)]
  reply = () => Response.json({ applied: ["knowledge-candidates"], settings: after }); read = () => Response.json({ settings: after })
  await click("Apply")
  expect(posted).toEqual([{ set: { "knowledge-candidates": 5 } }])
  await tick()
  expect(screen.getByRole("button", { name: /^Knowledge The first 5 found, not compared/ })).toBeTruthy()
})

test("groups are folded to their state, and the address remembers what is open", async () => {
  await show()
  expect(screen.getByRole("button", { name: /Conversations and memory 32 GiB RAM/ }).getAttribute("aria-expanded")).toBe("false")
  expect(screen.getByRole("button", { name: /Access Token set for Hugging Face/ })).toBeTruthy()
  expect(screen.queryByRole("textbox")).toBeNull()
  await click(/Conversations and memory/)
  expect(box("Conversation cache in RAM").value).toBe("32")
  expect(screen.getByText("Default 32 GiB · 3.75 GiB in use")).toBeTruthy()
  await click(/Writing answers/)
  expect(address).toBe("?open=conversations%2Cwriting")
  await click(/Conversations and memory/)
  expect(address).toBe("?open=writing")
})

test("a link opens a group; an unknown field and an unknown switch are shown, not lost", async () => {
  await show("/engine/settings?open=reading,cards")
  expect(within(screen.getByRole("list", { name: "Extra switches" })).getAllByRole("listitem").map((x) => x.textContent)).toEqual([
    expect.stringContaining("Step of the reading buffers8,192 tokens"), expect.stringContaining("brand_new3This console does not know this switch."),
  ])
  expect(within(screen.getByRole("list", { name: "Model and cards, fixed at start" })).getByText("newer-flag", { selector: "p" })).toBeTruthy()
})

test("what was measured stands under the setting, how it was measured in its fold, and nothing measured is said there", async () => {
  await show("/engine/settings?open=writing,conversations,reading")
  const row = (name: string) => screen.getByText(name, { selector: "label, p" }).closest("li")!
  const drafts = row("Copy drafting: shortest match")
  expect(within(drafts).getByText("Measured:").parentElement!.textContent).toBe("Measured: off instead of 3 made no difference on prose (8 Dec, older set-up)")
  expect(drafts.querySelector("details")!.textContent).toContain("One reply 78.5 against 80.25 tokens/s")
  const longest = row("Longest conversation")
  expect(within(longest).queryByText("Measured:")).toBeNull()
  expect(longest.querySelector("details")!.textContent).toContain("Not measured on this machine.")
  expect(row("Extra switches").querySelector("details")!.textContent).toContain("Step of the reading buffersNot measured on its own, only in the set above.")
})

test("the search looks at names, flags and explanations; only changed keeps what differs", async () => {
  await show("/engine/settings?q=max-context")
  expect(screen.getByText("Longest conversation", { selector: "p" })).toBeTruthy()
  expect(screen.queryByRole("textbox")).toBeNull()
  await act(async () => { fireEvent.change(screen.getByRole("searchbox"), { target: { value: "editing code" } }) })
  expect(screen.getAllByRole("textbox").map((x) => (x as HTMLInputElement).labels?.[0].textContent)).toEqual(["Copy drafting: shortest match"])
  await act(async () => { fireEvent.change(screen.getByRole("searchbox"), { target: { value: "ontext" } }) })
  await click("Show all settings")
  await act(async () => { fireEvent.click(screen.getByRole("switch", { name: "Only changed" })) })
  expect(address).toBe("?changed=1")
  expect(screen.getAllByRole("textbox")).toHaveLength(1)
})

test("edits are collected, shown old to new, and sent together in the server's unit; back to default sends null", async () => {
  await show("/engine/settings?open=writing,conversations")
  expect(pending()).toBeNull()
  type("Conversation cache in RAM", "48.5")
  await click("Back to default: Copy drafting: shortest match")
  expect(within(pending()!).getByText("32 GiB → 48.5 GiB")).toBeTruthy()
  expect(within(pending()!).getByText("5 → default (3)")).toBeTruthy()
  expect(posted).toEqual([])
  await click("Apply")
  expect(posted).toEqual([{ set: { "conversation-cache-mib": 49664, "suffix-draft": null } }])
  expect(pending()).toBeNull()
})

test("while the engine is busy the view says how old its figures are, and that a change is under way", async () => {
  let take = (_: Response) => {}
  read = () => Response.json({ settings: list, as_of_s: 20 })
  reply = () => new Promise((r) => { take = r })
  await show("/engine/settings?open=writing")
  expect(document.body.textContent).toContain("As of 20 s ago")
  type("Draft window", "7")
  await click("Apply")
  expect(pending()!.textContent).toContain("Applying…")
  expect(within(pending()!).getByRole("status").textContent).toContain("as soon as it can")
  expect(box("Draft window").value).toBe("7")
  read = () => Response.json({ settings: list })
  await act(async () => { take(Response.json({ applied: [], settings: list })); await new Promise((r) => setTimeout(r, 20)) })
  expect(pending()).toBeNull()
  expect(document.body.textContent).not.toContain("As of")
})

test("a wrong value cannot be applied, and Discard drops the edits", async () => {
  await show("/engine/settings?open=writing")
  type("Draft window", "99")
  expect(screen.getByRole("alert").textContent).toBe("Enter a whole number from 2 to 8.")
  expect((screen.getByRole("button", { name: "Apply" }) as HTMLButtonElement).disabled).toBe(true)
  await click("Discard")
  expect(box("Draft window").value).toBe("3")
})

test("a refusal appears beside its setting and keeps the edit", async () => {
  reply = () => Response.json({ errors: { "mtp-max-t": "more than was captured" } }, { status: 400 })
  await show("/engine/settings?open=writing")
  type("Draft window", "7")
  await click("Apply")
  expect(within(box("Draft window").closest("li")!).getByRole("alert").textContent).toBe("more than was captured")
  expect(within(pending()!).getByText("3 → 7")).toBeTruthy()
  await click("Discard")
})

test("a server without the route is named, not failed, and the rest of the view stays", async () => {
  read = () => Response.json({ error: { message: "not found" } }, { status: 404 })
  await show()
  await tick()
  expect(screen.getByText(/This server cannot change settings while it runs/)).toBeTruthy()
  expect(screen.getByRole("button", { name: /Access/ })).toBeTruthy()
})
