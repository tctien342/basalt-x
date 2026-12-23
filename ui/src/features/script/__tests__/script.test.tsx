/** The script sheet against a fake fetch: nothing goes to work before exactly this text was tried. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { changed, ScriptSheet } from ".."
import { askedText, checkText, costText, countsText, diffLines, templates, type Draft, type Script, type Try } from "../domain"

const TEXT = "def prepare(row):\n    return row\n"
const draft = (over: Partial<Draft> = {}): Draft => ({ version: 0, text: "", sha: "s0", by: null, at: null, last: null, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 100000, default: 5000 } }, ...over })
const tried = (over: Partial<Try> = {}): Try => ({ sha: "s1", at: 1, error: null, in: 3, out: 2, left_out: 1, failed: 1, errors: [{ row: 3, error: "KeyError: 'x' (line 2)" }], seconds: 0.4, check: { kept: 1, dropped: { "its answer is long": 1 }, why: null },
  rows: [{ before: { q: "who?" }, after: [{ subject: "a b", answer: "c" }, { subject: "d e", answer: "f" }], error: null }, { before: { q: "none" }, after: [], error: null }, { before: { q: "bad" }, after: [], error: "KeyError: 'x' (line 2)" }], ...over })

const ASKED = { calls: 4, kept: 2, tokens: [600, 60] as [number, number], seconds: 12, side: 3, rows: 2, by: [{ model: "judge", at: "this engine", answers: 6 }] }

let writes: { path: string; body: any }[] = [], answers: Record<string, [unknown, number?][]> = {}, first: Draft, read = ""
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  writes = []; answers = {}; first = draft()
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path.includes("/helper")) return json({ helper: null, jobs: [] })
    if (init.method !== "POST") { read = path; return json(first) }
    writes.push({ path, body: JSON.parse(init.body as string) })
    return json(...answers[path].shift()!)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const used: (Script | null)[] = []
const open = () => { used.length = 0; render(<TooltipProvider><ScriptSheet place={{ for: "pack", repo: "o/x", config: "default", split: "train" }} action="Use this script" use={(s) => { used.push(s) }} onClose={() => undefined} /></TooltipProvider>) }
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement
const click = async (name: string) => { await act(async () => { fireEvent.click(button(name)) }) }
const type = (value: string) => fireEvent.change(screen.getByLabelText("Script"), { target: { value } })

describe("the script sheet", () => {
  it("puts a text to work only after its own try", async () => {
    open()
    await screen.findByLabelText("Script")
    expect(read).toBe("/v1/scripts?for=pack&repo=o%2Fx&config=default&split=train")
    expect([button("Try on 20 rows").disabled, button("Use this script").disabled]).toEqual([true, true])
    await click("Rename columns")
    expect((screen.getByLabelText("Script") as HTMLTextAreaElement).value).toBe(templates("pack")[0].text)
    type(TEXT)
    const one = draft({ version: 1, text: TEXT, sha: "s1", by: "owner" })
    answers["/v1/scripts"] = [[one]]; answers["/v1/scripts/try"] = [[{ ...one, last: tried() }]]
    await click("Try on 20 rows")
    expect(writes).toEqual([{ path: "/v1/scripts", body: { for: "pack", repo: "o/x", config: "default", split: "train", text: TEXT, version: 0 } }, { path: "/v1/scripts/try", body: { for: "pack", repo: "o/x", config: "default", split: "train" } }])
    const says = screen.getByRole("region", { name: "The last try" }).textContent
    for (const part of ["3 rows in, 2 out, 1 left out, 1 failed", "The checks take 1 of 2. Left out: 1 because its answer is long.", "Becomes 2", '"subject": "a b"', "Left out", "KeyError: 'x' (line 2)"]) expect(says).toContain(part)
    type(TEXT + "#")
    expect(button("Use this script").disabled).toBe(true)
    expect(screen.getByText(/The text has changed since/)).toBeDefined()
    type(TEXT)
    fireEvent.change(screen.getByLabelText("Processes"), { target: { value: "25" } })
    expect(button("Use this script").disabled).toBe(true)
    fireEvent.change(screen.getByLabelText("Processes"), { target: { value: "4" } })
    await click("Use this script")
    expect(used).toEqual([{ text: TEXT, sha: "s1", workers: 4 }])
  })
  it("keeps what was typed when somebody else wrote", async () => {
    first = draft({ version: 1, text: TEXT, sha: "s1", kept: { text: TEXT, sha: "s1", workers: 2 } })
    open()
    await screen.findByLabelText("Script")
    type("mine")
    answers["/v1/scripts"] = [[{ error: { message: "changed" }, draft: draft({ version: 2, text: "theirs", sha: "s2" }) }, 409]]
    await click("Try on 20 rows")
    expect((screen.getByLabelText("Script") as HTMLTextAreaElement).value).toBe("mine")
    await click("Show the newer text")
    expect((screen.getByLabelText("Script") as HTMLTextAreaElement).value).toBe("theirs")
  })
  it("shows a change of the assistant until it is taken or undone", async () => {
    first = draft({ version: 2, text: TEXT, sha: "s1", by: "owner" })
    open()
    await screen.findByLabelText("Script")
    first = draft({ version: 3, text: "def prepare(row):\n    return None\n", sha: "s2", by: "agent", before: TEXT, last: tried({ sha: "s2" }) })
    await act(async () => { changed({ place: { for: "pack", repo: "o/x", config: "default", split: "train" } }) })
    const lines = await screen.findByLabelText("The changed lines")
    expect(lines.textContent).toBe("  def prepare(row):-     return row+     return None  ")
    expect([screen.queryByLabelText("Script"), button("Use this script").disabled, button("Try on 20 rows").disabled]).toEqual([null, true, true])
    answers["/v1/scripts"] = [[draft({ version: 4, text: TEXT, sha: "s1", by: "owner" })]]
    await click("Undo")
    expect(writes.at(-1)!.body).toMatchObject({ text: TEXT, version: 3 })
    expect((screen.getByLabelText("Script") as HTMLTextAreaElement).value).toBe(TEXT)
    await act(async () => { changed({ place: { for: "pack", repo: "o/x", config: "default", split: "train" } }) })
    answers["/v1/scripts"] = [[{ ...first, version: 4, before: null }]]
    await click("Accept")
    expect(button("Use this script").disabled).toBe(false)
  })
  it("keeps what is typed by itself, and does not lose it to a change of the assistant", async () => {
    first = draft({ version: 1, text: TEXT, sha: "s1" })
    open()
    await screen.findByLabelText("Script")
    answers["/v1/scripts"] = [[draft({ version: 2, text: TEXT + "# 1", sha: "s2" })]]
    type(TEXT + "# 1")
    await waitFor(() => expect(writes).toHaveLength(1), { timeout: 2000 })
    type(TEXT + "# 2")
    first = draft({ version: 3, text: "theirs", before: TEXT + "# 1", by: "agent" })
    await act(async () => { changed({ place: { for: "pack", repo: "o/x", config: "default", split: "train" } }) })
    expect((screen.getByLabelText("Script") as HTMLTextAreaElement).value).toBe(TEXT + "# 2")
    await click("Show the newer text")
    expect(screen.getByLabelText("The changed lines").textContent).toContain("+ theirs")
  })
  it("tells two texts apart line by line", () => {
    const marks = (a: string, b: string) => diffLines(a, b).map((l) => l.mark + l.text)
    expect(marks("a\nb\nc\nd", "a\nc\nx\nd")).toEqual([" a", "-b", " c", "+x", " d"])
    expect([marks("a", "a"), marks("", "a\nb")]).toEqual([[" a"], ["-", "+a", "+b"]])
  })
  it("says why it cannot run here, and lets a script go", async () => {
    first = draft({ version: 1, text: TEXT, sha: "s1", kept: { text: TEXT, sha: "s1", workers: 2 }, problem: "this server runs no Python scripts: it was started without --mini-tools-python", last: tried({ error: "the script does not run: NameError" , rows: [] }) })
    open()
    expect((await screen.findAllByRole("alert"))[0].textContent).toContain("--mini-tools-python")
    expect([button("Try on 20 rows").disabled, button("Use this script").disabled]).toEqual([true, true])
    await click("Do without a script")
    await waitFor(() => expect(used).toEqual([null]))
  })
  it("asks for the limits of a script that asks a model, and says what that takes", async () => {
    first = draft({ version: 1, text: TEXT, sha: "s1" })
    open()
    await screen.findByLabelText("Script")
    expect(screen.queryByLabelText("Questions a row")).toBeNull()
    const text = 'def prepare(row):\n    return {"text": ask(row["q"])}\n', one = draft({ version: 2, text, sha: "s1", by: "owner" })
    type(text)
    fireEvent.change(screen.getByLabelText("Questions a row"), { target: { value: "51" } })
    expect(button("Try on 20 rows").disabled).toBe(true)
    fireEvent.change(screen.getByLabelText("Questions a row"), { target: { value: "2" } })
    fireEvent.change(screen.getByLabelText("Questions in all"), { target: { value: "300" } })
    answers["/v1/scripts"] = [[one]]; answers["/v1/scripts/try"] = [[{ ...one, last: tried({ asked: ASKED }) }]]
    await click("Try on 20 rows")
    expect(writes[1].body.asks).toEqual({ row: 2, run: 300 })
    expect(screen.getByRole("region", { name: "The last try" }).textContent).toContain("6 answers of judge, 2 of them kept from before: 600 tokens read, 60 written.")
    await click("Use this script")
    expect(used).toEqual([{ text, sha: "s1", workers: 8, asks: { row: 2, run: 300 } }])
  })
  it("says what asking a model takes for all rows", () => {
    const t = tried({ asked: ASKED })
    expect(costText(tried())).toBeNull()
    expect(costText(t, 300, 5000)).toEqual({ over: false, text: "6 answers of judge, 2 of them kept from before: 600 tokens read, 60 written. For 300 rows about 600 questions, 66K tokens and 6 min 40 s, 3 at once." })
    expect(costText(t, 300, 500)?.over).toBe(true)
    expect([askedText(), askedText(ASKED)]).toEqual(["", "2 of them with answers of judge"])
    for (const of of ["pack", "lora"] as const) expect(templates(of).at(-1)!.text).toContain("ask(")
  })
  it("says the counts and the checks", () => {
    expect(countsText({ in: 1, out: 1 })).toBe("1 row in, 1 out, 0 left out, 0 failed")
    expect(checkText(tried({ check: { kept: 0, dropped: {}, why: "the script leaves nothing" } }))).toBe("Nothing can be used as it is: the script leaves nothing.")
  })
})
