/** The flow of code blocks against a fake fetch: nothing goes to work before exactly these blocks were tried. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { changed, FlowSheet } from ".."
import { askedText, checkText, costText, countsText, diffBlocks, diffLines, every, fitted, isTried, settingsOf, startBlock, withSetting, type Block, type BlockRun, type Draft, type Script, type Try } from "../domain"

const TEXT = "def prepare(row):\n    return row\n", LONG = 'COLUMN = "text"\nLEAST = 50  # characters\nKEEP = False\n\ndef prepare(row):\n    return row\n'
const block = (id: string, text = TEXT, over: Partial<Block> = {}): Block => ({ id, name: "", text, workers: 8, ...over })
const draft = (over: Partial<Draft> = {}): Draft => ({ version: 0, blocks: [], sha: "s0", by: null, at: null, last: null, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, batch: { min: 0, max: 10000, default: 0 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 100000, default: 5000 } }, ...over })
const ran = (id: string, over: Partial<BlockRun> = {}): BlockRun => ({ id, in: 3, out: 2, left_out: 1, failed: 0, errors: [], reused: 0, seconds: 0.4, done: true, rows: [{ before: { q: "who?" }, of: 1, made: 1, after: [{ q: "who?", n: 7 }], error: null }, { before: { q: "none" }, of: 1, made: 0, after: [], error: null }], ...over })
const tried = (over: Partial<Try> = {}): Try => ({ sha: "s1", at: 1, error: null, in: 3, out: 2, left_out: 1, failed: 1, errors: [{ row: 3, error: "KeyError: 'x' (line 2)" }], seconds: 0.4, check: { kept: 1, dropped: { "its answer is long": 1 }, why: null }, blocks: [ran("b1")],
  rows: [{ before: { q: "who?" }, after: [{ subject: "a b", answer: "c" }, { subject: "d e", answer: "f" }], error: null }, { before: { q: "bad" }, after: [], error: "KeyError: 'x' (line 2)" }], ...over })
const ASKED = { calls: 4, kept: 2, tokens: [600, 60] as [number, number], seconds: 12, side: 3, rows: 2, by: [{ model: "judge", at: "this engine", answers: 6 }] }
const READY = { blocks: [{ id: "length", name: "Filter by length", group: "Choose", what: "Leaves out short ones", text: LONG }, { id: "own", name: "Your own code", group: "Your own", what: "An empty block", text: TEXT }], flows: [{ id: "f1", name: "Books", at: 1, blocks: [block("b1", TEXT, { name: "One" }), block("b2", LONG, { name: "Two" })] }] }
const PLACE = { for: "pack", repo: "o/x", config: "default", split: "train" } as const

let writes: { path: string; body: any }[] = [], answers: Record<string, [unknown, number?][]> = {}, first: Draft
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
/** A write is answered with what was written unless the test says otherwise. */
beforeEach(() => {
  writes = []; answers = {}; first = draft()
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path.includes("/helper")) return json({ helper: null, jobs: [] })
    if (path.startsWith("/v1/scripts/ready")) return json(READY)
    if (init.method !== "POST") return json(path.includes("rows=3") ? { ...first, rows: [{ q: "who?", body: "a long text of a row" }] } : first)
    const body = JSON.parse(init.body as string)
    writes.push({ path, body })
    const own = answers[path]?.shift()
    if (own) return json(...own)
    if (path === "/v1/scripts") first = draft({ ...first, version: body.version + 1, blocks: body.blocks, read: body.read ?? null, sha: "s1", by: "owner", before: null })
    if (path === "/v1/scripts/try") first = { ...first, last: tried() }
    return json(first)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const used: (Script | null)[] = []
const open = async (more: Partial<Parameters<typeof FlowSheet>[0]> = {}) => {
  used.length = 0
  render(<TooltipProvider><FlowSheet place={PLACE} action="Use these blocks" use={(s) => { used.push(s) }} onClose={() => undefined} {...more} /></TooltipProvider>)
  await screen.findByRole("list", { name: "The way of the rows" })
}
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const click = async (name: string | RegExp) => { await act(async () => { fireEvent.click(button(name)) }) }
const code = () => screen.getByLabelText("Code") as HTMLTextAreaElement
const type = (value: string) => fireEvent.change(code(), { target: { value } })
const stops = () => within(screen.getByRole("list", { name: "The way of the rows" })).getAllByRole("listitem").map((l) => l.textContent)

describe("the flow of blocks", () => {
  it("shows the rows first, adds a ready-made block for them, and puts blocks to work only after their own try", async () => {
    await open()
    expect((await screen.findByRole("list", { name: "The first rows" })).textContent).toContain("a long text of a row")
    expect([button("Try on 20 rows").disabled, button("Use these blocks").disabled]).toEqual([true, true])
    await click("Add the first block")
    await click(/^Filter by length/)
    expect(code().value).toStartWith('COLUMN = "body"\n')                 // the longest column, not the "text" that is not there
    expect((screen.getByLabelText("Column") as HTMLSelectElement).value).toBe("body")
    fireEvent.change(screen.getByLabelText("Least"), { target: { value: "9" } })
    fireEvent.click(screen.getByRole("switch", { name: "Keep" }))
    expect(code().value).toContain("LEAST = 9  # characters\nKEEP = True\n")
    await click("Try on 20 rows")
    expect(writes.map((w) => w.path)).toEqual(["/v1/scripts", "/v1/scripts/try"])
    expect(writes[0].body).toMatchObject({ ...PLACE, version: 0, blocks: [{ id: "b1", name: "Filter by length" }] })
    expect(screen.getByRole("region", { name: "What it does to the rows" }).textContent).toContain("3 rows in, 2 out, 1 left out, 0 failed")
    expect(screen.getByRole("list", { name: "Before and after" }).textContent).toMatch(/Row 1.*Goes on.*n new7.*Row 2.*Left out/)
    expect(stops()).toEqual([expect.stringContaining("q, body"), "Filter by length3 in, 2 out tried", "What is learnt from1 taken of 2 tried"])
    type(TEXT)
    expect(button("Use these blocks").disabled).toBe(true)
    expect(screen.getByText(/The blocks have changed since/)).toBeDefined()
    await click("Try on 20 rows"); await click(/^What is learnt from/)
    const says = screen.getByRole("region", { name: "The last try" }).textContent
    for (const part of ["3 rows in, 2 out, 1 left out, 1 failed", "The checks take 1 of 2. Left out: 1 because its answer is long.", "Becomes 2", "KeyError: 'x' (line 2)"]) expect(says).toContain(part)
    await click("Use these blocks")
    expect(used).toEqual([{ sha: "s1", blocks: [{ id: "b1", name: "Filter by length", text: TEXT, workers: 8 }] }])
  })
  it("switches off, moves, copies and removes blocks, and keeps the draft by itself", async () => {
    first = draft({ version: 1, sha: "s1", blocks: [block("b1", TEXT, { name: "One" }), block("b2", LONG, { name: "Two" })] })
    await open()
    await click(/^Two/); await click("Move up")
    expect(stops().map((s) => s!.slice(0, 3))).toEqual(["Row", "Two", "One", "Wha"])
    fireEvent.click(screen.getByRole("switch", { name: "Two on or off" }))
    expect(stops()[1]).toContain("switched off")
    await click("Copy block")
    expect(stops()).toHaveLength(5)
    await waitFor(() => expect(writes).toHaveLength(1), { timeout: 2500 })
    expect(writes[0].body.blocks.map((b: Block) => [b.id, b.name, !!b.off])).toEqual([["b2", "Two", true], ["b3", "Two again", true], ["b1", "One", false]])
    await click("Remove block"); await act(async () => { fireEvent.click(within(screen.getByRole("dialog", { name: /^Remove Two again/ })).getByRole("button", { name: "Remove block" })) })
    expect(stops()).toHaveLength(4)
  })
  it("keeps a flow under a name and adds it elsewhere", async () => {
    first = draft({ version: 1, sha: "s1", blocks: [block("b1")] })
    await open()
    await click("Keep this flow to use it elsewhere")
    fireEvent.change(within(screen.getByRole("dialog", { name: "Keep this flow" })).getByLabelText("Name"), { target: { value: "Mine" } })
    answers["/v1/scripts/flows"] = [[READY]]
    await click("Keep flow")
    expect(writes[0]).toMatchObject({ path: "/v1/scripts/flows", body: { for: "pack", name: "Mine", blocks: [{ id: "b1" }] } })
    await click("Add a block after Block 1"); await click(/^Books/)
    expect(stops().map((s) => s!.slice(0, 5))).toEqual(["Rows ", "Block", "One", "Two", "What "].map((s, i) => (i === 2 || i === 3 ? expect.stringContaining(s) : s)))
  })
  it("begins with a block for the columns that were picked", async () => {
    await open({ start: startBlock("pack", { question: "q", answer: "body" }) })
    await click(/^Make facts/)
    expect(code().value).toBe('def prepare(row):\n    return {**row, "question": row["q"], "answer": row["body"]}\n')
    expect(startBlock("lora", { messages: "messages" })).toEqual([])
    expect(startBlock("lora", { user: "a", assistant: "b" })[0].text).toContain('{"role": "assistant", "content": row["b"]},')
    expect(startBlock("lora", { user: "a", input: "it's", assistant: "b" })[0].text).toContain(`{"role": "user", "content": f"{row['a'] or ''}\\n\\n{row['it\\'s'] or ''}".strip()},`)
    expect(startBlock("lora", { messages: "conversations" })[0].text).toContain('"messages": row["conversations"]')
  })
  it("goes to the block that broke, and shows a full run as it goes", async () => {
    first = draft({ version: 1, sha: "s1", blocks: [block("b1"), block("b2")], kept: { sha: "s1", blocks: [block("b1"), block("b2")] }, run: { at: 1, sha: "s1", over: true, error: null, block: null, blocks: [ran("b1", { in: 6000, out: 5112, reused: 312 }), ran("b2", { in: 5112, out: 40 })] } })
    await open({ place: { for: "pack", source: "s" } })
    expect(stops()[1]).toContain("6,000 in, 5,112 out")
    await click(/^Block 1/); await click("Last full run")
    expect(screen.getByRole("region", { name: "What it does to the rows" }).textContent).toContain("312 reused from before")
    await click("Run this block again")
    expect(writes).toEqual([{ path: "/v1/scripts/again", body: { for: "pack", source: "s", block: "b1" } }])
    answers["/v1/scripts/try"] = [[{ ...first, last: tried({ error: "block 2: the script does not run: SyntaxError (line 1)", block: "b2", rows: [] }) }]]
    await click("Try on 20 rows")
    expect([stops()[2], screen.getByRole("alert").textContent]).toEqual(["Block 2stopped here", "block 2: the script does not run: SyntaxError (line 1)"])
  })
  it("keeps what was typed when somebody else wrote", async () => {
    first = draft({ version: 1, blocks: [block("b1")], sha: "s1", kept: { blocks: [block("b1")], sha: "s1" } })
    await open()
    await click(/^Block 1/); type("mine")
    answers["/v1/scripts"] = [[{ error: { message: "changed" }, draft: draft({ version: 2, blocks: [block("b1", "theirs")], sha: "s2" }) }, 409]]
    await click("Try on 20 rows")
    expect(code().value).toBe("mine")
    await click("Show the newer one")
    expect(code().value).toBe("theirs")
  })
  it("shows a change of the assistant until it is taken or undone", async () => {
    first = draft({ version: 2, blocks: [block("b1")], sha: "s1", by: "owner" })
    await open()
    first = draft({ version: 3, blocks: [block("b1", "def prepare(row):\n    return None\n"), block("b2", TEXT, { name: "Extra" })], sha: "s2", by: "agent", before: { blocks: [block("b1")] }, last: tried({ sha: "s2" }) })
    await act(async () => { changed({ place: PLACE }) })
    expect((await screen.findByLabelText("The changed lines of Block 1")).textContent).toBe("  def prepare(row):-     return row+     return None  ")
    expect(screen.getByRole("region", { name: "Change by the assistant" }).textContent).toContain("ExtraNew")
    expect([screen.queryByLabelText("Code"), button("Use these blocks").disabled, button("Try on 20 rows").disabled]).toEqual([null, true, true])
    const theirs = first
    await click("Undo")
    expect(writes.at(-1)!.body).toMatchObject({ blocks: [{ text: TEXT }], version: 3 })
    expect(stops()).toHaveLength(3)
    first = theirs
    await act(async () => { changed({ place: PLACE }) })
    answers["/v1/scripts"] = [[{ ...theirs, version: 4, before: null }]]
    await click("Accept")
    expect(button("Use these blocks").disabled).toBe(false)
  })
  it("says why it cannot run here, and lets the blocks go", async () => {
    first = draft({ version: 1, blocks: [block("b1")], sha: "s1", kept: { blocks: [block("b1")], sha: "s1" }, problem: "this server runs no Python scripts: it was started without --mini-tools-python" })
    await open()
    expect(screen.getAllByRole("alert")[0].textContent).toContain("--mini-tools-python")
    expect([button("Try on 20 rows").disabled, button("Use these blocks").disabled]).toEqual([true, true])
    await click("Do without blocks")
    await waitFor(() => expect(used).toEqual([null]))
  })
  it("shows what became of each row that went in together with others", async () => {
    const rows = [{ before: [{ q: "a" }, { q: "a " }, { q: "b" }], of: 40, made: 21, after: [{ q: "a" }, { q: "b", messages: [{ role: "user", content: "hi" }] }, { sum: 3 }], from: [0, 2, null], error: null }]
    first = draft({ version: 1, blocks: [block("b1", "def prepare_rows(rows):\n    return rows\n")], sha: "s1", last: tried({ blocks: [ran("b1", { rows })] }) })
    await open()
    await click(/^Block 1/)
    const items = within(screen.getByRole("list", { name: "Before and after" })).getAllByRole("listitem").map((l) => l.textContent)
    expect(items).toEqual(["40 rows together, 21 go on. The first 3:", "Row 1qaGoes onqa", "Row 2qa Left out", "Row 3qbGoes onqbmessages newuser: hi", "From all of them1 newsum3"])
  })
  it("asks for the limits of a block that asks a model, and says what that takes", async () => {
    first = draft({ version: 1, blocks: [block("b1")], sha: "s1" })
    await open({ rows: 300 })
    await click(/^Block 1/)
    expect(screen.queryByLabelText("Questions a row")).toBeNull()
    type('def prepare(row):\n    return {"text": ask(row["q"])}\n')
    fireEvent.change(screen.getByLabelText("Questions a row"), { target: { value: "51" } })
    expect(screen.getByLabelText("Questions a row").getAttribute("aria-invalid")).toBe("true")
    fireEvent.change(screen.getByLabelText("Questions a row"), { target: { value: "2" } })
    fireEvent.change(screen.getByLabelText("Questions in all"), { target: { value: "300" } })
    answers["/v1/scripts/try"] = [[{ ...draft({ version: 2, blocks: [block("b1", 'def prepare(row):\n    return {"text": ask(row["q"])}\n', { asks: { row: 2, run: 300 } })], sha: "s1" }), last: tried({ blocks: [ran("b1", { asked: ASKED })] }) }]]
    await click("Try on 20 rows")
    expect(writes[0].body.blocks[0].asks).toEqual({ row: 2, run: 300 })
    expect(screen.getByRole("region", { name: "What it does to the rows" }).textContent).toContain("6 answers of judge, 2 of them kept from before: 600 tokens read, 60 written.")
    expect(screen.getByText(/more than the limit of questions in all/)).toBeDefined()
    type("def prepare_rows(rows):\n    return rows\n")
    expect([screen.queryByLabelText("Processes"), (screen.getByLabelText("Rows at a time") as HTMLInputElement).value]).toEqual([null, "0"])
  })
})

describe("the model of blocks", () => {
  it("knows its own blocks again after the server put the limits of ask() into them", async () => {
    const asking = 'def prepare(row):\n    return {**row, "q": ask(row["q"])}\n', limits = { row: 4, run: 5000 }
    await open()
    await click("Add the first block"); await click(/^Your own code/)
    type(asking); fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Other words " } })
    first = draft({ version: 1, sha: "s1", blocks: [block("b1", asking, { name: "Other words", asks: limits })] })
    answers["/v1/scripts"] = [[first]]
    await click("Try on 20 rows")
    expect(screen.queryByText(/The blocks have changed since/)).toBeNull()
    expect(stops()[1]).toBe("Other words 3 in, 2 out tried")
    expect((screen.getByLabelText("Name") as HTMLInputElement).value).toBe("Other words ")            // what is being typed stays as it is
    await new Promise((ok) => setTimeout(ok, 1000))
    expect(writes.map((w) => w.path)).toEqual(["/v1/scripts", "/v1/scripts/try"])
  })
  it("goes to the block that lets nothing through", async () => {
    first = draft({ version: 1, sha: "s1", blocks: [block("b1", TEXT, { name: "One" }), block("b2", TEXT, { name: "Two" })] })
    await open(); await click(/^What is learnt from/)
    answers["/v1/scripts/try"] = [[{ ...first, last: tried({ out: 0, check: { kept: 0, dropped: {}, why: "the script leaves nothing" }, blocks: [ran("b1"), ran("b2", { out: 0, failed: 2 })] }) }]]
    await click("Try on 20 rows")
    expect((screen.getByLabelText("Name") as HTMLInputElement).value).toBe("Two")
    fireEvent.click(screen.getByRole("switch", { name: "Two on or off" }))
    expect(screen.getByRole("region", { name: "What it does to the rows" }).textContent).toContain("Switched off: the rows go past it.")
  })
  it("fits a whole flow as a chain, and leaves a column that an earlier block makes", () => {
    const rows = [{ id: 1, body: "a long text of a row" }]
    expect(fitted('COLUMN = "text"  # column\ndef prepare(row): pass\n', rows)).toContain('COLUMN = "body"')
    expect(fitted('COLUMN = "question"  # column\ndef prepare(row): pass\n', rows, 'return {"question": 1}')).toContain('COLUMN = "question"')
  })
  it("tells two texts and two flows apart", () => {
    const marks = (a: string, b: string) => diffLines(a, b).map((l) => l.mark + l.text)
    expect(marks("a\nb\nc\nd", "a\nc\nx\nd")).toEqual([" a", "-b", " c", "+x", " d"])
    expect([marks("a", "a"), marks("", "a\nb")]).toEqual([[" a"], ["-", "+a", "+b"]])
    const a = [block("x"), block("y"), block("z")], b = [block("y", TEXT, { off: true }), block("x", "other"), block("n")]
    expect(diffBlocks(a, b).map((c) => [c.id, c.what])).toEqual([["y", "off"], ["y", "moved"], ["x", "changed"], ["x", "moved"], ["n", "new"], ["z", "gone"]])
    expect(diffBlocks(a, a)).toEqual([])
  })
  it("reads and writes the settings at the top of a block", () => {
    expect(settingsOf(LONG)).toEqual([{ name: "COLUMN", label: "Column", value: "text", hint: "", column: true }, { name: "LEAST", label: "Least", value: 50, hint: "characters", column: false }, { name: "KEEP", label: "Keep", value: false, hint: "", column: false }])
    expect(settingsOf('A = 1\nB = 2\nA = 3\ndef prepare(row):').map((s) => s.name)).toEqual(["B"])       // which A counts, only the code says
    expect(settingsOf('X = f"{a}"\nY = [1]\ndef prepare(row):\n    Z = 1\nW = 2')).toEqual([])
    expect(withSetting(LONG, "COLUMN", 'a "b"\n').split("\n")[0]).toBe('COLUMN = "a \\"b\\"\\n"')
    expect(fitted('PROMPT = "question"\nANSWER = "answer"\nSYSTEM = ""\n', [{ instruction: "x", output: "y" }])).toBe('PROMPT = "instruction"\nANSWER = "output"\nSYSTEM = ""\n')
  })
  it("knows a try by what the blocks do, not by their names", () => {
    const d = draft({ blocks: [block("b1"), block("b2", LONG, { off: true })], sha: "s1", last: tried() })
    expect([isTried(d, [block("k", TEXT, { name: "x", workers: 2 })]), isTried(d, d.blocks, 5), isTried(d, [block("b1"), block("b2", LONG)])]).toEqual([true, false, false])
    expect(every({ text: TEXT, sha: "s", workers: 3 } as unknown as Script)).toMatchObject([{ id: "b1", text: TEXT, workers: 3 }])
  })
  it("says the counts, the checks and what asking takes for all rows", () => {
    const t = tried({ asked: ASKED })
    expect(costText(tried())).toBeNull()
    expect(costText(t, 300, 5000)).toEqual({ over: false, text: "6 answers of judge, 2 of them kept from before: 600 tokens read, 60 written. For 300 rows about 600 questions, 66K tokens and 6 min 40 s, 3 at once." })
    expect([askedText(), askedText(ASKED), costText(t, 300, 500)?.over]).toEqual(["", "2 of them with answers of judge", true])
    expect(countsText({ in: 1, out: 1 })).toBe("1 row in, 1 out, 0 left out, 0 failed")
    expect(countsText({ in: 9, out: 1, enough: true })).toBe("9 rows in, 1 out, 0 left out, 0 failed, the rest was not needed")
    expect(checkText(tried({ check: { kept: 0, dropped: {}, why: "the script leaves nothing" } }))).toBe("Nothing can be used as it is: the script leaves nothing.")
  })
})
