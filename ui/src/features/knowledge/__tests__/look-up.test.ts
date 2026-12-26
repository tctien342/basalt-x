/** Looking up without React: found words, the piece that is shown, pieces of a page, and a call of the model in its thinking. */
import { describe, expect, it } from "bun:test"

import { apart, excerpt, indexText, lookedUp, lookedUpText, makingOf, marked, plain, unheaded, wordsOf } from "../lookUp"

const marks = (text: string, query: string) => marked(text, wordsOf(query)).filter((p) => p.found).map((p) => p.text)

describe("found words", () => {
  it("are marked in other forms, capitals and accents, and common words are not", () => {
    expect(marks("Set a Watchpoint; watchpoints are watched in the debugger", "How to set the watchpoint")).toEqual(["Set", "Watchpoint", "watchpoints"])
    expect(marks("Điểm dừng của trình gỡ lỗi", "diem dung cua no")).toEqual(["Điểm", "dừng"])
    expect(marks("set setup settle", "set")).toEqual(["set"])                    // a short word is not the start of others
    expect(marks("anything", "the of")).toEqual([])
  })
  it("leave the text as it was", () => {
    const text = "a (b) watch_point — watch\nend"
    expect(marked(text, wordsOf("watch end")).map((p) => p.text).join("")).toBe(text)
  })
  it("lead to the part of a long text that is shown", () => {
    const text = `${"Nothing of use here. ".repeat(40)}A [hardware watchpoint](https://x.example/w) stops \`gdb\` at once. ${"More words follow. ".repeat(40)}`
    const shown = excerpt(text, wordsOf("hardware watchpoint"))
    expect(shown).toContain("hardware watchpoint stops gdb")
    expect([shown.startsWith("… "), shown.endsWith(" …"), shown.length < 300]).toEqual([true, true, true])
    expect(excerpt("short", ["x"])).toBe("short")
    expect(excerpt("x".repeat(900), []).length).toBeLessThan(300)
  })
  it("plain text has no Markdown signs", () => expect(plain("## Head\n\n- **a** `b`\n```c\ncode\n```")).toBe("Head a b code"))
  it("and names in code keep theirs", () => expect(plain("_State of 2026_ calls __init__ and char *p of my_var_name")).toBe("State of 2026 calls __init__ and char *p of my_var_name"))
})

it("pieces of a page show what they share once, and the passage itself whole", () => {
  const shared = "these words stand in both of them. "
  const got = apart([{ id: "1", text: `one ${shared}` }, { id: "2", text: `${shared}two and the end of it` }, { id: "3", text: "the end of it, three" }], "2")
  expect(got.map((x) => x.text)).toEqual(["one", `${shared}two and the end of it`, ", three"])
  expect(apart([{ id: "1", text: "a cat" }, { id: "2", text: "cat b" }], "2").map((x) => x.text)).toEqual(["a cat", "cat b"])
})

it("says what of a source can be looked up", () => {
  const at = (index: object) => indexText({ state: "idle", index: { state: "ready", passages: 0, vectors: 0, at: null, error: null, ...index } as never })
  expect(at({ passages: 1200, vectors: 1200 })).toMatchObject({ text: "Ready", note: "1,200 passages, found by their words and their meaning." })
  expect(at({ passages: 12, vectors: 0 }).note).toBe("12 passages, found by their words.")
  expect(at({ passages: 1, vectors: 1 }).note).toBe("1 passage, found by its words and its meaning.")
  expect(at({ state: "building", passages: 12, vectors: 4 }).note).toBe("12 passages can be found by their words already, 4 by their meaning too.")
  expect(at({ state: "failed", error: "the disk is full", passages: 3 })).toMatchObject({ tone: "warn", note: "the disk is full. 3 passages from before can be found." })
  expect(at({ state: "none" }).text).toBe("Nothing to look up")
})

describe("a call in the thinking", () => {
  // word for word what /root/.orch/qwen4/knowledge-notice.md agrees with the server
  const CALL = `**📚 Knowledge** · 2 passages · 24 ms · 7/8 left
Searched “stop when a variable changes”, “hardware watchpoint” in GDB manual
1. [Set Watchpoints › Software watchpoints](https://doc.example/Set_(gdb).html) · GDB manual · 2026-12-24
   > You can use a watchpoint to stop execution…
2. Notes on breakpoints · Our documents
   > A breakpoint on a write needs…`
  it("is taken out with its questions and passages", () => {
    const { calls, rest } = lookedUp(`I should look.\n\n${CALL}\n\nNow I know. 1. a list stays`)
    expect(rest).toBe("I should look.\n\nNow I know. 1. a list stays")
    expect(calls).toEqual([{ queries: ["stop when a variable changes", "hardware watchpoint"], read: 0, source: "GDB manual", ms: "24 ms", error: "", passages: [
      { heading: "Set Watchpoints › Software watchpoints", link: "https://doc.example/Set_(gdb).html", source: "GDB manual", date: "2026-12-24", text: "You can use a watchpoint to stop execution…" },
      { heading: "Notes on breakpoints", link: "", source: "Our documents", date: "", text: "A breakpoint on a write needs…" }] }])
    expect(lookedUpText(calls[0])).toBe("Looked up “stop when a variable changes”, “hardware watchpoint” in GDB manual: 2 passages")
  })
  it("may find nothing, fail, or read passages by their id", () => {
    const { calls } = lookedUp("**📚 Knowledge** · 0 passages · 3 ms\nSearched “x”\n\n**📚 Knowledge** · ✗ too many calls · 0/8 left\nSearched “y”\n\n**📚 Knowledge** · 2 passages · 1 ms\nSearched “z” in GDB; Read 2 passages")
    expect(calls.map(lookedUpText)).toEqual(["Looked up “x”: nothing found", "Looked up “y”: too many calls", "Looked up “z” in GDB and read 2 passages: nothing found"])
  })
  it("stays in the text when it cannot be read, and while its second line is missing", () => {
    for (const text of ["plain thinking", "**📚 Knowledge** · 2 passages · 24 ms", "**📚 Knowledge** · 2 passages\nsomething else"]) expect(lookedUp(text)).toEqual({ calls: [], rest: text })
  })
  it("cannot be made up into a link that runs something", () => {
    expect(lookedUp("**📚 Knowledge** · 1 passage · 1 ms\nSearched “x”\n1. [a](javascript:alert(1)) · S").calls[0].passages[0].link).toBe("")
  })
})

it("a heading that stands over a passage is not said again in its text", () => {
  expect(unheaded("## `set` (2025)\n\nThe text.", "Watch > set (2025)")).toBe("The text.")
  expect(unheaded("## Other\n\nThe text.", "Watch")).toBe("## Other\n\nThe text.")
  expect([unheaded("## Watch", "Watch"), unheaded("No heading", "Watch")]).toEqual(["## Watch", "No heading"])
})

describe("search vectors that are made", () => {
  const x = { state: "ready" as const, passages: 4823, vectors: 2136, at: 1, error: null, making: { left: 2687, per_s: 12, waits: null, next: false } }
  const live = { source: "nextjs", name: "nextjs.org", done: 2200, total: 4823, per_s: 12, waits: null, layers: null }
  it("say how far, how fast and how long still, and the frames of the engine go before the list", () => {
    expect(makingOf(x, "nextjs")).toMatchObject({ far: "2,136 of 4,823", pace: "12 a second, about 4 min left", word: "Indexing", live: true })
    expect(makingOf(x, "nextjs", live)).toMatchObject({ done: 2200, word: "Indexing" })
    expect(makingOf({ ...x, making: null }, "nextjs", live)).toBeNull()
  })
  it("wait for a request, for the cards, or for another source", () => {
    expect(makingOf(x, "nextjs", { ...live, waits: "a request is running" })).toMatchObject({ word: "Waits for the engine", why: "", pace: "", live: false })
    expect(makingOf(x, "nextjs", { ...live, waits: "the cards are in use" })).toMatchObject({ why: "the cards are in use" })
    expect(makingOf(x, "gpui", live)).toMatchObject({ word: "Next to be indexed", done: 2136 })
  })
  it("keep saying that the words find everything from the first moment", () => {
    expect(indexText({ state: "idle", index: x })).toMatchObject({ text: "Indexing", ready: true, note: "4,823 passages, found by their words from the first moment." })
    expect(indexText({ state: "idle", index: { ...x, vectors: 4823, making: null } })).toMatchObject({ text: "Ready", ready: true })
  })
})
