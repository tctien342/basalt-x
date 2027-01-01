// The dialog of the shared picture: which answers are in it. What is drawn is caught before the canvas, which there is none of here.
import { afterEach, beforeEach, expect, mock, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import type { Making } from "@/features/picture/PictureDialog"
import type { Width } from "@/features/chat/live-page"
import type { Poster } from "../poster/poster"
import type { Run } from "../domain"
import type { Compare } from "../store"
import { server, settle } from "./server"

Object.assign(globalThis, { ResizeObserver: class { observe() {} unobserve() {} disconnect() {} }, IntersectionObserver: class { observe() {} unobserve() {} disconnect() {} } })
Object.defineProperty(document, "fonts", { value: { load: async () => [] }, configurable: true })
Image.prototype.decode = async () => {}
const real = await import("../store"), { useEffect, useEffectEvent, useSyncExternalStore } = await import("react")
let now = real.createCompare({ client: server().client })
mock.module("../store", () => ({ ...real, compare: new Proxy({}, { get: (_, k) => now[k as keyof typeof now] }), useCompare: <T,>(read: (s: Compare) => T) => useSyncExternalStore(now.subscribe, () => read(now.get())) }))
const drawn: string[] = [], posters: Poster[] = []
const pictures = await import("../pictures"), poster = await import("../poster/poster"), avatar = await import("@/components/avatar")
mock.module("../pictures", () => ({ ...pictures, picture: async (code: string) => { drawn.push(/<body>(.*?)</.exec(code)![1]); return { url: "", w: 1280, h: 800, thumb: new Blob(), fine: new Blob() } } }))
mock.module("@/components/avatar", () => ({ ...avatar, draw: async () => "data:," }))
const highlight = await import("@/features/chat/highlight")
mock.module("@/features/chat/highlight", () => ({ ...highlight, languages: async () => {} }))
mock.module("../poster/poster", () => ({ ...poster, plan: async (_: unknown, d: Poster) => { posters.push(d); throw new Error("far enough") } }))
mock.module("@/features/picture/PictureDialog", () => ({
  PictureDialog: ({ of, make, above, file }: { of: string; file: string; make(o: Making): Promise<void>; above: React.ReactNode }) => {
    const draws = useEffectEvent(make)
    useEffect(() => { const stop = new AbortController(); void (async () => { await null; await draws({ shape: "wide", ground: "stone", canvas: { getContext: () => ({}) } as never, signal: stop.signal }) })().catch(() => {}); return () => stop.abort(new Error("closed")) }, [of])
    return <div data-file={file}>{above}</div>
  },
}))
const { Share } = await import("../poster/Share")

beforeEach(() => { localStorage.clear(); drawn.length = 0; posters.length = 0; arranged.length = 0 })
afterEach(cleanup)
const page = (x: string) => `<!doctype html><html><body>${x}</body></html>`, holds = (check: () => void) => waitFor(check, { timeout: 4000 })
const s = server(), c = now = real.createCompare({ client: s.client, again: 5 })
await c.open()
async function run(prompt: string, models: string[], more: { kind?: "html" | "text"; times?: 1 | 2 } = {}): Promise<Run> {
  c.choose({ kind: "html", times: 1, ...more, picks: models.map((model) => ({ model, effort: "" })) } as never); c.write(prompt)
  await c.start()
  const { id, sides } = c.get().run!
  sides.forEach((_, n) => { s.say(id, n, more.kind === "text" ? "Words" : page(`${prompt}${n}`)); s.end(id, n); if (more.kind !== "text") s.check(id, n) })
  await settle(5)
  return c.read(id)
}
const cats = await run("cats", ["m-base", "m-coder"]), dogs = await run("dogs", ["m-coder", "m-base"]), twice = await run("owls", ["m-base", "m-coder"], { times: 2 })
await run("poem", ["m-base", "m-coder"], { kind: "text" })
c.watch(cats.id)
const arranged: number[][] = []
const show = (r: Run, width: Width = "desktop") => render(<TooltipProvider><Share run={r} width={width} onArrange={(o) => arranged.push(o)} onClose={() => {}} /></TooltipProvider>)
const press = (name: string | RegExp, of: { getByRole: typeof screen.getByRole } = screen) => fireEvent.click(of.getByRole("button", { name })), last = () => posters.at(-1)!

test("each alias can be left out but one answer stays; one alone is a picture of its own; a choice draws nothing again", async () => {
  show(cats)
  await holds(() => expect(last().plates.map((p) => p.name)).toEqual(["base", "coder"]))
  expect([last().about, drawn.sort(), document.querySelector("[data-file]")!.getAttribute("data-file")]).toEqual(["HTML, 2 aliases", ["cats0", "cats1"], "basalt-comparison-cats.png"])
  press("base")
  await holds(() => expect(last().plates.map((p) => p.name)).toEqual(["coder"]))
  expect([last().about, last().plates[0].figures.some((f) => f.best), document.querySelector("[data-file]")!.getAttribute("data-file")]).toEqual(["HTML", false, "basalt-answer-cats.png"])
  expect((screen.getByRole("button", { name: "coder" }) as HTMLButtonElement).disabled).toBe(true)
  press("base")
  await holds(() => expect(last().plates.length).toBe(2))
  expect(drawn.length).toBe(2)
  expect(s.calls.filter((x) => /share|set/.test(x.path))).toEqual([])
})
test("of several answers any can go, all of an alias too", async () => {
  show(twice)
  await holds(() => expect(last().about).toBe("HTML, 2 aliases, 2 answers each"))
  const base = within(screen.getByRole("group", { name: "base" })), coder = within(screen.getByRole("group", { name: "coder" }))
  press("Answer 1", base); press("Answer 2", base); press("Answer 1", coder)
  await holds(() => expect(last().plates.map((p) => [p.name, p.outs.length, p.note.includes("1 of 2 answers")])).toEqual([["coder", 1, true]]))
  expect((coder.getByRole("button", { name: "Answer 2" }) as HTMLButtonElement).disabled).toBe(true)
  press("Answer 2", base)
  await holds(() => expect(last().plates.map((p) => p.outs.length)).toEqual([1, 1]))
})
test("answers of another comparison: found by a search, of the same kind, with their own prompt said; taken out again", async () => {
  show(cats)
  press("Add from another comparison")
  await screen.findByRole("button", { name: "dogs" })
  expect(["cats", "poem"].filter((name) => screen.queryByRole("button", { name }))).toEqual([])
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "dog" } })
  await holds(() => expect(!screen.queryByRole("button", { name: "owls" })).toBe(true))
  press("dogs")
  const dialog = await screen.findByRole("dialog", { name: "Add from another comparison" })
  await within(dialog).findByRole("button", { name: "base" })
  press("base", within(dialog)); press("Add answer", within(dialog))
  await holds(() => expect(last().plates.map((p) => [p.name, p.apart])).toEqual([["base", ""], ["coder", ""], ["base", "Other prompt: “dogs”"]]))
  expect([last().about, last().scale, last().prompt, c.get().run!.id]).toEqual(["HTML, 3 aliases, from 2 comparisons", 0, "cats", cats.id])
  // once for its small picture, and once for this one
  expect(drawn.filter((d) => d.startsWith("cats")).length).toBe(2)
  press("Take out all of dogs")
  await holds(() => expect(last().plates.length).toBe(2))
  expect(last().scale).toBeGreaterThanOrEqual(0)
})
test("one whose names are hidden here stays hidden among others, with a letter of its own", async () => {
  c.watch(dogs.id); await settle(5); act(() => c.hide(true)); c.watch(cats.id); await settle(5)
  show(cats)
  press("Add from another comparison")
  await screen.findByRole("button", { name: "dogs" }); press("dogs")
  const dialog = screen.getByRole("dialog", { name: "Add from another comparison" })
  await within(dialog).findByRole("button", { name: "Alias A" }); press("Alias A", within(dialog)); press("Add answer", within(dialog))
  await holds(() => expect(last().plates.map((p) => [p.name, p.colour === "", p.note, p.figures.length])).toContainEqual(["Alias A", true, "", 0]))
  expect(last().plates.slice(0, 2).map((p) => p.name)).toEqual(["base", "coder"])
})
const move = (name: RegExp, key: "ArrowLeft" | "ArrowRight") => fireEvent.keyDown(screen.getByRole("button", { name }), { key }), grips = () => screen.getAllByRole("button", { name: /^Move/ }).sort((a, b) => Number(a.closest<HTMLElement>("[data-item]")!.style.order) - Number(b.closest<HTMLElement>("[data-item]")!.style.order)).map((b) => b.getAttribute("aria-label")!.slice(5))
test("another order: the page gets the same, the picture follows, and no answer is drawn again", async () => {
  c.watch(cats.id); await settle(5)
  show(cats)
  await holds(() => expect(last().plates.map((p) => p.name)).toEqual(["base", "coder"]))
  const before = drawn.length
  move(/^Move base/, "ArrowRight")
  await holds(() => expect(last().plates.map((p) => p.name)).toEqual(["coder", "base"]))
  expect([arranged, grips(), drawn.length, screen.getByText("Moved to place 2 of 2") !== null]).toEqual([[[1, 0]], ["coder", "base"], before, true])
})
test("one of another comparison goes among them: here only, and the picture stays that of this comparison", async () => {
  show(cats)
  press("Add from another comparison"); await screen.findByRole("button", { name: "owls" }); press("owls")
  const dialog = await screen.findByRole("dialog", { name: "Add from another comparison" })
  fireEvent.click(await within(dialog).findByRole("button", { name: "base, answer 1" }))
  press(/^Add answer/, within(dialog))
  await holds(() => expect(last().plates.length).toBe(3))
  expect(grips()).toEqual(["base, Usual", "coder, Usual", "base, Usual, from owls", "coder, Usual, from owls"])
  move(/^Move base.*owls/, "ArrowLeft"); move(/^Move base.*owls/, "ArrowLeft")
  await holds(() => expect(last().plates.map((p) => [p.name, p.apart])).toEqual([["base", "Other prompt: “owls”"], ["base", ""], ["coder", ""]]))
  expect([arranged, last().prompt]).toEqual([[], "cats"])
  press("Take out all of owls")
  await holds(() => expect(last().plates.length).toBe(2))
  expect(grips()).toEqual(["base", "coder"])
})
test("one alias several times is told apart by how much it thinks, here and over the columns", async () => {
  c.choose({ kind: "html", times: 1, picks: ["medium", "none", ""].map((effort) => ({ model: "m-base", effort })) } as never); c.write("bees"); await c.start()
  const { id, sides } = c.get().run!
  sides.forEach((_, n) => { s.say(id, n, page(`bees${n}`)); s.end(id, n); s.check(id, n) }); await settle(5)
  show(await c.read(id))
  expect(grips()).toEqual(["base, Medium", "base, No thinking", "base, Usual"])
  expect(screen.getByRole("button", { name: "base, No thinking" }).textContent).toBe("baseNo thinking")
})
