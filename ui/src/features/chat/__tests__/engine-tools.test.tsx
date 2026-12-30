import { afterEach, expect, test } from "bun:test"
import { act } from "react"
import { createRoot, type Root } from "react-dom/client"

import type { PrivateStep } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { ours, pictureHome, sidesOf } from "@/lib/picture"
import { parse } from "@/lib/md"
import { Worked, wordsFor } from "../engine-tools"
import { Markdown } from "../markdown"

const HOME = "https://files.example/box/", KEY = "0123456789abcdef".repeat(2)
const at = (n: number) => `${HOME}20261230/${KEY}/p${n}.png#40x30`
const pic = (n: number) => `![/tmp/p${n}.png](${at(n)})`
const step = (over: Partial<PrivateStep>, call: object = {}): PrivateStep => ({ at_s: 1, ms: 1500, from: 5, to: 10, calls: [{ tool: "internal_bash", args: '{"command":"ls -la"}', ok: true, result: "total 0", ...call }], ...over }) as PrivateStep

let root: Root | null = null
async function show(node: React.ReactNode): Promise<HTMLElement> {
  const box = document.body.appendChild(document.createElement("div"))
  root = createRoot(box)
  await act(async () => { root!.render(<TooltipProvider>{node}</TooltipProvider>) })
  return box
}
afterEach(async () => { await act(async () => root?.unmount()); root = null; document.body.replaceChildren(); pictureHome.set("") })

test("only pictures of the owner's storage count as pictures", () => {
  expect(ours(at(1))).toBe(false)
  pictureHome.set(HOME)
  expect(ours(at(1))).toBe(true)
  expect(sidesOf(at(1))).toEqual([40, 30])
  for (const url of [at(1).replace("files.example", "files.example.evil"), HOME + "x.png", at(1).replace("/box/", "/box/../"), at(1).replace(".png#", ".svg#"), at(1).replace(".png", ".png?u=1")]) expect(ours(url)).toBe(false)
})

test("neighbouring pictures become one gallery, one alone and those around a text do not", () => {
  pictureHome.set(HOME)
  expect(parse([pic(1), pic(2), pic(3)].join("\n\n")).map((b) => b.t)).toEqual(["pics"])
  expect(parse(`${pic(1)}\n\nText\n\n${pic(2)}`).map((b) => b.t)).toEqual(["p", "p", "p"])
  expect(parse(`Look: ${pic(1)}\n\n${pic(2)}`).map((b) => b.t)).toEqual(["p", "p"])
})

test("a click opens a picture among the others, and the arrow keys go on and around", async () => {
  pictureHome.set(HOME)
  const box = await show(<Markdown text={[pic(1), pic(2), pic(3)].join("\n\n")} />)
  const all = [...box.querySelectorAll<HTMLAnchorElement>(".md-pics a.md-pic")]
  expect(all.length).toBe(3)
  await act(async () => { all[2].click() })
  const big = () => document.querySelector<HTMLImageElement>('[role="dialog"] img')?.src
  expect(big()).toBe(at(3))
  expect(document.body.textContent).toContain("3 of 3")
  await act(async () => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })) })
  expect(big()).toBe(at(1))
  await act(async () => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })) })
  expect(big()).toBe(at(3))
  expect(document.body.textContent).toContain("Download all 3")
})

test("a text that was there before the storage's address is drawn again with its pictures", async () => {
  const box = await show(<Markdown text={pic(1)} />)
  expect(box.querySelector("img")).toBeNull()
  await act(async () => { pictureHome.set(HOME) })
  expect(box.querySelector("img")).not.toBeNull()
})

test("the engine's tools stand between the thinking, without their text in it, and open", async () => {
  const box = await show(<Worked reasoning="Hm.\n\nBLOCKSo." steps={[step({ from: 5, to: 10 })]} running={false} open={false} thinks={(p) => <p className="think">{p.text}</p>} />)
  expect([...box.querySelectorAll(".think")].some((x) => x.textContent!.includes("BLOCK"))).toBe(false)
  const line = box.querySelector("button")!
  expect(line.textContent).toContain("Ranls -la")
  await act(async () => { line.click() })
  expect(box.textContent).toContain("total 0")
})

test("a call that failed, one that runs and one that was stopped say so", async () => {
  const shown = async (s: PrivateStep, open: boolean) => { const b = await show(<Worked reasoning="" steps={[s]} running={open} open={open} thinks={() => null} />); const t = b.textContent!; await act(async () => root!.unmount()); return t }
  expect(await shown(step({}, { ok: false, result: "no such file" }), false)).toContain("failed")
  expect(await shown(step({ ms: null, from: null, to: null }, { ok: undefined, result: undefined }), true)).toContain("Running")
  expect(await shown(step({ ms: null, from: null, to: null }, { ok: undefined, result: undefined }), false)).toContain("stopped")
  expect(wordsFor({ tool: "internal_my_tool", args: "{}" }, false).said).toBe("Ran my tool")
})
