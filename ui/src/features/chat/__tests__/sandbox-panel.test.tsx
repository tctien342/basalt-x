// The Sandbox panel always has CPU and memory where there is a sandbox: what runs now, the last run, or nothing at rest.
import { afterEach, expect, test } from "bun:test"
import { cleanup, render, screen } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import type { Folder } from "../folder"
import { Sandbox } from "../sandbox"

afterEach(cleanup)
const figures = (over: Partial<Folder>) => {
  cleanup()
  render(<TooltipProvider><Sandbox folder={{ available: true, exists: true, running: false, files: 1, jobs: [], usage: null, ...over }} line={undefined} refresh={() => {}} onSeen={() => {}} /></TooltipProvider>)
  return ["CPU", "Memory"].map((name) => screen.queryByText(name)?.closest("div")?.querySelector("dd")?.textContent)
}

test("at rest nothing is used; a run that was not read yet is not called nothing", () => {
  expect(figures({})).toEqual(["0cores", "0MB"])
  expect(figures({ running: true })).toEqual(["–cores", "–MB"])
})

test("the last run, and no figures without a sandbox", () => {
  expect(figures({ usage: { now: null, last: { cpu: 2, peak: 211e6, seconds: 3 } } })[1]).toBe("211 MB, peak")
  expect(figures({ exists: false, cleared: { at: 1, why: "idle" } })).toEqual([undefined, undefined])
})
