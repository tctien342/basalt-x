// The warning that a chat's sandbox was cleared: said with its reason, closed for that clearing alone, and never without one.
import { afterEach, expect, test } from "bun:test"
import { cleanup, fireEvent, render } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import { ClearedNote } from "../cleared"

afterEach(() => { cleanup(); localStorage.clear() })
const shown = (chat: string, cleared: Parameters<typeof ClearedNote>[0]["cleared"]) => { cleanup(); return render(<TooltipProvider><ClearedNote chat={chat} cleared={cleared} /></TooltipProvider>) }

test("each reason is said, and without a clearing there is nothing", () => {
  expect(shown("a", null).container.textContent).toBe("")
  expect(shown("a", undefined).container.textContent).toBe("")
  expect(shown("a", { at: 1, why: "idle" }).getByRole("status").textContent).toContain("nothing used it for 7 days")
  expect(shown("a", { at: 1, why: "room" }).getByRole("status").textContent).toContain("needed the room")
  expect(shown("a", { at: 1, why: "large" }).getByRole("status").textContent).toContain("over its size limit")
  expect(shown("a", { at: 1, why: "lost" }).getByRole("status").textContent).toContain("when the server started")
})

test("closed, it stays closed for that clearing of that chat", () => {
  const first = shown("a", { at: 1, why: "idle" })
  fireEvent.click(first.getByRole("button", { name: "Close" }))
  expect(first.container.textContent).toBe("")
  expect(shown("a", { at: 1, why: "idle" }).container.textContent).toBe("")
  expect(shown("a", { at: 2, why: "room" }).container.textContent).toContain("cleared")
  expect(shown("b", { at: 1, why: "idle" }).container.textContent).toContain("cleared")
})

test("a list in the browser that cannot be read closes nothing", () => {
  localStorage.setItem("basalt.chat.cleared", "{")
  expect(shown("a", { at: 1, why: "idle" }).container.textContent).toContain("cleared")
})
