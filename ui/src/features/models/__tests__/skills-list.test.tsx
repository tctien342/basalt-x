/** Finding a skill among many: the search and the two filters, what is said about them, and that they are still there on the way back. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"

import { TooltipProvider } from "@/components/ui/tooltip"
import { optionsOf, pickOption } from "../../../test-select"
import type { Skill } from "../domain"
import SkillsPage from "../SkillsPage"

const real = globalThis.fetch
const skills: Skill[] = [
  ...Array.from({ length: 147 }, (_, i) => ({ id: `s${i}`, name: `Skill number ${i}`, description: "Does one thing", pack: i % 2 ? "acme/skills" : "umbra/tools", source: { url: "https://example.org" }, users: [] })),
  { id: "letters", name: "Viết thư", description: "Tiếng Việt tự nhiên", source: { own: true }, users: ["m-writer"] },
  { id: "charts", name: "Charts", description: "Draws charts", pack: "acme/skills", source: { url: "https://example.org" }, users: ["m-trader", "m-writer"] },
  { id: "shell", name: "Shell", description: "Reads a script", pack: "acme/skills", source: { url: "https://example.org" }, users: [] },
]
const CHOICES = Array.from({ length: 12 }, (_, i) => ({ name: i < 3 ? `chart-${i}` : `other-${i}`, path: `skills/${i}`, description: "" }))
beforeEach(() => {
  globalThis.fetch = (async (input: string, init?: RequestInit) => {
    const path = String(input)
    return new Response(JSON.stringify(init?.method === "POST" ? { choices: CHOICES } : path === "/v1/skills" ? { skills } : { base: "m-base", aliases: [] }))
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
const open = async () => {
  const router = createMemoryRouter([{ path: "/skills/:id?", element: <SkillsPage /> }, { path: "/away", element: <p>away</p> }], { initialEntries: ["/skills"] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  await screen.findByRole("searchbox", { name: "Search skills" })
  return router
}
const box = () => screen.getByRole("searchbox", { name: "Search skills" }) as HTMLInputElement
const type = (text: string) => fireEvent.change(box(), { target: { value: text } })
const pick = (name: string) => screen.getByRole("combobox", { name })
const names = () => screen.queryAllByRole("button", { name: /^Actions for / }).map((b) => b.getAttribute("aria-label")!.slice(12)).sort()

test("finds by name, purpose and alias, says how many, and Esc empties it", async () => {
  await open()
  expect(names()).toHaveLength(150)
  fireEvent.keyDown(document.body, { key: "/" })
  expect(document.activeElement).toBe(box())
  type("tieng viet"); expect(names()).toEqual(["Viết thư"])
  expect(screen.getByRole("status").textContent).toBe("1 of 150")
  type("m-writer"); expect(names()).toEqual(["Charts", "Viết thư"])
  fireEvent.keyDown(box(), { key: "Escape" })
  expect(box().value).toBe(""); expect(document.activeElement).toBe(box())
  expect(names()).toHaveLength(150)
})

test("where a skill is from and who uses it narrow the list, together with the search", async () => {
  await open()
  expect((await optionsOf(pick("Where from"))).map((o) => o.text)).toEqual(["From anywhere", "Yours (1)", "acme/skills (75)", "umbra/tools (74)"])
  await pickOption(pick("Used by"), "@m-writer"); expect(names()).toEqual(["Charts", "Viết thư"])
  await pickOption(pick("Where from"), "own"); expect(names()).toEqual(["Viết thư"])
  type("charts"); expect(names()).toEqual([])
  expect(screen.getByText("No skill matches “charts”")).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "Show all" }))
  expect(names()).toHaveLength(150); expect(box().value).toBe("")
})

test("what was searched is still there on the way back", async () => {
  const router = await open()
  type("chart"); await pickOption(pick("Used by"), "@m-trader")
  await act(() => router.navigate("/away")); expect(screen.getByText("away")).toBeTruthy()
  await act(() => router.navigate(-1))
  expect(box().value).toBe("chart"); expect(names()).toEqual(["Charts"])
})

test("among the skills of a repository, selecting all is for those that are seen", async () => {
  await open()
  fireEvent.click(screen.getByRole("button", { name: "Add from skills.sh" }))
  const sheet = within(screen.getByRole("dialog"))
  fireEvent.change(sheet.getByLabelText(/^Source/), { target: { value: "acme/skills" } })
  await act(async () => { fireEvent.click(sheet.getByRole("button", { name: "Add skill" })); await new Promise((r) => setTimeout(r, 10)) })
  expect(sheet.getByRole("button", { name: "Add 12 skills" })).toBeTruthy()
  fireEvent.click(sheet.getByRole("checkbox", { name: "Select all" })); expect((sheet.getByRole("button", { name: "Add 0 skills" }) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.change(sheet.getByRole("searchbox", { name: "Search these skills" }), { target: { value: "chart" } })
  fireEvent.click(sheet.getByRole("checkbox", { name: "Select these 3" }))
  // Esc empties the search, and the sheet with what is picked stays
  fireEvent.keyDown(sheet.getByRole("searchbox"), { key: "Escape" })
  expect((sheet.getByRole("searchbox") as HTMLInputElement).value).toBe("")
  expect(sheet.getByRole("button", { name: "Add 3 skills" })).toBeTruthy()
})
