/** The select: one of a list with titles and descriptions; long lists can be searched. */
import { useState } from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import { optionsOf, pickOption } from "../../../test-select"
import { Field } from "../fields"
import { matching, Select, SelectMany, type Option } from "../select"

afterEach(cleanup)
const FEW: Option[] = [{ value: "", title: "As the engine is set", about: "Follows it" }, { value: "q", title: "Quality" }, { value: "p", title: "Performance", about: "Faster" }, { value: "x", title: "Refused", disabled: true }]
const many: Option[] = Array.from({ length: 30 }, (_, i) => ({ value: `a${i}`, title: `Alias ${i}`, about: i === 7 ? "Viết tiếng Việt" : undefined, group: i < 15 ? "Live" : "Testing" }))
const key = async (k: string) => { await act(async () => { fireEvent.keyDown(document.activeElement!, { key: k }) }) }
const shown = (options: Option[], value: string, got: string[] = []) => { render(<Field label="Mode">{(c) => <Select {...c} options={options} value={value} onChange={(v) => got.push(v)} />}</Field>); return got }

test("has its label, shows the title, and gives what is picked, also the empty value", async () => {
  const got = shown(FEW, "q"), box = screen.getByLabelText("Mode") as HTMLButtonElement
  expect([box.textContent, box.value, box.type]).toEqual(["Quality", "q", "button"])
  expect(await optionsOf(box)).toEqual([{ value: "", text: "As the engine is set", disabled: false }, { value: "q", text: "Quality", disabled: false }, { value: "p", text: "Performance", disabled: false }, { value: "x", text: "Refused", disabled: true }])
  await pickOption(box, ""); await pickOption(box, "q"); await pickOption(box, "x").catch(() => {})
  expect(got).toEqual([""])   // the one it has is no change, a disabled one no choice
})

test("arrows, letters and Enter", async () => {
  const got = shown(FEW, "")
  screen.getByLabelText("Mode").focus()
  await key("ArrowDown")
  expect(screen.queryByPlaceholderText("Search")).toBeNull()
  screen.getByText("Follows it")
  await key("p"); await key("Enter")
  expect([got, screen.queryAllByRole("option").length]).toEqual([["p"], 0])
})

test("a long list is searched by title and description, without accents", async () => {
  const got = shown(many, "a3")
  await act(async () => { fireEvent.click(screen.getByLabelText("Mode")) })
  const search = screen.getByPlaceholderText("Search")
  await act(async () => { fireEvent.change(search, { target: { value: "tieng viet" } }) })
  expect(screen.getAllByRole("option").map((o) => o.dataset.option)).toEqual(["a7"])
  await act(async () => { fireEvent.change(search, { target: { value: "nothing" } }) })
  screen.getByText(/Nothing here matches/)
  await act(async () => { fireEvent.change(search, { target: { value: "testing 2" } }) })
  await act(async () => { fireEvent.keyDown(search, { key: "Enter" }) })
  expect(got).toEqual(["a20"])
  expect(matching(many, "đ")).toEqual([])
})

test("a value that no option has shows the placeholder", () => {
  render(<Select aria-label="Add" options={FEW.slice(1)} value="" onChange={() => {}} placeholder="Add one…" />)
  expect(screen.getByRole("combobox", { name: "Add" }).textContent).toBe("Add one…")
})

test("several of a list: it stays open, none takes the others away, and no more than the most", async () => {
  const got: string[][] = [], options = [{ value: "", title: "None" }, ...["a", "b", "c"].map((v) => ({ value: v, title: v.toUpperCase() }))]
  function Host() { const [v, set] = useState<string[]>([]); return <SelectMany aria-label="Which" options={options} value={v} most={2} onChange={(to) => { got.push(to); set(to) }} /> }
  render(<Host />)
  const box = screen.getByRole("combobox", { name: "Which" }), one = (v: string) => screen.getAllByRole("option").find((o) => o.dataset.option === v)!
  expect(box.textContent).toBe("None")
  await act(async () => { fireEvent.click(box) })
  for (const v of ["b", "a", "c", "b"]) await act(async () => { fireEvent.click(one(v)) })
  expect(got).toEqual([["b"], ["b", "a"], ["a"]])
  await act(async () => { fireEvent.click(one("c")) })
  expect(box.textContent).toBe("2: A, C")
  expect(one("b").getAttribute("aria-disabled")).toBe("true")
  await act(async () => { fireEvent.click(one("")) })
  expect([got.at(-1), box.textContent]).toEqual([[], "None"])
})
