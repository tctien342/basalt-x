import { afterEach, expect, test } from "bun:test"
import { cleanup, render, screen, waitFor } from "@testing-library/react"

import { PromptBlocks } from "../PromptBlocks"

const real = globalThis.fetch
afterEach(() => { cleanup(); globalThis.fetch = real })
const serve = (names: string[]) => { globalThis.fetch = (async () => Response.json({ blocks: names.map((name, i) => ({ name, tokens: 10 + i, text: `text ${i}` })) })) as unknown as typeof fetch }
const rows = () => [...document.querySelectorAll("li summary")].map((s) => s.querySelector("span:last-child")!.textContent)

// "format" comes several times. Keyed by the name alone, rows of the answer before stayed on the page.
test("after a save the list has exactly the blocks of the new answer, in its order", async () => {
  const errors: unknown[] = [], log = console.error
  console.error = (...a: unknown[]) => { errors.push(a[0]) }
  serve(["format", "rules", "format", "alias", "format", "tool", "format"])
  const page = render(<PromptBlocks name="m" stamp="1" />)
  await screen.findByText("91 tokens")
  expect(rows()).toEqual(["10", "11", "12", "13", "14", "15", "16"])
  for (const [stamp, names] of [["2", ["format", "alias", "format", "skills", "format"]], ["3", ["format", "rules", "format", "alias", "format", "tool", "notes", "format", "skills"]], ["4", ["alias", "format"]]] as const) {
    serve([...names])
    page.rerender(<PromptBlocks name="m" stamp={stamp} />)
    await waitFor(() => expect(rows()).toEqual(names.map((_, i) => String(10 + i))))
    expect(screen.getByRole("img").children.length).toBe(names.length)
  }
  console.error = log
  expect(errors.filter((e) => String(e).includes("key"))).toEqual([])
})
