import { afterEach, expect, test } from "bun:test"
import { readFileSync } from "node:fs"
import { cleanup, render, screen } from "@testing-library/react"
import { compile } from "tailwindcss"

import { Meter } from "../meter"

afterEach(cleanup)
const kit = readFileSync(new URL("../../motion/motion.css", import.meta.url), "utf8")
const css = async (source: string, classes: string[]) => (await compile(source)).build(classes)

// A bar is a flex box: anything that lets a part grow draws it full, whatever its width says. That happened once.
test("a part of a bar is drawn as wide as its share of the total", async () => {
  render(<Meter label="Context" total={200} parts={[{ label: "Used", value: 34, className: "bg-read" }, { label: "Kept", value: 16, className: "bg-ember" }]} live />)
  const parts = [...screen.getByRole("img", { name: "Context" }).children] as HTMLElement[]
  expect(parts.map((p) => p.style.width)).toEqual(["17%", "8%"])
  expect(await css(`@tailwind utilities;\n${kit}`, parts.flatMap((p) => [...p.classList]))).not.toMatch(/flex(-grow)?:/)
})
test("no name of the motion kit is already a class of Tailwind: it would do both", async () => {
  const names = [...kit.matchAll(/@utility ([\w-]+)/g)].map((m) => m[1])
  expect(names.length).toBeGreaterThan(8)
  for (const name of names) expect([name, (await css("@tailwind utilities;", [name])).includes(`.${name}`)]).toEqual([name, false])
})
