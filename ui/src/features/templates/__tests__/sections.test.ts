import { expect, test } from "bun:test"

import { searched, sectionFor, sectionsOf } from "../sections"

const TEXT = "# Chat templates\n\nOne text.\n\n## The thinking (`opens`)\n\nIt begins with `<think>`.\n\n```jinja\n# no heading\n{{ a }}\n```\n\n## Whole\n\nSee `opens` too, and `tool.function.name`.\n\n```jinja template\n{{ b }}\n```\n\n## Tiếng Việt\n\nĐây."
const all = sectionsOf(TEXT)

test("sections, with their examples; a line in an example is no heading", () => {
  expect(all.map((s) => s.title)).toEqual(["Chat templates", "The thinking (opens)", "Whole", "Tiếng Việt"])
  expect(all[1].bits[1]).toEqual({ code: "# no heading\n{{ a }}", lang: "jinja", whole: false })
  expect(all[2].bits[1]).toEqual({ code: "{{ b }}", lang: "jinja", whole: true })
})
test("a word opens the section that has it in its title, else the first that names it, else none", () => {
  expect([sectionFor(all, "opens")?.title, sectionFor(all, "<think>")?.title, sectionFor(all, "function")?.title, sectionFor(all, "nothing")]).toEqual(["The thinking (opens)", "The thinking (opens)", "Whole", null])
})
test("a check opens its own section, and a word of the same name does not", () => {
  const some = sectionsOf("## Given\n\n`tools` are the tools.\n\n### Check `tools`\n\nEach is told.\n\n### Check `length`\n\nIt is short, see `trim`.")
  expect(["check tools", "tools", "check length", "check other", "check given", "trim", "length"].map((w) => sectionFor(some, w)?.title ?? null)).toEqual(["Check tools", "Given", "Check length", null, null, null, null])
})
test("every word is looked for, without its accents, titles first", () => {
  expect(searched(all, "tieng viet").map((s) => s.title)).toEqual(["Tiếng Việt"])
  expect(searched(all, "opens").map((s) => s.title)).toEqual(["The thinking (opens)", "Whole"])
  expect(searched(all, "opens nothing")).toEqual([])
})
