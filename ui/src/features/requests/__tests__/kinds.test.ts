import { describe, expect, it } from "bun:test"

import { givenOf, givesBack, langOf, readAs, sheets, startOf, withoutFiles } from "../kinds"

describe("what a text is", () => {
  it("shows by itself: JSON, a difference, or words", () => {
    expect(readAs('{"a":[1]}')).toEqual({ text: '{\n  "a": [\n    1\n  ]\n}', lang: "json" })
    expect(readAs("[note] not JSON").lang).toBe("")
    expect(readAs("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@", "python").lang).toBe("diff")
    expect(readAs("x = 1", "python").lang).toBe("python")
  })
  it("follows from the call: a file in its language, a command, a change", () => {
    expect([langOf("/a/tide.py"), langOf("Makefile"), langOf(3)]).toEqual(["python", "", ""])
    expect([givesBack('{"file_path":"/a/tide.py"}'), givesBack('{"command":"cat a.py"}'), givesBack("cut {")]).toEqual(["python", "", ""])
    expect(givenOf("Bash", '{"command":"ls","timeout":5}')).toEqual({ short: [["timeout", "5"]], long: [{ label: "command", text: "ls", lang: "bash" }] })
    expect(givenOf("Edit", '{"file_path":"a.ts","old_string":"a\\nb","new_string":"c"}')).toEqual({ short: [["file_path", "a.ts"]], long: [{ label: "Change", lang: "diff", text: "-a\n-b\n+c" }] })
    expect(givenOf("Edit", '{"file_path":"a')).toBeNull()
  })
})

it("names the files that the server left out, and only those", () => {
  expect(withoutFiles("Look:\n[image/png, 292 KB]\nand ![x](image/png,3KB) [image]")).toEqual(["Look:\n", { kind: "image/png", size: "292" }, "\nand ", { kind: "image/png", size: "3" }, " [image]"])
  expect(withoutFiles("a [link](https://x.example) and list[0]")).toEqual(["a [link](https://x.example) and list[0]"])
  expect(withoutFiles("[image]")).toEqual([{ kind: "image", size: "" }])
})

it("cuts long texts at the ends of lines and loses nothing", () => {
  const text = Array.from({ length: 500 }, (_, i) => `line ${i}`).join("\n")
  expect(sheets(text).join("\n")).toBe(text)
  expect(sheets(text)).toHaveLength(7)
  expect(text.startsWith(startOf(text, 1000)) && text[startOf(text, 1000).length]).toBe("\n")
  expect(startOf("short", 1000)).toBe("short")
})
