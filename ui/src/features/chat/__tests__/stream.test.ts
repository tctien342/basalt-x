// A streamed answer must look like the same text drawn at once, at every moment, and leave finished parts alone.
import { expect, test } from "bun:test"

import { renderMarkdown } from "@/lib/md"
import { createStream, lastBreak } from "../stream"

const TEXT = [
  "# Title\n\nA paragraph with **bold** and `code`.\nIt goes on.\n\n**A bold start** of another one.\n\n",
  "- one\n\n- two, loose\n\n  still two\n\n      code in two\n\nAfter the list.\n\n1. first\n2. second\n\n10. tenth\n\n",
  "```py\ndef f():\n\n    return 1\n\nNot a paragraph\n```\n\nText.\n\n~~~\n```\n\nin tildes\n~~~\n\n",
  "- a\n  ```\nfoo\n\nbar\n\n```\n\nin a fence that the list confused\n\n```\n\n",
  "Long enough to be left behind. ".repeat(60), "\n\n- a\n\n", "- a list that goes on for long. ".repeat(60), "\n\n",
  "> quote\n\n> another\n\n| a | b |\n|---|--:|\n| 1 | 2 |\n\n---\n\nEnd[1](https://a.example/).\n\n* star\n\n    indented\n\nLast words",
].join("")

test("every beginning of a text looks as if it was drawn at once", () => {
  const box = document.createElement("div"), stream = createStream(box)
  for (let n = 1; n <= TEXT.length; n += 7) {
    stream.update(TEXT.slice(0, n))
    expect(box.innerHTML).toBe(renderMarkdown(TEXT.slice(0, n)).innerHTML)
  }
  stream.update("Something else")
  expect(box.innerHTML).toBe("<p>Something else</p>")
})

test("what is finished is not touched again", () => {
  const box = document.createElement("div"), stream = createStream(box)
  const long = `${"One. ".repeat(200)}\n\n${"Two. ".repeat(200)}\n\nThree`
  stream.update(long)
  const [one, two] = box.children
  stream.update(`${long} goes on.\n\nFour`)
  expect([box.children[0] === one, box.children[1] === two, box.children.length]).toEqual([true, true, 4])
})

test("no break inside a fence, or where a list could go on", () => {
  expect(lastBreak("a\n\nb\n\nc", 0)).toBe(6)
  expect(lastBreak("a\n\n```\n\nb", 0)).toBe(3)
  expect(lastBreak("- a\n\n- b\n\n  c\n\n1", 0)).toBe(0)
})

test("a list that grows keeps the items it has", () => {
  const box = document.createElement("div"), stream = createStream(box)
  const text = `1. one\n2. **two**\n${Array.from({ length: 200 }, (_, i) => `${i + 3}. item`).join("\n")}\n`
  stream.update(text)
  const [first, last] = [box.querySelector("li")!, [...box.querySelectorAll("li")].at(-1)!]
  stream.update(`${text}   goes on\n203. new`)
  const items = [...box.querySelectorAll("li")]
  expect([items[0] === first, items[201] === last, items.length]).toEqual([true, false, 203])
  expect(box.innerHTML).toBe(renderMarkdown(`${text}   goes on\n203. new`).innerHTML)
  stream.update(text.replace("1. one", "- one"))
  expect(box.innerHTML).toBe(renderMarkdown(text.replace("1. one", "- one")).innerHTML)
})
