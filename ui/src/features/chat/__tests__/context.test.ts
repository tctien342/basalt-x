// What fills the context: the engine's count where there is one, estimates for what came since, and parts that add up.
import { expect, test } from "bun:test"

import type { ContextView } from "@/api/types"
import { partsOf, perToken, usedOf } from "../context"
import type { Message } from "../store"

const user = (n: number, more: Partial<Message> = {}): Message => ({ role: "user", content: "x".repeat(n), ...more })
const said = (n: number, more: Partial<Message> = {}): Message => ({ role: "assistant", content: "y".repeat(n), ...more })
const total = (parts: { tokens: number }[]) => parts.reduce((n, p) => n + p.tokens, 0)

test("without a count it is what stands before the chat and the characters; with one, that and what came since", () => {
  expect(usedOf([], 0, 3500)).toBe(3500)
  expect(usedOf([user(360)], 0, 3500)).toBe(3600)
  expect(usedOf([user(360), said(720, { meta: { context: 9000 } }), user(360)], 720, 3500)).toBe(9300)
})

test("a token is as long as in this chat's replies, over all rounds of each", () => {
  expect(perToken([user(9), said(10)])).toBe(3.6)
  expect(perToken([user(9), said(0, { reasoning_content: "t".repeat(1000) }), { role: "tool", content: "r".repeat(9999) }, said(1000, { meta: { tokens: 1000 } })])).toBe(2)
})

test("the parts add up to the total, whether the estimates come to more or to less", () => {
  const messages = [user(3600), said(3600, { reasoning_content: "t".repeat(7200) })], blocks = [{ name: "rules", tokens: 900 }, { name: "notes", tokens: 100 }]
  const of = (all: number, more: object = {}) => partsOf({ messages, live: null, blocks, page: 0, total: all, ...more })
  expect(of(3000).map((p) => [p.id, p.tokens])).toEqual([["rules", 900], ["notes", 100], ["asked", 500], ["thought", 1000], ["said", 500]])
  expect(of(10_000).at(-1)).toMatchObject({ id: "rest", tokens: 5000 })
  expect(total(of(10_000))).toBe(10_000)
  // a picture or a PDF: only the server knows its tokens
  const withFile = partsOf({ messages: [user(360, { files: [{ name: "a.png", type: "image/png", size: 9, url: "data:x" }] })], live: null, blocks, page: 0, total: 3000 })
  expect(withFile.find((p) => p.id === "files")!.tokens).toBe(1900)
})

test("a folded chat is shown as the server keeps it", () => {
  const load = { pins: 10, facts: 20, flow: 30, tail: 40, out: 0, total: 100 }, view: ContextView = { budget: load, used: load, nodes: [], archived: 0 }
  expect(partsOf({ messages: [user(99_999)], live: null, blocks: [{ name: "rules", tokens: 50 }], page: 0, total: 150, view }).map((p) => p.id)).toEqual(["rules", "pins", "facts", "flow", "tail"])
})
