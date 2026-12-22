// Port of serve/tests/test_web_orb.cjs part 1: the orb state machine is a pure
// function of what the chat is doing, and every state has its own accessible
// name. (The orb UI + live-region behaviour lives in chatUi.test.tsx.)
import { describe, expect, test } from "bun:test"

import { t } from "@/lib/strings"

import { ORB_NAME_KEYS, orbState, orbTitle, type OrbStateInput } from "../orbState"

const S = (o: Partial<OrbStateInput> = {}) =>
  orbState({ busy: false, phase: null, approvals: 0, error: false, open: false, ...o })

describe("orbState truth table", () => {
  test("defaults to idle", () => {
    expect(S()).toBe("idle")
  })

  test("a request in flight is thinking before answer tokens", () => {
    expect(S({ busy: true, phase: "wait" })).toBe("thinking") // request sent, waiting for the first token
    expect(S({ busy: true, phase: "think" })).toBe("thinking") // reasoning tokens
    expect(S({ busy: true, phase: "tool" })).toBe("thinking") // running a tool between rounds
  })

  test("answer tokens make it streaming", () => {
    expect(S({ busy: true, phase: "answer" })).toBe("streaming")
  })

  test("approval wins over everything", () => {
    expect(S({ approvals: 1 })).toBe("approval")
    expect(S({ approvals: 1, busy: true, phase: "answer" })).toBe("approval") // over streaming
    expect(S({ approvals: 1, busy: true, phase: "wait", error: true })).toBe("approval") // over thinking and error
  })

  test("an error shows until the panel is opened", () => {
    expect(S({ error: true })).toBe("error")
    expect(S({ error: true, open: true })).toBe("idle") // not shown once the panel is open
    expect(S({ error: true, busy: true, phase: "wait" })).toBe("thinking") // a new request replaces the error
  })
})

describe("orb accessible names", () => {
  const names = (["idle", "thinking", "streaming", "approval", "error"] as const).map((s) => t(ORB_NAME_KEYS[s]))

  test("every state has its own name, led by Open chat", () => {
    expect(new Set(names).size).toBe(5)
    for (const n of names) expect(n.startsWith("Open chat")).toBe(true)
    expect(t(ORB_NAME_KEYS.idle)).toBe("Open chat")
    expect(t(ORB_NAME_KEYS.approval)).toMatch(/approval needed/)
  })

  test("the title swaps the lead-in (vanilla sync())", () => {
    expect(orbTitle("Open chat, thinking")).toBe("Chat, thinking")
    expect(orbTitle("Open chat")).toBe("Chat")
  })
})
