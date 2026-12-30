// How a load looks in the conversation: one quiet line, nothing to open, and nothing for a call that brought nothing new.
import { afterEach, expect, test } from "bun:test"

import { cleanup, fireEvent, render, screen } from "@testing-library/react"

import { TooltipProvider } from "@/components/ui/tooltip"
import { Conversation } from "../conversation"
import { skillText } from "../skills"
import type { Message, ToolCall } from "../store"
import { chat } from "../threads"

// an empty chat shows the engine, which is not here
afterEach(() => { cleanup(); chat().restore([]) })

test("a load is one line; a tool that was called too early does not look as if it ran", () => {
  const call = (id: string, name: string): ToolCall => ({ id, type: "function", function: { name, arguments: '{"name":"m-a"}' } })
  const given = (id: string, content: string, skills: string[]): Message => ({ role: "tool", tool_call_id: id, content, meta: { skills } })
  chat().restore([{ role: "user", content: "make m-a" }, { role: "assistant", content: "", tool_calls: [call("a", "create_alias"), call("b", "create_alias")] },
    given("a", `not run\n\n${skillText(["aliases"])}`, ["aliases", "thinking"]), given("b", "not run", []), { role: "assistant", content: "Done" }])
  const { container } = render(<TooltipProvider><Conversation /></TooltipProvider>)
  const steps = [...container.querySelectorAll(".chat-step")].map((e) => e.textContent)
  expect(steps).toEqual(["Loaded: Aliases, Thinking templates"])
  expect(container.querySelector(".chat-step button")).toBeNull()
  expect(container.textContent).not.toMatch(/Created alias|protected aliases/)
})

test("of a very long chat the newest messages are drawn, the others on request", () => {
  chat().restore(Array.from({ length: 2001 }, (_, i): Message => ({ role: i % 2 ? "assistant" : "user", content: `word ${i}.` })))
  const { container } = render(<TooltipProvider><Conversation /></TooltipProvider>)
  const drawn = () => [...container.textContent!.matchAll(/word (\d+)\./g)].map((m) => Number(m[1]))
  expect([drawn()[0], drawn().at(-1)]).toEqual([1800, 2000])
  fireEvent.click(screen.getByText("Show earlier messages"))
  expect([drawn()[0], drawn().at(-1)]).toEqual([1600, 2000])
  cleanup()
  chat().restore([{ role: "user", content: "word 0." }])
  render(<TooltipProvider><Conversation /></TooltipProvider>)
  expect(screen.queryByText("Show earlier messages")).toBeNull()
})
