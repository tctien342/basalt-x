// The cards that wait for the user: several changes, and questions.
import { afterEach, expect, mock, test } from "bun:test"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"

import { Approval, Questions } from "../cards"
import { chat } from "../threads"

const c = chat(), was = { ...c }, base = c.get()
const show = (patch: object) => { c.get = () => at; const at = { ...base, ...patch } }
afterEach(() => { cleanup(); Object.assign(c, was) })

test("what cannot be undone is not ticked, and the ticked ones are sent", () => {
  show({ cards: [{ id: "a", change: { what: "Save it" }, doubt: "" }, { id: "b", change: { what: "Delete it", always: true }, doubt: "Auto always asks before this." }] })
  c.decide = mock(() => {})
  render(<Approval />)
  expect([screen.getByLabelText<HTMLInputElement>("Save it").checked, screen.getByLabelText<HTMLInputElement>("Delete it").checked]).toEqual([true, false])
  fireEvent.click(screen.getByText("Approve 1 of 2"))
  expect([...(c.decide as any).mock.calls[0][0]]).toEqual(["a"])
  fireEvent.click(screen.getByLabelText("Delete it"))
  fireEvent.click(screen.getByText("Approve all 2"))
  expect([...(c.decide as any).mock.calls[1][0]]).toEqual(["a", "b"])
  fireEvent.click(screen.getByText("Decline all"))
  expect((c.decide as any).mock.calls[2][0]).toBe(false)
})

test("questions: one or more options, own words, left open", () => {
  show({ questions: [{ question: "Which?", options: [{ label: "A" }, { label: "B" }], multiple: false }, { question: "Parts?", options: [{ label: "X" }, { label: "Y" }], multiple: true }, { question: "Name?", options: [], multiple: false }] })
  c.answerQuestions = mock(() => {})
  render(<Questions />)
  expect(screen.getByText<HTMLButtonElement>("Send answers").disabled).toBe(true)
  for (const l of ["A", "B", "X", "Y"]) fireEvent.click(screen.getByLabelText(l))
  fireEvent.change(screen.getByLabelText("Your own answer to: Parts?"), { target: { value: "and Z" } })
  fireEvent.click(screen.getByText("Send 2 of 3 answers"))
  expect((c.answerQuestions as any).mock.calls[0][0]).toEqual([{ chosen: ["B"], text: "" }, { chosen: ["X", "Y"], text: "and Z" }, { chosen: [], text: "" }])
  fireEvent.click(screen.getByText("Skip"))
  expect((c.answerQuestions as any).mock.calls[1][0]).toBe(null)
})
