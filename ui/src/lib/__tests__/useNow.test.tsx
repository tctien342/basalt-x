import { act, cleanup, render, screen } from "@testing-library/react"
import { afterEach, expect, setSystemTime, test } from "bun:test"

import { useNow } from "@/lib/useNow"

afterEach(() => { cleanup(); setSystemTime() })

test("the time moves on in its steps and draws once a step", async () => {
  let drawn = 0
  const Clock = () => { drawn++; return <p>{useNow(10)}</p> }
  setSystemTime(new Date(1_000_004_000))
  render(<Clock />)
  expect(screen.getByText("1000000")).toBeTruthy()
  setSystemTime(new Date(1_000_008_000))
  await act(() => new Promise((r) => setTimeout(r, 1100)))
  expect(drawn).toBe(1)
  setSystemTime(new Date(1_000_011_000))
  await act(() => new Promise((r) => setTimeout(r, 1100)))
  expect([screen.getByText("1000010") !== null, drawn]).toEqual([true, 2])
})
