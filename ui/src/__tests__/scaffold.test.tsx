// Scaffold smoke: proves `bun test` + happy-dom + Testing Library + the "@"
// alias and the token-bearing App all wire up. Feature tests port from the
// vanilla .cjs suites in the later tasks.
import { describe, expect, it } from "bun:test"

import { render, screen } from "@testing-library/react"

import App from "@/App"

describe("scaffold", () => {
  it("renders the BASALT-X placeholder through the glass token pipeline", () => {
    render(<App />)
    expect(screen.getByText("BASALT-X")).toBeTruthy()
  })
})