// Scaffold smoke: proves `bun test` + happy-dom + Testing Library + the "@"
// alias and the token-bearing App all wire up. The Task 1 shell replaced the
// placeholder, so the assertion is the shell wordmark link.
import { describe, expect, it } from "bun:test"

import { render, screen } from "@testing-library/react"

import App from "@/App"

describe("scaffold", () => {
  it("renders the BASALT-X shell through the glass token pipeline", () => {
    render(<App />)
    expect(screen.getByRole("link", { name: "BASALT-X home" })).toBeTruthy()
  })
})