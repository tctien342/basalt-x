import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { cleanup, render } from "@testing-library/react"

import { Glider, Progress, Roll, Rows, Swap } from ".."

afterEach(cleanup)
const list = (keys: string[]) => <Rows as="ul">{keys.map((k) => <li key={k}>{k}</li>)}</Rows>

describe("when nothing may move", () => {
  const old = Element.prototype.animate
  beforeEach(() => { delete (Element.prototype as { animate?: unknown }).animate })
  afterEach(() => { if (old) Element.prototype.animate = old })

  test("a number is at once the new one", () => {
    const { container, rerender } = render(<Roll>12 tok/s</Roll>)
    rerender(<Roll>48 tok/s</Roll>)
    expect(container.textContent).toBe("48 tok/s")
  })
  test("a list has only the rows it was given", () => {
    const { container, rerender } = render(list(["a", "b", "c"]))
    rerender(list(["c", "d"]))
    expect(container.textContent).toBe("cd")
  })
})

describe("when things move", () => {
  const old = Element.prototype.animate, calls: Element[] = []
  let done: (() => void)[] = []
  beforeEach(() => {
    calls.length = 0; done = []
    Element.prototype.animate = function (this: Element) { calls.push(this); return { finished: new Promise<void>((r) => done.push(r)), cancel() {} } as unknown as Animation }
  })
  afterEach(() => { Element.prototype.animate = old })

  test("a row that left fades out hidden from readers, then it is gone", async () => {
    const { container, rerender } = render(list(["a", "b"]))
    expect(calls.length).toBe(2)
    rerender(list(["b", "c"]))
    const ghost = container.querySelector("[data-ghost]")!
    expect(ghost.textContent).toBe("a"); expect(ghost.getAttribute("aria-hidden")).toBe("true")
    rerender(list(["b", "c"]))
    expect(container.querySelectorAll("[data-ghost]").length).toBe(1)
    done.forEach((f) => f()); await Promise.resolve(); await new Promise((r) => setTimeout(r, 0))
    expect(container.textContent).toBe("bc")
  })
  test("a number ends on the real text", async () => {
    const { container, rerender } = render(<Roll ms={40}>1,000</Roll>)
    rerender(<Roll ms={40}>2,500</Roll>)
    expect(container.textContent).toBe("1,000")
    await new Promise((r) => setTimeout(r, 200))
    expect(container.textContent).toBe("2,500")
  })
})

test("tab content comes from the side of its tab, and does not move at first", () => {
  const { container, rerender } = render(<Swap id="a" order={1}>a</Swap>), from = () => (container.firstChild as HTMLElement).style.getPropertyValue("--from")
  expect(from()).toBe("0")
  rerender(<Swap id="b" order={0}>b</Swap>); expect(from()).toBe("-1")
  rerender(<Swap id="c" order={2}>c</Swap>); expect(from()).toBe("1")
})
test("progress says how far it is, or that nobody knows", () => {
  const { getByRole, rerender } = render(<Progress value={0.42} label="Loading" />)
  expect(getByRole("progressbar").getAttribute("aria-valuenow")).toBe("42")
  rerender(<Progress value={null} label="Loading" />)
  expect(getByRole("progressbar").hasAttribute("aria-valuenow")).toBe(false)
})
test("a gliding mark that has gone does not mind a late call of its observer", () => {
  const old = globalThis.ResizeObserver, calls: (() => void)[] = []
  globalThis.ResizeObserver = class { constructor(f: () => void) { calls.push(f) } observe() {} unobserve() {} disconnect() {} } as never
  try {
    const { unmount } = render(<div><Glider className="x" /><b data-on="" /></div>)
    calls[0]()
    unmount()
    expect(calls[0]).not.toThrow()
  } finally { globalThis.ResizeObserver = old }
})

test("a gliding mark follows the choice without being drawn again itself", async () => {
  const mark = <Glider className="x" />     // the same element each time, as the React Compiler keeps it
  const Two = ({ on }: { on: number }) => <div>{mark}{[0, 1].map((i) => <b key={i} data-on={on === i ? "" : undefined} ref={(e) => { if (e) Object.defineProperty(e, "offsetLeft", { value: i * 40, configurable: true }) }} />)}</div>
  const { container, rerender } = render(<Two on={0} />), at = () => container.querySelector("i")!.style.transform
  expect(at()).toBe("translate(0px, 0px)")
  rerender(<Two on={1} />)
  await new Promise((r) => setTimeout(r, 5))
  expect(at()).toBe("translate(40px, 0px)")
})
