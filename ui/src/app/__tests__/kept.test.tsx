/** Pages that stay while another one is open: as they were, and silent. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { useEffect, useState } from "react"
import { createMemoryRouter, Link, RouterProvider, useLocation } from "react-router"

import { usePoll } from "@/lib/usePoll"
import { KeptPages } from "../kept"
import { Page, type Head } from "../page"

let asked: string[] = [], drawn: string[] = [], ended: string[] = []
beforeEach(() => { asked = []; drawn = []; ended = [] })
afterEach(cleanup)

function View() {
  const { pathname, search } = useLocation(), [n, setN] = useState(0)
  usePoll(`kept-test:${pathname}`, async () => { asked.push(pathname); return {} }, { intervalMs: 20 })
  useEffect(() => () => { ended.push(pathname) }, [pathname])
  drawn.push(pathname + search)
  return <Page title="A page"><Inside pathname={pathname} n={n} more={() => setN(n + 1)} /></Page>
}
function Inside({ pathname, n, more }: { pathname: string; n: number; more(): void }) {
  return <section data-testid={pathname}><input aria-label={`words of ${pathname}`} /><button onClick={more}>{pathname} {n}</button></section>
}
const HEAD: Head = { note: null, actions: null, tell: () => {} }
function Frame() {
  const { pathname } = useLocation()
  return <><Link to="/a">to a</Link><Link to="/b">to b</Link><Link to="/loose">to loose</Link>{["c", "d", "e", "f"].map((x) => <Link key={x} to={`/${x}`}>to {x}</Link>)}
    <main id="main"><KeptPages id={pathname} of="" kept={pathname !== "/loose"} order={0} head={HEAD} /></main></>
}
const open = (at: string) => render(<RouterProvider router={createMemoryRouter([{ element: <Frame />, children: [{ path: "*", element: <View /> }] }], { initialEntries: [at] })} />)
const main = () => document.querySelector("main")!
const wait = (ms: number) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
const go = async (to: string) => { fireEvent.click(screen.getByText(`to ${to}`)); await wait(5) }
const page = (path: string) => main().querySelector<HTMLElement>(`[data-testid="${path}"]`)
const seen = (path: string) => { const el = page(path); return !!el && !el.closest<HTMLElement>("[data-page]")!.style.display.includes("none") }

test("a page is as it was left when one comes back, with its scroll place", async () => {
  open("/a?q=1")
  fireEvent.change(page("/a")!.querySelector("input")!, { target: { value: "half a word" } })
  fireEvent.click(page("/a")!.querySelector("button")!)
  main().scrollTop = 120; fireEvent.scroll(main())
  await go("b")
  expect([seen("/a"), seen("/b"), main().scrollTop]).toEqual([false, true, 0])
  const was = page("/a")
  await go("a")
  expect([seen("/a"), seen("/b"), main().scrollTop]).toEqual([true, false, 120])
  expect(page("/a")).toBe(was)
  expect(was!.querySelector("input")!.value).toBe("half a word")
  expect(was!.querySelector("button")!.textContent).toBe("/a 1")
})

test("a hidden page asks the server for nothing, ends its effects and does not see the new address", async () => {
  open("/a?q=1"); await wait(60)
  expect(asked.filter((x) => x === "/a").length).toBeGreaterThan(1)
  await go("b")
  asked = []; drawn = []
  await wait(120)
  expect(asked.length).toBeGreaterThan(2)
  expect(new Set(asked)).toEqual(new Set(["/b"]))
  expect(ended).toContain("/a")
  expect(drawn.filter((x) => x.startsWith("/a") && x !== "/a?q=1")).toEqual([])
  await go("a")
  expect(asked.at(-1)).toBe("/a")     // read again at once
})

test("only a few stay, the one left longest ago goes; what is not to be kept goes at once", async () => {
  open("/a")
  await go("loose"); expect(page("/a")).toBeTruthy()
  await go("b"); expect(page("/loose")).toBeNull()
  for (const x of ["c", "d", "e"]) await go(x)
  expect(["/a", "/b", "/c", "/d", "/e"].map((x) => !!page(x))).toEqual([true, true, true, true, true])
  await go("a"); await go("f")
  expect(["/a", "/b", "/c", "/d", "/e", "/f"].map((x) => !!page(x))).toEqual([true, false, true, true, true, true])
})
