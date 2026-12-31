// The DOM for every test (bunfig.toml preload). The address matters: the router reads it.
import { GlobalRegistrator } from "@happy-dom/global-registrator"
import { afterEach } from "bun:test"
import { ReadableStream, TransformStream, WritableStream } from "stream/web"

import { kept } from "./lib/find"

GlobalRegistrator.register({ url: "http://localhost:3000/" })
Object.assign(globalThis, { ReadableStream, TransformStream, WritableStream })   // happy-dom's own are incomplete

const { clearToasts } = await import("./components/ui/toast")   // after the DOM is there: React looks for it when it is loaded
// All test files share one process, its modules and its browser store. What one test typed into a list, saved or said is not there in the next.
// (The conversation that is open is shared too: a test that writes in it ends with `threads.fresh()`.)
afterEach(() => { kept.clear(); clearToasts(); localStorage.clear() })

// Two rows of a list with the same key: React only says so, and rows that are gone stay on the page. Here it fails the test.
const say = console.error
console.error = (...what: unknown[]) => {
  if (String(what[0]).includes("two children with the same key")) throw new Error(`Two rows of one list have the key ${String(what[1])}`)
  say(...what)
}

// Nothing is laid out or painted here, so nothing is to move either: without `animate` the motion kit leaves no fading copies behind,
// which a test would find beside the real thing. The tests of the kit bring one of their own.
delete (Element.prototype as { animate?: unknown }).animate
