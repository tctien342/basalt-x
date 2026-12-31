// The DOM for every test (bunfig.toml preload). The address matters: the router reads it.
import { GlobalRegistrator } from "@happy-dom/global-registrator"
import { afterEach } from "bun:test"
import { ReadableStream, TransformStream, WritableStream } from "stream/web"

import { kept } from "./lib/find"

GlobalRegistrator.register({ url: "http://localhost:3000/" })
Object.assign(globalThis, { ReadableStream, TransformStream, WritableStream })   // happy-dom's own are incomplete

afterEach(() => kept.clear())   // what one test typed into a list is not there in the next

// Two rows of a list with the same key: React only says so, and rows that are gone stay on the page. Here it fails the test.
const say = console.error
console.error = (...what: unknown[]) => {
  if (String(what[0]).includes("two children with the same key")) throw new Error(`Two rows of one list have the key ${String(what[1])}`)
  say(...what)
}
