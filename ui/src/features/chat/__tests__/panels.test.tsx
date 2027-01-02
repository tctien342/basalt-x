// The bar of the reply, and what the panels ask of the server. What they look like at work was driven in a browser.
import { afterEach, expect, test } from "bun:test"
import { act, cleanup, render } from "@testing-library/react"

import { createApi } from "@/api/client"
import { WayBar } from "../cockpit"
import { linkTo } from "../folder"
import { threads, chat } from "../threads"
import { Todos } from "../panels"

const real = globalThis.fetch
afterEach(() => { cleanup(); globalThis.fetch = real })

test("one bar: a part for what took time, as long as its share, and none for what did not happen", async () => {
  threads.fresh()
  globalThis.fetch = (async (url: string) => {
    if (url !== "/v1/chat/completions") return new Response("{}", { status: 404 })
    await new Promise((r) => setTimeout(r, 30))
    return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`)
  }) as typeof fetch
  const { container } = render(<><WayBar /><Todos /></>)
  expect(container.textContent).toBe("")
  await act(async () => { await chat().send("x") })
  const parts = [...container.querySelectorAll<HTMLElement>("[data-part]")]
  expect(parts.map((p) => p.dataset.part)).toContain("reading")
  expect(parts.map((p) => p.dataset.part)).not.toContain("tool")
  expect(container.textContent).not.toContain("Tools")
  expect(parts.every((p) => parseFloat(p.style.flexGrow) > 0)).toBe(true)
})

test("a file of the folder goes to the folder's addresses, a stored one to the storage", async () => {
  const asked: [string, unknown][] = []
  const api = createApi({ getKey: () => "", fetchImpl: (async (url: string, init: RequestInit) => { asked.push([url, init.body instanceof File ? init.body.name : init.body ? JSON.parse(init.body as string) : null]); return new Response("{}") }) as typeof fetch })
  const link = linkTo("c-0123456789abcdef", "/tmp/a b:c.txt")
  await api.tools.storedFile(link)
  await api.tools.storedPage(link, 2)
  await api.tools.storedText("https://files.example/x")
  await api.folder.upload("c-0123456789abcdef", "/tmp/shop", new File(["x"], "é&.txt"))
  const at = "/v1/folder/c-0123456789abcdef"
  expect(asked).toEqual([[`${at}/file`, { path: "/tmp/a b:c.txt" }], [`${at}/page`, { path: "/tmp/a b:c.txt", page: 2 }], ["/v1/tools/storage/text", { link: "https://files.example/x" }], [`${at}/upload?path=%2Ftmp%2Fshop&name=%C3%A9%26.txt`, "é&.txt"]])
})
