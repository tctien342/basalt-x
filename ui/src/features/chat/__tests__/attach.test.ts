// Files that go with a question.
import { afterEach, expect, test } from "bun:test"

import { decode, partOf, readFile, sizeWords, textOf } from "../attach"
import { SHOWS } from "../store"
import { createChat } from "./ready"

const real = globalThis.fetch
afterEach(() => { globalThis.fetch = real; localStorage.clear() })

test("text of any name is read, and what is no text is refused", async () => {
  const a = await readFile(new File(["xin chào"], "a.log"))
  expect([a.type, a.size, textOf(a)]).toEqual(["text/plain", 9, "xin chào"])
  expect(partOf(a)).toMatchObject({ type: "file", file: { filename: "a.log" } })
  for (const [file, why] of [[new File([new Uint8Array([80, 75, 0, 0])], "a.zip"), /only pictures/], [new File([], "a.txt"), /empty/], [new File([new Uint8Array(4 << 20)], "big.txt"), /larger than 3 MB/]] as const) expect(readFile(file)).rejects.toThrow(why)
  expect([decode(new Uint8Array([0xff, 0xfe, 65, 0])), decode(new Uint8Array([233]))]).toEqual(["A", "é"])
  expect([sizeWords(600), sizeWords(4200), sizeWords(2.5e6)]).toEqual(["600 B", "4 KB", "2.5 MB"])
})
test("a document keeps its kind, and one that is not kept any more is said to be gone", async () => {
  expect(partOf(await readFile(new File(["%PDF"], "r.PDF")))).toMatchObject({ file: { filename: "r.PDF", file_data: expect.stringMatching(/^data:application\/pdf;base64,/) } })
  expect(partOf({ name: "y.png", type: "image/png", size: 1, url: "data:image/png;base64,AA==" })).toMatchObject({ type: "image_url", filename: "y.png" })
  expect(partOf({ name: "x.png", type: "image/png", size: 1, url: "" })).toMatchObject({ type: "text", text: expect.stringContaining("x.png is not kept") })
})
test("a question with files, with engine work off: no tools, only what the page can draw", async () => {
  const bodies: any[] = []
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if (url !== "/v1/chat/completions") return new Response("{}", { status: 404 })
    bodies.push(JSON.parse(init.body as string))
    return new Response('data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
  }) as typeof fetch
  const chat = createChat(), file = await readFile(new File(["1,2"], "t.csv"))
  chat.setWork(false); await chat.send("Sum?", [file])
  expect(bodies[0].tool_choice).toBe("none")
  expect(bodies[0].messages[0]).toEqual({ role: "system", content: SHOWS })
  expect(bodies[0].messages.at(-1)).toMatchObject({ role: "user", content: [{ type: "file" }, { type: "text", text: "Sum?" }] })
  expect(bodies[0].tools).toBeUndefined()
  chat.setWork(true); await chat.send("And now?")
  expect([bodies[1].tool_choice, bodies[1].tools.length > 20, bodies[1].messages.some((m: any) => Array.isArray(m.content) && m.content.length === 2)]).toEqual(["auto", true, true])   // the file stays in the conversation
})
