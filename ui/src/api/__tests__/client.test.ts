/**
 * The typed client: URL shape of every endpoint family, auth header, error
 * mapping and the chat SSE stream. The fetch mock captures every request, so
 * these tests pin the wire contract the handler serves.
 */
import { describe, expect, it, mock } from "bun:test"

import { ApiError, createApi } from "@/api/client"

interface Captured {
  url: string
  init: RequestInit | undefined
}

interface MockOptions {
  status?: number
  body?: unknown
  /** A Response factory for the mock (stream tests need a fresh Response per call). */
  response?: () => Response
}

function withMockFetch(options: MockOptions = {}, apiOptions: { baseUrl?: string; getKey?: () => string } = {}) {
  const calls: Captured[] = []
  const fetchImpl = mock(async (input: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(input), init })
    if (options.response) return options.response()
    return new Response(JSON.stringify(options.body ?? {}), {
      status: options.status ?? 200,
      headers: { "content-type": "application/json" },
    })
  })
  const api = createApi({ fetchImpl: fetchImpl as unknown as typeof fetch, ...apiOptions })
  return { api, calls }
}

const headersOf = (init: RequestInit | undefined): Record<string, string> =>
  (init?.headers ?? {}) as Record<string, string>

const sseResponse = (text: string) =>
  new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text))
      controller.close()
    },
  }), { status: 200, headers: { "content-type": "text/event-stream" } })

describe("URL shapes", () => {
  it("reads", async () => {
    const { api, calls } = withMockFetch()
    await api.metrics()
    await api.slots()
    await api.logs({ after: 3, limit: 500 })
    await api.health()
    await api.models()
    await api.props()
    await api.monitor()
    await api.monitorDetail("r-1")
    expect(calls.map((c) => c.url)).toEqual([
      "/metrics",
      "/slots",
      "/api/logs?after=3&limit=500",
      "/health",
      "/v1/models",
      "/props",
      "/api/monitor",
      "/api/monitor?id=r-1",
    ])
  })

  it("?model= names a service on /metrics (the handler's multi-model route)", async () => {
    const { api, calls } = withMockFetch()
    await api.metrics({ model: "qwen4-35b-base" })
    expect(calls[0]?.url).toBe("/metrics?model=qwen4-35b-base")
  })

  it("notes family", async () => {
    const { api, calls } = withMockFetch()
    await api.notes.list({ limit: 20, category: "mistakes", q: "find skills", deleted: true, sort: "hits" })
    await api.notes.get("n 1")
    await api.notes.overview()
    await api.notes.stamp()
    await api.notes.batch("ui-42")
    await api.notes.inbox()
    expect(calls.map((c) => c.url)).toEqual([
      "/notes/list?limit=20&category=mistakes&q=find+skills&deleted=1&sort=hits",
      "/notes/note?id=n+1",
      "/notes/overview",
      "/notes/stamp",
      "/notes/batch?id=ui-42",
      "/notes/inbox",
    ])
  })

  it("lora family", async () => {
    const { api, calls } = withMockFetch()
    await api.lora.list()
    await api.lora.check()
    await api.lora.add({ repo: "o/r", id: "a" })
    await api.lora.adapter("my-adapter", "load")
    await api.lora.aliases()
    await api.lora.validate({ name: "x" })
    await api.lora.createAlias({ name: "x" })
    await api.lora.updateAlias("a.b-c", { name: "a.b-c" })
    await api.lora.deleteAlias("a.b-c")
    await api.lora.testPrompts({ name: "x", n: 5 })
    expect(calls.map((c) => `${c.init?.method ?? "GET"} ${c.url}`)).toEqual([
      "GET /v1/lora",
      "POST /v1/lora/check",
      "POST /v1/lora/add",
      "POST /v1/lora/my-adapter/load",
      "GET /v1/lora/aliases",
      "POST /v1/lora/aliases/validate",
      "POST /v1/lora/aliases",
      "POST /v1/lora/aliases/a.b-c",
      "POST /v1/lora/aliases/a.b-c/delete",
      "POST /v1/lora/aliases/test-prompts",
    ])
  })

  it("skills family", async () => {
    const { api, calls } = withMockFetch()
    await api.skills.list()
    await api.skills.get("find-skills")
    await api.skills.add({ source: "u" })
    await api.skills.search({ q: "find skills", limit: 5 })
    await api.skills.update("s", {})
    await api.skills.remove("s")
    expect(calls.map((c) => `${c.init?.method ?? "GET"} ${c.url}`)).toEqual([
      "GET /v1/skills",
      "GET /v1/skills/find-skills",
      "POST /v1/skills",
      "GET /v1/skills/search?q=find+skills&limit=5",
      "POST /v1/skills/s/update",
      "POST /v1/skills/s/delete",
    ])
  })

  it("control family posts a body (every control names its model)", async () => {
    const { api, calls } = withMockFetch()
    await api.control.load("basalt")
    await api.control.unload("basalt")
    await api.control.sleep()
    await api.control.wake("basalt")
    await api.control.pricing({ cost_input_per_million: 1 })
    await api.control.totalsReset()
    await api.control.cacheClear()
    await api.control.monitorClear()
    await api.control.nameClient("0a", null)
    expect(calls.map((c) => `${c.init?.method ?? "GET"} ${c.url} ${String(c.init?.body ?? "")}`)).toEqual([
      'POST /v1/load {"model":"basalt"}',
      'POST /v1/unload {"model":"basalt"}',
      "POST /sleep {}",
      'POST /wake {"model":"basalt"}',
      'POST /api/pricing {"cost_input_per_million":1}',
      "POST /api/totals-reset {}",
      "POST /v1/cache/clear {}",
      "POST /api/monitor/clear {}",
      'POST /api/monitor/clients {"key":"0a","client":null}',
    ])
  })

  it("chat family posts /v1/chat/completions (the stream handle forces stream:true)", async () => {
    const { api, calls } = withMockFetch({ response: () => sseResponse('data: {"x":1}\n\ndata: [DONE]\n\n') })
    await api.chat.completions({ model: "m", messages: [] })
    const handle = await api.chat.stream({ model: "m", messages: [] })
    expect(calls[0]?.url).toBe("/v1/chat/completions")
    expect(String(calls[0]?.init?.body)).toContain('"stream":false')
    expect(String(calls[1]?.init?.body)).toContain('"stream":true')
    expect(headersOf(calls[1]?.init).Accept).toBe("text/event-stream")
    const events = []
    for await (const event of handle.read()) events.push(event)
    expect(events).toEqual([{ data: '{"x":1}' }]) // [DONE] terminates without an event
  })

  it("baseUrl prefixes every request; no-store everywhere", async () => {
    const { api, calls } = withMockFetch({}, { baseUrl: "http://h:8091" })
    await api.health()
    expect(calls[0]?.url).toBe("http://h:8091/health")
    expect(calls[0]?.init?.cache).toBe("no-store")
  })
})

describe("auth", () => {
  it("sends the session key as a Bearer header when one is held", async () => {
    const { api, calls } = withMockFetch({}, { getKey: () => "secret" })
    await api.metrics()
    expect(headersOf(calls[0]?.init).Authorization).toBe("Bearer secret")
  })

  it("sends no Authorization when the session holds no key", async () => {
    const { api, calls } = withMockFetch({}, { getKey: () => "" })
    await api.metrics()
    expect("Authorization" in headersOf(calls[0]?.init)).toBe(false)
  })

  it("the default client reads the basalt.key session key at request time", async () => {
    sessionStorage.setItem("basalt.key", "session-k")
    const calls: Captured[] = []
    const viaDefault = createApi({
      fetchImpl: (async (input: string, init?: RequestInit) => {
        calls.push({ url: String(input), init })
        return new Response("{}", { status: 200, headers: { "content-type": "application/json" } })
      }) as unknown as typeof fetch,
    })
    await viaDefault.health()
    expect(headersOf(calls[0]?.init).Authorization).toBe("Bearer session-k")
    sessionStorage.removeItem("basalt.key")
  })
})

describe("error mapping", () => {
  it('maps {"error": {"message"}} to ApiError{status, message}', async () => {
    const { api } = withMockFetch({ status: 500, body: { error: { message: "boom" } } })
    const error = await api.metrics().then(() => null, (e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(500)
    expect((error as ApiError).message).toBe("boom")
  })

  it('maps a bare {"error": "text"} body too', async () => {
    const { api } = withMockFetch({ status: 404, body: { error: "nope" } })
    const error = await api.notes.overview().then(() => null, (e: unknown) => e)
    expect((error as ApiError).status).toBe(404)
    expect((error as ApiError).message).toBe("nope")
  })

  it("falls back to HTTP <status> without a body message, and survives non-JSON bodies", async () => {
    const bare = withMockFetch({ status: 401, body: {} })
    expect((await bare.api.health().then(() => null, (e: unknown) => e) as ApiError).message).toBe("HTTP 401")
    const html = withMockFetch({ response: () => new Response("<html>", { status: 502 }) })
    expect((await html.api.metrics().then(() => null, (e: unknown) => e) as ApiError).message).toBe("HTTP 502")
  })
})

describe("chat stream handle", () => {
  it("maps a failed stream to ApiError before reading events", async () => {
    const { api } = withMockFetch({ status: 401, body: { error: { message: "locked out" } } })
    const error = await api.chat.stream({ model: "m", messages: [] }).then(() => null, (e: unknown) => e)
    expect((error as ApiError).status).toBe(401)
    expect((error as ApiError).message).toBe("locked out")
  })

  it("close() ends the iteration", async () => {
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("data: one\n\n"))
      },
    })
    const { api } = withMockFetch({ response: () => new Response(stream, { status: 200 }) })
    const handle = await api.chat.stream({ model: "m", messages: [] })
    const iterator = handle.read()[Symbol.asyncIterator]()
    expect((await iterator.next()).value).toEqual({ data: "one" })
    handle.close()
    expect((await iterator.next()).done).toBe(true)
  })
})
