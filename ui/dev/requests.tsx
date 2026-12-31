/**
 * The Requests page on a made-up server: http://localhost:5180/dev/requests.html#/requests and #/requests/sessions
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `slow=800`: every answer takes so many ms; `requests=5000`, `steps=1000`: how many
 * requests there are and how long the first session is; `running`: the newest of both still runs, and its answer grows. `clients=20`: so many different ones asked.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { world } from "./engine"
import { requestsServer } from "./requests-server"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark", slow = Number(query.get("slow") ?? 0)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)

const server = requestsServer({ requests: Number(query.get("requests") ?? 5000), steps: Number(query.get("steps") ?? 1000), running: query.has("running"), clients: Number(query.get("clients") ?? 0) })
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path, search } = new URL(input instanceof Request ? input.url : String(input), location.href)
  if (path === "/api/state/stream") return new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(world("idle", "run", 0).frame)}\n\n`)) } }), { headers: { "Content-Type": "text/event-stream" } })
  if (slow) await new Promise((r) => setTimeout(r, slow))
  const got = server(path + search, init?.method === "POST" ? JSON.parse(String(init.body)) : undefined)
  return got ? json(got.body, got.status) : json({}, 404)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
