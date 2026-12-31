// The page's client on the made-up server of dev/compare-server.ts, as the tests use it.
import { createApi } from "@/api/client"
import { comparisons } from "../../../../dev/compare-server"

/** In short rounds, not in one: on a busy machine what is sent, read and drawn one after another gets its turns too. */
export async function settle(ms = 0) { for (let left = ms; left >= 0; left -= 8) await new Promise((r) => setTimeout(r, Math.min(left, 8))) }
export const MODELS = ["m-base", "m-coder", "m-writer", "m-agent", "m-uncen", "m-teacher"]
export function server(models = MODELS, slots?: number) {
  const s = comparisons({ models, slots }), json = (v: unknown) => new Response(JSON.stringify(v), { headers: { "Content-Type": "application/json" } })
  const fetchImpl = (async (input: string, init: RequestInit) => {
    const mine = await s.handle(input, init)
    if (mine) return mine
    if (input === "/v1/models") return json({ data: models.map((id) => ({ id, reasoning: { supported_efforts: ["high", "none"], default_effort: "high" } })) })
    if (input === "/v1/lora/aliases") return json({ aliases: [{ name: "m-coder", about: "For code" }] })
    return new Response("{}", { status: 404 })
  }) as typeof fetch
  return { ...s, client: createApi({ fetchImpl, getKey: () => "" }) }
}
