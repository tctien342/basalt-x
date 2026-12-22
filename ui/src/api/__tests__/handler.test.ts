/**
 * One integration test against the real bridge handler: the foundation's mock
 * engine (`python -m serve.server --mock-engine`, serve/engine/mock.py) on
 * :8091, driven through the typed client. This proves the whole wire contract
 * the console depends on — handler routes, JSON shapes, error bodies — without
 * a browser.
 */
import { afterAll, beforeAll, describe, expect, it } from "bun:test"
import { spawn } from "node:child_process"
import { existsSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

import { ApiError, createApi } from "@/api/client"

const PORT = Number(process.env.JAVIS_HANDLER_PORT ?? 8091)
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..")
const PYTHON = existsSync(path.join(REPO, ".venv", "bin", "python"))
  ? path.join(REPO, ".venv", "bin", "python")
  : "python3"

describe("real bridge handler (:8091, mock engine)", () => {
  const api = createApi({ baseUrl: `http://127.0.0.1:${PORT}`, getKey: () => "" })
  let server: ReturnType<typeof spawn> | undefined

  beforeAll(async () => {
    server = spawn(PYTHON, ["-m", "serve.server", "--mock-engine", "--port", String(PORT)], {
      cwd: REPO,
      stdio: "ignore",
    })
    server.unref()
    // happy-dom's fetch applies CORS against the window origin (localhost:3000);
    // point it at the handler so same-origin reads succeed.
    const win = window as unknown as { happyDOM?: { setURL?: (url: string) => void } }
    win.happyDOM?.setURL?.(`http://127.0.0.1:${PORT}/`)
    const deadline = Date.now() + 30_000
    for (;;) {
      try {
        const response = await fetch(`http://127.0.0.1:${PORT}/health`)
        if (response.ok) return
      } catch {
        /* not up yet */
      }
      if (Date.now() > deadline) throw new Error(`the handler did not come up on :${PORT} within 30 s`)
      await new Promise((resolve) => setTimeout(resolve, 250))
    }
  }, 40_000)

  afterAll(() => {
    server?.kill()
  })

  it("/metrics serves the mock engine's metrics", async () => {
    const metrics = await api.metrics()
    expect(metrics.engine.model).toBe("basalt")
    expect(metrics.live).toBeTruthy()
    expect(Array.isArray(metrics.hardware_static?.gpus)).toBe(true)
    expect(metrics.models?.[0]?.id).toBe("basalt")
  })

  it("/health reports the loaded mock service", async () => {
    const health = await api.health()
    expect(health.status).toBe("ok")
    expect(health.model).toBe("basalt")
    expect(health.loaded).toBe(true)
  })

  it("/v1/models lists the mock model in both OpenAI shapes", async () => {
    const models = await api.models()
    expect(models.object).toBe("list")
    expect(models.data?.[0]?.id).toBe("basalt")
    expect(models.models?.[0]?.id).toBe("basalt")
  })

  it("maps the handler's real error bodies to ApiError (the mock has no notes store)", async () => {
    const error = await api.notes.overview().then(() => null, (e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(404)
    expect((error as ApiError).message).toContain("notes")
  })
})
