import path from "node:path"

import tailwindcss from "@tailwindcss/vite"
import babel from "@rolldown/plugin-babel"
import react, { reactCompilerPreset } from "@vitejs/plugin-react"
import { defineConfig, type ProxyOptions } from "vite"

// Dev server: the engine at UI_ENGINE (default: the live one) answers everything that is not a source file. Reads and
// chat completions pass; every other write is refused unless UI_WRITE=1, so a page under development cannot change
// production notes, aliases or the model.
const engine = process.env.UI_ENGINE ?? "http://127.0.0.1:8080"
const READS = new Set(["GET", "HEAD", "OPTIONS"])
const POST_OK = ["/v1/chat/completions", "/v1/responses/steer", "/v1/lora/aliases/validate", "/v1/lora/aliases/test-prompts", "/v1/chat-templates/check", "/v1/chat-templates/render"]

const proxy: ProxyOptions = {
  target: engine,
  changeOrigin: true,
  // the server takes library calls only from its own page; what may pass is decided right below
  configure: (p) => { p.on("proxyReq", (req) => req.removeHeader("origin")) },
  bypass(req, res) {
    const url = (req.url ?? "").split("?")[0]
    if (process.env.UI_WRITE === "1" || READS.has(req.method ?? "GET") || POST_OK.includes(url)) return undefined
    res!.statusCode = 403
    res!.setHeader("Content-Type", "application/json")
    res!.end(JSON.stringify({ error: { message: "Read-only preview: this change was not sent to the engine." } }))
    return false
  },
}

// Build: flat files with hashed names under /web/, because the bridge serves only flat names there (serve/handler.py)
// and fonts from /fonts/. The app is one page with hash routes, so no server route is needed.
export default defineConfig(({ command }) => ({
  plugins: [react(), babel({ presets: [reactCompilerPreset()] }), tailwindcss()],
  base: command === "build" ? "/web/" : "/",
  build: { assetsDir: "", assetsInlineLimit: 0 },
  // public files get the /web/ base too, but the bridge has the fonts at /fonts/
  experimental: { renderBuiltUrl: (file, { type }) => (type === "public" && file.startsWith("fonts/") ? `/${file}` : undefined) },
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
  server: {
    host: "0.0.0.0",
    proxy: Object.fromEntries(
      ["/metrics", "/slots", "/health", "/props", "/v1", "/api", "/notes/", "/sleep", "/wake", "/status", "/load", "/unload"].map((p) => [p, proxy]),
    ),
  },
}))
