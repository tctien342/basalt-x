import path from "node:path"

import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vitest/config"

// One config for build and tests: `npm run build` (tsc -b && vite build),
// `npm test` (vitest run). dist/ is shipped into ../serve/web by scripts/ship.mjs.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  // The bridge handler serves the shipped bundle under /web/ (serve/handler.py:
  // WEB_PREFIXES), so built asset URLs are absolute /web/... and resolve from
  // every page URL (/, /api-monitor, /monitor.html, /notes). The dev server
  // serves the app under /web/ too.
  base: "/web/",
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "src") },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
  },
})