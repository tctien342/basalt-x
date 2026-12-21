import path from "node:path"

import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vitest/config"

// One config for build and tests: `npm run build` (tsc -b && vite build),
// `npm test` (vitest run). dist/ is shipped into ../serve/web by scripts/ship.mjs.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  // The bundle is served by the bridge handler from serve/web/ at page URLs
  // (/, /api-monitor, /monitor.html, /notes); relative asset URLs keep the
  // shipped bundle location-independent.
  base: "./",
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "src") },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
  },
})
