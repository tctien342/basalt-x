// The languages code is coloured in. Loaded with the first code block; the rest of the chat only knows highlight.ts.
import cmake from "highlight.js/lib/languages/cmake"
import dart from "highlight.js/lib/languages/dart"
import dockerfile from "highlight.js/lib/languages/dockerfile"
import elixir from "highlight.js/lib/languages/elixir"
import haskell from "highlight.js/lib/languages/haskell"
import julia from "highlight.js/lib/languages/julia"
import latex from "highlight.js/lib/languages/latex"
import nginx from "highlight.js/lib/languages/nginx"
import powershell from "highlight.js/lib/languages/powershell"
import scala from "highlight.js/lib/languages/scala"
import { common, createLowlight } from "lowlight"

import type { Token } from "./highlight"

const low = createLowlight({ ...common, cmake, dart, dockerfile, elixir, haskell, julia, latex, nginx, powershell, scala })
low.registerAlias({ cpp: ["cuda", "cu", "glsl", "hlsl", "metal", "opencl"], javascript: ["json5"], json: ["jsonl", "ndjson"], xml: ["vue", "svelte"], shell: ["shell-session"], bash: ["fish"] })

/** The coloured parts of a text, or null for a language that is not known. */
export const tokens = (lang: string, text: string): Token[] | null => (low.registered(lang) ? (low.highlight(lang, text).children as Token[]) : null)
