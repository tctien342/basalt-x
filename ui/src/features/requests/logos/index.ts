/** The logo of each client, shown in one colour. Where they come from: LICENSES.md. A client without one has ours when it is a web page, else a terminal. */
import type { Who } from "@/api/types"
import basalt from "./basalt-x.svg"
import terminal from "./terminal.svg"
import anthropic from "./anthropic.svg"
import claudeCode from "./claude-code.svg"
import cline from "./cline.svg"
import codex from "./codex.svg"
import copilot from "./copilot.svg"
import goose from "./goose.svg"
import grok from "./grok.svg"
import kilo from "./kilo.svg"
import kimi from "./kimi.svg"
import librechat from "./librechat.svg"
import lobechat from "./lobechat.svg"
import omp from "./omp.svg"
import openWebui from "./open-webui.svg"
import openai from "./openai.svg"
import opencode from "./opencode.svg"
import pi from "./pi.svg"
import qwen from "./qwen.svg"
import roo from "./roo.svg"
import sillytavern from "./sillytavern.svg"
import vercel from "./vercel.svg"

/** By the ids of serve/clients.py. */
const LOGOS: Record<string, string> = { anthropic, "claude-code": claudeCode, cline, codex, copilot, goose, grok, kilo, kimi, librechat, lobechat, omp, "open-webui": openWebui, openai, opencode, pi, qwen, roo, sillytavern, vercel, "claude-agent-sdk": anthropic }
/** Whether its logo tells it from all others: two of one maker have the same, and our mark stands for several. */
export const hasLogo = (who: Who): boolean => Object.values(LOGOS).filter((x) => x === LOGOS[who.id]).length === 1
export const logoOf = (who: Who): string => LOGOS[who.id] ?? (who.kind === "web" || who.kind === "console" || who.kind === "own" ? basalt : terminal)
