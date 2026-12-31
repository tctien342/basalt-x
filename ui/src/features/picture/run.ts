// Draws a ground away from the page's own thread: ours in a worker, a stranger's in a worker inside a shut frame. Out comes a picture.
import { hosted } from "@/features/chat/still"
import { atOf, look, type Fault, type Spec } from "./ground"

export interface Painted { picture: ImageBitmap; /** Words on it are light. */ dark: boolean; accent?: string; faults: Fault[] }
/** `faults` says why there is no picture. */
export class Unpainted extends Error { readonly faults: Fault[]; constructor(faults: Fault[]) { super(faults[0].text); this.faults = faults } }
/** A stranger's ground is stopped after so long, ms. */
export const LIMIT = 5000

const canvas = (w: number, h: number) => new OffscreenCanvas(w, h)
const colour = (v: unknown) => (typeof v === "string" && /^#[0-9a-f]{6}$/i.test(v) ? v : undefined)

type Answer = { n: number; picture?: ImageBitmap; dark?: boolean; faults: Fault[] }
let worker: Worker | null = null, count = 0
const waits = new Map<number, (a: Answer) => void>()
/** One of ours by its name; one after the other. */
export async function paintOwn(id: string, spec: Spec, signal: AbortSignal): Promise<Painted> {
  worker ??= Object.assign(new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }), {
    onmessage({ data }: MessageEvent<Answer>) { waits.get(data.n)?.(data); waits.delete(data.n) },
    onerror() { for (const [n, f] of waits) f({ n, faults: [{ kind: "script", text: "This browser could not draw it." }] }); waits.clear(); worker = null },
  })
  const n = ++count, a = await new Promise<Answer>((done) => { waits.set(n, done); worker!.postMessage({ n, id, spec }) })
  if (signal.aborted) { a.picture?.close(); throw signal.reason }
  if (!a.picture) throw new Unpainted(a.faults)
  return { picture: a.picture, dark: !!a.dark, faults: a.faults }
}

/** The names a stranger's code finds empty. The server wraps it the same way (serve/grounds), so that lines and faults agree: its first line is the second one of the script. */
const HIDDEN = "document, window, self, globalThis, fetch, XMLHttpRequest, WebSocket, importScripts, setTimeout, setInterval, requestAnimationFrame, postMessage"
export const script = (code: string, spec: Spec): string => `$begin();var $ground = (function (${HIDDEN}) { return (function () {
${code}
return ground })() })();
function $at() { return (${atOf.toString()})(${JSON.stringify(spec)}) }
function $begin() { self.$own = $at(); Math.random = self.$own.random }
var $c = new OffscreenCanvas(Math.round(self.$own.w * self.$own.scale), Math.round(self.$own.h * self.$own.scale)), $x = $c.getContext("2d");
$x.scale(self.$own.scale, self.$own.scale);
var $said = $ground($x, self.$own), $picture = $c.transferToImageBitmap();
postMessage({ picture: $picture, accent: $said && $said.accent }, [$picture])`
const frame = (word: string) => `<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-${word}' blob:; worker-src blob:"><script nonce="${word}">addEventListener("message", (e) => {
  if (e.source !== parent || typeof e.data !== "string") return
  let w; const say = (m, t = []) => { clearTimeout(timer); w && w.terminate(); parent.postMessage({ basaltGround: 1, ...m }, "*", t) }
  const timer = setTimeout(() => say({ fault: "time" }), ${LIMIT})
  w = new Worker(URL.createObjectURL(new Blob([e.data], { type: "text/javascript" })))
  w.onerror = (x) => { x.preventDefault(); say({ fault: "script", text: String(x.message || "It could not be read."), line: x.lineno }) }
  w.onmessage = ({ data }) => say(data, data.picture ? [data.picture] : [])
}); parent.postMessage({ basaltGround: 1, ready: true }, "*")</script>`

/** A stranger's: it has no origin, no network and no page, and is ended when it takes too long. */
export function paintCode(code: string, spec: Spec, signal: AbortSignal): Promise<Painted> {
  return new Promise((done, fail) => {
    const f = document.createElement("iframe")
    const end = () => { clearTimeout(timer); window.removeEventListener("message", hear); signal.removeEventListener("abort", away); f.remove() }
    const away = () => { end(); fail(signal.reason) }, bad = (...faults: Fault[]) => { end(); fail(new Unpainted(faults)) }
    const slow: Fault = { kind: "time", text: `It was not done after ${LIMIT / 1000} seconds. Draw less, or in fewer steps.` }, timer = setTimeout(() => bad(slow), LIMIT + 3000)
    const hear = (e: MessageEvent) => {
      const m = e.data
      if (e.source !== f.contentWindow || m?.basaltGround !== 1) return
      if (m.ready) return f.contentWindow!.postMessage(script(code, spec), "*")
      if (m.fault === "time") return bad(slow)
      if (m.fault || !(m.picture instanceof ImageBitmap)) { const line = Number.isInteger(m.line) && m.line > 1 && m.line <= code.split("\n").length + 1 ? m.line - 1 : undefined, text = String(m.text ?? "It gave no picture.").replace(/^Uncaught /, "").slice(0, 260); return bad({ kind: "script", text: line ? `${text} (line ${line})` : text, line }) }
      const seen = look(m.picture, spec, canvas)
      if (seen.faults[0]?.kind === "empty") return bad(...seen.faults)
      end(); done({ picture: m.picture, ...seen, accent: colour(m.accent) })
    }
    if (signal.aborted) return away()
    signal.addEventListener("abort", away)
    window.addEventListener("message", hear)
    f.setAttribute("sandbox", "allow-scripts")
    f.tabIndex = -1; f.ariaHidden = "true"; f.style.cssText = "position:fixed;width:1px;height:1px;border:0;opacity:0;pointer-events:none"
    f.srcdoc = frame(Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join(""))
    hosted().append(f)
  })
}
