// A page or a drawing of a model in a frame: while it is written (`growingPage`, where nothing of it runs) and when it is run (`livePage`). preview.ts has what runs in the frames, frames.ts watches them. No React: a frame that is made anew loses its page.
import { AGAIN, watch } from "./frames"
import { growingDoc, hosts, wholeDoc } from "./preview"

/** The window a page is drawn in: the same for every alias, whatever the size of its card. */
export const WINDOWS = { desktop: { w: 1280, h: 800 }, phone: { w: 390, h: 844 } }
export type Width = keyof typeof WINDOWS

/** The shortest time between two drawings of one page that is written, ms, and so many times as long as the last one took; with several the line of frames.ts makes it longer. A drawing shows little until something is there: then sooner. One that takes longer than `HOLDS` lets the others go on. */
const PACE = { page: 2200, picture: 600, first: 500 }, REST = 8, SLOWEST = 12_000, HOLDS = 1500
/** A whole page that never says it is loaded is shown after so long. */
const LONGEST = 3000

/** What a frame says of them is a stranger's word. */
export const linesOf = (said: unknown): number[] => (Array.isArray(said) ? said.filter((n): n is number => Number.isInteger(n) && n > 0).slice(0, 5) : [])
const drawnAgain = () => new Promise<void>((go) => { if (typeof requestAnimationFrame === "undefined") go(); else requestAnimationFrame(() => requestAnimationFrame(() => go())) })

export function frameOf(doc: string, title: string): HTMLIFrameElement {
  const f = document.createElement("iframe")
  f.title = title
  f.setAttribute("sandbox", "allow-scripts allow-forms")
  f.referrerPolicy = "no-referrer"
  f.style.cssText = "position:absolute;inset:0;width:100%;height:100%;border:0;background:#fff;color-scheme:light"
  f.srcdoc = doc
  return f
}

export interface GrowingPage {
  /** The text so far; `writing`: more may come. A text that does not go on from the one before begins a new page. */
  update(source: string, writing: boolean): void
  /** Nobody sees it just now: it is not drawn. */
  pause(on: boolean): void
  /** How far it is scrolled. */
  where(): Promise<[number, number]>
  destroy(): void
}
export function growingPage(host: HTMLElement, { picture, title, onSeen }: { picture: boolean; title: string; /** Something of it can be seen. */ onSeen(): void }): GrowingPage {
  let source = "", writing = true, gone = false, off = false, near = typeof IntersectionObserver === "undefined", seen = false, later: ReturnType<typeof setTimeout> | undefined
  /** Its text so far in the frame, and what waits for its answer. */
  let now: { frame: HTMLIFrameElement; port: MessagePort | null; sent: number; hellos: number; busy: boolean; then: ((m: { at?: [number, number] }) => void) | null; timer?: ReturnType<typeof setTimeout> } | null = null
  const eye = watch({ ask() { now?.port?.postMessage({ alive: true }) }, down() { clear(); later = setTimeout(go, AGAIN) } })
  function clear() {
    clearTimeout(later)
    if (now) { clearTimeout(now.timer); now.port?.close(); now.frame.remove(); now = null }
    eye.rest()
  }
  /** The next piece, when the last one was drawn, its turn has come, and somebody can see it. */
  async function push() {
    const g = now
    if (!g || g.busy || !g.port || !near || off || g.sent >= source.length) return
    g.busy = true
    const free = await eye.turn({ first: !seen, el: host }), at = performance.now()
    if (g !== now || !g.port) return free(false)
    if (!near || off) { g.busy = false; return free(false) }
    const piece = source.slice(g.sent)
    g.sent = source.length
    const slow = setTimeout(free, HOLDS)
    await new Promise<void>((took) => { g.then = () => took(); g.port!.postMessage({ piece }) })
    g.then = null
    const cost = performance.now() - at
    // its turn ends when this page has drawn again: one that is behind makes the rest after it longer
    void drawnAgain().then(() => { clearTimeout(slow); free() })
    if (g !== now) return
    const least = !seen ? PACE.first : picture ? PACE.picture : PACE.page
    g.timer = setTimeout(() => { g.busy = false; void push() }, writing ? Math.min(SLOWEST, Math.max(least, cost * REST)) : 0)
  }
  /** The page in the frame asks for its port: at the start, and when it loaded itself again. */
  function hello(g: NonNullable<typeof now>) {
    if (++g.hellos > 2) return void (g.port = null)        // it goes on doing that: it is left alone until it is finished
    const { port1, port2 } = new MessageChannel()
    g.port?.close()
    g.port = port1
    g.sent = 0
    port1.onmessage = ({ data: m }) => {
      eye.heard()
      if (m.seen && !seen) { seen = true; onSeen() }
      if (m.took || m.at) g.then?.(m)
    }
    g.frame.contentWindow!.postMessage({}, "*", [port2])
    g.then?.({})               // the piece that was on its way when it did
    eye.heard()
    if (g.hellos === 1) void push()
  }
  const go = () => {
    if (gone || !near || off || !source) return
    if (now) return void push()
    now = { frame: frameOf(growingDoc(picture), title), port: null, sent: 0, hellos: 0, busy: false, then: null }
    host.append(now.frame)
  }
  const hear = (e: MessageEvent) => { if (now && e.data?.basaltPreview === 1 && e.data.hello && e.source === now.frame.contentWindow) hello(now) }
  window.addEventListener("message", hear)
  const eyes = near ? null : new IntersectionObserver(([e]) => { if (e) { near = e.isIntersecting; go() } })
  eyes?.observe(host)
  return {
    update(text, more) {
      if (text === source && more === writing) return
      if (!text.startsWith(source)) { clear(); seen = false }
      source = text; writing = more
      if (!more && now?.busy && now.timer) { clearTimeout(now.timer); now.timer = undefined; now.busy = false }
      go()
    },
    pause(on) { off = on; go() },
    where: () => new Promise((say) => {
      const g = now
      if (!g?.port || g.busy) return say([0, 0])
      g.then = (m) => say(m.at ?? [0, 0]); g.port.postMessage({ where: true }); setTimeout(() => say([0, 0]), 200)
    }),
    destroy() { gone = true; eyes?.disconnect(); window.removeEventListener("message", hear); clear(); eye.stop() },
  }
}

export interface PageState {
  /** It stands. */ seen: boolean
  /** Its first error. */ error: string
  /** Lines of the page: where that was thrown, and from where that was called. */ lines: number[]
  /** Taken away: a script of it never ended, or it loaded itself again and again. */ stopped: "" | "endless" | "reloads"
  /** It wants something from these hosts, and the network is shut. */ wants: string[]
}
const FRESH: PageState = { seen: false, error: "", lines: [], stopped: "", wants: [] }

export interface LivePage {
  /** Once more from its beginning, with or without the network. */
  again(net?: boolean): void
  focus(): void
  destroy(): void
}
/** A whole page with all it does. */
export function livePage(host: HTMLElement, source: string, { picture, title, net: open, tell }: { picture: boolean; title: string; net: boolean; tell(s: PageState): void }): LivePage {
  let state = FRESH, net = open, gone = false, whole: { frame: HTMLIFrameElement; hellos: number; loaded(): void } | null = null, later: ReturnType<typeof setTimeout> | undefined
  const set = (p: Partial<PageState>) => { if (gone) return; state = { ...state, ...p }; tell(state) }
  const eye = watch({
    ask() { whole?.frame.contentWindow?.postMessage({ basaltAlive: true }, "*") },
    down(blamed) {
      clear()
      if (blamed) return set({ ...FRESH, stopped: "endless" })
      set(FRESH)
      later = setTimeout(() => void run(), AGAIN)
    },
  })
  function clear() { clearTimeout(later); whole?.frame.remove(); whole = null; eye.rest() }
  async function run() {
    const free = await eye.turn()
    if (gone || whole) return free(false)
    eye.runs(true)
    const w = whole = { frame: frameOf(wholeDoc(source, net, picture), title), hellos: 0, loaded() {} }
    const loaded = new Promise<void>((done) => { const t = setTimeout(done, LONGEST); w.loaded = () => { clearTimeout(t); done() } })
    set({ error: "", lines: [], wants: net ? [] : hosts(source) })
    host.append(w.frame)
    eye.heard()
    await loaded
    free()
    if (whole === w) set({ seen: true })
  }
  const hear = (e: MessageEvent) => {
    const m = e.data, w = whole
    if (!w || m?.basaltPreview !== 1 || e.source !== w.frame.contentWindow) return
    eye.heard()
    if (m.hello && ++w.hellos > 4) { clear(); return set({ ...FRESH, stopped: "reloads" }) }
    if (typeof m.error === "string" && !state.error && !state.wants.length) set({ error: m.error.slice(0, 500), lines: linesOf(m.lines) })
    if (m.loaded) w.loaded()
  }
  window.addEventListener("message", hear)
  void run()
  return {
    again(open = net) { net = open; clear(); set(FRESH); void run() },
    focus() { whole?.frame.focus() },
    destroy() { gone = true; window.removeEventListener("message", hear); clear(); eye.stop() },
  }
}
