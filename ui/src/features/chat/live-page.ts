// A page or a drawing that is shown while the model still writes it (preview.ts has what runs in its frames, frames.ts watches them). No React: a frame that is made anew loses its page.
import { AGAIN, watch } from "./frames"
import { growingDoc, hosts, wholeDoc } from "./preview"

/** Pieces go in at most so often, ms. */
const PACE = 90
/** A whole page that never says it is loaded is shown after so long. */
const LONGEST = 3000

export interface PageState {
  /** Something can be seen in it. */ seen: boolean
  /** The finished page is what is shown, no longer the growing one. */ whole: boolean
  /** The first error of the finished page. */ error: string
  /** Taken away: a script of it never ended, or it loaded itself again and again. */ stopped: "" | "endless" | "reloads"
  /** It wants something from these hosts, and the network is shut. */ wants: string[]
}
const FRESH: PageState = { seen: false, whole: false, error: "", stopped: "", wants: [] }

export interface LivePage {
  /** The text so far; `writing`: more may come. A text that does not go on from the one before begins a new page. */
  update(source: string, writing: boolean): void
  /** The finished page once more, with or without the network. */
  again(net?: boolean): void
  destroy(): void
}

export function livePage(host: HTMLElement, { picture, title, tell }: { picture: boolean; title: string; tell(s: PageState): void }): LivePage {
  let state = FRESH, source = "", writing = true, net = false, gone = false, near = typeof IntersectionObserver === "undefined"
  /** The growing page: its text so far in the frame, and what waits for its answer. */
  let grows: { frame: HTMLIFrameElement; port: MessagePort | null; sent: number; hellos: number; busy: boolean; then: ((m: { at?: [number, number] }) => void) | null; timer?: ReturnType<typeof setTimeout> } | null = null
  let whole: { frame: HTMLIFrameElement; hellos: number; hear(m: { loaded?: boolean; there?: boolean }): void } | null = null
  let begun = false            // the finished page was begun for this text
  let later: ReturnType<typeof setTimeout> | undefined
  const set = (p: Partial<PageState>) => { if (gone) return; state = { ...state, ...p }; tell(state) }
  const eye = watch({
    ask() { grows?.port?.postMessage({ alive: true }); if (whole) whole.frame.contentWindow?.postMessage({ basaltAlive: true }, "*") },
    down(blamed) {
      clear()
      if (blamed) return set({ ...FRESH, stopped: "endless" })
      set(FRESH)
      later = setTimeout(go, AGAIN)
    },
  })

  function frame(doc: string): HTMLIFrameElement {
    const f = document.createElement("iframe")
    f.title = title
    f.setAttribute("sandbox", "allow-scripts allow-forms")
    f.referrerPolicy = "no-referrer"
    f.style.cssText = "position:absolute;inset:0;width:100%;height:100%;border:0;background:#fff;color-scheme:light"
    f.srcdoc = doc
    return f
  }
  const dropGrowing = () => { if (grows) { clearTimeout(grows.timer); grows.port?.close(); grows.frame.remove(); grows = null } }
  function clear() {
    clearTimeout(later)
    dropGrowing()
    whole?.frame.remove()
    whole = null
    begun = false
    eye.rest()
  }

  /** The next piece, when the last one was taken, it is another frame's turn no more, and somebody can see it. */
  async function push() {
    const g = grows
    if (!g || g.busy || !near || state.stopped) return
    if (!g.port || g.sent >= source.length) return writing || !g.hellos ? undefined : void finish()
    g.busy = true
    const free = await eye.turn(), at = performance.now()
    if (g !== grows || !g.port) return free()
    const piece = source.slice(g.sent)
    g.sent = source.length
    await new Promise<void>((took) => { g.then = () => took(); g.port!.postMessage({ piece }) })
    g.then = null
    free()
    if (g !== grows) return
    g.timer = setTimeout(() => { g.busy = false; void push() }, writing ? Math.max(PACE, (performance.now() - at) * 2) : 0)
  }

  function grow() {
    const g = grows = { frame: frame(growingDoc(picture)), port: null, sent: 0, hellos: 0, busy: false, then: null } as NonNullable<typeof grows>
    host.append(g.frame)
  }
  /** The page in the growing frame asks for its port: at the start, and when it loaded itself again. */
  function hello(g: NonNullable<typeof grows>) {
    if (++g.hellos > 2) return void (g.port = null)        // it goes on doing that: it is left alone until it is finished
    const { port1, port2 } = new MessageChannel()
    g.port?.close()
    g.port = port1
    g.sent = 0
    port1.onmessage = ({ data: m }) => {
      eye.heard()
      if (m.seen && !state.seen) set({ seen: true })
      if (m.took || m.at) g.then?.(m)
    }
    g.frame.contentWindow!.postMessage({}, "*", [port2])
    g.then?.({})               // the piece that was on its way when it did
    eye.heard()
    if (g.hellos === 1) void push()
  }

  /** Loads the finished page under the growing one and lets it through when it stands. */
  async function finish() {
    if (begun || gone) return
    begun = true
    const free = await eye.turn()
    if (gone || !begun || writing) return free()
    const old = grows, wants = net ? [] : hosts(source)
    const w = whole = { frame: frame(wholeDoc(source, net, picture)), hellos: 0, hear() {} } as NonNullable<typeof whole>
    const heard = (what: "loaded" | "there", most: number) => new Promise<void>((done) => {
      const t = setTimeout(done, most)
      w.hear = (m) => { if (m[what]) { clearTimeout(t); done() } }
    })
    const loaded = heard("loaded", LONGEST)
    set({ error: "", wants })
    host.prepend(w.frame)
    eye.heard()
    await loaded
    free()
    if (whole !== w) return
    if (old && old === grows && old.port) {
      const at = await new Promise<[number, number] | undefined>((say) => { old.then = (m) => say(m.at); old.port!.postMessage({ where: true }); setTimeout(say, 200) })
      if (whole !== w) return
      if (at && (at[0] || at[1])) { const there = heard("there", 300); w.frame.contentWindow?.postMessage({ basaltGo: at }, "*"); await there }
    }
    if (whole !== w) return
    if (grows) {
      const g = grows
      g.frame.style.transition = "opacity 140ms linear"
      g.frame.style.opacity = "0"
      setTimeout(() => { if (grows === g) dropGrowing() }, 160)
    }
    set({ seen: true, whole: true })
  }

  const go = () => {
    if (gone || !near || state.stopped || !source) return
    if (grows) return void push()
    if (writing) grow()
    else void finish()
  }
  const hear = (e: MessageEvent) => {
    const m = e.data
    if (!m || m.basaltPreview !== 1) return
    if (grows && e.source === grows.frame.contentWindow) { if (m.hello) hello(grows); return }
    const w = whole
    if (!w || e.source !== w.frame.contentWindow) return
    eye.heard()
    if (m.hello && ++w.hellos > 4) { clear(); return set({ ...FRESH, stopped: "reloads" }) }
    if (typeof m.error === "string" && !state.error && !state.wants.length) set({ error: m.error.slice(0, 500) })
    w.hear(m)
  }
  window.addEventListener("message", hear)
  const seen = near ? null : new IntersectionObserver(([e]) => { if (e) { near = e.isIntersecting; go() } }, { rootMargin: "200px" })
  seen?.observe(host)

  return {
    update(text, more) {
      if (text === source && more === writing) return
      if (!writing || !text.startsWith(source)) {
        // the finished text may be another one than what was drawn while it came: that stays until the finished page is there
        if (writing && !more && grows) grows.sent = text.length
        else { clear(); set(FRESH) }
      }
      source = text
      writing = more
      go()
    },
    again(open = net) { net = open; writing = false; clear(); set(FRESH); go() },
    destroy() { gone = true; seen?.disconnect(); window.removeEventListener("message", hear); clear(); eye.stop() },
  }
}
