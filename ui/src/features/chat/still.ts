// A picture of a page that this console may not read: the page describes itself from inside its frame, and what it says is only ever the source of an image, never part of a document here.
import { watch } from "./frames"
import { linesOf } from "./live-page"
import { wholeDoc } from "./preview"
import { arrives, EMPTY, makesCanvas, marksOf, settles } from "./settles"

/** What an element looks like, as XHTML with its styles. */
export interface Still { xml: string; w: number; h: number }

/**
 * Describes `root` as it stands: every style as the browser worked it out (so a movement stays where it is, and nothing depends on a window's size), a canvas as a picture, a
 * form with what is in it, no scripts. `instead`: what is taken for a canvas. It runs inside the shut frame by its source text and here for texts of our own: it may use nothing from outside itself.
 */
export function still(root: Element, most = 9000, instead?: Map<Element, HTMLCanvasElement>): Still {
  const doc = root.ownerDocument, win = doc.defaultView!, XH = "http://www.w3.org/1999/xhtml", SVG = "http://www.w3.org/2000/svg"
  const page = root === doc.documentElement, box = root.getBoundingClientRect(), names = new Map<string, string>(), sheet: string[] = [], pinned: Element[] = []
  const skip = /^(?:animation|transition|-webkit-locale|cursor|pointer-events|user-select|will-change|content-visibility|view-|scroll-|timeline|offset-|page|speak|orphans|widows)|(?:^|-)(?:block|inline)(?:-|$)/
  const probe = doc.createElement("i")
  probe.style.setProperty("all", "initial")
  root.append(probe)
  const plain = new Map<string, string>(), first = win.getComputedStyle(probe), keys: string[] = []
  for (let i = 0; i < first.length; i++) if (!skip.test(first[i])) { keys.push(first[i]); plain.set(first[i], /^(?:border|outline|column-rule).*-width$/.test(first[i]) ? "" : first.getPropertyValue(first[i])) }   // such a width reads 0 while there is no line, and is not
  probe.remove()

  /** `lent`: a part that is drawn elsewhere (`use`) takes from there what it does not say itself. */
  const looks = (of: CSSStyleDeclaration, more: string, lent = false) => {
    let css = lent ? "" : "all:initial;"
    for (const k of keys) { const v = of.getPropertyValue(k); if (v !== plain.get(k)) css += `${k}:${v};` }
    return css + more
  }
  const named = (css: string, part = "") => {
    let name = names.get(part + css)
    if (!name) { name = `s${names.size}`; names.set(part + css, name); sheet.push(`.${name}${part}{${css}}`) }
    return name
  }
  const clean = (t: string) => t.replace(/[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\u{10000}-\u{10ffff}]/gu, "")
  /** Words on one line stay on it, though the width is told a hair too small. */
  const oneLine = (el: Element, s: CSSStyleDeclaration) => {
    if (s.whiteSpace !== "normal" || ![...el.childNodes].some((n) => n.nodeType === 3 && n.nodeValue!.trim())) return false
    const range = doc.createRange()
    range.selectNodeContents(el)
    const rows = [...range.getClientRects()].filter((r) => r.width > 0)
    return rows.length > 0 && Math.max(...rows.map((r) => r.bottom)) - Math.min(...rows.map((r) => r.top)) < Math.max(...rows.map((r) => r.height)) * 1.5
  }
  let many = 0
  const copy = (el: Element): Node | null => {
    if (++many > most) throw new Error("The page has too many parts for a picture.")
    const tag = el.localName, svg = el.namespaceURI === SVG, s = win.getComputedStyle(el)
    if (/^(?:script|style|link|meta|title|head|base|noscript|template|iframe|object|embed|audio)$/.test(tag) && !(svg && tag === "title")) return null
    if (!svg && s.display === "none") return null
    let out: Element
    if (tag === "canvas" || tag === "img" || tag === "video") {
      out = doc.createElementNS(XH, "img")
      try {
        let from = instead?.get(el) ?? el as HTMLCanvasElement
        if (tag !== "canvas") {
          from = doc.createElement("canvas")
          const m = el as HTMLImageElement & HTMLVideoElement
          from.width = m.naturalWidth || m.videoWidth || Math.round(m.clientWidth)
          from.height = m.naturalHeight || m.videoHeight || Math.round(m.clientHeight)
          from.getContext("2d")!.drawImage(m, 0, 0, from.width, from.height)
        }
        if (from.width && from.height) {
          let url = ""
          try { url = from.toDataURL() } catch {
            // one that a worker draws gives its picture only to another canvas
            const c = doc.createElement("canvas"); c.width = from.width; c.height = from.height; c.getContext("2d")!.drawImage(from, 0, 0); url = c.toDataURL()
          }
          out.setAttribute("src", url)
        }
      } catch { /* a picture it may not read either: its place stays */ }
    } else {
      out = doc.createElementNS(svg ? SVG : XH, svg ? tag : page && (el === root || el === doc.body) || !/^[a-z][a-z0-9]*$/.test(tag) ? "div" : tag)
      for (const a of el.attributes) if (/^(?:xlink:)?[a-zA-Z_][\w-]*$/.test(a.name) && !/^(?:on.*|style|class|srcset|src|autofocus|checked|selected)$/i.test(a.name) && !(a.name === "value" && tag === "input")) out.setAttributeNS(a.namespaceURI, a.name, clean(a.value))
    }
    if (/^(?:br|wbr|option|optgroup)$/.test(tag)) { /* the browser's own */ }
    else {
      let more = oneLine(el, s) ? "white-space:nowrap;" : ""
      if (s.position === "fixed") { more += "position:absolute;"; if (page) pinned.push(out) }
      if (page && (el === root || el === doc.body)) more += "background:none;overflow:visible;"
      let css = named(looks(s, more, svg && !!el.closest("symbol,defs")))
      for (const part of ["::before", "::after"]) {
        const p = win.getComputedStyle(el, part)
        if (p.content !== "none" && p.content !== "normal" && p.display !== "none") css += ` ${named(looks(p, ""), part)}`
      }
      const letter = !svg && s.display !== "inline" && el.firstChild?.nodeType === 3 ? win.getComputedStyle(el, "::first-letter") : s
      if (letter.fontSize !== s.fontSize || letter.color !== s.color || letter.cssFloat !== s.cssFloat) css += ` ${named(looks(letter, "", true), "::first-letter")}`
      out.setAttribute("class", css)
    }
    if (tag === "input") {
      const i = el as HTMLInputElement
      if (i.type === "checkbox" || i.type === "radio") { if (i.checked) out.setAttribute("checked", "") } else if (i.type !== "file") out.setAttribute("value", clean(i.type === "password" ? "•".repeat(i.value.length) : i.value))
    } else if (tag === "option") { if ((el as HTMLOptionElement).selected) out.setAttribute("selected", "") }
    if (tag === "textarea") out.textContent = clean((el as HTMLTextAreaElement).value)
    else if (out.localName !== "img" || svg) for (const n of el.childNodes) {
      if (n.nodeType === 3) out.append(doc.createTextNode(clean(n.nodeValue!)))
      else if (n.nodeType === 1) { const c = copy(n as Element); if (c && !pinned.includes(c as Element)) out.append(c) }
    }
    return out
  }

  const made = copy(root), w = page ? win.innerWidth : box.width, h = page ? Math.max(win.innerHeight, doc.documentElement.scrollHeight) : box.height
  const sheetOf = doc.createElementNS(XH, "div")
  let ground = ""
  if (page) {
    // the ground of the page is that of its root, or else of its body, and goes on over all of it
    const of = [root, doc.body].map((e) => win.getComputedStyle(e)).find((s) => s.backgroundImage !== "none" || !/^(?:transparent|rgba\(0, 0, 0, 0\))$/.test(s.backgroundColor))
    const r = root.getBoundingClientRect(), fixed = of?.backgroundAttachment.includes("fixed")
    if (of) ground = `background-color:${of.backgroundColor};background-image:${of.backgroundImage};background-position:${of.backgroundPosition};background-repeat:${of.backgroundRepeat};background-size:${of.backgroundSize.split(",").map((x) => (x.trim() === "auto" ? `${w}px ${fixed ? win.innerHeight : r.height}px` : x)).join(",")};`
  }
  sheetOf.setAttribute("style", `position:relative;isolation:isolate;overflow:hidden;width:${w}px;height:${h}px;${ground || (page ? "background:#fff;" : "")}`)
  const faces: string[] = []
  if (page) for (const s of doc.styleSheets) try { for (const r of s.cssRules) if (r.cssText.startsWith("@font-face") && r.cssText.includes("data:")) faces.push(r.cssText) } catch { /* one from elsewhere */ }
  const style = doc.createElementNS(XH, "style")
  style.textContent = clean(faces.concat(sheet).join("\n"))
  sheetOf.append(style)
  if (made) sheetOf.append(made)
  sheetOf.append(...pinned)
  return { xml: new win.XMLSerializer().serializeToString(sheetOf), w, h }
}

/** What a page looks like, as files. */
export interface Drawn {
  /** For a card, a slab of the shared picture and a place in a list. In a browser that lets nobody read such a picture they are all the drawing itself. */ small: Blob; fine: Blob; thumb: Blob
  /** Its size in the frame. */ w: number; h: number
  /** Something goes on in it: a frame loop, a clock, a movement without an end, a film. */ moves: boolean
  /** It was drawn when its time was over, and was empty or still growing: so often. */ unready?: number
  /** The first error of its scripts, and the lines of the page it comes from. */ error: string; lines?: number[]
}
/** How wide the files are, times the width of the page in the frame, and `thumb`: its box. */
const SMALL = 0.8, FINE = 1.4, THUMB = [240, 150], SIDE = 16000

/** A page with a canvas that is not ready after the first gives up its turn when others wait, ms; after the second it is taken as it is. */
const PATIENT = 2500, LOOKS = 9000
/**
 * In the frame, before the page: counts what goes on in it. Once it is loaded: waits until the frame has its size (a busy browser gives it late) and has drawn some frames (counted, not timed: a busy one may give none for a second), looks at one with a large canvas until it is ready (settles.ts), lets another that moves play for a moment, walks once down one that is wanted
 * whole so that what appears on the way has appeared, brings movements that end to their end, describes it and draws that. The drawing is done here because it may take long, and this is not the console's process.
 */
const tells = (picture: boolean, whole: boolean, width: number, height: number, makes: boolean) => `(()=>{const still=${still.toString()},marks=${marksOf.toString()},settles=${settles.toString()},arrives=${arrives.toString()},rest=t=>new Promise(r=>setTimeout(r,t)),frames=(n,most=2500)=>Promise.race([(async()=>{for(;n--;)await new Promise(r=>raf(r))})(),rest(most)]);
let beats=0;const raf=requestAnimationFrame.bind(window),every=setInterval.bind(window),stop=clearInterval.bind(window),clocks=new Set(),W=${whole};
window.requestAnimationFrame=f=>raf(t=>{beats++;f(t)});window.setInterval=(f,t,...a)=>{const id=every(f,t,...a);if(!(t>5000))clocks.add(id);return id};window.clearInterval=id=>{clocks.delete(id);stop(id)};
const made=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(k,o){return made.call(this,k,/^webgl|^experimental/.test(k)?{...o,preserveDrawingBuffer:true}:o)};
addEventListener("load",async()=>{let told,files=[];try{
for(let i=0;i<60&&!innerWidth;i++)await rest(50);await rest(120);await frames(3);
if([...document.querySelectorAll("canvas")].some(c=>!c.width||!c.height)){dispatchEvent(new Event("resize"));await frames(2)}
const was=beats;await frames(5);const endless=document.getAnimations().some(a=>a.effect&&!(a.effect.getComputedTiming().endTime<1e5)),moves=beats-was>2||clocks.size>0||endless||[...document.querySelectorAll("video")].some(v=>!v.paused)||!!document.querySelector("svg animate,svg animateTransform,svg animateMotion");
const set=${picture}?null:await settles(marks,${EMPTY},raf,${PATIENT},${LOOKS},${makes},looks=>parent.postMessage({basaltPreview:1,looks},"*"));if(moves&&!set)await rest(600);
const svg=${picture}&&document.querySelector("body>svg"),down=document.documentElement.scrollHeight;
if(svg){const b=svg.viewBox.baseVal;if(b&&b.width>0&&b.height>0){const k=Math.min((innerWidth||${width})/b.width,(innerHeight||${height})/b.height);svg.style.cssText+=";width:"+b.width*k+"px;height:"+b.height*k+"px";document.body.style.padding="0"}}
if(W&&!svg&&down>innerHeight*1.2){for(let y=0,i=0;y<down&&i<12;y+=innerHeight*.8,i++){scrollTo({top:y,behavior:"instant"});await rest(40)}scrollTo({top:0,behavior:"instant"});await rest(150)}
for(const a of document.getAnimations())if(a.effect&&a.effect.getComputedTiming().endTime<1e5)try{a.finish()}catch{}await frames(2);
const places=[...document.querySelectorAll("canvas,img,video")].map(e=>{const r=e.getBoundingClientRect();return{x:r.left+scrollX,y:r.top+scrollY,w:r.width,h:r.height}}).sort((a,b)=>b.w*b.h-a.w*a.h).slice(0,12),s=still(svg||document.documentElement,9000,set?.instead),h=svg||W?s.h:Math.min(s.h,innerHeight),w=s.w;
const doc='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'"><foreignObject x="0" y="0" width="'+w+'" height="'+s.h+'">'+s.xml+'</foreignObject></svg>';
told={w,h,moves,unready:!!set?.unready};
try{const img=new Image;img.src="data:image/svg+xml;charset=utf-8,"+encodeURIComponent(doc);await img.decode();
const late=!svg&&places.length>0&&/^Apple/.test(navigator.vendor),file=(c,q)=>new Promise((r,n)=>{try{c.toBlob(b=>b?r(b):n(new Error("too large")),"image/webp",q)}catch(e){n(e)}}),
paint=async k=>{k=Math.min(k,${SIDE}/h,Math.sqrt(4e7/(w*h)));const c=document.createElement("canvas");c.width=Math.max(1,Math.round(w*k));c.height=Math.max(1,Math.round(h*k));const g=c.getContext("2d"),draw=i=>{g.imageSmoothingQuality="high";g.drawImage(i,0,0,w*k,h*k)};draw(img);if(late)await arrives(doc,c,draw,img,w,h,places);return c};
const a=await paint(${SMALL}),b=await paint(${FINE}),T=${JSON.stringify(THUMB)},k=svg?Math.min(T[0]/w,T[1]/h):Math.max(T[0]/w,T[1]/h),t=document.createElement("canvas"),g=t.getContext("2d");t.width=T[0];t.height=T[1];g.imageSmoothingQuality="high";g.drawImage(a,svg?(T[0]-w*k)/2:0,svg?(T[1]-h*k)/2:0,w*k,h*k);
files=[await file(a,.86),await file(b,.9),await file(t,.8)]}catch{files=[doc]}
}catch(x){told={fault:String(x&&x.message||x)}}
parent.postMessage({basaltPreview:1,still:told,files},"*")})})()`

/** The frame gave nothing, which says little about the page: another time it may. */
export class NotDrawn extends Error { constructor(why: string) { super(`The page could not be drawn: ${why}.`) } }

let host: HTMLElement | null = null
/** Where the frames stand. It is there from the beginning and stays: each thing that comes to or leaves the body itself has the browser work out the styles of the whole console again. */
export function hosted(): HTMLElement {
  if (!host?.isConnected) { host = document.createElement("div"); host.style.cssText = "position:fixed;left:0;top:0;width:0;height:0;z-index:2147483647;contain:layout style"; document.body.append(host) }
  return host
}
if (typeof document !== "undefined" && document.body) hosted()
/** The longest it may take, ms: loading, then telling; the time in which its canvas is looked at comes on top. */
const LONGEST = 12_000
/** It is not ready, and others wait: it comes again behind them. */
class Later extends Error {}
/** A page as it looks in a window of this size, or a drawing. `whole`: down to its end, not only the first screen. It has no network. Rejects with a reason to show. */
export async function pageStill(source: string, how: { picture: boolean; width: number; height: number; whole: boolean }, signal: AbortSignal): Promise<Drawn> {
  return once(source, how, signal, true).catch((e) => { if (e instanceof Later) return once(source, how, signal, false); throw e })
}
async function once(source: string, { picture, width, height, whole }: Parameters<typeof pageStill>[1], signal: AbortSignal, yields: boolean): Promise<Drawn> {
  const f = document.createElement("iframe")
  let lost = () => {}
  const eye = watch({ ask() { f.contentWindow?.postMessage({ basaltAlive: true }, "*") }, down() { lost() } }), free = await eye.turn()
  try {
    signal.throwIfAborted()
    return await new Promise<Drawn>((done, fail) => {
      const late = () => fail(new Error("The page did not get ready in time."))
      let timer = setTimeout(late, LONGEST)
      let hellos = 0, looked = false, error = "", lines: number[] = []
      const hear = (e: MessageEvent) => {
        const m = e.data
        if (e.source !== f.contentWindow || m?.basaltPreview !== 1) return
        eye.heard()
        if (m.hello && ++hellos > 4) fail(new Error("The page loads itself again and again."))
        if (typeof m.error === "string" && !error) { error = m.error.slice(0, 500); lines = linesOf(m.lines) }
        if (m.looks === "looks" && !looked) { looked = true; clearTimeout(timer); timer = setTimeout(late, LONGEST + LOOKS) }
        if (m.looks === "waits" && yields && eye.others()) return fail(new Later())
        const s = m.still
        if (!s) return
        if (typeof s.fault === "string") return fail(new Error(s.fault.slice(0, 200)))
        if (!(s.w > 0 && s.h > 0) || !Array.isArray(m.files)) return fail(new NotDrawn(`its frame had the size ${Math.round(+s.w) || 0} × ${Math.round(+s.h) || 0}`))
        // it is a stranger's word: a picture, or text that is only ever shown as one
        const files = m.files.map((x: unknown) => (x instanceof Blob && /^image\/(?:webp|png)$/.test(x.type) && x.size < 4e7 ? x : typeof x === "string" && x.length < 4e7 ? new Blob([x], { type: "image/svg+xml" }) : null))
        if (!files[0]) return fail(new NotDrawn("the browser gave no picture"))
        done({ small: files[0], fine: files[1] ?? files[0], thumb: files[2] ?? files[0], w: Math.min(+s.w, 4000), h: Math.min(+s.h, 40000), moves: s.moves === true, unready: s.unready === true ? 1 : undefined, error, lines })
      }
      window.addEventListener("message", hear)
      signal.addEventListener("abort", () => fail(signal.reason))
      const stop = () => { clearTimeout(timer); window.removeEventListener("message", hear) }
      const end = <T extends unknown[]>(fn: (...a: T) => void) => (...a: T) => { stop(); fn(...a) }
      done = end(done); fail = end(fail)
      lost = () => fail(new Error("One of its scripts did not come to an end."))
      f.setAttribute("sandbox", "allow-scripts allow-forms")
      f.referrerPolicy = "no-referrer"
      f.tabIndex = -1
      f.ariaHidden = "true"
      // A browser gives a frame that it does not draw on the screen one frame a second, and one out of sight none: so one pixel of it lies over the corner of the window, all but clear.
      f.style.cssText = `position:fixed;left:0;top:0;width:${width}px;height:${height}px;border:0;clip-path:inset(0 ${width - 1}px ${height - 1}px 0);opacity:.01;pointer-events:none;color-scheme:light;background:#fff`
      f.srcdoc = wholeDoc(source, false, picture, tells(picture, whole, width, height, makesCanvas(source)))
      hosted().append(f)
    })
  } finally { f.remove(); free(); eye.stop() }
}

let fonts: Promise<string> | null = null
/** Our own letters, for texts of ours: an image may load nothing. */
const ourFonts = () => fonts ??= Promise.all([["Geist", "/fonts/geist-latin-wght.woff2"], ["Geist Mono", "/fonts/geist-mono-latin-wght.woff2"]].map(async ([name, at]) => {
  const bytes = new Uint8Array(await (await fetch(at)).arrayBuffer())
  let s = ""
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192))
  return `@font-face{font-family:"${name}";src:url(data:font/woff2;base64,${btoa(s)}) format("woff2");font-weight:100 900}`
})).then((f) => f.join(""), () => { fonts = null; return "" })

/** The image of it. An image runs no scripts and loads nothing, whatever stands in it. */
export async function stillImage(s: Still, own = false): Promise<HTMLImageElement> {
  const img = new Image()
  // as a data: address: with a blob: one Chrome takes the canvas for tainted
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${s.w}" height="${s.h}" viewBox="0 0 ${s.w} ${s.h}">${own ? `<style>${await ourFonts()}</style>` : ""}<foreignObject x="0" y="0" width="${s.w}" height="${s.h}">${s.xml}</foreignObject></svg>`)}`
  await img.decode()
  return img
}
