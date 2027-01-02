import { EDGE } from "./frame-size"

// The page a reply wrote, run in a frame of its own: no access to this console (an origin of its own) and none to the network until the user allows it.
// The frame cannot go to another address either: index.html forbids this page frames from anywhere.
const SHUT = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' data: blob:; style-src 'unsafe-inline' data:; img-src data: blob:; font-src data:; media-src data: blob:; worker-src blob:; form-action 'none'; base-uri 'none'"
const OPEN = "default-src https: data: blob: 'unsafe-inline' 'unsafe-eval'; form-action 'none'; base-uri 'none'"

/** Gives pages that keep something a store that forgets, as the browser has none for them. */
const STORES = `for(const k of ["localStorage","sessionStorage"])try{window[k].length}catch{const m=new Map();Object.defineProperty(window,k,{value:{getItem:n=>m.has(String(n))?m.get(String(n)):null,setItem:(n,v)=>{m.set(String(n),String(v))},removeItem:n=>{m.delete(String(n))},clear:()=>m.clear(),key:i=>[...m.keys()][i]??null,get length(){return m.size}}})}`
/** Runs first in the frame: tells its errors, and the host of what the rules kept it from loading, which the browser does not count as an error. `lines`: where an error was thrown and from where that was called; our own script stands on line 1. */
const HELPER = `(()=>{const say=m=>parent.postMessage({basaltPreview:1,...m},"*");
${STORES}
const lines=(x,n)=>[...new Set([n,...[...String(x&&x.stack||"").matchAll(/(?:about:srcdoc|data:text\\/javascript[^\\s:]*):(\\d+):\\d+/g)].map(m=>+m[1]).filter(l=>l>1)])].filter(Boolean).slice(0,5);
addEventListener("error",e=>{if(e.message)say({error:e.message+(e.lineno?" (line "+e.lineno+")":""),lines:lines(e.error,e.lineno)})});
addEventListener("unhandledrejection",e=>{const r=e.reason;say({error:String(r&&r.message||r),lines:lines(r)})});
addEventListener("securitypolicyviolation",e=>{const m=/^(?:https?|wss?):\\/\\/([^/:?#]+)/.exec(e.blockedURI);if(m)say({blocked:m[1]})})})()`.replace(/\n/g, "")
/** Tells how high the page is and in what height of the frame (frame-size.ts), once its pictures and fonts are there, and when one of the two is another. In another height a page sets itself anew, often a moment later: until that is over nothing is told. A frame out of sight hears of its new height only when it is seen, so it is asked (`basaltSize`), and answers in any case. */
const SIZE = `(()=>{let was="",on=false,rest;const size=()=>{if(rest)return;const d=document.documentElement,view=innerHeight,height=Math.ceil(d.scrollHeight+view-d.clientHeight);if(on&&was!==(was=height+" "+view))parent.postMessage({basaltPreview:1,height,view},"*")},
begin=()=>{if(on||!document.body)return;on=true;const seen=new ResizeObserver(size);seen.observe(document.documentElement);seen.observe(document.body);size()};
const anew=()=>{clearTimeout(rest);rest=setTimeout(()=>{rest=0;size()},200)};addEventListener("resize",anew);addEventListener("message",e=>{if(e.source===parent&&e.data&&e.data.basaltSize){was="";anew()}});addEventListener("load",begin);addEventListener("DOMContentLoaded",()=>setTimeout(begin,1200))})()`.replace(/\n/g, "")

/** The tag of a drawing that is the whole source. */
export const svgOf = (source: string): string | undefined => /^\s*(?:<\?xml[^>]*>\s*)?(?:<!doctype[^>]*>\s*)?(?:<!--[\s\S]*?-->\s*)*(<svg(?=[\s>])(?:"[^"]*"|'[^']*'|[^>"'])*>)/i.exec(source)?.[1]
const headOf = (net: boolean, script = "", rules = net ? OPEN : SHUT) => `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${rules}"><meta name="viewport" content="width=device-width">${script && `<script>${script}</script>`}`

/** The document for the frame. All of ours stands on its first line, so that a line named in an error is the page's own. */
export function frameDoc(source: string, net: boolean): string {
  const svg = svgOf(source), head = headOf(net, `${HELPER};${svg ? `${FIT}addEventListener("DOMContentLoaded",fit)` : SIZE}`)
  return svg ? `${head}<style>body{margin:0;box-sizing:border-box;height:100vh;display:grid;place-items:center;padding:${EDGE}px}body>svg{max-width:100%;max-height:calc(100vh - ${2 * EDGE}px);height:auto}</style>${source.replace(/^\s*<\?xml[^>]*>/, "")}` : head + source.replace(/^\s*<!doctype[^>]*>/i, "")
}

/** A drawing on a ground that shows what is see-through, always as large as the frame. */
const GROUND = `<style>html,body{height:100%}body{margin:0;padding:16px;box-sizing:border-box;overflow:hidden;background:repeating-conic-gradient(#f1f1f1 0 25%,#fff 0 50%) 0 0/20px 20px}body>svg{display:block;width:100%;height:100%}</style>`
/** One without a viewBox says its size only by width and height: it would be cut instead of made smaller. */
const FIT = `const fit=()=>{const s=document.querySelector("body>svg");if(s&&!s.hasAttribute("viewBox")){const w=parseFloat(s.getAttribute("width")),h=parseFloat(s.getAttribute("height"));if(w>0&&h>0)s.setAttribute("viewBox","0 0 "+w+" "+h)}};`

/** Of a page that is still written: only the script with this word may run, so none of its own do, nor its handlers. */
const WRITING = (word: string) => `default-src 'none'; script-src 'nonce-${word}'; style-src 'unsafe-inline' data:; img-src data: blob:; font-src data:; form-action 'none'; base-uri 'none'`
/** Its movements stand where they end; those without an end stand somewhere on their way. */
const STANDS = `<style>*,*::before,*::after{animation-delay:-99999s!important;animation-play-state:paused!important;transition:none!important}</style>`

/**
 * In the frame of a page that is still being written. It asks for its port with `hello` and hands every piece that comes over it to the browser's own parser, so what is
 * there stays and a cut tag or an open style shows nothing. Nothing in it moves or runs: that costs all the time, and an unfinished page has nothing to say with it. `document.open` keeps the
 * document and with it its rules (they are written once more all the same); it takes the listeners of the window away, so everything comes over the port. A piece is `took` when it is drawn, so that the
 * time of the answer is what the drawing cost.
 */
const GROWS = (head: string) => `(()=>{${FIT}
const D=document,open=D.open.bind(D),write=D.write.bind(D);let begun=false,seen=false;
const look=()=>{const b=D.body;return!!b&&(!!b.querySelector("svg *,canvas,img,video,input,button,hr,table")||!!b.innerText.trim())};
addEventListener("message",e=>{const port=e.ports[0];if(e.source!==parent||!port)return;
port.onmessage=({data:m})=>{if(m.piece!==undefined){if(!begun){begun=true;open();write(${JSON.stringify(head).replace(/</g, "\\u003c")})}write(m.piece);fit();for(const s of D.getElementsByTagName("svg"))if(s.pauseAnimations)s.pauseAnimations();
seen=seen||look();let told=false;const tell=()=>{if(!told){told=true;port.postMessage({took:true,seen})}};requestAnimationFrame(()=>setTimeout(tell));setTimeout(tell,400)}
else if(m.where)port.postMessage({at:[scrollX,scrollY]});else port.postMessage({alive:true})}},{once:true});
parent.postMessage({basaltPreview:1,hello:true},"*")})()`.replace(/\n/g, "")
export function growingDoc(picture: boolean): string {
  const word = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join(""), head = headOf(false, "", WRITING(word)), own = `${STANDS}${picture ? GROUND : ""}`
  return `${head}${own}<script nonce="${word}">${GROWS(head + own)}</script>`
}

/** In the frame of a whole page: says when it is loaded and its first movements are over, answers whether it is alive. */
const WHOLE = `(()=>{${FIT}const say=m=>parent.postMessage({basaltPreview:1,...m},"*"),rest=t=>new Promise(r=>setTimeout(r,t));
addEventListener("message",e=>{const m=e.source===parent&&e.data||{};if(m.basaltAlive)say({alive:true})});
addEventListener("DOMContentLoaded",fit);
addEventListener("load",async()=>{await rest(60);const ends=document.getAnimations().filter(a=>a.effect&&a.effect.getComputedTiming().endTime<1e5).map(a=>a.finished);await Promise.race([Promise.allSettled(ends),rest(900)]);say({loaded:true})});
say({hello:true})})()`.replace(/\n/g, "")
const SCRIPT = /<script\b((?:"[^"]*"|'[^']*'|[^>"'])*)>([\s\S]*?)<\/script\s*>/gi, RUNS = /\stype\s*=\s*(?:""|''|["']?\s*(?:(?:text|application)\/(?:java|ecma)script|module)\s*(?:["'\s]|$))/i
/**
 * Safari takes the scripts that stand in a frame without an origin for those of another site, and says only "Script error." of them. Not of one that comes from a data: address, which the frame's rules
 * allow as they are: so each script becomes one, with as many empty lines before it as stand before it in the page, and the line named in an error is still the page's own.
 */
export function readable(page: string): string {
  return page.replace(SCRIPT, (all: string, about: string, code: string, at: number) => {
    if (!code.trim() || /\ssrc\s*=/i.test(about) || (/\stype\s*=/i.test(about) && !RUNS.test(about))) return all
    const before = page.slice(0, at + "<script>".length + about.length).split("\n").length - 1, bytes = new TextEncoder().encode("\n".repeat(before) + code)
    let s = ""
    for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192))
    // only a script with an address of its own can be late
    return `<script${/\bmodule\b/i.test(about) ? about : about.replace(/\s(?:async|defer)\b(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"']+))?/gi, "")} src="data:text/javascript;charset=utf-8;base64,${btoa(s)}"></script>`
  })
}
/** Safari, and every browser on an iPhone. */
const MASKS = typeof navigator !== "undefined" && /^Apple/.test(navigator.vendor ?? "")
/** `more`: a script of ours that runs before the page, such as the one that describes it for a picture (still.ts). */
export function wholeDoc(source: string, net: boolean, picture: boolean, more = "", masks = MASKS): string {
  const page = source.replace(/^\s*(?:<\?xml[^>]*>\s*)?(?:<!doctype[^>]*>)?/i, "")
  return `${headOf(net, `${HELPER};${WHOLE};${more.replace(/<(?=\/script|!--)/gi, "\\x3c")}`)}${picture ? GROUND : ""}${masks && !picture ? readable(page) : page}`
}

const LOADS = [/<(?:script|img|link|iframe|video|audio|source|embed)\b[^>]*?\b(?:src|href)\s*=\s*["']?((?:https?:)?\/\/[^"'\s>]+)/gi, /\burl\(\s*["']?((?:https?:)?\/\/[^"')\s]+)/gi, /\b(?:from|import|fetch\(|import\()\s*["'`](https?:\/\/[^"'`\s]+)/gi]
/** An import map names the addresses of a page's modules, as of three.js: in the code stand only their short names. */
const MAP = /<script\b[^>]*\btype\s*=\s*["']?importmap\b[^>]*>([\s\S]*?)<\/script/gi
/** The addresses the page would load something from, by host. What is put together by its code is not seen here: the frame tells of that (HELPER). */
export function hosts(source: string): string[] {
  const found = new Set<string>()
  const named = [...source.matchAll(MAP)].flatMap((m) => [...m[1].matchAll(/:\s*"((?:https?:)?\/\/[^"\s]+)"/g)])
  for (const m of [...LOADS.flatMap((r) => [...source.matchAll(r)]), ...named]) { const h = /^(?:https?:)?\/\/([^/:?#]+)/i.exec(m[1])?.[1]; if (h) found.add(h.toLowerCase()) }
  return [...found]
}

/** A page to look at, not a line of markup in an explanation. */
export const isPage = (source: string): boolean => /<(?:!doctype|html|body|script|style|svg|canvas)\b/i.test(source)
