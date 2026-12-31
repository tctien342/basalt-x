// The page a reply wrote, run in a frame of its own: no access to this console (an origin of its own) and none to the network until the user allows it.
// The frame cannot go to another address either: index.html forbids this page frames from anywhere.
const SHUT = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' data: blob:; style-src 'unsafe-inline' data:; img-src data: blob:; font-src data:; media-src data: blob:; worker-src blob:; form-action 'none'; base-uri 'none'"
const OPEN = "default-src https: data: blob: 'unsafe-inline' 'unsafe-eval'; form-action 'none'; base-uri 'none'"

/** Gives pages that keep something a store that forgets, as the browser has none for them. */
const STORES = `for(const k of ["localStorage","sessionStorage"])try{window[k].length}catch{const m=new Map();Object.defineProperty(window,k,{value:{getItem:n=>m.has(String(n))?m.get(String(n)):null,setItem:(n,v)=>{m.set(String(n),String(v))},removeItem:n=>{m.delete(String(n))},clear:()=>m.clear(),key:i=>[...m.keys()][i]??null,get length(){return m.size}}})}`
/** Runs first in the frame: tells its height and its errors. */
const HELPER = `(()=>{const say=m=>parent.postMessage({basaltPreview:1,...m},"*");
${STORES}
addEventListener("error",e=>{if(e.message)say({error:e.message+(e.lineno?" (line "+e.lineno+")":"")})});
addEventListener("unhandledrejection",e=>say({error:String(e.reason&&e.reason.message||e.reason)}));
const size=()=>{const b=document.body;if(b)say({height:Math.ceil(Math.max(document.documentElement.offsetHeight,b.scrollHeight))})};
addEventListener("DOMContentLoaded",()=>{size();new ResizeObserver(size).observe(document.documentElement);new ResizeObserver(size).observe(document.body)});addEventListener("load",size)})()`.replace(/\n/g, "")

const isSvg = (source: string) => /^\s*(?:<\?xml[^>]*>\s*)?(?:<!--[\s\S]*?-->\s*)*<svg[\s>]/i.test(source)
const headOf = (net: boolean, script = "") => `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${net ? OPEN : SHUT}"><meta name="viewport" content="width=device-width">${script && `<script>${script}</script>`}`

/** The document for the frame. All of ours stands on its first line, so that a line named in an error is the page's own. */
export function frameDoc(source: string, net: boolean): string {
  const svg = isSvg(source)
  const head = headOf(net, HELPER)
  return svg ? `${head}<style>body{margin:0;display:grid;place-items:center;padding:16px}svg{max-width:100%;height:auto}</style>${source.replace(/^\s*<\?xml[^>]*>/, "")}` : head + source.replace(/^\s*<!doctype[^>]*>/i, "")
}

/** A drawing on a ground that shows what is see-through, always as large as the frame. */
const GROUND = `<style>html,body{height:100%}body{margin:0;padding:16px;box-sizing:border-box;overflow:hidden;background:repeating-conic-gradient(#f1f1f1 0 25%,#fff 0 50%) 0 0/20px 20px}body>svg{display:block;width:100%;height:100%}</style>`
/** One without a viewBox says its size only by width and height: it would be cut instead of made smaller. */
const FIT = `const fit=()=>{const s=document.querySelector("body>svg");if(s&&!s.hasAttribute("viewBox")){const w=parseFloat(s.getAttribute("width")),h=parseFloat(s.getAttribute("height"));if(w>0&&h>0)s.setAttribute("viewBox","0 0 "+w+" "+h)}};`

/**
 * In the frame of a page that is still being written. It asks for its port with `hello` and hands every piece that comes over it to the browser's own parser, so what is
 * there stays, a script runs once when it is whole, and a cut tag or an open style shows nothing. `document.open` keeps the document and with it its rules (they are
 * written once more all the same); it takes the listeners of the window away, so everything comes over the port. A page's own `document.write` counts only while the parser
 * runs its script: later it would end up in the middle of the page, and `close` would end it.
 */
const GROWS = (head: string) => `(()=>{${STORES}${FIT}
const D=document,open=D.open.bind(D),write=D.write.bind(D),wrote=D.writeln.bind(D),own=(k,value)=>Object.defineProperty(D,k,{value});let fed=false,begun=false,seen=false;
own("write",(...a)=>{if(fed)write(...a)});own("writeln",(...a)=>{if(fed)wrote(...a)});own("open",()=>D);own("close",()=>{});
const look=()=>{const b=D.body;return!!b&&(!!b.querySelector("svg *,canvas,img,video,input,button,hr,table")||!!b.innerText.trim())};
addEventListener("message",e=>{const port=e.ports[0];if(e.source!==parent||!port)return;
port.onmessage=({data:m})=>{if(m.piece!==undefined){fed=true;try{if(!begun){begun=true;open();write(${JSON.stringify(head).replace(/</g, "\\u003c")})}write(m.piece)}finally{fed=false}fit();seen=seen||look();port.postMessage({took:true,seen})}
else if(m.where)port.postMessage({at:[scrollX,scrollY]});else port.postMessage({alive:true})}},{once:true});
parent.postMessage({basaltPreview:1,hello:true},"*")})()`.replace(/\n/g, "")
export function growingDoc(picture: boolean): string {
  const head = headOf(false), own = picture ? GROUND : ""
  return `${head}${own}<script>${GROWS(head + own)}</script>`
}

/** In the frame of a whole page that takes the place of the growing one: says when it is loaded and its first movements are over, goes to where the reader was, answers whether it is alive. */
const WHOLE = `(()=>{${FIT}const say=m=>parent.postMessage({basaltPreview:1,...m},"*"),rest=t=>new Promise(r=>setTimeout(r,t));
addEventListener("message",e=>{const m=e.source===parent&&e.data||{};if(m.basaltGo){scrollTo({left:m.basaltGo[0],top:m.basaltGo[1],behavior:"instant"});setTimeout(()=>say({there:true}),40)}if(m.basaltAlive)say({alive:true})});
addEventListener("DOMContentLoaded",fit);
addEventListener("load",async()=>{await rest(60);const ends=document.getAnimations().filter(a=>a.effect&&a.effect.getComputedTiming().endTime<1e5).map(a=>a.finished);await Promise.race([Promise.allSettled(ends),rest(900)]);say({loaded:true})});
say({hello:true})})()`.replace(/\n/g, "")
/** `more`: a script of ours that runs before the page, such as the one that describes it for a picture (still.ts). */
export function wholeDoc(source: string, net: boolean, picture: boolean, more = ""): string {
  return `${headOf(net, `${HELPER};${WHOLE};${more.replace(/<(?=\/script|!--)/gi, "\\x3c")}`)}${picture ? GROUND : ""}${source.replace(/^\s*(?:<\?xml[^>]*>\s*)?(?:<!doctype[^>]*>)?/i, "")}`
}

const LOADS = [/<(?:script|img|link|iframe|video|audio|source|embed)\b[^>]*?\b(?:src|href)\s*=\s*["']?((?:https?:)?\/\/[^"'\s>]+)/gi, /\burl\(\s*["']?((?:https?:)?\/\/[^"')\s]+)/gi, /\b(?:from|import|fetch\(|import\()\s*["'`](https?:\/\/[^"'`\s]+)/gi]
/** The addresses the page would load something from, by host. */
export function hosts(source: string): string[] {
  const found = new Set<string>()
  for (const r of LOADS) for (const m of source.matchAll(r)) { const h = /^(?:https?:)?\/\/([^/:?#]+)/i.exec(m[1])?.[1]; if (h) found.add(h.toLowerCase()) }
  return [...found]
}

/** A page to look at, not a line of markup in an explanation. */
export const isPage = (source: string): boolean => /<(?:!doctype|html|body|script|style|svg|canvas)\b/i.test(source)
