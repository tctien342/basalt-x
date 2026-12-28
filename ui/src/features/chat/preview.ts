// The page a reply wrote, run in a frame of its own: no access to this console (an origin of its own) and none to the network until the user allows it.
// The frame cannot go to another address either: index.html forbids this page frames from anywhere.
const SHUT = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' data: blob:; style-src 'unsafe-inline' data:; img-src data: blob:; font-src data:; media-src data: blob:; worker-src blob:; form-action 'none'; base-uri 'none'"
const OPEN = "default-src https: data: blob: 'unsafe-inline' 'unsafe-eval'; form-action 'none'; base-uri 'none'"

/** Runs first in the frame: tells its height and its errors, and gives pages that keep something a store that forgets, as the browser has none for them. */
const HELPER = `(()=>{const say=m=>parent.postMessage({basaltPreview:1,...m},"*");
for(const k of ["localStorage","sessionStorage"])try{window[k].length}catch{const m=new Map();Object.defineProperty(window,k,{value:{getItem:n=>m.has(String(n))?m.get(String(n)):null,setItem:(n,v)=>{m.set(String(n),String(v))},removeItem:n=>{m.delete(String(n))},clear:()=>m.clear(),key:i=>[...m.keys()][i]??null,get length(){return m.size}}})}
addEventListener("error",e=>{if(e.message)say({error:e.message+(e.lineno?" (line "+e.lineno+")":"")})});
addEventListener("unhandledrejection",e=>say({error:String(e.reason&&e.reason.message||e.reason)}));
const size=()=>{const b=document.body;if(b)say({height:Math.ceil(Math.max(document.documentElement.offsetHeight,b.scrollHeight))})};
addEventListener("DOMContentLoaded",()=>{size();new ResizeObserver(size).observe(document.documentElement);new ResizeObserver(size).observe(document.body)});addEventListener("load",size)})()`.replace(/\n/g, "")

/** The document for the frame. All of ours stands on its first line, so that a line named in an error is the page's own. */
export function frameDoc(source: string, net: boolean): string {
  const svg = /^\s*(?:<\?xml[^>]*>\s*)?(?:<!--[\s\S]*?-->\s*)*<svg[\s>]/i.test(source)
  const head = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${net ? OPEN : SHUT}"><meta name="viewport" content="width=device-width"><script>${HELPER}</script>`
  return svg ? `${head}<style>body{margin:0;display:grid;place-items:center;padding:16px}svg{max-width:100%;height:auto}</style>${source.replace(/^\s*<\?xml[^>]*>/, "")}` : head + source.replace(/^\s*<!doctype[^>]*>/i, "")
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
