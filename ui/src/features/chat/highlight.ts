// Colours for code. Like lib/md it only builds nodes. A growing text is read anew only as often as that stays cheap; what comes between is added without colour.
export interface Token { type: string; value?: string; properties?: { className?: string[] }; children?: Token[] }

/** Longer code stays plain: reading it would hold the page. */
const MOST = 200_000
/** So much of the time at most goes into reading a text that still grows. */
const SHARE = 1 / 15

let read: ((lang: string, text: string) => Token[] | null) | null = null, coming: Promise<void> | null = null
/** Loads the languages; what it gives says whether they were there already. */
export const languages = (): Promise<void> | null => (read ? null : (coming ??= import("./highlighter").then((m) => { read = m.tokens }, () => { coming = null })))

function node(t: Token): Node {
  if (t.type === "text") return document.createTextNode(t.value ?? "")
  const el = document.createElement("span")
  el.className = (t.properties?.className ?? []).join(" ")
  for (const c of t.children ?? []) el.append(node(c))
  return el
}

let last: Promise<unknown> = Promise.resolve()
/** Work for later: one after another, each in a task of its own. What it gives calls it off. */
export function inTurn(work: () => void): () => void {
  let on = true
  last = last.then(() => (on ? new Promise<void>((done) => setTimeout(() => { try { if (on) work() } finally { done() } })) : undefined))
  return () => { on = false }
}

/** Keeps the parts that did not change, so that a selection in them stays too. */
export function createCode(box: HTMLElement) {
  let parts: { key: string; node: Node }[] = [], shown = "", at = -Infinity, cost = 0
  const plain = (text: string) => {
    if (!shown || !text.startsWith(shown)) { const all = document.createTextNode(text); box.replaceChildren(all); parts = [{ key: "", node: all }] }
    else if (text.length > shown.length) { const more = document.createTextNode(text.slice(shown.length)); box.append(more); parts.push({ key: "", node: more }) }
  }
  return {
    draw(lang: string, text: string, settled: boolean) {
      const began = performance.now()
      const found = read && lang && text.length <= MOST && (settled || began - at > cost / SHARE) ? read(lang.toLowerCase(), text) : null
      if (!found) plain(text)
      else {
        const keys = found.map((t) => JSON.stringify(t))
        let k = 0
        while (k < parts.length && k < keys.length && parts[k].key === keys[k]) k++
        if (!parts.length) box.replaceChildren()
        for (const p of parts.splice(k)) p.node.parentNode?.removeChild(p.node)
        for (; k < found.length; k++) { const n = node(found[k]); box.append(n); parts.push({ key: keys[k], node: n }) }
        at = performance.now()
        cost = at - began
      }
      shown = text
    },
  }
}
