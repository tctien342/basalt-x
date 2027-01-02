// "Ask to edit": a file that a reply shows lies ready in the chat's /tmp on the server, and the field names it as @file; the user writes what to change and sends it.
// It goes the way of fix.ts: a file beside the prompt, which the server writes into the folder where it is missing (serve/uploads.py, workspace.bring_back).
import { api } from "@/api/client"
import { toast } from "@/components/ui/toast"
import { hash } from "@/lib/avatar"
import { address, CHAT_MAX, DOC_MAX, extOf, heldBy, type Attachment } from "./attach"
import { effortFor, type createChat, type Message, type State } from "./store"

/** What is shown: the text of a block, or the file behind a link or a picture. `path`: where the model has it when it sent it as a file, for a block that was none the one that fix.ts gives it. */
export interface Shown { /** Without a folder. */ name: string; text?: string; url?: string; path?: string; /** It lies at `path` in the chat's folder now, and is meant as it is there: nothing is sent along. */ inFolder?: true }

/** The model that is asked can change files, by its alias or because the chat asks for it. */
export const canEdit = (s: State): boolean => { const m = s.models.find((x) => x.id === s.model); return !!(m?.folder || m?.lends) }

const BLOCK = /^📄 `(\/tmp\/[^`\n]+)`[ \t]*\n\s*^(`{3,})[^`\n]*\n(.*?)\n\2[ \t]*$/gms, LINK = /(?:📎 |!)\[(\/tmp\/[^\]\n]+)\]\(([^)\s]+)\)/g
const squeezed = (text: string) => text.replace(/\s+/g, "")
/** A file's address says what is in it: each one that is sent gets its own. */
const plain = (url: string) => (url.startsWith("data:") ? url.slice(url.indexOf(",") + 1) : url.replace(/#.*$/, ""))

/** What the replies last gave the user as this file (serve/workspace.py `send`). */
function lastOf(replies: string[], path: string): string | undefined {
  for (const text of replies.toReversed()) {
    if (!text.includes(path)) continue
    const all = [...[...text.matchAll(BLOCK)].map((m) => ({ at: m.index, path: m[1], is: squeezed(m[3]) })), ...[...text.matchAll(LINK)].map((m) => ({ at: m.index, path: m[1], is: plain(m[2]) }))]
    const hit = all.filter((x) => x.path === path).sort((a, b) => a.at - b.at).at(-1)
    if (hit) return hit.is
  }
}

/** Where the file lies for the model. The newest version of one it sent is that file. Anything else gets a name made from what is in it: the same again is the same file,
 *  and an older version never takes the place of a newer one, nor is the newer one changed instead. */
function placeOf(replies: string[], name: string, is: string, path?: string): { path: string; there: boolean } {
  const last = path && lastOf(replies, path)
  if (path && (last === undefined || last === is)) return { path, there: last === is }
  const ext = extOf(name), stem = (ext ? name.slice(0, -ext.length - 1) : name).replace(/[^\w.-]+/g, "_").replace(/-[0-9a-f]{8}$/, "").slice(0, 60) || "file"
  for (let n = 0; ; n++) {
    const at = `/tmp/upload/${stem}-${hash(n ? `${n}\n${is}` : is).toString(16).padStart(8, "0")}${ext && `.${ext}`}`, now = lastOf(replies, at)
    if (now === undefined || now === is) return { path: at, there: now === is }
  }
}

async function bytesOf(url: string): Promise<Blob> {
  const r = /^(?:blob|data):/.test(url) ? await fetch(url) : await api.tools.storedFile(url)
  if (Number(r.headers.get("Content-Length")) > DOC_MAX) { void r.body?.cancel(); throw new Error("it is too large") }
  return r.blob()
}

/** The reference to what is shown, with its bytes unless the server has them from the reply itself. */
export async function referTo(s: Pick<State, "messages" | "live" | "waiting" | "files">, shown: Shown): Promise<Attachment> {
  if (shown.inFolder) return { name: shown.name, type: "application/octet-stream", size: 0, url: "", edit: { path: shown.path! } }
  const replies = [...s.messages.filter((m: Message) => m.role === "assistant").map((m) => m.content), ...(s.live ? [s.live.content] : [])], { text, url = "" } = shown
  // a picture that stands in the reply itself is shown by an address of this page alone
  let blob = text !== undefined ? new Blob([text], { type: "text/plain" }) : url.startsWith("blob:") ? await bytesOf(url) : null, data = blob && await address(blob)
  const { path, there } = placeOf(replies, shown.name, text !== undefined ? squeezed(text) : plain(data ?? url), shown.path)
  if (!there && !data) data = await address(blob = await bytesOf(url))
  const room = !data || heldBy([...s.messages, ...s.waiting, s]) + data.length <= CHAT_MAX
  if (!there && (!room || blob!.size > DOC_MAX)) throw new Error(room ? "it is too large" : "the files of this chat would be too many to keep. Start a new chat for it")
  return { name: path.split("/").at(-1)!, type: text !== undefined ? "text/plain" : "application/octet-stream", size: blob?.size ?? 0, url: data && room && (text !== undefined || !there) ? data : "", edit: { path } }
}

/** Marks the field of the open chat (composer.tsx). */
export const FIELD = "data-chat-field"
export const field = () => document.querySelector<HTMLElement>(`[${FIELD}]`)

/** The button: the file goes into the field of this chat, and the user writes. False: it could not, and the page said why. */
export async function askToEdit(chat: ReturnType<typeof createChat>, shown: Shown): Promise<boolean> {
  await chat.whole
  try { if (!chat.refer(await referTo(chat.get(), shown))) return false } catch (e) { toast(`${shown.name} cannot be edited here: ${(e as Error).message}.`, { tone: "err" }); return false }
  const s = chat.get()
  if (effortFor(s.models.find((m) => m.id === s.model), s.effort) === "none") toast("The model edits files only while it thinks. Choose a thinking effort for this.")
  field()?.focus()
  return true
}
