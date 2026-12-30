// "Ask for a fix": a page, diagram or chart of a reply that fails. Its text goes as a file into the chat's /tmp on the server, by the way of the files that a question brings
// (serve/uploads.py), so the model changes what is wrong there and sends the file, and does not write all of it again.
import { hash } from "@/lib/avatar"
import { address, CHAT_MAX, type Attachment } from "./attach"
import { effortFor, type State } from "./store"

export type Kind = "diagram" | "chart" | "page"
export interface Broken { kind: Kind; lang: string; text: string; why: string; /** The file it was sent as, when that is known. */ path?: string }

/** Named by its text: another block is another file, and the same one asked for again is the file that may be mended by now. */
export const pathOf = ({ kind, lang, text, path }: Broken): string =>
  path ?? `/tmp/upload/${kind}-${hash(text).toString(16).padStart(8, "0")}.${kind === "page" ? (/svg|xml/.test(lang) ? "svg" : "html") : kind === "diagram" ? "mmd" : "chart"}`

/** The model that is asked can change files and send them. It does so only while it thinks. */
export function patches(s: State): boolean {
  const model = s.models.find((m) => m.id === s.model)
  return !!model?.folder && effortFor(model, s.effort) !== "none"
}

/** What the user says, and the file that goes with it. */
export async function fixOf(s: State, b: Broken): Promise<{ text: string; files: Attachment[] }> {
  const again = { text: `The ${b.kind} in your reply ${b.kind === "page" ? "reports an error when it runs" : "cannot be drawn"}. Send it again, corrected.\n\n${b.why}`, files: [] }
  if (!patches(s)) return again
  const path = pathOf(b), data = new Blob([b.text], { type: "text/plain" }), url = await address(data)
  const held = [...s.messages, ...s.waiting].flatMap((m) => m.files ?? []).reduce((n, x) => n + x.url.length, 0), room = held + url.length <= CHAT_MAX
  if (!room && !b.path) return again
  return { text: `Fix this ${b.kind}.`, files: [{ name: path.split("/").at(-1)!, type: "text/plain", size: data.size, url: room ? url : "", fix: { path, kind: b.kind, why: b.why } }] }
}

/** It waits to be sent, or the reply to it is on its way. `path`: of `pathOf`, which reads all of the text. */
export function isAsked(s: State, path: string, why: string): boolean {
  const about = (text: string, files: Attachment[] = []) => files.some((f) => f.fix?.path === path && f.fix.why === why) || text.endsWith(`Send it again, corrected.\n\n${why}`)
  const now = s.busy ? s.messages.findLast((m) => m.role === "user") : undefined
  return s.waiting.some((w) => about(w.text, w.files)) || (!!now && about(now.content, now.files))
}
