// What the user sends while the model works: the waiting messages, and how one is put into the reply that runs (POST /v1/responses/steer).
import { url } from "@/api/endpoints"
import type { Attachment } from "./attach"
import { http, isObj } from "./tools"

/** `instant`: into the thinking, or in place of the rest of the answer. `next`: once what is written or run now is done, all of them at once. `queue`: after the whole reply, one a turn. */
export type Mode = "instant" | "next" | "queue"
export const SEND_MODES: Mode[] = ["next", "instant", "queue"]

export interface Waiting {
  id: string
  text: string
  mode: Mode
  files?: Attachment[]
  /** What was open on the page when it was written. */
  open?: string
  /** `held`: by this page. `asked`, `accepted`: on its way to the server, and there; it can still come back. `leaving`: asked back. `in`: the model has it, in a reply that is not in the conversation yet. */
  state: "held" | "asked" | "accepted" | "leaving" | "in"
  /** The server's name for it, and what the reply was at when it took it. */
  steer?: string
  at?: string
  /** The server cannot put it into a reply: it goes as an ordinary message. */
  plain?: true
  /** The reply was stopped or failed, or the page was loaded anew: it goes only when the user says so. */
  stopped?: true
}

/** Beside the text of a stream: what became of steers. */
export interface SteerEvent { id: string; ids?: string[]; state: "applied" | "returned"; at?: "thinking" | "answer" | "tool"; messages?: string[]; /** false: nothing of it comes as thinking. */ inserted?: boolean }

export const newName = (): string => Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, "0")).join("")

/** As it is kept with the conversation. */
export const saved = (list: Waiting[]): Partial<Waiting>[] => list.map(({ id, text, mode, files, open }) => ({ id, text, mode, ...(files ? { files } : {}), ...(open ? { open } : {}) }))
/** What was kept: nothing of it goes by itself any more. */
export const restored = (list: unknown): Waiting[] =>
  (Array.isArray(list) ? list : []).filter((w) => isObj(w) && typeof w.text === "string").map((w): Waiting => ({
    id: String(w.id || newName()), text: w.text, mode: SEND_MODES.includes(w.mode) ? w.mode : "next", ...(Array.isArray(w.files) ? { files: w.files } : {}), ...(typeof w.open === "string" ? { open: w.open } : {}), state: "held", stopped: true,
  }))

/** It can go into the reply that runs. */
export const fits = (w: Waiting): boolean => !w.plain && !w.files?.length
/** The next one for the server. The ones for `next` keep their order: behind one that cannot go there the others wait too. */
export function due(list: Waiting[]): Waiting | undefined {
  let blocked = false
  return list.find((w) => {
    if (w.state !== "held" || w.stopped || w.mode === "queue") return false
    if (w.mode === "instant" && fits(w)) return true
    if (!blocked && fits(w)) return true
    blocked = true
    return false
  })
}

/** The waiting ones that an event is about: by the server's names, else by their text, as an event can be here before the answer to its request. */
export function named(list: Waiting[], e: SteerEvent): Waiting[] {
  const ids = e.ids ?? [e.id], out = list.filter((w) => w.steer && ids.includes(w.steer)), there = (w: Waiting) => w.state !== "held" && w.state !== "in"
  for (const text of e.messages ?? []) {
    if (out.some((w) => w.text === text)) continue
    const w = list.find((x) => there(x) && x.text === text)
    if (w) out.push(w)
  }
  return out
}

/** `why`: this server knows no steering; it does not take this one, or none in this request (`all`); not now. */
export type Handed = { id: string; at?: string } | { why: "old" | "unfit" | "later"; all?: boolean }
export async function handOver(request: string, text: string, mode: Mode): Promise<Handed> {
  const r = await http(url.chat.steer(), { previous_response_id: request, input: text, mode }).catch(() => null), d = isObj(r?.data) ? r.data : {}
  if (!r) return { why: "later" }
  if (r.ok && isObj(d.steer) && typeof d.steer.id === "string") return { id: d.steer.id, at: typeof d.state === "string" ? d.state : undefined }
  if (d.type !== "response.steer.failed") return { why: r.ok || [404, 405, 501].includes(r.status) ? "old" : "later" }
  const code = isObj(d.error) ? d.error.code : ""
  return code === "steering_not_supported" ? { why: "unfit", all: true } : { why: code === "invalid_input" ? "unfit" : "later" }
}
/** Asks for one that was accepted back. False: the model has it, or the server did not answer. */
export const takeBack = async (request: string, steer: string): Promise<boolean> => (await http(url.chat.steer(), { previous_response_id: request, cancel: steer }).catch(() => null))?.ok ?? false
