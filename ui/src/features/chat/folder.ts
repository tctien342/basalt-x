// The sandbox folder of a chat on the server (serve/api/folder.py): what the tools of its replies see as /tmp. It is read with the panel beside the chat, and again when something may have changed.
import { useEffect, useState } from "react"

import { api, ApiError } from "@/api/client"
import { usePoll } from "@/lib/usePoll"
import { useChat, useThreads } from "./threads"
import { grown, type Line, type Usage } from "./usage"

/** A file of it as an address, for what reads files by their address (api.tools.storedFile and its like). */
export const linkTo = (chat: string, path: string): string => `folder:${chat}:${path}`

export interface Job { id: string; tool: string; state: "running" | "done" | "failed" | "stopped"; seconds: number }
/** `at`, `until`: seconds; when it was used last, and when it is cleared if nothing uses it. `more`: there are more files than were counted. `network`: null when this alias has no tools there. */
export interface Folder { available: boolean; exists: boolean; running?: boolean; files?: number; bytes?: number; more?: boolean; at?: number; until?: number; network?: boolean | null; room?: number; newest?: Newest[]; /** With hidden files. */ disk?: { used: number; most: number }; /** Null: nothing is known. */ usage?: Usage | null; /** The folder it had went, and it has no new one yet. */ cleared?: Cleared | null; jobs: Job[] }
export interface Cleared { at: number; why: "idle" | "room" | "large" | "lost" }
export interface Newest { path: string; size: number; at: number }
export interface Entry { name: string; dir: boolean; size: number; at: number }
export interface Listing { folder: string; entries: Entry[]; left_out: number }

export const ROOT = "/tmp"
/** Attachments of messages go there by themselves. */
export const ATTACHED = `${ROOT}/upload`

/** How often while a reply runs: its tools write files and start jobs without a word to the page. */
const EVERY_MS = 3000, AT_WORK_MS = 1000, AT_REST_MS = 60_000
const NONE: Job[] = []
/** What this page has seen of each chat's sandbox. */
const lines = new Map<string, Line>()

/** The folder of the open chat. An older server has none: undefined. */
export interface Seen { folder: Folder | undefined; line: Line | undefined; jobs: readonly Job[]; refresh(): void; /** Whether the panel with its figures can be seen. */ onSeen(seen: boolean): void }
export function useFolder(): Seen {
  const chat = useThreads((t) => t.current), model = useChat((s) => s.model), busy = useChat((s) => s.busy), said = useChat((s) => s.messages.length), works = useChat((s) => !!s.live?.steps?.some((x) => x?.ms === null)), [jobs, setJobs] = useState(false), [runs, setRuns] = useState(false), [seen, onSeen] = useState(false), [exists, setExists] = useState(false)       // one that exists may be cleared while the chat stays open
  const poll = usePoll("chat-folder", async () => {
    const folder = await (api.folder.state(chat, model) as Promise<Folder>).catch((e): Folder => { if (e instanceof ApiError && e.status === 404) return { available: false, exists: false, jobs: NONE }; throw e })
    if (folder.usage?.now) lines.set(chat, grown(lines.get(chat), folder.usage.now))
    return { chat, folder, line: lines.get(chat) }
  }, { key: `${chat} ${model}`, intervalMs: !busy && !jobs ? AT_REST_MS : seen && (works || runs) ? AT_WORK_MS : EVERY_MS, active: busy || jobs || exists })
  const { refresh } = poll, got = poll.data?.chat === chat ? poll.data : undefined, data = got?.folder          // not that of the chat before
  useEffect(() => { setJobs(!!data?.jobs.some((j) => j.state === "running")); setRuns(!!data?.running); setExists(!!data?.exists) }, [data])
  // another chat or model, the reply is over, another message is there, or a tool of the engine begins or ends
  useEffect(() => { refresh() }, [chat, model, busy, said, works, refresh])
  return { folder: data?.available ? data : undefined, line: data?.available ? got?.line : undefined, jobs: data?.jobs ?? NONE, refresh, onSeen }
}
