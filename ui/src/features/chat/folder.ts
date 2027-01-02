// The sandbox folder of a chat on the server (serve/api/folder.py): what the tools of its replies see as /tmp. It is read with the panel beside the chat, and again when something may have changed.
import { useEffect, useState } from "react"

import { api, ApiError } from "@/api/client"
import { usePoll } from "@/lib/usePoll"
import { useChat, useThreads } from "./threads"

/** A file of it as an address, for what reads files by their address (api.tools.storedFile and its like). */
export const linkTo = (chat: string, path: string): string => `folder:${chat}:${path}`

export interface Job { id: string; tool: string; state: "running" | "done" | "failed" | "stopped"; seconds: number }
/** `at`, `until`: seconds; when it was used last, and when it is cleared if nothing uses it. `more`: there are more files than were counted. `network`: null when this alias has no tools there. */
export interface Folder { available: boolean; exists: boolean; running?: boolean; files?: number; bytes?: number; more?: boolean; at?: number; until?: number; network?: boolean | null; room?: number; jobs: Job[] }
export interface Entry { name: string; dir: boolean; size: number; at: number }
export interface Listing { folder: string; entries: Entry[]; left_out: number }

export const ROOT = "/tmp"
/** Attachments of messages go there by themselves. */
export const ATTACHED = `${ROOT}/upload`

/** How often while a reply runs: its tools write files and start jobs without a word to the page. */
const EVERY_MS = 3000
const NONE: Job[] = []

/** The folder of the open chat. An older server has none: undefined. */
export function useFolder(): { folder: Folder | undefined; jobs: readonly Job[]; refresh(): void } {
  const chat = useThreads((t) => t.current), model = useChat((s) => s.model), busy = useChat((s) => s.busy), said = useChat((s) => s.messages.length), [jobs, setJobs] = useState(false)
  const poll = usePoll("chat-folder", async () => ({ chat, folder: await (api.folder.state(chat, model) as Promise<Folder>).catch((e): Folder => { if (e instanceof ApiError && e.status === 404) return { available: false, exists: false, jobs: NONE }; throw e }) }), { key: `${chat} ${model}`, intervalMs: EVERY_MS, active: busy || jobs })
  const { refresh } = poll, data = poll.data?.chat === chat ? poll.data.folder : undefined          // not that of the chat before
  useEffect(() => { setJobs(!!data?.jobs.some((j) => j.state === "running")) }, [data])
  // another chat or model, the reply is over, or another message is there
  useEffect(() => { refresh() }, [chat, model, busy, said, refresh])
  return { folder: data?.available ? data : undefined, jobs: data?.jobs ?? NONE, refresh }
}
