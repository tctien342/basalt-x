// Typed access to the basalt.* storage keys (DESIGN.md §11, plan Task 1).
// The keys stay verbatim so sessions survive the rebuild; every access is
// guarded because the LAN console runs in browsers with restricted storage
// (the vanilla shell.js wrapped every access in try/catch too).
export const STORAGE_KEYS = {
  theme: "basalt.theme",
  key: "basalt.key",
  chat: "basalt.chat.v1",
  notesSort: "basalt.notes.sort",
  sidebar: "basalt.sidebar",
  profile: "basalt.profile",
  errorsRead: "basalt.errors.read",
  asSource: "basalt.requests.source",
  places: "basalt.places",
  cleared: "basalt.chat.cleared",
} as const

export type ThemeChoice = "auto" | "light" | "dark"
export type NotesSort = "updated" | "hits" | "created"

/** basalt.chat.v1 — the persisted conversation (≈200 msgs, the chat task caps it).
    Messages are UIMessage-shaped ({id, role, parts}); the old vanilla wire shape
    ({role, content, tool_calls}) migrates on load (features/chat/chatStore). */
export interface ChatV1Message {
  id?: string
  role: string
  content?: string
  parts?: unknown[]
  [extra: string]: unknown
}
export interface ChatV1 {
  model?: string
  effort?: string
  mode?: string
  permit?: string
  /** The conversation that was open last, when the server keeps them. */
  thread?: string
  temp?: number
  /** false: plain chat, without the engine's tools. */
  work?: boolean
  /** The most tool calls of one reply, 0 for no limit; absent: as the alias is set. */
  calls?: number
  /** It goes on by itself when steps of its list are open (features/chat/unfinished.ts). */
  goOn?: boolean
  /** Messages that were not sent yet (features/chat/steer.ts). */
  waiting?: unknown[]
  messages: ChatV1Message[]
}

function read(store: Storage | undefined, key: string): string | null {
  try {
    return store?.getItem(key) ?? null
  } catch {
    return null
  }
}
function write(store: Storage | undefined, key: string, value: string): void {
  try {
    store?.setItem(key, value)
  } catch {
    /* full or restricted storage — the vanilla shell tolerated this everywhere */
  }
}

const local = (): Storage | undefined => (typeof localStorage === "undefined" ? undefined : localStorage)
const session = (): Storage | undefined => (typeof sessionStorage === "undefined" ? undefined : sessionStorage)

/* basalt.theme — the stored choice; absent or invalid reads as null. */
export function getTheme(): ThemeChoice | null {
  const v = read(local(), STORAGE_KEYS.theme)
  return v === "auto" || v === "light" || v === "dark" ? v : null
}
export function setTheme(choice: ThemeChoice): void {
  write(local(), STORAGE_KEYS.theme, choice)
}

/* basalt.key — the session API key (sessionStorage, like the vanilla app). */
export function getSessionKey(): string {
  return read(session(), STORAGE_KEYS.key) ?? ""
}
export function setSessionKey(key: string): void {
  write(session(), STORAGE_KEYS.key, key)
}

/* basalt.notes.sort — the notes list sort (vanilla notes.js SORTS). */
export function getNotesSort(): NotesSort | null {
  const v = read(local(), STORAGE_KEYS.notesSort)
  return v === "updated" || v === "hits" || v === "created" ? v : null
}
export function setNotesSort(sort: NotesSort): void {
  write(local(), STORAGE_KEYS.notesSort, sort)
}

/* basalt.chat.v1 — the conversation store (the chat task caps it at ≈200 msgs). */
export function getChat(): ChatV1 | null {
  const raw = read(local(), STORAGE_KEYS.chat)
  if (!raw) return null
  try {
    const parsed: unknown = JSON.parse(raw)
    if (parsed && typeof parsed === "object" && Array.isArray((parsed as ChatV1).messages)) {
      return parsed as ChatV1
    }
    return null
  } catch {
    return null
  }
}
export function setChat(chat: ChatV1): void {
  write(local(), STORAGE_KEYS.chat, JSON.stringify(chat))
}

/* basalt.sidebar: open or closed; null until the reader chose, then the width decides. */
export function getSidebar(): boolean | null {
  const v = read(local(), STORAGE_KEYS.sidebar)
  return v === "open" ? true : v === "closed" ? false : null
}
export function setSidebar(open: boolean): void {
  write(local(), STORAGE_KEYS.sidebar, open ? "open" : "closed")
}

/* basalt.profile: the last measurements of the Engine page's Profile view, as they were stored. */
export function getProfiles(): unknown[] {
  try {
    const kept: unknown = JSON.parse(read(local(), STORAGE_KEYS.profile) ?? "[]")
    return Array.isArray(kept) ? kept : []
  } catch {
    return []
  }
}
export function setProfiles(list: readonly unknown[]): void {
  write(local(), STORAGE_KEYS.profile, JSON.stringify(list))
}

/* basalt.requests.source: the texts on the Requests page as they were sent, not rendered. */
export function getAsSource(): boolean {
  return read(local(), STORAGE_KEYS.asSource) === "yes"
}
export function setAsSource(on: boolean): void {
  write(local(), STORAGE_KEYS.asSource, on ? "yes" : "no")
}

/* basalt.errors.read: the time of the newest error the reader has opened the log for, in seconds; 0 for none. */
export function getErrorsRead(): number {
  return Number(read(local(), STORAGE_KEYS.errorsRead)) || 0
}
export function setErrorsRead(t: number): void {
  write(local(), STORAGE_KEYS.errorsRead, String(t))
}

/* basalt.places: where one was last in each entry of the menu, for this tab of the browser. */
export function getPlaces(): Record<string, string> {
  try {
    const kept: unknown = JSON.parse(read(session(), STORAGE_KEYS.places) ?? "{}")
    return kept && typeof kept === "object" ? Object.fromEntries(Object.entries(kept).filter((e): e is [string, string] => typeof e[1] === "string")) : {}
  } catch {
    return {}
  }
}
export function setPlaces(places: Readonly<Record<string, string>>): void {
  write(session(), STORAGE_KEYS.places, JSON.stringify(places))
}

/* basalt.chat.cleared: chat -> when its sandbox was cleared, of the warnings that were closed. */
export function getClosedClearings(): Record<string, number> {
  try {
    const kept: unknown = JSON.parse(read(local(), STORAGE_KEYS.cleared) ?? "{}")
    return kept && typeof kept === "object" ? Object.fromEntries(Object.entries(kept).filter((e): e is [string, number] => typeof e[1] === "number")) : {}
  } catch {
    return {}
  }
}
export function setClosedClearings(closed: Readonly<Record<string, number>>): void {
  write(local(), STORAGE_KEYS.cleared, JSON.stringify(closed))
}
