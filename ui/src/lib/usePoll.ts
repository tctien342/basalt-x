/**
 * usePoll — the console's one polling owner (plan Task 2 + Global Constraints
 * "polling contract": no component invents its own interval).
 *
 * Ownership is per `resource`: one loop, at most one in-flight fetch, shared by
 * every component polling the same resource (the monitor's tab badge and its
 * list are one feed). Polling pauses while the tab is hidden — unless
 * `pollWhenHidden` (the monitor keeps a 10 s hidden heartbeat for the badge) —
 * or while `active: false` (an off-screen feed). A response that lands after its
 * `key` selection changed is dropped, never overwriting newer data. StrictMode
 * remounts do not double the loop: the state lives in a module registry, not in
 * the component, and an in-flight fetch serves the remount.
 *
 * An answer that says the same as the last one draws nothing: it only tells its readers
 * every BEAT_MS, for the words that say how long ago something was. What did not change in
 * an answer keeps its identity (`same.ts`), so `memo` works for rows. After `refresh()` the
 * answer always counts as new: whoever changed something waits for it.
 *
 * Cadences come from the vanilla tabs (serve/web/*.js):
 *   monitor        shown 0.7–2 s (live requests / idle), hidden 10 s   → pollWhenHidden + gate function
 *   notes stamp    3 s, 2 s while a dream runs                          → gate function
 *   notes overview 15 s                                                 → DEFAULT_INTERVAL_MS
 *   LoRA           5 s, 1 s during an operation                         → gate function
 *   aliases        10 s                                                 → DEFAULT_INTERVAL_MS
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useSyncExternalStore } from "react"

import { share } from "./same"
import { readVisibility } from "./useVisibility"

export interface PollGate {
  /** True while the document is visible (the vanilla tabs poll fast only while shown). */
  visible: boolean
}

export interface UsePollOptions {
  /**
   * Cadence in ms, or a function of the gate for feeds whose cadence changes
   * (monitor: 700/2000 while shown, 10000 while hidden; LoRA: 1000 during an op).
   * The function is re-read on every schedule, so it may close over fresh refs.
   */
  intervalMs?: number | ((gate: PollGate) => number)
  /** Keep polling while the tab is hidden. Default false: hidden pauses the loop. */
  pollWhenHidden?: boolean
  /** false pauses polling entirely (off-screen feed). Default true. */
  active?: boolean
  /**
   * Selection identity fed to the fetcher. Changing it drops in-flight responses
   * for the old selection (they never overwrite newer data) and refetches.
   */
  key?: string | number
}

export interface UsePollResult<T> {
  data: T | undefined
  error: unknown
  /** The last fetch failed but earlier data was kept (the vanilla "Offline · stale" state). */
  stale: boolean
  /** Fetch now whatever the cadence says (explicit refresh: tab show, post-mutation). */
  refresh(): void
}

/** The plan's generic feed cadence (notes overview, aliases). */
export const DEFAULT_INTERVAL_MS = 15_000
/** How long the readers of a feed are left alone while it says nothing new. */
export const BEAT_MS = 10_000

interface Entry {
  fetcher: () => Promise<unknown>
  options: UsePollOptions
  keyValue: string | number | undefined
  hasKey: boolean
  listeners: Set<() => void>
  version: number
  data: unknown
  hasData: boolean
  error: unknown
  stale: boolean
  generation: number
  inFlight: boolean
  kickPending: boolean
  /** Somebody asked for this answer: it counts as new whatever it says. */
  asked: boolean
  toldAt: number
  timer: ReturnType<typeof setTimeout> | null
}

const entries = new Map<string, Entry>()
let visibilityBound = false

function shouldPoll(entry: Entry): boolean {
  return entry.options.active !== false && (readVisibility() || entry.options.pollWhenHidden === true)
}

function intervalOf(entry: Entry): number {
  const configured = entry.options.intervalMs
  const ms = typeof configured === "function" ? configured({ visible: readVisibility() }) : configured
  return typeof ms === "number" && Number.isFinite(ms) && ms > 0 ? ms : DEFAULT_INTERVAL_MS
}

function notify(entry: Entry): void {
  entry.version += 1
  entry.toldAt = Date.now()
  for (const listener of entry.listeners) listener()
}

function stopTimer(entry: Entry): void {
  if (entry.timer !== null) {
    clearTimeout(entry.timer)
    entry.timer = null
  }
}

type Settled = { ok: true; value: unknown } | { ok: false; error: unknown }

function settle(entry: Entry, generation: number, result: Settled): void {
  entry.inFlight = false
  if (generation === entry.generation) {
    // the very object of the last answer may have been written to: that cannot be told, so it counts as new
    const known = result.ok && entry.hasData && !entry.asked && !Object.is(result.value, entry.data)
    const value = result.ok ? (known ? share(entry.data, result.value) : result.value) : undefined
    const quiet = known && Object.is(value, entry.data) && entry.error === undefined && !entry.stale && Date.now() - entry.toldAt < BEAT_MS
    if (!entry.kickPending) entry.asked = false   // else the next answer is the one that was asked for
    if (result.ok) {
      entry.data = value
      entry.hasData = true
      entry.error = undefined
      entry.stale = false
    } else {
      entry.error = result.error
      entry.stale = entry.hasData // keep the last good data, flag it (vanilla "Offline · stale")
    }
    if (!quiet) notify(entry)
  }
  // A refresh or selection change that arrived mid-flight fetches next, at once.
  if (entry.kickPending) {
    entry.kickPending = false
    kick(entry)
    return
  }
  if (entry.listeners.size > 0 && shouldPoll(entry)) {
    entry.timer = setTimeout(() => kick(entry), intervalOf(entry))
  }
}

function kick(entry: Entry): void {
  stopTimer(entry)
  if (entry.inFlight) {
    entry.kickPending = true
    return
  }
  entry.inFlight = true
  const generation = entry.generation
  const fetcher = entry.fetcher
  const run = async (): Promise<Settled> => {
    try {
      return { ok: true, value: await fetcher() }
    } catch (error) {
      return { ok: false, error }
    }
  }
  void run().then((result) => settle(entry, generation, result))
}

/**
 * Re-evaluate gating (first attach, visibility change, active flip): fetch now
 * when due, stop the timer when not. Never sets `kickPending` — an in-flight
 * fetch already serves whoever is waiting, and its settle re-arms the loop.
 */
function evaluate(entry: Entry): void {
  if (entry.listeners.size === 0) {
    stopTimer(entry)
    return
  }
  if (!shouldPoll(entry)) {
    stopTimer(entry)
    return
  }
  if (!entry.inFlight && entry.timer === null) kick(entry)
}

function bindVisibility(): void {
  if (visibilityBound || typeof document === "undefined") return
  visibilityBound = true
  document.addEventListener("visibilitychange", () => {
    for (const entry of entries.values()) {
      if (entry.listeners.size > 0) evaluate(entry)
    }
  })
}

function acquire(resource: string, fetcher: () => Promise<unknown>, options: UsePollOptions, listener: () => void): Entry {
  bindVisibility()
  let entry = entries.get(resource)
  if (!entry) {
    entry = {
      fetcher,
      options,
      keyValue: options.key,
      hasKey: options.key !== undefined,
      listeners: new Set(),
      version: 0,
      data: undefined,
      hasData: false,
      error: undefined,
      stale: false,
      generation: 0,
      inFlight: false,
      kickPending: false,
      asked: false,
      toldAt: 0,
      timer: null,
    }
    entries.set(resource, entry)
  } else {
    entry.fetcher = fetcher
    entry.options = options
    if (options.key !== undefined && !entry.hasKey) {
      entry.keyValue = options.key
      entry.hasKey = true
    }
  }
  const first = entry.listeners.size === 0
  entry.listeners.add(listener)
  if (first) evaluate(entry)
  return entry
}

function release(resource: string, listener: () => void): void {
  const entry = entries.get(resource)
  if (!entry) return
  entry.listeners.delete(listener)
  if (entry.listeners.size === 0) stopTimer(entry)
}

function versionOf(resource: string): number {
  return entries.get(resource)?.version ?? -1
}

export function usePoll<T>(resource: string, fetcher: () => Promise<T>, options: UsePollOptions = {}): UsePollResult<T> {
  // the answer is read from the registry, outside React: compiled, the entry found at the first draw (none yet) would be kept for good
  "use no memo"
  // The registry entry always calls the freshest fetcher/options (selections,
  // cadences and gating change without restarting the loop). The ref is filled in
  // a layout effect — before the subscribe effect reads it on every commit — so
  // nothing writes to a ref during render.
  const latest = useRef({ fetcher, options })
  useLayoutEffect(() => {
    latest.current = { fetcher, options }
    const entry = entries.get(resource)
    if (!entry) return // first mount: the subscribe effect acquires with this ref
    entry.fetcher = () => latest.current.fetcher()
    entry.options = latest.current.options
    evaluate(entry)
  })

  const subscribe = useCallback(
    (onStoreChange: () => void) => {
      acquire(
        resource,
        () => latest.current.fetcher(),
        latest.current.options,
        onStoreChange,
      )
      return () => release(resource, onStoreChange)
    },
    [resource],
  )
  const getSnapshot = useCallback(() => versionOf(resource), [resource])
  useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  // A selection change: drop the old selection's in-flight response, refetch now.
  const keyValue = options.key
  useEffect(() => {
    const entry = entries.get(resource)
    if (!entry) return
    if (entry.hasKey && entry.keyValue === keyValue) return
    if (!entry.hasKey && keyValue === undefined) return
    entry.keyValue = keyValue
    entry.hasKey = keyValue !== undefined
    entry.generation += 1
    if (shouldPoll(entry)) kick(entry)
  }, [resource, keyValue])

  const refresh = useCallback(() => {
    const entry = entries.get(resource)
    if (!entry || entry.listeners.size === 0) return
    entry.asked = true
    kick(entry)
  }, [resource])

  const entry = entries.get(resource)
  return {
    data: entry?.hasData ? (entry.data as T) : undefined,
    error: entry?.error,
    stale: entry?.stale ?? false,
    refresh,
  }
}
