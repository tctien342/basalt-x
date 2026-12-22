// useTheme + the pure theme helpers, ported from serve/web/shell.js.
// Cycle: auto → light → dark → auto (an unknown stored value falls back to
// "auto"). A first visit with nothing stored renders DARK — the pre-paint
// script in index.html does the same, so first paint and React agree
// (plan Task 1 step 4). The module is the single theme store: ThemeSwitch
// and the command palette must see the same state, so this uses
// useSyncExternalStore instead of per-component useState.
import { useCallback, useSyncExternalStore } from "react"

import { getTheme, setTheme, type ThemeChoice } from "./storage"

export const THEME_CYCLE = ["auto", "light", "dark"] as const
export type ResolvedTheme = "light" | "dark"

export interface ThemeSnapshot {
  choice: ThemeChoice
  resolved: ResolvedTheme
}

/** auto → light → dark → auto; anything unknown becomes "auto" (vanilla port). */
export function nextTheme(choice: string): ThemeChoice {
  const i = (THEME_CYCLE as readonly string[]).indexOf(choice)
  return i < 0 ? "auto" : THEME_CYCLE[(i + 1) % THEME_CYCLE.length]
}

/** What the OS prefers — "auto" resolves through it. */
export function systemPrefersLight(): boolean {
  return typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: light)").matches
}

export function resolveTheme(choice: string, prefersLight: boolean): ResolvedTheme {
  return choice === "light" || choice === "dark" ? choice : prefersLight ? "light" : "dark"
}

export function applyThemeToDocument(resolved: ResolvedTheme): void {
  document.documentElement.dataset.theme = resolved
}

function readSnapshot(): ThemeSnapshot {
  const choice = getTheme() ?? "dark" // first visit defaults to dark (pre-paint parity)
  const resolved = resolveTheme(choice, systemPrefersLight())
  applyThemeToDocument(resolved) // idempotent: the inline script already painted this
  return { choice, resolved }
}

let snapshot: ThemeSnapshot = readSnapshot()
const listeners = new Set<() => void>()

function emit(): void {
  for (const listener of listeners) listener()
}
function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}
function getSnapshot(): ThemeSnapshot {
  return snapshot
}

/** Test seam: re-read storage after localStorage changed (bun test reuses the module registry). */
export function refreshTheme(): void {
  snapshot = readSnapshot()
  emit()
}

// While the choice is "auto", follow the OS like the vanilla shell did.
let osWatched = false
export function watchSystemTheme(): void {
  if (osWatched || typeof matchMedia !== "function") return
  osWatched = true
  matchMedia("(prefers-color-scheme: light)").addEventListener("change", (event) => {
    if (snapshot.choice !== "auto") return
    snapshot = { choice: "auto", resolved: resolveTheme("auto", event.matches) }
    applyThemeToDocument(snapshot.resolved)
    emit()
  })
}

export function useTheme(): { choice: ThemeChoice; resolved: ResolvedTheme; cycle(): void } {
  const current = useSyncExternalStore(subscribe, getSnapshot, getSnapshot)
  const cycle = useCallback(() => {
    const choice = nextTheme(getSnapshot().choice)
    setTheme(choice)
    snapshot = { choice, resolved: resolveTheme(choice, systemPrefersLight()) }
    applyThemeToDocument(snapshot.resolved)
    emit()
  }, [])
  return { choice: current.choice, resolved: current.resolved, cycle }
}