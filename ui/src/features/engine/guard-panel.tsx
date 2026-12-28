/** The device guard: for every device the temperature it is held below, chosen by itself, by the owner, or not at all. A change works at once. */
import { useState } from "react"

import { api, ApiError } from "@/api/client"
import type { GuardDevice, GuardMode } from "@/api/types"
import { useEngine } from "@/app/engine"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/fields"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { deviceName, guardText, holdFrom } from "@/lib/guard"
import { int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

const COLD = 30
const RESTS = { gpu: "When it gets there, its work waits a little after each window.", cpu: "When it gets there, the experts on the CPU wait between layers.", ram: "When it gets there, the experts on the CPU wait between layers, and fewer are read ahead.", ssd: "When it gets there, the refresh of the 2-bit copies waits; the model's own reads do not." }

/** From cold to the alarm: how warm it is, and the mark where it is held. */
function Scale({ d }: { d: GuardDevice }) {
  const alarm = d.learnt ?? d.alarm ?? 100, top = Math.max(alarm, d.hold ?? 0) + 4, at = (t: number) => `${Math.max(0, Math.min(100, ((t - COLD) / (top - COLD)) * 100))}%`, t = d.temp ?? COLD
  return (
    <div role="img" aria-label={`${int(d.temp)} °C${d.hold === null ? "" : `, held below ${d.hold} °C`}, alarm at ${alarm} °C`} className="relative my-2 h-2 rounded-full bg-raised">
      <i className="absolute inset-y-0 right-0 rounded-r-full bg-err/25" style={{ left: at(alarm) }} />
      <i className={`absolute inset-y-0 left-0 rounded-full transition-[width] duration-700 ${t >= alarm ? "bg-err" : d.rest ? "bg-warn" : "bg-fg-3"}`} style={{ width: at(t) }} />
      {d.hold === null ? null : <i title={`Held below ${d.hold} °C`} className="absolute -inset-y-1 w-0.5 bg-fg transition-[left] duration-700" style={{ left: at(d.hold) }} />}
    </div>
  )
}

export function GuardPanel() {
  const { frame, live } = useEngine(), feed = usePoll("guard", () => api.control.guard(), { intervalMs: 2000 })
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [typed, setTyped] = useState<Record<string, string>>({})
  if (feed.error instanceof ApiError && feed.error.status === 404) return <p className="text-sm text-fg-3">This server has no device guard. A newer one shows it here.</p>
  if (!feed.data) return feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The guard could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-40" />
  const { devices, refused, least } = feed.data
  const set = async (changes: Record<string, { mode: GuardMode; hold?: number; forget?: boolean }>, said: string) => {
    setBusy(true); setError("")
    try { await api.control.setGuard(changes); toast(said); setTyped({}); feed.refresh() } catch (e) {
      const errors = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      setError(errors ? Object.values(errors).join("; ") : message(e))
    } finally { setBusy(false) }
  }
  const own = devices.filter((d) => d.mode !== "auto")
  return (
    <div>
      {devices.length ? (
        <ul aria-label="Devices" className="divide-y divide-line">
          {devices.map((d) => {
            const name = deviceName(d, frame), text = typed[d.id] ?? String(d.hold ?? ""), hold = Number(text), wrong = d.mode === "own" && (!Number.isInteger(hold) || hold < least || hold > 110)
            const commit = () => { if (typed[d.id] !== undefined && !wrong && hold !== d.hold) void set({ [d.id]: { mode: "own", hold } }, `${name} is held below ${hold} °C`) }
            return (
              <li key={d.id} className="grid gap-x-8 gap-y-1 py-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
                <div className="min-w-0">
                  <p className="flex flex-wrap items-center gap-2"><span className="font-medium">{name}</span>
                    <span className="num text-fg-2">{d.temp === null ? "no reading" : `${int(d.temp)} °C`}</span>
                    {d.rest ? <Badge tone="warn">{guardText(d)}</Badge> : null}{d.mode === "auto" ? null : <Badge>Not default</Badge>}</p>
                  <Scale d={d} />
                  <p className="num text-sm text-pretty text-fg-3">{holdFrom(d)} {d.hold === null ? "" : RESTS[d.kind]}</p>
                </div>
                <div className="flex flex-wrap items-center gap-2 lg:justify-end">
                  <Select aria-label={`Guard of ${name}`} className="w-44" value={d.mode} disabled={!live || busy}
                    onChange={(mode) => void set({ [d.id]: mode === "own" ? { mode, hold: Math.max(least, d.hold ?? d.auto ?? 70) } : { mode: mode as GuardMode } }, `${name}: ${mode === "auto" ? "automatic" : mode === "own" ? "your own temperature" : "not guarded"}`)}
                    options={[
                      { value: "auto", title: d.auto === null ? "Automatic" : `Automatic, ${d.auto} °C`, about: "Just below where this device slows itself down." },
                      { value: "own", title: "Own temperature", about: "Lower is cooler and slower." },
                      { value: "off", title: "Off", about: "It may get so hot that it slows itself down." },
                    ]} />
                  {d.mode === "own" ? (
                    <span className="flex items-center gap-1.5">
                      <Input aria-label={`Temperature of ${name}`} aria-invalid={wrong || undefined} inputMode="numeric" className="num w-16 text-right" value={text} disabled={!live || busy}
                        onChange={(e) => setTyped((t) => ({ ...t, [d.id]: e.target.value }))} onBlur={commit} onKeyDown={(e) => { if (e.key === "Enter") commit() }} />
                      <span className="text-sm text-fg-2">°C</span>
                    </span>
                  ) : null}
                  {wrong ? <p role="alert" className="w-full text-sm text-err lg:text-right">Enter {least} to 110.</p> : null}
                  {d.learnt !== null ? <Button size="sm" variant="ghost" disabled={!live || busy} title="After better cooling: it is learnt anew the next time it throttles"
                    onClick={() => void set({ [d.id]: { mode: d.mode, ...(d.mode === "own" ? { hold: d.hold! } : {}), forget: true } }, `${name}: forgotten where it throttled`)}>Forget {d.learnt} °C</Button> : null}
                </div>
              </li>
            )
          })}
        </ul>
      ) : <p className="text-sm text-fg-3">No device of this machine tells its temperature.</p>}
      {own.length ? <Button size="sm" disabled={!live || busy} onClick={() => void set(Object.fromEntries(own.map((d) => [d.id, { mode: "auto" as const }])), "Every device is on automatic")}>All to automatic</Button> : null}
      {refused ? <p className="mt-2 text-sm text-pretty text-warn">The engine that runs cannot rest, so nothing is held back: {refused}</p> : null}
      {error ? <div className="mt-2"><ErrorNote>{error}</ErrorNote></div> : null}
    </div>
  )
}
