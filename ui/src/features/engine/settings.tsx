/** The settings that change while the engine runs: drafted here, sent together. */
import { useEffect, useId, useState } from "react"
import { IconChevronRight, IconRestore } from "@tabler/icons-react"

import { api, ApiError } from "@/api/client"
import type { EngineSetting, EngineSettingsResponse, SettingValue } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Input, Select, Switch } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { before, change, check, edits, grouped, shown } from "@/lib/engineSettings"
import { isNum } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

/** A field's text, a switch's value or, as `null`, "back to the default". */
type Draft = Record<string, string | boolean | null>

let kept: Draft = {}        // edits not applied stay while the operator looks at another view

export function Settings({ live }: { live: boolean }) {
  const feed = usePoll("engine-settings", () => api.control.settings(), { intervalMs: 5000 })
  const [draft, setDraft] = useState<Draft>(kept)
  const [refused, setRefused] = useState<Record<string, string>>({}), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  // the answer to a change stands until the next reading
  const [answer, setAnswer] = useState<{ over?: EngineSettingsResponse; settings: EngineSetting[] } | null>(null)
  useEffect(() => { kept = draft }, [draft])

  const settings = answer && answer.over === feed.data ? answer.settings : feed.data?.settings
  if (feed.error instanceof ApiError && feed.error.status === 404) {
    return <Panel title="Settings"><Empty title="This server cannot change settings while it runs">A newer engine server shows them here. Until then they are set when it starts.</Empty></Panel>
  }
  if (!settings) {
    return (
      <Panel title="Settings">
        {feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The settings could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-40" />}
      </Panel>
    )
  }

  const hot = settings.filter((s) => s.hot), cold = settings.filter((s) => !s.hot)
  const pending = edits(hot, draft), wrong = pending.some((e) => e.error)
  const oneHelp = cold.every((s) => s.help === cold[0]?.help) ? cold[0]?.help : ""    // said once, not on every row

  const put = (key: string, value: Draft[string] | undefined) => {
    setDraft((d) => {
      const { [key]: _old, ...rest } = d
      return value === undefined ? rest : { ...rest, [key]: value }
    })
    setRefused(({ [key]: _gone, ...rest }) => rest)
  }
  const discard = () => { setDraft({}); setRefused({}); setError("") }

  const send = async (set: Record<string, SettingValue | null>) => {
    const r = await api.control.setSettings(set)
    if (r.settings.length) setAnswer({ over: feed.data, settings: r.settings })       // empty: the engine could not list them just now
    feed.refresh()
  }
  const apply = async () => {
    const set = Object.fromEntries(pending.map((e) => [e.setting.key, e.value])), old = before(hot, Object.keys(set))
    setBusy(true); setError(""); setRefused({})
    try {
      await send(set)
      setDraft({})
      toast(`Applied ${pending.length === 1 ? pending[0].setting.label : `${pending.length} settings`}`, {
        action: { label: "Undo", run: () => void send(old).catch((e) => toast(`Undo failed: ${message(e)}`, { tone: "err" })) },
      })
    } catch (e) {
      const errors = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      if (!errors) setError(`Nothing was applied: ${message(e)}`)
      else {
        setRefused(errors)
        const elsewhere = Object.entries(errors).filter(([k]) => !hot.some((s) => s.key === k))
        setError(elsewhere.length ? `Nothing was applied: ${elsewhere.map(([k, v]) => `${k}: ${v}`).join("; ")}` : "Nothing was applied. The reason is beside the setting.")
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel title="Settings" note="Changed while the engine runs, and kept after a restart">
      {hot.length === 0 ? <Empty title="Nothing can be changed while it runs">This engine build takes its settings only when it starts.</Empty> : (
        <div className="columns-1 gap-x-10 lg:columns-2">
          {grouped(hot).map((g) => (
            <section key={g.title} aria-label={g.title} className="mb-5 break-inside-avoid last:mb-0">
              <h3 className="border-b border-line pb-1.5 font-medium text-fg-2">{g.title}</h3>
              <ul className="divide-y divide-line">
                {g.settings.map((s) => (
                  <Row key={s.key} s={s} raw={draft[s.key]} edited={pending.some((e) => e.setting.key === s.key)}
                    error={refused[s.key]} disabled={!live || busy} put={(v) => put(s.key, v)} />
                ))}
              </ul>
            </section>
          ))}
        </div>
      )}
      {cold.length ? (
        <details className="group mt-4 border-t border-line pt-1">
          <summary className="flex min-h-9 items-center gap-2 font-medium text-fg-2">
            <IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform group-open:rotate-90" />
            Needs a restart <span className="num font-normal text-fg-3">{cold.length}</span>
          </summary>
          {oneHelp ? <p className="text-sm text-pretty text-fg-3">{oneHelp}</p> : null}
          <dl className="divide-y divide-line">
            {cold.map((s) => (
              <div key={s.key} className="flex flex-wrap items-baseline justify-between gap-x-4 py-2">
                <dt>{s.label}</dt>
                <dd className="num ml-auto max-w-full text-right font-medium break-words">{shown(s, s.value)}</dd>
                {oneHelp && !s.note ? null : <dd className="w-full text-sm text-pretty text-fg-3">{oneHelp ? s.note : `${s.help}${s.note ? ` ${s.note}` : ""}`}</dd>}
              </div>
            ))}
          </dl>
        </details>
      ) : null}
      {pending.length || error ? (
        <div role="group" aria-label="Changes not applied" className="sticky bottom-0 z-10 -mx-4 mt-3 -mb-4 border-t border-line-strong bg-surface px-4 py-3">
          {error ? <div className="mb-2"><ErrorNote>{error}</ErrorNote></div> : null}
          {pending.length ? (
            <ul className="max-h-32 overflow-y-auto text-sm">
              {pending.map((e) => (
                <li key={e.setting.key} className="[overflow-wrap:anywhere]">
                  <span className="text-fg-2">{e.setting.label}:</span>{" "}
                  {e.error ? <span className="text-err">enter {e.error}</span> : <span className="num">{change(e)}</span>}
                </li>
              ))}
            </ul>
          ) : null}
          {/* the quick chat button floats over the right end on a phone */}
          <div className="mt-2 flex flex-wrap gap-2 pr-14 md:pr-0">
            <Button variant="primary" disabled={!live || busy || wrong || !pending.length} onClick={() => void apply()}>Apply</Button>
            <Button disabled={busy} onClick={discard}>Discard</Button>
          </div>
        </div>
      ) : null}
    </Panel>
  )
}

function Row({ s, raw, edited, error, disabled, put }: {
  s: EngineSetting; raw: Draft[string] | undefined; edited: boolean; error?: string; disabled: boolean; put(value: Draft[string] | undefined): void
}) {
  const id = useId()
  const now = raw === undefined ? s.value : raw === null ? s.default : raw
  const parsed = check(s, now), wrong = "error" in parsed ? `Enter ${parsed.error}.` : ""
  const off = s.value !== s.default || s.changed
  // a switch, list or slider back at what runs is no edit; typed text is kept as typed until the field is left
  const pick = (v: SettingValue) => put(v === s.value ? undefined : typeof v === "boolean" ? v : String(v))
  const described = { "aria-describedby": `${id}-help${error || wrong ? ` ${id}-error` : ""}`, "aria-invalid": error || wrong ? true : undefined }
  const range = isNum(s.min) && isNum(s.max) ? { min: s.min, max: s.max, step: s.step ?? (s.type === "int" ? 1 : (s.max - s.min) / 100) } : null

  return (
    <li className="py-3">
      <div className="flex min-h-7.5 flex-wrap items-center gap-x-2 gap-y-1">
        <label htmlFor={id} className="min-w-0 font-medium">{s.label}</label>
        {edited ? <Badge tone="warn">Not applied</Badge> : s.changed ? <Badge>Not default</Badge> : null}
        <span className="ml-auto flex items-center gap-2">
          {s.type === "bool" ? (
            <>
              <span aria-hidden="true" className="text-sm text-fg-2">{now ? "On" : "Off"}</span>
              <Switch id={id} label={s.label} checked={!!now} disabled={disabled} onCheckedChange={pick} {...described} />
            </>
          ) : null}
          {raw !== null && (off || edited) ? (
            <IconButton label={`Reset ${s.label} to default`} size="sm" disabled={disabled} onClick={() => put(off ? null : undefined)}><IconRestore /></IconButton>
          ) : null}
        </span>
      </div>
      <p id={`${id}-help`} className="text-sm text-pretty text-fg-3">{s.help}</p>
      {s.type === "choice" ? (
        <Select id={id} className="mt-2 max-w-full" value={String(now)} disabled={disabled} onChange={(e) => pick(s.choices?.find((c) => String(c) === e.target.value) ?? e.target.value)} {...described}>
          {s.choices?.map((c) => <option key={c} value={String(c)}>{s.unit ? `${c} ${s.unit}` : c}</option>)}
        </Select>
      ) : s.type !== "bool" ? (
        <div className="mt-2 flex items-center gap-3">
          {range ? (
            <input type="range" aria-label={`${s.label} slider`} aria-valuetext={"value" in parsed ? shown(s, parsed.value) : undefined} {...range}
              value={"value" in parsed ? Number(parsed.value) : Number(s.value)} disabled={disabled} onChange={(e) => pick(Number(e.target.value))} className="h-7 min-w-0 flex-1 accent-fg" />
          ) : null}
          <span className="w-28 shrink-0">
            <Input id={id} inputMode={s.type === "int" ? "numeric" : "decimal"} className="num text-right" value={String(now)} disabled={disabled}
              onChange={(e) => put(e.target.value)} onBlur={() => { if (!edited) put(undefined) }} {...described} />
          </span>
          {s.unit ? <span className="shrink-0 text-sm text-fg-2">{s.unit}</span> : null}
        </div>
      ) : null}
      <p className="num mt-1 text-sm text-fg-3">{edited ? `Now ${shown(s, s.value)} · ` : ""}Default {shown(s, s.default)}</p>
      {s.note ? <p className="num text-sm [overflow-wrap:anywhere] text-fg-2">{s.note}</p> : null}
      {error || wrong ? <p id={`${id}-error`} role="alert" className="text-sm text-err">{error || wrong}</p> : null}
    </li>
  )
}
