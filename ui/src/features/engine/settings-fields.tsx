/** One setting on the page: what it is in words, its value, and, when it can change now, its control. */
import { useId, type ReactNode } from "react"
import { IconChevronRight } from "@tabler/icons-react"

import type { EngineSetting, SettingValue } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input, Switch } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { check, shown } from "@/lib/engineSettings"
import { isNum } from "@/lib/format"
import { NOT_MEASURED, type Measured } from "./settings-measured"
import { SETTING_TEXT, switchesOf, type SettingText } from "./settings-text"

/** A field's text, a switch's value or, as `null`, "back to the default". */
export type Draft = Record<string, string | boolean | null>

const clock = (hours: number) => { const m = Math.round(hours * 60); return `${String(Math.floor(m / 60) % 24).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}` }

/** A value in the words of the page. */
export function say(s: EngineSetting, v: SettingValue): string {
  const t = SETTING_TEXT[s.key]
  if (t?.zero && v === 0) return t.zero
  if (t?.clock && isNum(v)) return clock(v)
  if (t?.read) return t.read(String(v))
  return t?.choices?.[String(v)]?.[0] ?? shown({ ...s, unit: s.unit || t?.unit }, v)
}
/** "3838 MiB in use" is written by the engine. */
export const noteText = (note: string) => note.replace(/\b(\d+) MiB\b/g, (_m, n: string) => shown({ unit: "MiB" } as EngineSetting, Number(n)))
export const labelOf = (s: EngineSetting) => SETTING_TEXT[s.key]?.label ?? s.label

export function Fold({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <details>
      <summary className="flex min-h-8 w-fit cursor-pointer items-center gap-1 rounded-sm text-sm text-fg-2 hover:text-fg">
        <IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform [details[open]>summary>&]:rotate-90" />{title}
      </summary>
      <div className="[details[open]>&]:unfold"><div className="min-w-0">{children}</div></div>
    </details>
  )
}

/** What was measured, in one line; nothing when nothing was. */
function MeasuredLine({ m }: { m?: Measured }) {
  if (!m || m === NOT_MEASURED) return null
  // a figure stays with its unit
  const result = m.result.replace(/(\d) (?=(?:s|ms|MiB|GiB)\b)/g, "$1\u00a0")
  return <span className="block text-sm text-fg-3"><span className="text-fg-2">Measured:</span> {result} <span className="whitespace-nowrap">({m.date}{m.old ? `, ${m.old}` : ""})</span></span>
}
/** How it was measured, for the fold. */
const circumstances = (m?: Measured) => (!m || m === NOT_MEASURED ? "Not measured on this machine." : `${m.setup}${m.more ? ` ${m.more}` : ""}`)

function Explain({ s, t }: { s: EngineSetting; t?: SettingText }) {
  const end = t?.clock ? say : shown
  const range = isNum(s.min) && isNum(s.max) ? `${end(s, s.min)} to ${end(s, s.max)}` : undefined
  const rows: [string, ReactNode][] = [
    ["More", t?.more], ["Less", t?.less],
    ...Object.entries(t?.choices ?? {}).filter(([v]) => (s.type === "bool" ? v === "true" || v === "false" : v !== "true" && v !== "false")).map(([, [name, text]]): [string, ReactNode] => [name, text]),
    ["Costs", t?.cost], ["When", t?.when], ["Measured", circumstances(t?.measured)],
    ...(t?.switches ? switchesOf(t, s.value) : []).map((x): [string, ReactNode] => [x.label, x.measured === NOT_MEASURED ? "Not measured on its own, only in the set above." : circumstances(x.measured)]),
    [s.hot ? "Default" : "Engine's own", s.hot ? `${say(s, s.default)}${range ? `, from ${range}` : ""}` : t?.own],
    ["Flag", <code key="f" className="font-mono text-sm">--{s.key}</code>],
  ]
  return (
    <Fold title={<>Explain<span className="sr-only"> {labelOf(s)}</span></>}>
      <dl className="mb-1 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 border-l border-line pl-3 text-sm text-pretty">
        {rows.filter(([, v]) => v).map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="text-fg-2">{v}</dd></div>)}
      </dl>
    </Fold>
  )
}

const ROW = "grid gap-x-8 gap-y-1 py-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]"

/** `children`: what the setting does now, under the whole row. */
export function LiveRow({ s, raw, edited, error, disabled, put, children }: {
  s: EngineSetting; raw: Draft[string] | undefined; edited: boolean; error?: string; disabled: boolean; put(value: Draft[string] | undefined): void; children?: ReactNode
}) {
  const id = useId(), t = SETTING_TEXT[s.key], label = labelOf(s)
  const now = raw === undefined ? s.value : raw === null ? s.default : raw
  const parsed = check(s, now), wrong = "error" in parsed ? `Enter ${parsed.error}.` : ""
  // a switch, list or slider back at what runs is no edit; typed text is kept as typed until the field is left
  const pick = (v: SettingValue) => put(v === s.value ? undefined : typeof v === "boolean" ? v : String(v))
  const described = { "aria-describedby": `${id}-help${error || wrong ? ` ${id}-error` : ""}`, "aria-invalid": error || wrong ? true : undefined }
  const range = isNum(s.min) && isNum(s.max) ? { min: s.min, max: s.max, step: s.step ?? (s.type === "int" ? 1 : (s.max - s.min) / 100) } : null

  return (
    <li className={ROW}>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <label htmlFor={id} className="min-w-0 font-medium">{label}</label>
          {edited ? <Badge tone="warn">Not applied</Badge> : s.changed ? <Badge>Not default</Badge> : null}
        </div>
        <p id={`${id}-help`} className="text-sm text-pretty text-fg-3">{t?.line ?? s.help}</p>
        <MeasuredLine m={t?.measured} />
        <Explain s={s} t={t} />
      </div>
      <div className="min-w-0">
        {s.type === "bool" ? (
          <span className="flex min-h-9 items-center gap-2">
            <Switch id={id} label={label} checked={!!now} disabled={disabled} onCheckedChange={pick} {...described} />
            <span aria-hidden="true" className="text-sm text-fg-2">{now ? "On" : "Off"}</span>
          </span>
        ) : s.type === "choice" ? (
          <Select id={id} className="max-w-full min-w-52" value={String(now)} disabled={disabled} onChange={(v) => pick(s.choices?.find((c) => String(c) === v) ?? v)} {...described}
            options={(s.choices ?? []).map((c) => ({ value: String(c), title: say(s, c), about: t?.choices?.[String(c)]?.[1] }))} />
        ) : (
          <div className="flex items-center gap-3">
            {range ? (
              <span className="relative flex min-w-0 flex-1">
              {/* the thumb is 16 px wide and stays inside, so its middle runs from 8 px to 8 px before the end */}
              {isNum(s.default) && range.max > range.min ? <i aria-hidden="true" title={`Default ${say(s, s.default)}`} className="pointer-events-none absolute -bottom-0.5 h-1.5 w-px bg-fg-2" style={{ left: `calc(8px + (100% - 16px) * ${(s.default - range.min) / (range.max - range.min)})` }} /> : null}
              <input type="range" aria-label={`${label} slider`} aria-valuetext={"value" in parsed ? say(s, parsed.value) : undefined} {...range}
                value={"value" in parsed ? Number(parsed.value) : Number(s.value)} disabled={disabled} onChange={(e) => pick(Number(e.target.value))} className="h-7 min-w-0 flex-1 accent-fg" />
              </span>
            ) : null}
            <span className="w-22 shrink-0">
              <Input id={id} inputMode={s.type === "int" ? "numeric" : "decimal"} className="num text-right" value={String(now)} disabled={disabled}
                onChange={(e) => put(e.target.value)} onBlur={() => { if (!edited) put(undefined) }} {...described} />
            </span>
            <span className="num w-14 shrink-0 text-sm text-fg-2">{t?.clock ? ("value" in parsed ? say(s, parsed.value) : "") : s.unit}</span>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-x-3">
          <p className="num min-w-0 flex-1 text-sm text-fg-3 [overflow-wrap:anywhere]">{edited ? `Now ${say(s, s.value)} · ` : ""}Default {say(s, s.default)}{s.note ? ` · ${noteText(s.note)}` : ""}</p>
          {raw !== null && (s.changed || edited) ? (
            <Button size="sm" variant="ghost" aria-label={`Back to default: ${label}`} disabled={disabled} onClick={() => put(s.changed ? null : undefined)}>Back to default</Button>
          ) : null}
        </div>
        {error || wrong ? <p id={`${id}-error`} role="alert" className="text-sm text-err">{error || wrong}</p> : null}
      </div>
      {children}
    </li>
  )
}

/** Fixed when the engine starts: read as a fact, no control. */
export function FixedRow({ s, children }: { s: EngineSetting; children?: ReactNode }) {
  const t = SETTING_TEXT[s.key], switches = t?.switches ? switchesOf(t, s.value) : null
  return (
    <li className="py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <p className="font-medium">{labelOf(s)}</p>
        <p className="num ml-auto max-w-full text-right font-medium [overflow-wrap:anywhere]">{switches ? `${switches.length} set` : say(s, s.value)}</p>
      </div>
      <p className="text-sm text-pretty text-fg-3">{t?.line ?? s.help}</p>
      <MeasuredLine m={t?.measured} />
      {s.note ? <p className="text-sm text-fg-2 [overflow-wrap:anywhere]">{noteText(s.note)}</p> : null}
      {switches ? (
        <ul aria-label={labelOf(s)} className="mt-2 divide-y divide-line border-l border-line pl-3 text-sm">
          {switches.map((x) => (
            <li key={x.name} className="flex flex-wrap items-baseline justify-between gap-x-4 py-1.5">
              <span className="font-medium">{x.label}</span>
              <span className="num ml-auto">{x.own === "off" && x.value === "1" ? "On" : shown({ ...s, unit: x.unit }, Number.isFinite(+x.value) ? +x.value : x.value)}</span>
              <span className="w-full text-pretty text-fg-3">{x.line} <span className="whitespace-nowrap">Without it: {x.own ?? "not known"}.</span> <code className="font-mono">{x.name}</code><MeasuredLine m={x.measured} /></span>
            </li>
          ))}
        </ul>
      ) : null}
      <Explain s={s} t={t} />
      {children}
    </li>
  )
}
