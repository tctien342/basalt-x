/**
 * The Settings view: every engine setting in groups, each folded to its state. What can change now is drafted here and
 * sent together; what is fixed at the start is listed below it as facts. The address keeps what is open and searched.
 */
import { useEffect, useRef, useState, type ReactNode } from "react"
import { useSearchParams } from "react-router"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { EngineSetting, EngineSettingsResponse, SettingValue } from "@/api/types"
import { useEngine, type Frame } from "@/app/engine"
import { Glider, Swap } from "@/components/motion"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { SearchInput, Switch } from "@/components/ui/fields"
import { countOf, escEmpties } from "@/components/ui/find"
import { Empty, ErrorNote, InPanel, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { before, change, edits, inLargerUnit } from "@/lib/engineSettings"
import { int } from "@/lib/format"
import { deviceName, guarding } from "@/lib/guard"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { AsOf } from "./as-of"
import { useShortcuts } from "@/lib/useShortcuts"
import { CopiesStrip } from "./copies-strip"
import { message } from "./copy"
import { GuardPanel } from "./guard-panel"
import { helperText, type HelperState } from "./helper"
import { HelperPanel } from "./helper-panel"
import { machineFacts } from "./info"
import { FixedRow, Fold, labelOf, LiveRow, say, type Draft } from "./settings-fields"
import { GROUP_OF, GROUPS, SETTING_TEXT, type GroupId } from "./settings-text"
import { MachineFacts } from "./setup"
import { WebSearch } from "./search-panel"
import { FileStorage } from "./storage-panel"
import { Tokens, tokensText, useTokens } from "./token"

/** What the loop guard did, in one line. */
export function guardedText({ thinking, answers, calls }: NonNullable<EngineSetting["did"]>): string {
  const times = (n: number) => (n === 1 ? "once" : n === 2 ? "twice" : `${int(n)} times`)
  const did = [thinking && `closed the thinking ${times(thinking)}`, answers && `ended ${answers === 1 ? "1 reply" : `${int(answers)} replies`}`, calls && `dropped ${calls === 1 ? "1 call that repeated itself" : `${int(calls)} calls that repeated themselves`}`].filter(Boolean)
  return `Since the server started, it ${did.length ? did.join(", ") : "has not stepped in"}.`
}

let kept: Draft = {}        // edits not applied stay while the operator looks at another view

const groupOf = (s: EngineSetting): GroupId => SETTING_TEXT[s.key]?.group ?? GROUP_OF[s.group] ?? "cards"
/** Every word typed begins a word of the setting's name, flag or explanation: "ram" is not "program". */
const found = (words: string[], text: string) => { const t = text.toLowerCase(); return words.every((w) => t.split(w).slice(0, -1).some((before) => !/[a-z0-9]$/.test(before))) }
const haystack = (s: EngineSetting) => { const { read: _r, ...t } = SETTING_TEXT[s.key] ?? {}; return `${s.key} ${s.label} ${s.help} ${JSON.stringify(Object.values(t))} ${s.key === "exp" ? JSON.stringify(t) : ""}` }

export default function SettingsView() {
  const { frame, live } = useEngine()
  return <Settings frame={frame} live={live} />
}

export function Settings({ frame, live }: { frame: Frame | null; live: boolean }) {
  const [params, setParams] = useSearchParams()
  const query = params.get("q") ?? "", words = query.toLowerCase().split(/\s+/).filter(Boolean), onlyChanged = params.get("changed") === "1"
  const search = useRef<HTMLInputElement>(null)
  useShortcuts({ "/": (e) => { e.preventDefault(); search.current?.select() } })
  const open = (params.get("open") ?? "").split(",").filter(Boolean)
  const set = (key: string, value: string) => setParams((p) => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const narrowed = !!words.length || onlyChanged, wide = useMediaQuery("(min-width: 70rem)")

  const feed = usePoll("engine-settings", () => api.control.settings(), { intervalMs: 5000 })
  const helper = usePoll("helper", async () => (await api.helper.state()) as HelperState, { intervalMs: 15_000 })
  const tokens = useTokens()
  const [draft, setDraft] = useState<Draft>(kept)
  const [refused, setRefused] = useState<Record<string, string>>({}), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  // the answer to a change stands until the next reading
  const [answer, setAnswer] = useState<{ over?: EngineSettingsResponse; settings: EngineSetting[] } | null>(null)
  useEffect(() => { kept = draft }, [draft])

  const none = feed.error instanceof ApiError && feed.error.status === 404
  const read = answer && answer.over === feed.data ? answer.settings : feed.data?.settings
  if (!read && !none) {
    return (
      <Panel title="Settings">
        {feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The settings could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-40" />}
      </Panel>
    )
  }

  const raw = none ? [] : read!, settings = raw.map((s) => ({ ...inLargerUnit(s), label: labelOf(s) })), order = Object.keys(SETTING_TEXT)
  settings.sort((a, b) => (order.indexOf(a.key) + 1 || 999) - (order.indexOf(b.key) + 1 || 999))
  const pending = edits(settings, draft), wrong = pending.some((e) => e.error)
  const value = (key: string) => { const s = settings.find((x) => x.key === key); return s && say(s, s.value) }
  const states: Partial<Record<GroupId, ReactNode>> = {
    helper: helper.data ? (helper.data.helper ? helperText(helper.data.helper) : "No helper; this engine does the small jobs") : "",
    guard: !frame?.hardware?.guard ? "" : guarding(frame.hardware).map((d) => `Holds back ${deviceName(d, null)}`).join(", ") || (frame.hardware.guard.every((d) => d.mode === "off") ? "Off" : "Nothing is held back"),
    access: tokensText(tokens.data),
    cards: frame ? machineFacts(frame).filter((f) => ["Quantisation", "Graphics cards", "Version"].includes(f.label)).map((f) => f.value).join(", ") : "",
  }

  const put = (key: string, v: Draft[string] | undefined) => {
    setDraft((d) => {
      const { [key]: _old, ...rest } = d
      return v === undefined ? rest : { ...rest, [key]: v }
    })
    setRefused(({ [key]: _gone, ...rest }) => rest)
  }
  const discard = () => { setDraft({}); setRefused({}); setError("") }

  const send = async (changes: Record<string, SettingValue | null>) => {
    setBusy(true)
    try {
      const r = await api.control.setSettings(changes)
      if (r.settings.length) setAnswer({ over: feed.data, settings: r.settings })       // empty: the engine could not list them just now
      feed.refresh()
    } finally {
      setBusy(false)
    }
  }
  const apply = async () => {
    // back in the server's unit
    const changes = Object.fromEntries(pending.map((e) => {
      const { per } = settings.find((s) => s.key === e.setting.key)!
      return [e.setting.key, per > 1 && typeof e.value === "number" ? Math.round(e.value * per) : e.value]
    }))
    const old = before(raw, Object.keys(changes))
    setError(""); setRefused({})
    try {
      await send(changes)
      setDraft({})
      toast(`Applied ${pending.length === 1 ? pending[0].setting.label : `${pending.length} settings`}`, {
        action: { label: "Undo", run: () => void send(old).catch((e) => toast(`Undo failed: ${message(e)}`, { tone: "err" })) },
      })
    } catch (e) {
      const errors = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      if (!errors) setError(`Nothing was applied: ${message(e)}`)
      else {
        setRefused(errors)
        setError(`Nothing was applied. ${Object.entries(errors).map(([k, v]) => `${settings.find((s) => s.key === k)?.label ?? k}: ${v}`).join("; ")}`)
      }
    }
  }

  const groups = GROUPS.map((g) => {
    const mine = settings.filter((s) => groupOf(s) === g.id), named = found(words, `${g.title} ${g.words ?? ""}`)
    const hits = mine.filter((s) => (!onlyChanged || (s.hot && s.changed)) && (!words.length || named || found(words, haystack(s))))
    const extra = g.id === "helper" ? !(helper.error instanceof ApiError && helper.error.status === 404) : g.id === "access" || (g.id === "cards" && !!frame) || (g.id === "guard" && !!frame?.hardware?.guard)
    return { ...g, mine, hits, extra: extra && !onlyChanged && named, there: narrowed ? hits.length > 0 || (extra && !onlyChanged && named) : mine.length > 0 || extra }
  }).filter((g) => g.there)
  const toggle = (id: string) => set("open", (open.includes(id) ? open.filter((x) => x !== id) : [...open, id]).join(","))
  const changed = settings.filter((s) => s.hot && s.changed).length
  /** What a setting does now, for the one that shows it. */
  const atWork = (s: EngineSetting) => (s.key === "q2-cache-gib" && frame?.expert_copies ? <CopiesStrip c={frame.expert_copies} lately={frame.copies_lately} /> : s.did ? <p className="num text-sm text-pretty text-fg-2">{guardedText(s.did)}</p> : null)
  const body = (g: (typeof groups)[number]) => {
    const hot = g.hits.filter((s) => s.hot), cold = g.hits.filter((s) => !s.hot), cards = g.id === "cards", facts = cold.map((s) => <FixedRow key={s.key} s={s}>{atWork(s)}</FixedRow>)
    return (
      <>
        <p className="text-sm text-pretty text-fg-3">{g.line}</p>
        {hot.length ? (
          <ul className="divide-y divide-line">
            {hot.map((s) => (
              <LiveRow key={s.key} s={s} raw={draft[s.key]} edited={pending.some((e) => e.setting.key === s.key)}
                error={refused[s.key]} disabled={!live || busy} put={(v) => put(s.key, v)}>{atWork(s)}</LiveRow>
            ))}
          </ul>
        ) : null}
        {g.extra ? (
          <InPanel value>
            {g.id === "helper" ? <HelperPanel /> : g.id === "guard" ? <GuardPanel /> : g.id === "access" ? <><Tokens /><WebSearch /><FileStorage /></> : frame ? <MachineFacts frame={frame} /> : null}
          </InPanel>
        ) : null}
        {!facts.length ? null : cards || narrowed ? (
          <>
            {cards ? null : <p className="pt-3 text-sm text-fg-2">Fixed at start</p>}
            <ul aria-label={`${g.title}, fixed at start`} className="divide-y divide-line">{facts}</ul>
          </>
        ) : (
          <Fold title={<>Fixed at start <span className="num text-fg-3">{cold.length}</span></>}>
            <p className="text-sm text-pretty text-fg-3">Read from the config when the engine starts. A change needs a restart.</p>
            <ul aria-label={`${g.title}, fixed at start`} className="divide-y divide-line">{facts}</ul>
          </Fold>
        )}
      </>
    )
  }
  const badge = (g: (typeof groups)[number]) => {
    const edited = pending.filter((e) => groupOf(e.setting) === g.id).length, off = g.mine.filter((s) => s.hot && s.changed).length
    return edited ? <Badge tone="warn">{edited} not applied</Badge> : off ? <Badge>{off} changed</Badge> : null
  }
  const stateOf = (g: (typeof groups)[number]) => (g.state ? g.state(value) : states[g.id]) || g.line
  // side by side one group is always open: the last one asked for
  const at = groups.find((g) => g.id === open.at(-1)) ?? groups[0]

  return (
    <Panel title="Settings" note="Changes work at once and are kept after a restart" className={cn(!live && "opacity-60")}>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line pb-3">
        <SearchInput ref={search} label="Search settings" count={countOf(!!words.length, groups.reduce((n, g) => n + g.hits.length, 0), settings.length)} value={query} onChange={(e) => set("q", e.target.value)} onKeyDown={escEmpties(query, () => set("q", ""))} className="min-w-52 flex-1 md:max-w-96" />
        <label className="flex min-h-9 items-center gap-2 text-sm text-fg-2">
          <Switch label="Only changed" checked={onlyChanged} onCheckedChange={(on) => set("changed", on ? "1" : "")} />
          Only changed <span className="num text-fg-3">{changed}</span>
        </label>
      </div>
      <AsOf s={feed.data?.as_of_s} className="pt-3" />
      {none ? <p className="pt-3 text-sm text-pretty text-fg-3">This server cannot change settings while it runs. A newer engine server shows them here.</p>
        : settings.every((s) => !s.hot || s.source === "bridge") ? <p className="pt-3 text-sm text-pretty text-fg-3">The engine's own settings are shown while a model is loaded and awake.</p> : null}
      {groups.length && wide ? (
        <div className="-mb-4 grid grid-cols-[19rem_minmax(0,1fr)]">
          <nav aria-label="Groups of settings" className="relative -ml-2 border-r border-line py-2 pr-2">
            <Glider className="rounded-md bg-raised before:absolute before:inset-y-2 before:left-0 before:w-0.5 before:bg-ember" />
            {groups.map((g) => (
              <button key={g.id} type="button" data-on={!narrowed && g === at ? "" : undefined} aria-current={!narrowed && g === at ? "true" : undefined}
                onClick={() => setParams((p) => { p.delete("q"); p.delete("changed"); p.set("open", g.id); return p }, { replace: true })}
                className="relative block w-full rounded-md px-3 py-2 text-left hover:bg-hover">
                <span className="flex min-h-5 items-center justify-between gap-2"><span className="font-semibold">{g.title}</span>{narrowed && g.hits.length ? <span className="num text-sm text-fg-3">{g.hits.length} found</span> : badge(g)}</span>
                <span className="num line-clamp-2 text-sm text-pretty text-fg-3 [overflow-wrap:anywhere]">{stateOf(g)}</span>
              </button>
            ))}
          </nav>
          <div className="min-w-0 pl-6">
            {narrowed ? groups.map((g) => <section key={g.id} aria-label={g.title} className="border-b border-line py-4 last:border-b-0"><h3 className="text-lg font-semibold">{g.title}</h3>{body(g)}</section>)
              : <Swap id={at.id} order={groups.indexOf(at)}><section aria-label={at.title} className="py-4"><h3 className="text-lg font-semibold">{at.title}</h3>{body(at)}</section></Swap>}
          </div>
        </div>
      ) : groups.length ? groups.map((g) => {
        const shownOpen = narrowed || open.includes(g.id)
        return (
          <section key={g.id} aria-label={g.title} className="border-b border-line last:border-b-0">
            <h3>
              <button type="button" aria-expanded={shownOpen} disabled={narrowed} onClick={() => toggle(g.id)}
                className="flex min-h-14 w-full items-center gap-3 rounded-sm py-2 text-left hover:enabled:bg-hover">
                <IconChevronRight aria-hidden="true" className={cn("size-4 shrink-0 text-fg-3 transition-transform", shownOpen && "rotate-90")} />
                <span className="min-w-0 flex-1 lg:flex lg:items-baseline lg:gap-4">
                  <span className="block shrink-0 font-semibold lg:w-60">{g.title}</span>
                  <span className="num block min-w-0 text-sm text-pretty text-fg-2 [overflow-wrap:anywhere]">{stateOf(g)}</span>
                </span>
                {badge(g)}
              </button>
            </h3>
            {shownOpen ? (
              <div className="unfold"><div className="min-w-0 pb-4 md:pl-7">
                {body(g)}
              </div></div>
            ) : null}
          </section>
        )
      }) : (
        <Empty title={onlyChanged && !words.length ? "Everything is at its default" : "No setting matches"}
          action={<Button onClick={() => setParams((p) => { p.delete("q"); p.delete("changed"); return p }, { replace: true })}>Show all settings</Button>}>
          {words.length ? "The search looks at names, flags and explanations." : "Nothing was changed while the engine runs."}
        </Empty>
      )}
      {pending.length || error || busy ? (
        <div role="group" aria-label="Changes not applied" className="arrive sticky bottom-0 z-10 -mx-4 mt-3 -mb-4 border-t border-line-strong bg-surface px-4 py-3">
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
          {busy ? <p role="status" className="mt-1 text-sm text-pretty text-fg-2">The engine takes it as soon as it can: at once, or after the part of a long prompt that it is reading.</p> : null}
          {/* the quick chat button floats over the right end on a phone */}
          <div className="mt-2 flex flex-wrap gap-2 pr-14 md:pr-0">
            <Button variant="primary" disabled={!live || busy || wrong || !pending.length} onClick={() => void apply()}>{busy ? "Applying…" : "Apply"}</Button>
            <Button disabled={busy} onClick={discard}>Discard</Button>
          </div>
        </div>
      ) : null}
    </Panel>
  )
}
