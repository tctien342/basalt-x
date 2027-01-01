import { useRef, useState, type ReactNode } from "react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Progress } from "@/components/motion"
import { Badge, type Tone } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ago, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { useNow } from "@/lib/useNow"
import { SideBySide } from "./SideBySide"
import { errorText, keepBounds, type Defaults } from "./domain"

/** The settings that trade exactness for speed (serve/alias_check.py, `ORIGINAL`). */
const SPEED = ["quality_mode", "expert_mode", "expert_reads", "adaptive_k", "expert_prior", "missed_q2", "prompt_mode", "layer_runs"]
export const speedOf = (d: Defaults): Defaults => Object.fromEntries(SPEED.filter((k) => d[k] !== undefined).map((k) => [k, d[k]]))
const same = (a: Defaults, b: Defaults) => JSON.stringify(speedOf(a)) === JSON.stringify(speedOf(b))

interface Mean { mean: number; se: number | null }
interface Figures { texts: number; kld: Mean; noise: Mean; same: Mean; noise_same: Mean; nll: Mean; noise_nll: Mean }
interface Said { text: string; p: number | null }
interface Example { kind: string; before: string; original: Said; path: Said; kld: number; again: boolean | null }
/** Places where these settings would go on with another token than the full model. */
export interface Examples { changed: number; tokens: number; shown: Example[] }
type PathId = "reading" | "writing" | "alias"
/** One path of the alias against the original. `why`: what keeps it from a verdict. */
export interface PathResult extends Figures { kinds: Record<string, Figures>; covered: number; worst: number; tokens: number; copies: { used: number; read_used: number } | null; verdict: "noise" | "small" | "large" | "unclear" | null; why: string | null; examples?: Examples }
/** `paths`: a path that runs as the original does is left out. */
export interface Result { paths: { alias: PathResult } & Partial<Record<PathId, PathResult>>; asked: Defaults; settings: Defaults; at: number; seconds: number; upper: boolean; outdated: boolean; /** `alias` alone, against the original of `original_at`. */ quick?: boolean; original_at?: number }
export interface CheckState {
  available: boolean; running: { alias: string; pass: string; done: number; of: number; held: boolean; examples?: Examples | null } | null
  failed: { alias: string; message: string } | null; results: Record<string, Result>
}

const KINDS: Record<string, string> = { vi: "Multilingual", code: "Code", en: "English" }
const SAID: Record<string, [Tone, string, string]> = {
  noise: ["ok", "Within the noise", "These settings move the model no further than running the full model a second time does."],
  small: ["neutral", "Small", "These settings move the model a little: more than the noise, less than the settings that were turned down before."],
  large: ["warn", "Large", "These settings clearly change what the model expects next. Try the answers before you rely on them."],
  unclear: ["neutral", "Unclear", "The texts differ too much from each other to tell. Another run says more only if other work was going on."],
}
const DOING: Record<string, string> = { reading: "Reading alone", writing: "Writing alone", alias: "Both, as the alias runs" }
const PATHS: [PathId, string][] = [["reading", "Reading alone"], ["writing", "Writing alone"], ["alias", "Both, as it runs"]]
const pct = (v: number) => `${(100 * v).toFixed(1)}%`
const spread = (m: Mean, digits: number) => (m.se === null ? "" : ` ± ${m.se.toFixed(digits)}`)
const capital = (text: string) => text.replace(/^./, (c) => c.toUpperCase())

function Verdict({ of }: { of: PathResult }) {
  const said = of.verdict ? SAID[of.verdict] : null
  return <Badge tone={said ? said[0] : "warn"} title={of.why ?? undefined}>{said ? said[1] : "No verdict"}</Badge>
}

function Row({ name, of, under, children }: { name: string; of: Figures; under?: boolean; children?: ReactNode }) {
  return (
    <tr>
      <th scope="row" className={under ? "py-1.5 pl-4 font-normal text-fg-2" : "py-2 font-medium"}>{name}</th>
      <td className="py-1.5 pl-4 text-right whitespace-nowrap">{of.kld.mean.toFixed(4)}<span className="text-fg-3">{spread(of.kld, 4)}</span></td>
      <td className="py-1.5 pl-4 text-right text-fg-3">{of.noise.mean.toFixed(4)}</td>
      <td className="py-1.5 pl-4 text-right">{pct(of.same.mean)}</td>
      <td className="py-1.5 pl-4 text-right text-fg-3">{pct(of.noise_same.mean)}</td>
      <td className="py-1.5 pl-4 text-right whitespace-nowrap">{of.nll.mean > 0 ? "+" : ""}{of.nll.mean.toFixed(3)}<span className="text-fg-3">{spread(of.nll, 3)}</span></td>
      <td className="py-1.5 pl-4">{children}</td>
    </tr>
  )
}

function Table({ paths, quick }: { paths: Result["paths"]; quick?: boolean }) {
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-150 text-left text-sm">
        <thead className="text-fg-3"><tr className="border-b border-line">
          {["", "KL divergence", "Noise", "Same top token", "Noise", "Loss change", "Verdict"].map((h, i) => <th key={i} scope="col" className={cn("py-2 font-normal", i && "pl-4", i && i < 6 && "text-right")}>{h}</th>)}
        </tr></thead>
        <tbody className="divide-y divide-line">
          {PATHS.filter(([id]) => !quick || id === "alias").map(([id, name]) => {
            const of = paths[id]
            return of ? <Row key={id} name={name} of={of}><Verdict of={of} /></Row>
              : <tr key={id}><th scope="row" className="py-2 font-medium">{name}</th><td colSpan={6} className="py-2 pl-4 text-fg-3">As the full model: nothing is switched on here</td></tr>
          })}
          {Object.entries(paths.alias.kinds).map(([k, of]) => <Row key={k} name={KINDS[k] ?? k} of={of} under />)}
        </tbody>
      </table>
    </div>
  )
}

/** A token as it is, without the blanks around it, which are shown when it has nothing else. */
const shown = (text: string) => (text.trim() || text.replace(/\n/g, "↵").replace(/ /g, "␣") || "–")
const Token = ({ who, said }: { who: string; said: Said }) => (
  <span className="flex min-w-0 items-baseline gap-2">
    <span className="w-24 shrink-0 text-fg-3">{who}</span>
    <code className="rounded-sm bg-raised px-1.5 font-mono whitespace-pre-wrap text-fg [overflow-wrap:anywhere]">{shown(said.text)}</code>
    {said.p === null ? null : <span className="num text-fg-3">{pct(said.p)}</span>}
  </span>
)

function Changes({ of, running }: { of: Examples; running?: boolean }) {
  return (
    <div className="grid gap-1">
      <h4 className="font-medium">Where the next word changes</h4>
      <p className="num text-sm text-pretty text-fg-3">{of.changed ? `${int(of.changed)} of ${int(of.tokens)} places${running ? " so far" : ""}${of.changed > of.shown.length ? `, the ${of.shown.length} furthest apart` : ""}. Both read the same text up to there; the percentage is how sure each is of its word.` : `None of ${int(of.tokens)} places${running ? " so far" : ""}.`}</p>
      <ul className="divide-y divide-line">
        {of.shown.map((e) => (
          <li key={`${e.kind}${e.before}`} className="grid gap-1.5 py-2.5 text-sm">
            <p className="whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]"><span className="mr-2 text-fg-3">{KINDS[e.kind] ?? e.kind}</span>…{e.before}<span aria-hidden="true" className="ml-0.5 border-b-2 border-fg-3 px-2" /></p>
            <Token who="Full model" said={e.original} />
            <Token who="These settings" said={e.path} />
            {e.again ? <p className="text-fg-3">The full model itself chose another word here the second time.</p> : null}
          </li>
        ))}
      </ul>
    </div>
  )
}

/** How far an alias's speed settings move the model from the full one, measured on the server: the form's settings, saved or not. Nothing on a server without the test. */
export function Closeness({ name, defaults, disabled }: { /** The saved alias; "" for a new one. */ name: string; defaults: Defaults; /** Why it cannot run now. */ disabled?: string }) {
  const now = useNow(), busy = useRef(false), [trying, setTrying] = useState(false), [refused, setRefused] = useState<string | null>(null)
  const feed = usePoll("alias-check", async () => {
    const got = (await api.aliasCheck.state()) as CheckState
    busy.current = got.running !== null
    return got
  }, { intervalMs: () => (busy.current ? 1000 : 10_000) }), state = feed.data
  if (!state?.available) return null
  const run = state.running, mine = run?.alias === name ? run : null, result = state.results[name], failed = refused ?? (state.failed?.alias === name && !run ? state.failed.message : null)
  const changed = !!result && !same(result.asked, defaults), old = !!result && (changed || result.outdated), alias = result?.paths.alias, said = alias?.verdict ? SAID[alias.verdict] : null
  const act = async (call: () => Promise<unknown>) => {
    setRefused(null)
    try {
      await call()
    } catch (e) {
      setRefused(errorText(e))
    }
    feed.refresh()
  }
  const blocked = disabled ?? (trying ? "A prompt is being answered." : run && !mine ? `${run.alias} is being tested.` : undefined)
  return (
    <section aria-label="Compared with the full model" className="grid gap-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 basis-64">
          <h3 className="font-medium">Compared with the full model</h3>
          <p className="text-sm text-pretty text-fg-3">Runs the same texts with these settings and with all of them off, and measures how far the two are apart: for reading the prompt, for writing, and for both. It uses the form's settings, saved or not, and the saved adapters. The quick test measures only both together on half the tokens: it finds a clear fault, not a small difference. Your requests go first.</p>
        </div>
        {mine ? <Button size="sm" onClick={() => void act(() => api.aliasCheck.cancel())}>Cancel</Button>
          : <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={!!blocked} title={blocked ?? "Takes longer the first time after a new engine or other adapters: the full model is measured first"} onClick={() => void act(() => api.aliasCheck.start(name, speedOf(defaults), true))}>Quick test</Button>
            <Button size="sm" disabled={!!blocked} title={blocked} onClick={() => void act(() => api.aliasCheck.start(name, speedOf(defaults)))}>Full test</Button>
          </div>}
      </div>
      {mine ? (
        <div className="grid gap-1.5">
          <Progress value={mine.of ? mine.done / mine.of : null} label="Test of the settings" className="bg-read" />
          <p role="status" className="num text-sm text-fg-3">{mine.held ? "Waiting: a request goes first" : DOING[mine.pass] ?? "The full model"}{mine.of ? `, ${int(mine.done)} of ${int(mine.of)} tokens` : ""}</p>
          {mine.examples?.changed ? <Changes of={mine.examples} running /> : null}
        </div>
      ) : null}
      {failed ? <p role="alert" className="text-sm text-err [overflow-wrap:anywhere]">The test did not run: {failed}</p> : null}
      {result && alias && !mine ? <>
        <p className="flex flex-wrap items-center gap-2 text-pretty">
          <Verdict of={alias} />
          {result.quick ? <Badge tone="neutral">Quick test</Badge> : null}
          {old ? <Badge tone="warn">Out of date</Badge> : null}
          <span className="min-w-0 flex-1 basis-64">{old ? (changed ? "Measured for other settings than the form has now." : "The adapters or the engine's settings have changed since.") : said ? said[2] : `${capital(alias.why ?? "")}. Run it again when the engine has nothing else to do.`}</span>
        </p>
        <Table paths={result.paths} quick={result.quick} />
        {alias.examples ? <Changes of={alias.examples} /> : null}
        <p className="num text-sm text-pretty text-fg-3">
          {int(alias.tokens)} tokens of {alias.texts} texts, {ago(result.at, now)}, in {int(result.seconds)} s. Noise is the full model against itself{result.quick && result.original_at ? `, measured ${ago(result.original_at, now)}` : " in the same run"}. The divergence is a lower bound: the likeliest tokens of each place, {pct(alias.covered)} of the probability, are compared one by one and all others as one. At the worst single token it is {alias.worst.toFixed(2)}.
          {result.upper ? " Drafted tokens only was measured as All tokens, so the real distance is smaller." : ""}
          {keepBounds(String(result.settings.expert_mode)) ? " The moving list stayed at its first size; in a long reply it can grow." : ""}
          {alias.copies ? ` 2-bit copies used: ${int(alias.copies.read_used)} while reading, ${int(alias.copies.used)} while writing.` : ""}
        </p>
      </> : null}
      <div className="border-t border-line pt-3"><SideBySide name={name} speed={speedOf(defaults)} disabled={disabled ?? (run ? `${run.alias} is being tested.` : undefined)} onBusy={setTrying} /></div>
    </section>
  )
}
