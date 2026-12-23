import { useState, type FormEvent } from "react"

import { api } from "@/api/client"
import type { MetricsTotals } from "@/api/types"
import { Roll } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Confirm, Sheet } from "@/components/ui/overlay"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { duration, int, isNum, percent, tokens } from "@/lib/format"
import { message } from "./copy"
import { PRICES, priceBody, priceDraft, usd, type PriceKey } from "./prices"

export function Totals({ totals: t, live }: { totals?: MetricsTotals; live: boolean }) {
  const [reset, setReset] = useState(false), [editing, setEditing] = useState(false)
  const priced = !!t && PRICES.some((p) => (t[p.key] ?? 0) > 0)
  const since = isNum(t?.since) ? new Date(t.since * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : null
  const readings = [
    { label: "Requests", value: int(t?.requests) },
    { label: "Prompt tokens", value: tokens(t?.prompt), note: isNum(t?.prompt_ms) ? `${duration(t.prompt_ms / 1000)} reading` : undefined },
    { label: "Prompt from cache", value: percent(t?.reused, t?.prompt, 1), note: `${tokens(t?.reused)} tokens not read again` },
    { label: "Tokens written", value: tokens(t?.written), note: isNum(t?.decode_ms) ? `${duration(t.decode_ms / 1000)} generating` : undefined },
    { label: "Cost at your prices", value: priced ? usd(t.cost_usd) : "–", note: priced ? "What an API would have charged" : "No prices set" },
  ]
  return (
    <Panel title="Totals" note={since ? `Since ${since}` : undefined}
      actions={<><Button size="sm" disabled={!live} onClick={() => setEditing(true)}>{priced ? "Edit prices" : "Set prices"}</Button><Button size="sm" variant="ghost" disabled={!live} onClick={() => setReset(true)}>Reset totals</Button></>}>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3 lg:grid-cols-5">
        {readings.map((r) => (
          <div key={r.label} className="min-w-0 lg:not-first:border-l lg:not-first:border-line lg:not-first:pl-5">
            <dt className="text-sm text-fg-2">{r.label}</dt>
            <dd className="mt-0.5 text-3xl font-semibold tracking-tight"><Roll>{r.value}</Roll></dd>
            {r.note ? <dd className="text-sm text-fg-3">{r.note}</dd> : null}
          </div>
        ))}
      </dl>
      <Prices open={editing} onOpenChange={setEditing} totals={t} />
      <Confirm open={reset} onOpenChange={setReset} title="Reset totals?" action="Reset totals"
        description="Requests, tokens, times and cost start again from zero. The engine keeps the figures so far in a .prev file beside its totals file."
        onConfirm={async () => { await api.control.totalsReset(); toast("Totals reset") }} />
    </Panel>
  )
}

function Prices({ open, onOpenChange, totals }: { open: boolean; onOpenChange(open: boolean): void; totals?: MetricsTotals }) {
  const [draft, setDraft] = useState<Record<PriceKey, string> | null>(null), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  const values = draft ?? priceDraft(totals)
  const close = () => { setDraft(null); setError(""); onOpenChange(false) }
  const save = async (e: FormEvent) => {
    e.preventDefault()
    const body = priceBody(values)
    if (!body) return setError("Each price is a number of zero or more.")
    setBusy(true); setError("")
    try { await api.control.pricing(body); toast("Prices saved"); close() } catch (err) { setError(`The prices were not saved: ${message(err)}`) } finally { setBusy(false) }
  }
  return (
    <Sheet open={open} onOpenChange={(o) => (o ? onOpenChange(true) : close())} title="Prices" description="US dollars per million tokens. Used only to work out the cost in the totals."
      footer={<><Button onClick={close}>Cancel</Button><Button variant="primary" type="submit" form="prices" disabled={busy}>Save prices</Button></>}>
      <form id="prices" onSubmit={save} noValidate className="grid gap-4">
        {PRICES.map((p) => (
          <Field key={p.key} label={p.label} hint={"hint" in p ? p.hint : undefined}>
            {(c) => <Input {...c} inputMode="decimal" value={values[p.key]} placeholder={"optional" in p ? "Same as input" : "0"} onChange={(e) => setDraft({ ...values, [p.key]: e.target.value })} />}
          </Field>
        ))}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </form>
    </Sheet>
  )
}
