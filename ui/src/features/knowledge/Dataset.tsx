/** A Hugging Face dataset before it is added: what its rows hold, the first ones as the pack would get them, and who made them. */
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Field, Input, Select } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { OriginNote } from "@/features/train/bits"
import { unused } from "@/features/train/domain"
import { int } from "@/lib/format"
import { COLUMN_NAMES, LAYOUTS, layoutOf, leftOut, type Columns, type DatasetLook, type Layout } from "./domain"

export interface Choice { config?: string; split?: string; columns?: Columns }

/** `script`: it makes the rows, so no column is chosen; `write` opens it. `again`: look with another choice; nothing is kept by it. `rows`: how many are taken at most. */
export function DatasetChoice({ of, limit, rows, setRows, busy, refused, again, script, write }: {
  of: DatasetLook; limit: number; rows: string; setRows(v: string): void; busy: boolean; refused: Record<string, string>; again(choice: Choice): void; script: boolean; write(): void
}) {
  const [layout, setLayout] = useState<Layout>(layoutOf(of.known ?? of.columns)), [columns, setColumns] = useState<Columns>(of.known ?? of.columns)
  const left = unused(of.names, Object.values(columns)), some = Object.values(columns).some(Boolean)
  const where = { config: of.config, split: of.split }, wrong = !(Number(rows) >= 1 && Number(rows) <= limit && Number.isInteger(Number(rows)))
  const pick = (next: Columns) => { setColumns(next); if (LAYOUTS[layout].ready(next)) again({ ...where, columns: next }) }
  return (
    <>
      <OriginNote origin={of.origin} />
      {of.configs.length > 1 || of.splits.length > 1 ? (
        <div className="flex flex-wrap gap-4">
          {of.configs.length > 1 ? <Field label="Configuration">{(c) => <Select {...c} disabled={busy} value={of.config} onChange={(e) => again({ config: e.target.value })}>{of.configs.map((v) => <option key={v}>{v}</option>)}</Select>}</Field> : null}
          {of.splits.length > 1 ? <Field label="Split">{(c) => <Select {...c} disabled={busy} value={of.split} onChange={(e) => again({ config: of.config, split: e.target.value })}>{of.splits.map((v) => <option key={v}>{v}</option>)}</Select>}</Field> : null}
        </div>
      ) : null}
      {script ? <p className="text-sm">Your code blocks make the rows. <button type="button" className="underline underline-offset-3" onClick={write}>Change them</button></p> : <>
      <fieldset className="min-w-0">
        <legend className="mb-1.5 text-sm font-medium text-fg-2">What a row holds</legend>
        <Segmented<Layout> label="What a row holds" className="mb-3" value={layout} onChange={(v) => { setLayout(v); setColumns({}) }} options={(Object.keys(LAYOUTS) as Layout[]).map((value) => ({ value, label: LAYOUTS[value].label }))} />
        <div className="flex flex-wrap gap-4">
          {LAYOUTS[layout].columns.map((key) => (
            <Field key={key} label={COLUMN_NAMES[key]}>
              {(c) => <Select {...c} disabled={busy} value={columns[key] ?? ""} onChange={(e) => pick({ ...columns, [key]: e.target.value || undefined })}>
                <option value="">None</option>{of.names.map((n) => <option key={n}>{n}</option>)}
              </Select>}
            </Field>
          ))}
        </div>
        <p className="mt-1.5 text-sm text-pretty text-fg-3">{refused.columns ?? LAYOUTS[layout].hint}</p>
        {left.names.length && some ? <p className="mt-1.5 text-sm text-pretty text-fg-3">Not learnt from: <span className="font-mono">{left.names.join(", ")}</span>.{left.about && layout !== "text" ? <span className="text-warn"> {left.about} looks like the text a question is about: a pack answers without it. A block can leave out the rows that have one.</span> : null}</p> : null}
        <Button size="sm" className="mt-2" disabled={busy} onClick={write}>Prepare with blocks</Button>
      </fieldset>
      {of.samples.length ? (
        <ol aria-label="The first rows" className="divide-y divide-line border-y border-line text-sm">
          {of.samples.map((r, i) => (
            <li key={i} className="py-2 [overflow-wrap:anywhere]">
              {r.question !== undefined ? <><p>{r.question}</p><p className="text-fg-3">Answer: {r.answer}. Name: {r.name}</p></> : <><p className="font-medium">{r.title || "No title"}</p><p className="line-clamp-3 text-fg-3">{r.text}</p></>}
            </li>
          ))}
        </ol>
      ) : null}
      {of.tried ? <p className="num text-sm text-pretty text-fg-3">Of the first {int(of.tried.read)} rows {int(of.tried.kept)} can be used.{leftOut(of.tried) ? ` Left out: ${leftOut(of.tried)}.` : ""}</p> : null}
      </>}
      <Field label="Rows at most" error={refused.rows ?? (wrong ? `A whole number from 1 to ${int(limit)}` : undefined)} hint="Taken from the start; rows that cannot be used do not count.">
        {(c) => <Input {...c} inputMode="numeric" className="num w-32" value={rows} onChange={(e) => setRows(e.target.value.trim())} />}
      </Field>
    </>
  )
}
