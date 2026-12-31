/** Step 2: rows from Hugging Face, from a file, or written by the model; then what the server made of them. */
import { useEffect, useRef, useState, type FormEvent } from "react"
import { IconChevronRight, IconUpload } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { named, Select } from "@/components/ui/select"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { errorText } from "@/features/models/domain"
import { askedText, countsText, every, FlowSheet, MovedFields, sent, startBlock, useOpenPage, type OpenField, type Script, type Values } from "@/features/script"
import { bytes, int } from "@/lib/format"
import { DataSummary, OriginNote, Rows } from "./bits"
import { ACCEPTED, asTurns, fieldErrors, fromText, guessMapping, isList, mappingReady, unused, type Inspection, type JobDetail, type Mapping, type Source } from "./domain"

const SOURCES = [{ value: "hf", label: "Hugging Face" }, { value: "upload", label: "Upload a file" }, { value: "none", label: "Written by the model" }] as const

export function DataStep({ job, refresh, next }: { job: JobDetail; refresh(): void; next(): void }) {
  const list = isList(job), data = job.data, prepared = !!data?.rows, preparing = job.state === "preparing"
  const why = job.state === "stopped" || job.state === "failed" ? "" : job.why      // those say it of the last run
  const [picked, setPicked] = useState<Source | "mix" | null>(null)
  const source: Source | "mix" = picked ?? (data?.source && (prepared || data.source !== "none") ? data.source : "hf")
  const [busy, setBusy] = useState(""), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const [repo, setRepo] = useState(data?.repo ?? ""), [config, setConfig] = useState(data?.config ?? ""), [split, setSplit] = useState(data?.split ?? "")
  // the file that the job has already; its first rows are kept until they are prepared
  const kept = data?.source === "upload" && data.raw_rows ? { rows: data.raw_rows, columns: data.columns, preview: prepared ? [] : data.preview ?? [], mapping_guess: data.mapping ?? data.mapping_guess } as Inspection : null, mapped = () => (kept ? guessMapping(kept.columns ?? [], kept.mapping_guess) : {})
  const [looked, setFound] = useState<Inspection | null>(null), [mapping, setMapping] = useState<Mapping>(mapped), found = looked ?? (source === "upload" && busy !== "upload" ? kept : null)
  const [limit, setLimit] = useState(data?.limit ? String(data.limit) : ""), [share, setShare] = useState(String(Math.round((data?.eval_share ?? 0.1) * 100)))
  const [write, setWrite] = useState("200"), [file, setFile] = useState<File | null>(null)

  const [script, setScript] = useState<Script | null>(data?.script ?? null), [writing, setWriting] = useState(false), [whole, setWhole] = useState(false)

  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError(""); setRefused({})
    try { await go() } catch (e) { setRefused(fieldErrors(e)); setError(errorText(e)) } finally { setBusy("") }
  }
  const show = (got: Inspection) => {
    setFound(got)
    setMapping(guessMapping(got.columns ?? [], got.mapping_guess))
  }
  const look = async (over: { config?: string; split?: string } = {}) => {
    const c = over.config ?? config, s = over.split ?? split, same = found && data?.repo === repo.trim()
    const got = (await api.train.inspect({ repo: repo.trim(), config: c || undefined, split: s || undefined, revision: same ? found.revision : undefined })) as Inspection
    const at = { config: c || got.configs?.[0] || "", split: s || (got.splits?.includes("train") ? "train" : got.splits?.[0]) || "" }
    setConfig(at.config); setSplit(at.split)
    show(got)
    if (!prepared && job.state === "draft") { await api.train.act(job.id, "edit", { data: { source: "hf", repo: repo.trim(), config: at.config || undefined, split: at.split || undefined, revision: got.revision } }); refresh() }
  }
  const inspect = (over?: { config?: string; split?: string }) => run("inspect", () => look(over))
  // a dataset that was looked at before the page was left is there again
  const begin = useRef(() => { if (data?.source === "hf" && data.repo && !data.train && job.state === "draft") void inspect() })
  useEffect(() => begin.current(), [])
  const upload = (f: File) => run("upload", async () => {
    if (!ACCEPTED.some((end) => f.name.toLowerCase().endsWith(end))) throw new Error(`Only ${ACCEPTED.join(", ")} files`)
    setFile(f); setFound(null); setScript(null)
    await api.train.act(job.id, "edit", { data: { source: "upload" } })
    show((await api.train.upload(job.id, f)) as Inspection)
    refresh()
  })
  const share_ = Number(share) / 100, rows = limit.trim() ? Number(limit) : null
  const sizesWrong = !(share_ > 0 && share_ <= 0.5) || (rows !== null && !(Number.isInteger(rows) && rows > 0))
  // what the chat may change here, and how
  const own = source === "upload" || !!data?.train && data.source === "hf" && data.repo === repo.trim() && data.config === (config || null) && data.split === (split || null)      // else it is a dataset that the job does not have yet
  const set = source === "mix" && (prepared || !!data?.script)      // all rows of a set, after its datasets were read
  const place = !own && !set ? { for: "lora" as const, repo: repo.trim(), config: config || undefined, split: split || undefined } : { for: "lora" as const, job: job.id }
  const fields: Record<string, OpenField> = found && source !== "none" ? {
    ...(found.configs?.length ? { config: { label: "Configuration", value: config, choices: found.configs } } : {}), ...(found.splits?.length ? { split: { label: "Split", value: split, choices: found.splits } } : {}),
    limit: { label: "Row limit", value: rows, min: 1, optional: true }, eval_percent: { label: "Held back to check, in percent", value: Number(share), min: 1, max: 50 },
    ...(script ? {} : Object.fromEntries(([["messages", "Messages"], ["user", "Prompt"], ["input", "Text it is about"], ["assistant", "Answer"], ["system", "System"]] as const).map(([k, label]) => [`column.${k}`, { label: `${label} column`, value: mapping[k] ?? null, choices: found.columns ?? [], optional: true }]))),
  } : {}
  const change = async (v: Values) => {
    if (busy || preparing) throw new Error("the page is at work: try again in a moment")
    if (v.config !== undefined || v.split !== undefined) {
      const to = { config: String(v.config ?? config), split: v.split !== undefined ? String(v.split) : v.config !== undefined ? "" : split }
      await look(to)
      setConfig(to.config); if (to.split) setSplit(to.split)
      setScript(null)
    }
    const named = Object.keys(v).filter((k) => k.startsWith("column."))
    if (named.length) setMapping((m) => {
      const next: Mapping = { ...m }
      for (const k of named) next[k.slice(7) as keyof Mapping] = (v[k] as string | null) ?? undefined
      return next
    })
    if (v.limit !== undefined) setLimit(v.limit === null ? "" : String(v.limit))
    if (v.eval_percent !== undefined) setShare(String(v.eval_percent))
  }
  useOpenPage({ place, name: `the data step of the training job ${job.id}`, fields, change, showScript: () => { if (set) setWhole(true); else if (found) setWriting(true) } })
  const prepare = (e: FormEvent) => {
    e.preventDefault()
    void run("prepare", async () => {
      if (source === "hf") await api.train.act(job.id, "edit", { data: { source, repo: repo.trim(), config: config || undefined, split: split || undefined, revision: found?.revision } })
      if (source === "none") {
        await api.train.act(job.id, "edit", { data: { source } })
        await api.train.act(job.id, "data", { synthetic: Number(write), eval_share: share_ })
      } else await api.train.act(job.id, "data", { ...(script ? { script: sent(script) } : { mapping }), eval_share: share_, ...(rows ? { limit: rows } : {}) })
      refresh()
    })
  }
  const columns = found?.columns ?? [], left = unused(columns, Object.values(mapping))
  const column = (label: string, key: keyof Mapping, optional = false) => (
    <Field label={label}>
      {(c) => (
        <Select {...c} value={mapping[key] ?? ""} onChange={(name) => setMapping({ ...mapping, [key]: name || undefined })}
          options={[...(optional || !mapping[key] ? [{ value: "", title: optional ? "None" : "Pick a column", about: optional ? "The data has no such column." : undefined }] : []), ...named(columns)]} />
      )}
    </Field>
  )
  const sizes = (
    <div className="flex flex-wrap gap-4">
      {source === "none" ? (
        <Field label="Rows to write" hint="The model makes them up from your goal. They are marked as synthetic." error={refused.synthetic}>
          {(c) => <Input {...c} inputMode="numeric" className="num w-32" value={write} onChange={(e) => setWrite(e.target.value)} />}
        </Field>
      ) : (
        <Field label="Row limit (optional)" hint="Empty takes all, up to the server's limit." error={refused.limit}>
          {(c) => <Input {...c} inputMode="numeric" className="num w-32" value={limit} onChange={(e) => setLimit(e.target.value)} />}
        </Field>
      )}
      <Field label="Held back to check, %" hint={list ? "Rows the list is not made from. It is checked on them." : "Rows it never learns from. They tell when it stops getting better."} error={refused.eval_share}>
        {(c) => <Input {...c} inputMode="decimal" className="num w-32" value={share} onChange={(e) => setShare(e.target.value)} />}
      </Field>
    </div>
  )

  return (
    <>
      <Panel title="Data" note={list ? "Texts like those the alias will get" : "The examples it learns from"}>
        <div className="flex flex-col gap-4">
          <Segmented<Source | "mix"> label="Where the examples come from" className="self-start" value={source} options={data?.source === "mix" ? [{ value: "mix", label: "Set from the chat" }, ...SOURCES] : SOURCES} onChange={(v) => { setPicked(v); setScript(v === data?.source ? data.script ?? null : null); setFound(null); setMapping(v === "upload" ? mapped() : {}); setError("") }} />

          {source === "mix" && data ? <p className="text-sm text-pretty text-fg-3">Put together in the chat{fromText(data)}. Ask there to change its datasets.</p> : data?.source === "mix" ? <p className="text-sm text-pretty text-warn">Preparing data here replaces the set from the chat.</p> : null}
          {set ? (
            <div className="flex flex-wrap items-center gap-3">
              <Button disabled={!!busy || preparing} onClick={() => setWhole(true)}>{data?.script ? "Change the blocks over all rows" : "Prepare all rows with blocks"}</Button>
              <span className="num text-sm text-fg-3">{data?.script ? `${int(every(data.script).filter((b) => !b.off).length)} in use` : "To balance the datasets, take out duplicates between them, or word all alike"}</span>
            </div>
          ) : null}
          {whole ? <FlowSheet place={{ for: "lora", job: job.id }} rows={data?.prepared?.in ?? data?.rows ?? undefined} action="Use and prepare" onClose={() => setWhole(false)}
            use={(script) => run("prepare", async () => { await api.train.act(job.id, "data", { ...(script ? { script: sent(script) } : {}), eval_share: data?.eval_share ?? share_ }); refresh() })} /> : null}
          {source === "hf" ? (
            <form onSubmit={(e) => { e.preventDefault(); if (repo.trim()) void inspect({ config: "", split: "" }) }} className="flex flex-wrap items-end gap-2">
              <Field label="Dataset" hint="Hugging Face, owner/name. Only its data files are read, at one fixed revision." error={refused.repo} className="min-w-64 flex-1">
                {(c) => <Input {...c} autoComplete="off" spellCheck={false} className="font-mono text-sm" value={repo} onChange={(e) => { setRepo(e.target.value); setScript(null); setFound(null); setConfig(""); setSplit("") }} />}
              </Field>
              <Button type="submit" className="mb-6.5" disabled={!repo.trim() || !!busy}>{busy === "inspect" ? "Looking…" : "Inspect"}</Button>
            </form>
          ) : null}

          {source === "upload" ? (
            <label onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && !busy) void upload(f) }}
              className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-md border border-dashed border-line-strong px-4 py-8 text-center hover:bg-hover has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ember", busy && "opacity-60")}>
              <IconUpload aria-hidden="true" className="size-6 text-fg-3" />
              <span className="font-medium">{kept ? "Drop another file here, or choose one" : "Drop a file here, or choose one"}</span>
              <span className="text-sm text-fg-3">{ACCEPTED.join(", ")}. One example a row: chat messages, or a prompt and an answer.</span>
              <input type="file" className="sr-only" accept={ACCEPTED.join(",")} disabled={!!busy} onChange={(e) => { const f = e.target.files?.[0]; if (f) void upload(f); e.target.value = "" }} />
            </label>
          ) : null}
          {source === "upload" && (file || data?.file) ? (
            <p role="status" className="text-sm text-fg-2 [overflow-wrap:anywhere]">{busy === "upload" ? "Uploading " : "File: "}{file?.name ?? data?.file}{file ? <span className="num text-fg-3"> ({bytes(file.size)})</span> : null}</p>
          ) : null}

          {found && source !== "none" ? (
            <form onSubmit={prepare} className="flex flex-col gap-4 border-t border-line pt-4">
              <MovedFields fields={fields} />
              <p className="num text-sm text-fg-2">
                {[found.rows != null ? `${int(found.rows)} rows` : "", found.revision ? `revision ${found.revision.slice(0, 8)}` : "", source === "hf" ? `licence ${found.licence || "not stated"}` : ""].filter(Boolean).join(", ")}
              </p>
              {source === "hf" ? <OriginNote origin={found.origin} /> : null}
              {(found.configs?.length ?? 0) > 1 || (found.splits?.length ?? 0) > 1 ? (
                <div className="flex flex-wrap gap-4">
                  <Field label="Configuration">{(c) => <Select {...c} value={config} onChange={(v) => { setConfig(v); setScript(null); setSplit(""); void inspect({ config: v, split: "" }) }} options={named(found.configs ?? [])} />}</Field>
                  <Field label="Split">{(c) => <Select {...c} value={split} onChange={(v) => { setSplit(v); setScript(null); void inspect({ split: v }) }} options={named(found.splits ?? [])} />}</Field>
                </div>
              ) : null}
              {columns.length ? (
                <>
                  {script ? <p className="text-sm">{every(script).filter((b) => !b.off).length === 1 ? "One code block makes" : `${int(every(script).filter((b) => !b.off).length)} code blocks make`} the chats. <button type="button" className="underline underline-offset-3" onClick={() => setWriting(true)}>Change them</button></p> : <fieldset className="min-w-0">
                    <legend className="mb-1.5 text-sm font-medium text-fg-2">How a row becomes a chat</legend>
                    <Segmented<"messages" | "pair"> label="Row layout" className="mb-3" value={mapping.messages !== undefined ? "messages" : "pair"}
                      onChange={(v) => setMapping(v === "messages" ? { messages: columns.find((c) => c.toLowerCase().includes("messages")) ?? columns[0] } : { ...guessMapping(columns.filter((c) => !/messages|conversations?/i.test(c))), messages: undefined })}
                      options={[{ value: "messages", label: "One column of messages" }, { value: "pair", label: "Prompt and answer columns" }]} />
                    <div className="flex flex-wrap gap-4">
                      {mapping.messages !== undefined ? column("Messages column", "messages") : <>{column("Prompt column", "user")}{mapping.input ? column("Text it is about (optional)", "input", true) : null}{column("Answer column", "assistant")}{column("System column (optional)", "system", true)}</>}
                    </div>
                    {left.names.length ? (
                      <p className="mt-2 text-sm text-pretty text-fg-3">Not learnt from: <span className="font-mono">{left.names.join(", ")}</span>.{left.about && !mapping.messages ? <> <span className="text-warn">{left.about} looks like the text a prompt is about.</span> <button type="button" className="text-fg underline underline-offset-3" onClick={() => setMapping({ ...mapping, input: left.about })}>Put it after the prompt</button></> : null}</p>
                    ) : null}
                    <Button size="sm" className="mt-2" disabled={!!busy || preparing} onClick={() => setWriting(true)}>Prepare with blocks</Button>
                  </fieldset>}
                  {script || !found.preview?.length ? null : <div>
                    <p className="mb-1.5 text-sm font-medium text-fg-2">Preview</p>
                    <Rows label="The first rows as chats" rows={(found.preview ?? []).slice(0, 20).map((r) => asTurns(r, mapping))} />
                  </div>}
                </>
              ) : null}
              {sizes}
              <div className="flex justify-end"><Button type="submit" variant={prepared ? "secondary" : "primary"} disabled={!!busy || preparing || sizesWrong || (!!columns.length && !script && !mappingReady(mapping))}>Prepare data</Button></div>
            </form>
          ) : null}

          {source === "none" ? (
            <form onSubmit={prepare} className="flex flex-col gap-4">
              <p className="text-sm text-pretty text-fg-3">For when you have no examples. The model writes them while the engine is idle; real examples of your own are better.</p>
              <WhoDoes jobs={["train-rows"]} />
              {sizes}
              <div className="flex justify-end"><Button type="submit" variant={prepared ? "secondary" : "primary"} disabled={!!busy || preparing || !(Number(write) >= 1) || !(share_ > 0 && share_ <= 0.5)}>Write the data</Button></div>
            </form>
          ) : null}
          {error ? <ErrorNote>{error}</ErrorNote> : null}
          {writing ? <FlowSheet key={`${config} ${split}`} place={place} rows={rows ?? data?.prepared?.in ?? (source === "hf" ? found?.rows : null) ?? undefined} action="Use these blocks" start={startBlock("lora", { ...mapping })} use={setScript} onClose={() => setWriting(false)} /> : null}
        </div>
      </Panel>

      {preparing || prepared || why ? (
        <Panel title="Prepared data" actions={preparing ? <Status tone="read" live className="text-sm">Preparing</Status> : null}>
          <div aria-live="polite" className="flex flex-col gap-3">
            {why ? <p className={cn("text-sm [overflow-wrap:anywhere]", preparing ? "text-fg-2" : "text-err")}>{why}</p> : null}
            {prepared && data ? (
              <>
                <DataSummary data={data} />
                {data.prepared ? <p className="num text-sm text-fg-3">Prepared with your blocks: {[countsText(data.prepared), askedText(data.prepared.asked)].filter(Boolean).join(", ")}.</p> : null}
                {data.preview?.length ? <Rows label="Prepared rows" rows={data.preview.slice(0, 20)} /> : null}
              </>
            ) : preparing ? <p className="text-sm text-fg-3">Reading and checking the rows. This page follows along; you can leave it.</p> : null}
          </div>
        </Panel>
      ) : null}
      <div className="flex justify-end pr-14 md:pr-0"><Button variant={prepared ? "primary" : "secondary"} disabled={!prepared || preparing} onClick={next}>{list ? "Next: settings" : "Next: test set"}<IconChevronRight /></Button></div>
    </>
  )
}
