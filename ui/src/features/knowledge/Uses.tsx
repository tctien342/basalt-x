/** The two uses of a source, side by side: things can be looked up in it, and a pack can be trained on it. Each works without the other. */
import { useState, type ReactNode } from "react"
import { IconSearch, IconStack2 } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Switch, Textarea } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { Meter } from "@/components/ui/meter"
import { Panel } from "@/components/ui/panel"
import { Aliases, sentence, useMaking, type useDo } from "./bits"
import { int } from "@/lib/format"
import { ABOUT_MAX, learntText, type Source, type SourceDetail } from "./domain"
import { underWay } from "./due"
import { indexText, noPack, onlyLookUp } from "./lookUp"
import { onFor, type Pack, type PacksData } from "./packData"
import { PackLines, ShowPack } from "./Packs"

type Run = ReturnType<typeof useDo>["run"]
export const PACK_COSTS = "Costs much more: a model writes facts and questions from the text, by itself when the setting “Prepare data by itself” allows it. The training after it takes one graphics card for a while and waits until you start it."
export const ONLY_LOOKED_UP = "It can then be looked up, but nothing is ever trained on it."

/** A part of the page that a stage of the strip leads to. */
export const Part = ({ id, children }: { id: string; children: ReactNode }) => <div id={id} tabIndex={-1} className="scroll-mt-4 rounded-md outline-offset-4 outline-line-strong empty:hidden focus:outline-1">{children}</div>

const heading = (icon: ReactNode, name: string) => <span className="flex items-center gap-2 text-lg [&_svg]:size-4.5 [&_svg]:text-fg-3">{icon}{name}</span>

export function Uses({ source: s, refresh, packs, found, run, way }: { source: SourceDetail; refresh?(): void; packs?: PacksData; found?: [string, Pack]; run: Run; way: ReactNode }) {
  const making = useMaking(s, refresh), state = indexText(s, making), x = s.index!, by = s.looked_up_by ?? [], [writing, setWriting] = useState(false), [asking, setAsking] = useState(false), claude = s.origin_note === "claude", closed = onlyLookUp(s), unasked = !closed && noPack(s), made = packState(s)
  // it also ends what is going on, and a training that is stopped does not go on later
  const [stopping, setStopping] = useState(false), going = underWay(s) ? "The training of its pack is stopped and does not go on later." : s.writing ? "The writing of its learning text is stopped." : ""
  const unwant = () => run("stop making a pack", () => api.knowledge.act(s.id, "edit", { wants_pack: false }), "Only looked up from now on")
  const note = (origin_note: "claude" | null) => run("change it", () => api.knowledge.act(s.id, "edit", { origin_note, ...(origin_note ? {} : { sure: true }) }), origin_note ? "Only for looking up from now on" : "Noted: no text by Claude is in it")
  return (
    <div className="mb-4 grid gap-4 lg:grid-cols-2">
      <Panel title={heading(<IconSearch aria-hidden="true" />, "Look up")} actions={<Status tone={state.tone} live={state.live}>{state.text}</Status>} signal={s.index!.state} light={state.tone === "ok" ? "var(--ok)" : state.tone === "index" ? "var(--fg)" : "var(--read)"} bodyClassName="flex flex-col gap-3">
        <p className="text-sm text-pretty text-fg-2">The model searches the text while it answers, and reads the passages themselves. That is exact and names its place, and takes one more step.</p>
        <div>
          <p className="num text-pretty [overflow-wrap:anywhere] max-sm:min-h-11">{state.note}</p>
          {/* it stays when all are done, so that the page does not move then */}
          {x.passages && (making || x.vectors) ? (
            <>
              <Meter className="mt-2" total={x.passages} label={`${making?.far ?? `${int(x.vectors)} of ${int(x.passages)}`} passages found by their meaning too`} parts={[{ label: "By their meaning too", value: making?.done ?? x.vectors, className: making?.live ? "bg-fg-2" : making ? "bg-fg-3" : "bg-ok" }]} live={!!making?.live} />
              <p className="num mt-1.5 flex flex-wrap justify-between gap-x-3 text-sm text-fg-3"><span>By their meaning too: <span className="text-fg-2">{making?.far ?? `${int(x.vectors)} of ${int(x.passages)}`}</span></span><span>{making ? making.live ? making.pace : making.why ? sentence(making.why) : making.word === "Indexing" ? "" : "Goes on when nobody asks" : ""}</span></p>
            </>
          ) : null}
        </div>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">
          <dt className="text-fg-3">Used by</dt><dd className="min-w-0 text-pretty">{by.length ? <Aliases names={by} /> : "No alias yet. Open an alias and switch it on under Knowledge."}</dd>
          <dt className="text-fg-3">Good for</dt><dd className="min-w-0 text-pretty [overflow-wrap:anywhere]">{s.about || <span className="text-fg-3">Not said yet. The model reads this line to know when to search here.</span>} <Button size="sm" variant="ghost" className="-my-1" onClick={() => setWriting(true)}>{s.about ? "Change" : "Say it"}</Button></dd>
        </dl>
      </Panel>
      <Part id="pack"><Panel className="h-full" title={heading(<IconStack2 aria-hidden="true" />, "Pack")} actions={found ? <ShowPack id={found[0]} /> : <Status tone={made.tone} live={made.live}>{made.text}</Status>} bodyClassName="flex flex-col gap-3">
        <p className="text-sm text-pretty text-fg-2">Short facts are trained into a table beside the model. They come to it at once, without a search, but only when their name is in the question.</p>
        {closed ? <p className="text-pretty">{s.why_not ? sentence(s.why_not) : "This source is only for looking up."}</p> : null}
        {packs && found ? <div><PackLines found={found} data={packs} /></div> : null}
        {closed ? null : unasked ? (
          <div className="flex flex-col items-start gap-3">
            <p className="text-sm text-pretty text-fg-3">{PACK_COSTS}</p>
            <Button onClick={() => void run("make a pack", () => api.knowledge.act(s.id, "edit", { wants_pack: true }), "The first step stands below")}>{found ? "Make a newer pack" : "Make a pack"}</Button>
          </div>
        ) : (
          <div>
            {way}
            {s.wants_pack ? <Button size="sm" variant="ghost" className="-mt-2 -ml-2.5 text-fg-3" onClick={() => { if (going) setStopping(true); else void unwant() }}>Stop making a pack</Button> : <div className="-mb-4" />}
          </div>
        )}
        <label className="mt-auto flex items-start gap-3 border-t border-line pt-3">
          <Switch label="Text by Claude is in it" className="mt-0.5" checked={claude} onCheckedChange={(on) => { if (on) void note("claude"); else setAsking(true) }} />
          <span className="text-sm">Text by Claude is in it<span className="block text-pretty text-fg-3">{claude ? "It is looked up, and nothing is ever trained on it." : ONLY_LOOKED_UP}</span></span>
        </label>
      </Panel></Part>
      {writing ? <AboutDialog source={s} onClose={() => setWriting(false)} save={(about) => run("save it", () => api.knowledge.act(s.id, "edit", { about }), "Saved")} /> : null}
      <Confirm open={stopping} onOpenChange={setStopping} title="Stop making a pack?" action="Stop it" description={`${going} The source can still be looked up${found ? ", and the pack that is there stays" : ""}.`} onConfirm={async () => { await unwant() }} />
      <Confirm open={asking} onOpenChange={setAsking} title="Is there no text by Claude in it?" action="There is none" description="Text by Claude must not become training text. Without this mark a pack can be trained on the source, so take it away only when you have looked."
        onConfirm={async () => { await note(null) }} />
    </div>
  )
}

function AboutDialog({ source, onClose, save }: { source: Source; onClose(): void; save(about: string): Promise<boolean> }) {
  const [about, setAbout] = useState(source.about ?? "")
  const submit = () => void save(about.trim()).then((ok) => { if (ok) onClose() })
  return (
    <Modal size="medium" open onOpenChange={(o) => { if (!o) onClose() }} title={`What is ${source.name} good for?`} footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="source-about" variant="primary">Save line</Button></>}>
      <form id="source-about" onSubmit={(e) => { e.preventDefault(); submit() }}>
        <Field label="Good for" hint={`One line, at most ${ABOUT_MAX} characters. The model reads it to know when to search here.`}>
          {(c) => <Textarea {...c} autoFocus rows={2} maxLength={ABOUT_MAX} placeholder="How to use the debugger GDB: commands, watchpoints, scripting" value={about} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); submit() } }} onChange={(e) => setAbout(e.target.value.replace(/\n/g, " "))} />}
        </Field>
      </form>
    </Modal>
  )
}

/** What is there of a pack, in a few words. */
export function packState(s: Source & Partial<Pick<SourceDetail, "pack">>, pack?: Pack): { text: string; tone: "ok" | "read" | "neutral"; live?: boolean } {
  if (s.writing && !s.writing.why) return { text: "Its text is being written", tone: "read", live: true }
  if (underWay(s as SourceDetail)) return { text: "On its way", tone: "read", live: true }
  if (pack) return onFor(pack).length ? { text: `On for ${onFor(pack).join(", ")}`, tone: "ok" } : { text: "On for no alias", tone: "neutral" }
  return { text: onlyLookUp(s) ? "Not for a pack" : learntText(s) ? "Text written, no pack yet" : noPack(s) ? "None" : "None yet", tone: "neutral" }
}

/** Both uses in a row of the list. */
export function SmallUses({ source: s, pack }: { source: Source; pack?: Pack }) {
  const look = indexText(s), by = s.looked_up_by ?? [], made = packState(s, pack)
  return (
    <dl className="my-1.5 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
      <div className="flex min-w-0 gap-2"><dt className="shrink-0 text-fg-3">Look up</dt><dd className="min-w-0"><Status tone={look.tone} live={look.live} className="whitespace-normal">{look.ready ? by.length ? `Used by ${by.join(", ")}` : "Ready, used by no alias" : look.text}</Status></dd></div>
      <div className="flex min-w-0 gap-2"><dt className="shrink-0 text-fg-3">Pack</dt><dd className="min-w-0"><Status tone={made.tone} live={made.live} className="whitespace-normal">{made.text}</Status></dd></div>
    </dl>
  )
}
