/** The server's settings beside the night window: what the training of a knowledge pack does while somebody chats (on the packs page), and when data are prepared by themselves (at the night queue). */
import { useEffect, useState } from "react"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Field, Input } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { usePoll } from "@/lib/usePoll"
import { useOverview } from "./bits"
import { CARD_TEXT, fieldErrors, type Defaults } from "./domain"

function useServer() {
  const { data, refresh } = useOverview()
  const texts = usePoll("train-defaults", async () => (await api.train.defaults()) as Defaults, { intervalMs: 60_000 }).data?.server_settings ?? []
  const [busy, setBusy] = useState(false), [refused, setRefused] = useState<Record<string, string>>({})
  const save = async (change: Record<string, unknown>) => {
    setBusy(true); setRefused({})
    try { await api.train.queue({ window: change }) } catch (e) {
      const fields = fieldErrors(e)
      setRefused(fields)
      if (!Object.keys(fields).length) toast(`Could not change the setting: ${errorText(e)}`, { tone: "err" })
    } finally { setBusy(false); refresh() }
  }
  return { data, now: data?.window, text: (key: string) => texts.find((s) => s.key === key), busy, refused, save }
}

/** Nothing on a server that does not send the setting. */
export function Prepares() {
  const { data, now, text, busy, refused, save } = useServer(), when = text("prepare")
  if (!data?.available || !when || now?.prepare === undefined) return null
  return (
    <Field label={when.label} hint={when.help} error={refused.prepare} className="mt-3 border-t border-line pt-3">
      {(c) => <Select {...c} value={now.prepare ?? ""} disabled={busy} onChange={(prepare) => void save({ prepare })} options={(when.choices ?? []).map((x) => ({ value: x.value, title: x.label, about: x.help }))} />}
    </Field>
  )
}

/** Nothing on a server that does not send `server_settings`, or without training. */
export function Beside() {
  const { data, now, text, busy, refused, save } = useServer(), answer = text("on_request"), wait = text("resume_after_s"), night = text("night_cards")
  const [seconds, setSeconds] = useState("")
  useEffect(() => { if (now?.resume_after_s !== undefined) setSeconds(String(now.resume_after_s)) }, [now?.resume_after_s])
  if (!data?.available || !now || !answer || !wait || now.on_request === undefined || now.resume_after_s === undefined) return null
  const n = Number(seconds), wrong = !Number.isInteger(n) || n < (wait.min ?? 0) || n > (wait.max ?? Infinity)
  const saveSeconds = () => { if (!wrong && n !== now.resume_after_s) void save({ resume_after_s: n }) }
  const card = CARD_TEXT[data.runner.card ?? ""]
  return (
    <section aria-labelledby="beside" className="mt-4 border-t border-line pt-3">
      <h3 id="beside" className="font-semibold">While a pack is trained</h3>
      {card ? <Status tone="read" live className="mt-1 whitespace-normal">{card}</Status> : null}
      <div className="mt-2 grid gap-3 sm:grid-cols-2">
        <Field label={answer.label} hint={answer.help} error={refused.on_request}>
          {(c) => <Select {...c} value={now.on_request ?? ""} disabled={busy} onChange={(on_request) => void save({ on_request })} options={(answer.choices ?? []).map((x) => ({ value: x.value, title: x.label, about: x.help }))} />}
        </Field>
        <Field label={wait.label} hint={wait.help} error={refused.resume_after_s ?? (wrong ? `A whole number from ${wait.min} to ${wait.max}` : undefined)}>
          {(c) => <Input {...c} inputMode="numeric" className="num w-24" value={seconds} disabled={busy} onChange={(e) => setSeconds(e.target.value)} onBlur={saveSeconds} onKeyDown={(e) => { if (e.key === "Enter") saveSeconds() }} />}
        </Field>
        {night && now.night_cards !== undefined ? (
          <Field label={night.label} hint={night.help} error={refused.night_cards} className="sm:col-span-2">
            {(c) => <Select {...c} value={now.night_cards ?? ""} disabled={busy} onChange={(night_cards) => void save({ night_cards })} options={(night.choices ?? []).map((x) => ({ value: x.value, title: x.label, about: x.help }))} />}
          </Field>
        ) : null}
      </div>
      <p className="mt-2 text-sm text-pretty text-fg-3">For knowledge packs only. LoRA training always has both cards.</p>
    </section>
  )
}
