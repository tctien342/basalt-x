/** The fields that the chat changed on this page, with a way to take the change or to undo it. */
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { errorText } from "@/features/models/domain"
import { int } from "@/lib/format"
import { keepMoved, undoMoved, useMoved, type OpenField, type Value } from "./open"

const say = (v: Value) => (v === null || v === "" ? "none" : typeof v === "number" ? int(v) : v)

export function MovedFields({ fields }: { fields: Record<string, OpenField> }) {
  const moved = useMoved(fields), [busy, setBusy] = useState(false), [error, setError] = useState("")
  if (!moved.length) return null
  const undo = async () => { setBusy(true); setError(""); try { await undoMoved(moved) } catch (e) { setError(errorText(e)) } finally { setBusy(false) } }
  return (
    <div role="status" className="flex flex-wrap items-center gap-2 rounded-md border border-line-strong bg-raised px-3 py-2 text-sm">
      <p className="num min-w-0 flex-1 basis-60 [overflow-wrap:anywhere]">The assistant changed {moved.map((m) => `${m.label} from ${say(m.from)} to ${say(m.to)}`).join(", ")}.</p>
      <Button type="button" size="sm" disabled={busy} onClick={keepMoved}>Accept</Button>
      <Button type="button" size="sm" disabled={busy} onClick={() => void undo()}>Undo</Button>
      {error ? <p role="alert" className="w-full text-err">{error}</p> : null}
    </div>
  )
}
