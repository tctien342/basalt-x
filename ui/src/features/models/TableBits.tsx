import { useState } from "react"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Segmented } from "@/components/ui/segmented"
import { bytes } from "@/lib/format"
import { bitsOf, bitsSizes, errorText, isRunning, percentText, type Adapter, type Bits, type Operation } from "./domain"

export const BITS_SENTENCE = "8-bit takes about half the memory; answers can differ slightly."
const OPTIONS = [{ value: "16", label: "16-bit" }, { value: "8", label: "8-bit" }] as const

export function BitsChoice({ value, onChange }: { value: Bits; onChange(v: Bits): void }) {
  return <Segmented<Bits> label="Table bits" value={value} onChange={onChange} options={OPTIONS} />
}

/** 16 or 8 bits for one adapter. The engine converts and tests the new file while the old one serves, so this stays open to
 *  show how that goes; closing it stops nothing. */
export function TableBits({ a, operation, onClose, onStarted }: { a: Adapter; operation: Operation | null; onClose(): void; onStarted(): void }) {
  const has = bitsOf(a), size = bitsSizes(a)
  const [picked, setPicked] = useState<Bits | null>(null), [sent, setSent] = useState<number | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState("")
  const choice = picked ?? has, running = isRunning(operation), other = has === "8" ? "16" : "8"
  // the conversion of this adapter that is under way, or the one started here
  const op = operation?.kind === "convert" && operation.adapter === a.id && (operation.state === "running" || operation.id === sent) ? operation : null

  const save = async () => {
    setBusy(true); setError("")
    try {
      const got = await api.lora.adapter(a.id, "set", { bits: Number(choice) })
      setSent((got.operation as { id?: number } | undefined)?.id ?? null)
      onStarted()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title={`16-bit or 8-bit for ${a.id}`} description={BITS_SENTENCE}
      footer={<>
        <Button onClick={onClose} disabled={busy}>{op || sent !== null ? "Close" : "Cancel"}</Button>
        <Button variant="primary" disabled={busy || running || choice === has} onClick={() => void save()}>Switch to {other}-bit</Button>
      </>}>
      <BitsChoice value={choice} onChange={(v) => { setPicked(v); setSent(null) }} />
      <dl className="num mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        {OPTIONS.map(({ value, label }) => (
          <div key={value} className="contents">
            <dt className="text-fg-3">{label}</dt>
            <dd>{size ? `${value === has || size.exact ? "" : "about "}${bytes(size[value])} on card 0` : "–"}{value === has ? <span className="text-fg-3">, as it is now</span> : null}</dd>
          </div>
        ))}
      </dl>
      {a.q8_error ? <p className="mt-2 text-sm text-fg-3">The 8-bit tables differ from the 16-bit ones by {percentText(a.q8_error.median)} in the typical module, {percentText(a.q8_error.max)} at most.</p> : null}
      {choice !== has && !op ? <p className="mt-2 text-sm text-fg-3">Its files are converted and tested before any alias uses them. Running requests finish on the old one.</p> : null}
      {op ? (
        <div aria-live="polite" className="mt-3 text-sm">
          {op.state === "failed" ? <p role="alert" className="text-err [overflow-wrap:anywhere]">Could not switch, so it stays {has}-bit. {op.error}</p>
            : op.state === "done" ? <Status tone="ok">Now {has}-bit</Status>
              : <Status tone="read" live>Running: {op.step}</Status>}
        </div>
      ) : running ? <p className="mt-2 text-sm text-warn">Another operation is running. Switch when it ends.</p>
        : a.bits_error ? <p className="mt-2 text-sm text-err [overflow-wrap:anywhere]">The last {a.bits_error}</p> : null}
      {error ? <p role="alert" className="mt-2 text-sm text-err [overflow-wrap:anywhere]">{error}</p> : null}
    </Modal>
  )
}
