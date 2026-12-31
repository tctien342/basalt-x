/** That a view shows what the engine said a while ago: it answers only between two parts of a long prompt. Nothing while its answer is of now. */
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"

/** `s`: `as_of_s` of the server's reply. */
export function AsOf({ s, className }: { s?: number; className?: string }) {
  return s ? <Words s={s} className={className} /> : null
}

function Words({ s, className }: { s: number; className?: string }) {
  const now = useNow()
  return <p className={`num text-sm text-fg-3 ${className ?? ""}`}>As of {ago(now - s, now)}. The engine is reading a long prompt and answers after the part it is at.</p>
}
