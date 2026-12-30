/** The lines in which two texts differ, with a few of the same around them. */
import { Lines } from "@/features/script/Code"
import { diffLines, type Line } from "@/features/script/domain"

const NEAR = 3
/** Long stretches that are the same become one line that says so. */
export function shortened(lines: readonly Line[], near = NEAR): Line[] {
  const out: Line[] = []
  for (let i = 0; i < lines.length;) {
    if (lines[i].mark !== " ") { out.push(lines[i++]); continue }
    let to = i
    while (to < lines.length && lines[to].mark === " ") to++
    const head = i ? near : 0, tail = to < lines.length ? near : 0, hidden = to - i - head - tail
    if (hidden < 2) out.push(...lines.slice(i, to))
    else out.push(...lines.slice(i, i + head), { mark: " ", text: `… ${hidden} lines are the same` }, ...lines.slice(to - tail, to))
    i = to
  }
  return out
}
export function Diff({ from, to, label }: { from: string; to: string; label: string }) {
  if (from === to) return <p className="text-sm text-fg-3">There is no difference.</p>
  const lines = diffLines(from, to), gone = lines.filter((l) => l.mark === "-").length, come = lines.filter((l) => l.mark === "+").length
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <p className="num text-sm text-fg-3"><span className="text-ok">+ {come}</span> <span className="ml-1 text-err">- {gone}</span> {gone + come === 1 ? "line" : "lines"}</p>
      <Lines label={label} lines={shortened(lines)} />
    </div>
  )
}
