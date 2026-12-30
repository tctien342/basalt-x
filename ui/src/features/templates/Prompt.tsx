/** The prompt that comes out: turn by turn, each piece in the colour of what it is. A press on a piece goes to the line that wrote it. */
import { memo, useEffect, useRef, type CSSProperties, type KeyboardEvent } from "react"
import { cn } from "cn"

import { PART, type PartKind, type Rendered } from "./domain"
import { turns, visible, type Piece } from "./turns"

/** Each with its name beside it; what a tool gave back has the colour of the call and a dashed line. */
export const COLOR: Record<PartKind, string> = { user: "var(--p0)", assistant: "var(--p1)", thinking: "var(--p2)", tool_call: "var(--p3)", tool_result: "var(--p3)", system: "var(--p4)", tools: "var(--p5)", generation: "var(--ember)", marker: "var(--fg-3)", other: "var(--line-strong)" }

/** `line`: that of the cursor in the editor; its pieces stand out. `show` counts up when they are to be scrolled to. */
export const Prompt = memo(function Prompt({ got, spaces, line, show, goTo }: { got: Rendered; spaces: boolean; line: number | null; show: number; goTo(line: number): void }) {
  const box = useRef<HTMLDivElement>(null), list = turns(got.prompt, got.segments), first = list[0]?.pieces.find((p) => p.line)
  useEffect(() => { if (show) box.current?.querySelector("[data-here]")?.scrollIntoView({ block: "center" }) }, [show])
  // one stop for the Tab key; the arrows go from piece to piece
  const move = (e: KeyboardEvent) => {
    const step = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? -1 : 0, all = [...box.current!.querySelectorAll<HTMLElement>("[data-line]")], at = all.indexOf(document.activeElement as HTMLElement)
    if (at < 0) return
    if (step) { e.preventDefault(); all[Math.max(0, Math.min(all.length - 1, at + step))].focus() }
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); goTo(Number(all[at].dataset.line)) }
  }
  const kinds = (Object.keys(PART) as PartKind[]).filter((k) => k !== "marker" && list.some((t) => t.pieces.some((p) => p.kind === k && p.text.trim())))
  return (
    <>
    <ul aria-label="Colours" className="mb-3 flex flex-wrap gap-x-3 gap-y-1 text-xs text-fg-2">
      {kinds.map((k) => <li key={k} className="flex items-center gap-1.5"><i aria-hidden="true" style={{ "--c": COLOR[k] } as CSSProperties} className={cn("size-2.5 rounded-xs border border-(--c)", k === "tool_result" ? "border-dashed" : "bg-(--c)")} />{PART[k]}</li>)}
    </ul>
    <div ref={box} role="group" aria-label="The prompt, piece by piece. Arrow keys go from one to the next, Enter to its line." onKeyDown={move} className="flex flex-col gap-1.5">
      {list.map((t, i) => (
        <section key={i} aria-label={title(t.kind, t.message)} style={{ "--c": COLOR[t.kind] } as CSSProperties} className={cn("border-l-2 border-(--c) pl-3 [content-visibility:auto] [contain-intrinsic-size:auto_6rem]", t.kind === "tool_result" && "border-dashed")}>
          <h4 className="text-xs text-fg-3">{title(t.kind, t.message)}</h4>
          <div className="font-mono text-sm leading-6 whitespace-pre-wrap [overflow-wrap:anywhere]">
            {t.pieces.map((p, k) => <PieceView key={k} p={p} spaces={spaces} here={line !== null && p.line === line} stop={p === first} goTo={goTo} />)}
          </div>
        </section>
      ))}
    </div>
    </>
  )
})
const title = (kind: PartKind, message: number | null) => (message === null ? PART[kind] : `${message + 1}. ${PART[kind]}`)

function PieceView({ p, spaces, here, stop, goTo }: { p: Piece; spaces: boolean; here: boolean; stop: boolean; goTo(line: number): void }) {
  const text = spaces ? visible(p.text) : p.text
  const look = cn("rounded-xs", p.kind === "marker" ? "font-semibold text-fg shadow-[inset_0_0_0_1px_var(--line-strong)]" : p.kind === "generation" ? "text-ember" : "bg-[color-mix(in_oklab,var(--c)_14%,transparent)] text-fg-2", here && "bg-[color-mix(in_oklab,var(--ember)_32%,transparent)]")
  if (!p.line) return <span className={look} title={PART[p.kind]}>{text}</span>
  return <span role="button" tabIndex={stop ? 0 : -1} data-line={p.line} data-here={here ? "" : undefined} aria-label={`${PART[p.kind]}, line ${p.line}: ${p.text.trim().slice(0, 80) || "a line end"}`} title={`${PART[p.kind]}, from line ${p.line}`} style={{ "--c": COLOR[p.kind] } as CSSProperties}
    className={cn(look, "cursor-pointer hover:bg-hover")} onClick={() => { if (!window.getSelection()?.toString()) goTo(p.line!) }}>{text}</span>
}
