// The markdown surface for assistant text and reasoning: md.ts's createView
// keeps the blocks that did not change between two updates, so a streaming
// reply re-renders only its tail (the ≤50 ms streaming contract, DESIGN.md §8).
import { useEffect, useRef } from "react"

import { createView } from "@/lib/md"

export function MarkdownView({ text, className }: { text: string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    ref.current && createView(ref.current).update(text)
  }, [text])
  return <div ref={ref} className={className ? `md ${className}` : "md"} />
}
