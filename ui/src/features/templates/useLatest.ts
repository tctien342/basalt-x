import { useEffect, useRef, useState } from "react"

import { latest, type Latest } from "./latest"

export interface Answer<A> { /** The last good answer, also while a newer question is on its way. */ value: A | null; /** The question it belongs to. */ of: string; error: unknown; busy: boolean }
/** The answer to `question`, asked again when that changes; null asks nothing and keeps what there is. `typed`: the part of it that is typed, which waits for a pause; any other change is asked at once. */
export function useLatest<A>(question: string | null, run: (question: string, signal: AbortSignal) => Promise<A>, typed: string | null = question, ms = 450): Answer<A> {
  const [at, setAt] = useState<Answer<A>>({ value: null, of: "", error: null, busy: false }), asker = useRef<Latest<string> | null>(null), latestRun = useRef(run), was = useRef<string | null>(null)
  useEffect(() => { latestRun.current = run })
  useEffect(() => {
    asker.current = latest<string, A>((q, signal) => latestRun.current(q, signal), {
      asking: () => setAt((a) => ({ ...a, busy: true })),
      got: (of, value) => setAt({ value, of, error: null, busy: false }),
      failed: (of, error) => setAt((a) => ({ ...a, of, error, busy: false })),
    }, ms)
    was.current = null
    return () => asker.current?.stop()
  }, [ms])
  useEffect(() => {
    if (question === null) return
    const pause = was.current !== null && was.current !== typed
    was.current = typed
    if (pause) asker.current!.ask(question)
    else asker.current!.now(question)
  }, [question, typed])
  return at
}
