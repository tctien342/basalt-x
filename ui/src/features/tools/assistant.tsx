/** The page's own way to its assistant: a question goes into the chat beside the page, and what comes of it is said here, so nobody has to open the chat. */
import { useRef, useState, useSyncExternalStore } from "react"
import { cn } from "cn"

import { engineState, useEngine } from "@/app/engine"
import { Button } from "@/components/ui/button"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { Orb } from "@/features/chat/orb"
import { chatStatus, ORB_WORDS, orbState, quickChat } from "@/features/chat/status"
import { Clamp } from "@/features/models/bits"

export interface Asked { text: string; running: boolean; said: string; failed: string }
/** The chat is loaded with the first question. */
const threads = async () => (await import("@/features/chat/threads")).threads

export function useAssistant() {
  const [asked, setAsked] = useState<Asked | null>(null), turn = useRef(0)
  const ask = async (text: string) => {
    const mine = ++turn.current, over = (got: Partial<Asked>) => { if (turn.current === mine) setAsked({ text, running: false, said: "", failed: "", ...got }) }
    setAsked({ text, running: true, said: "", failed: "" })
    try { over(await (await threads()).ask(text)) } catch (e) { over({ failed: (e as Error).message }) }
  }
  return { asked, ask, forget: () => { turn.current++; setAsked(null) }, stop: async () => (await threads()).chat().stop() }
}
/** The chat with the page's own conversation in it, to write to it by hand. */
export const openAssistant = async () => { (await threads()).choose(); quickChat.open() }

/** Why nobody would answer now, or "". Asleep is not away: a question wakes the engine. */
export function useAway(): string {
  const { frame, status } = useEngine()
  return status === "offline" || status === "locked" || (frame && frame.live.state === "unloaded") ? engineState({ frame, status }).word.toLowerCase() : ""
}

export const Says = ({ children }: { children: string }) => <Clamp>{children.replace(/\*\*|`/g, "")}</Clamp>
/** What the assistant does with a question of the page's: at work, waiting for a yes, or how it ended. `shown`: what it said stands with its change. */
export function AssistantLine({ asked, shown = false, again, stop, className }: { asked: Asked; shown?: boolean; again(): void; stop(): void; className?: string }) {
  const state = orbState(useSyncExternalStore(chatStatus.subscribe, chatStatus.get)), waits = state === "approval"
  if (!asked.running) return asked.failed ? <ErrorNote action={<Button size="sm" onClick={again}>Ask again</Button>}>The assistant did not finish: {asked.failed}</ErrorNote>
    : asked.said && !shown ? <Panel title="The assistant says" actions={<Button size="sm" onClick={quickChat.open}>Open chat</Button>}><Says>{asked.said}</Says></Panel> : null
  return (
    <div className={cn("arrive hud hud-solid flex min-h-13 flex-wrap items-center gap-x-3 gap-y-2 px-4 py-2", className)}>
      <Orb state={waits ? "approval" : state === "idle" || state === "done" || state === "failed" ? "reading" : state} size={26} />
      <p role="status" className="min-w-0 flex-1">{waits ? "The assistant needs your answer" : <>The assistant is working<span className="ml-2 text-sm text-fg-3">{ORB_WORDS[state === "idle" ? "reading" : state]}</span></>}</p>
      {waits ? <Button size="sm" variant="primary" onClick={quickChat.open}>Look at it</Button> : <Button size="sm" variant="ghost" onClick={quickChat.open}>Open chat</Button>}
      <Button size="sm" onClick={stop}>Stop</Button>
    </div>
  )
}
