import { useEffect, useRef, useState, type FormEvent } from "react"
import { IconPlayerStopFilled, IconSend2 } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Button } from "@/components/ui/button"
import { Input, Switch, Textarea } from "@/components/ui/fields"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { Markdown } from "./bits"
import { errorText } from "./domain"
import { streamReply, type Message, type Reply } from "./stream"

interface Side extends Reply { done: boolean; error?: string }
interface Turn { prompt: string; alias: Side; base?: Side }
const EMPTY: Side = { text: "", thinking: "", done: false }

/** Talk to the saved alias, beside the base model if wanted. Each side keeps its own conversation. */
export function TryIt({ name, base, note, disabled }: { name: string; base: string | null; note?: string; disabled?: string }) {
  const [turns, setTurns] = useState<Turn[]>([]), [input, setInput] = useState(""), [compare, setCompare] = useState(false), [temp, setTemp] = useState("0.7")
  const [prompts, setPrompts] = useState<string[]>([]), [asking, setAsking] = useState(false), [error, setError] = useState("")
  const ctl = useRef<AbortController | null>(null), history = useRef<{ alias: Message[]; base: Message[] }>({ alias: [], base: [] }), log = useRef<HTMLDivElement>(null)
  const busy = turns.some((t) => !t.alias.done || (t.base && !t.base.done))
  useEffect(() => () => ctl.current?.abort(), [])
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight }, [turns])

  const run = (prompt: string) => {
    const text = prompt.trim()
    if (!text || busy || disabled) return
    const both = compare && !!base && base !== name, at = turns.length, c = new AbortController(), temperature = Math.min(2, Math.max(0, Number.parseFloat(temp) || 0))
    ctl.current = c
    setInput(""); setError("")
    setTurns([...turns, { prompt: text, alias: EMPTY, base: both ? EMPTY : undefined }])
    const side = async (key: "alias" | "base", model: string) => {
      const put = (v: Side) => setTurns((all) => all.map((t, i) => (i === at ? { ...t, [key]: v } : t)))
      let got: Reply = EMPTY
      try {
        const user: Message = { role: "user", content: text }
        got = await streamReply(model, [...history.current[key], user], temperature, c.signal, (r) => { got = r; put({ ...r, done: false }) })
        history.current[key].push(user, { role: "assistant", content: got.text })
        put({ ...got, done: true })
      } catch (e) {
        put({ text: got.text, thinking: got.thinking, done: true, error: c.signal.aborted ? "Stopped." : errorText(e) })
      }
    }
    void side("alias", name)
    if (both) void side("base", base)
  }

  const generate = async () => {
    setAsking(true); setError("")
    try {
      const got = (await api.lora.testPrompts({ name, n: 5 })) as { prompts?: string[] }
      setPrompts(got.prompts ?? [])
      if (!got.prompts?.length) setError("No prompts came back. Try again.")
    } catch (e) {
      setError(errorText(e))
    } finally {
      setAsking(false)
    }
  }

  const clear = () => { ctl.current?.abort(); history.current = { alias: [], base: [] }; setTurns([]) }
  const submit = (e: FormEvent) => { e.preventDefault(); run(input) }

  return (
    <Panel title="Try it" note={disabled ? undefined : "Thinking off, up to 1,024 tokens"} actions={turns.length ? <Button variant="ghost" size="sm" onClick={clear}>Clear</Button> : null}
      className="max-h-full min-h-0" bodyClassName="flex flex-col gap-3">
      {disabled ? <p className="text-sm text-fg-3">{disabled}</p> : (
        <>
          {note ? <p className="text-sm text-warn">{note}</p> : null}
          {turns.length ? (
            <div ref={log} className="-mx-4 max-h-[50dvh] min-h-32 flex-1 divide-y divide-line overflow-y-auto border-y border-line lg:max-h-none" aria-live="polite">
              {turns.map((t, i) => (
                <div key={i} className="arrive flex flex-col gap-2 px-4 py-3">
                  <p className="self-end rounded-md bg-raised px-3 py-1.5 whitespace-pre-wrap [overflow-wrap:anywhere]">{t.prompt}</p>
                  <Answer who={t.base ? name : ""} side={t.alias} />
                  {t.base ? <Answer who={`Base (${base})`} side={t.base} /> : null}
                </div>
              ))}
            </div>
          ) : null}
          <form onSubmit={submit} className="flex flex-col gap-2">
            <Textarea aria-label="Prompt" placeholder="Ask this alias something" rows={3} value={input} onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); run(input) } }} />
            <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
              {base && base !== name ? <label className="flex items-center gap-2 text-sm"><Switch label="Compare with base" checked={compare} onCheckedChange={setCompare} />Compare with base</label> : null}
              <label className="flex items-center gap-2 text-sm text-fg-2">Temperature<Input type="number" min="0" max="2" step="0.1" value={temp} onChange={(e) => setTemp(e.target.value)} className="num h-7.5 w-18 px-2" /></label>
              <span className="ml-auto">
                {busy ? <Button size="sm" onClick={() => ctl.current?.abort()}><IconPlayerStopFilled />Stop</Button>
                  : <Button size="sm" type="submit" disabled={!input.trim()}><IconSend2 />Send</Button>}
              </span>
            </div>
          </form>
          <div className="flex flex-col gap-1.5">
            <Button variant="ghost" size="sm" className="self-start" disabled={asking} onClick={() => void generate()}>{asking ? "Asking…" : prompts.length ? "New test prompts" : "Suggest test prompts"}</Button>
            <WhoDoes jobs={["lora-tests"]} />
            {prompts.length ? (
              <ul className="stagger divide-y divide-line">
                {prompts.map((p, i) => <li key={i}><button type="button" disabled={busy} onClick={() => run(p)} className="w-full rounded-sm px-2 py-1.5 text-left text-sm text-fg-2 hover:bg-hover hover:text-fg disabled:opacity-45">{p}</button></li>)}
              </ul>
            ) : null}
          </div>
          {error ? <ErrorNote>{error}</ErrorNote> : null}
        </>
      )}
    </Panel>
  )
}

function Answer({ who, side }: { who: string; side: Side }) {
  return (
    <div className="min-w-0">
      {who ? <p className="mb-0.5 text-xs font-medium text-fg-3">{who}</p> : null}
      {side.thinking ? <details className="mb-1 text-sm text-fg-3"><summary>Thinking</summary><Markdown text={side.thinking} /></details> : null}
      <Markdown text={side.text} />
      {!side.done && !side.text ? <p className="pulse-dot text-sm text-ember">Waiting for the first words…</p> : null}
      {side.error ? <p className={cn("text-sm", side.error === "Stopped." ? "text-fg-3" : "text-err")}>{side.error}</p> : null}
    </div>
  )
}
