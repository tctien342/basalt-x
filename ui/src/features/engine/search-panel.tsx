/** The address the chat's agent searches the web with, its token and its sources (serve/web_tools.py). The token is written here and never shown. */
import { useState, type FormEvent } from "react"

import { api, ApiError } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

interface Search { url: string; token: { set: boolean; hint: string | null }; sources: string[]; tested: number }
interface Tried { source: string | null; seconds: number; results: number; why: string | null }

export function WebSearch() {
  const feed = usePoll("web-search", async () => ((await api.webSearch.state()) as { search: Search | null }).search, { intervalMs: 60_000 })
  const [typed, setTyped] = useState<string | null>(null), [token, setToken] = useState(""), [busy, setBusy] = useState(""), [removing, setRemoving] = useState(false)
  const [error, setError] = useState(""), [wrong, setWrong] = useState<Record<string, string>>({}), [tried, setTried] = useState<Tried[]>([])
  if (feed.data === undefined) {
    return feed.error && !(feed.error instanceof ApiError && feed.error.status === 404)
      ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The web search could not be read: {message(feed.error)}</ErrorNote> : null
  }
  const now = feed.data, url = typed ?? now?.url ?? ""
  const run = async (what: string, go: () => Promise<unknown>, said: string) => {
    setBusy(what); setError(""); setWrong({}); setTried([])
    try {
      const got = (await go()) as { tried?: Tried[] }
      setTried(got.tried ?? []); setTyped(null); setToken(""); toast(said); feed.refresh()
    } catch (e) {
      const fields = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      if (fields) setWrong(fields)
      else setError(message(e))
    } finally { setBusy("") }
  }
  const save = (e: FormEvent) => {
    e.preventDefault()
    if (url.trim()) void run("save", () => api.webSearch.save({ url: url.trim(), ...(token.trim() ? { token: token.trim() } : {}) }), "Saved the web search")
  }
  const silent = tried.filter((t) => t.why)
  return (
    <section aria-label="Web search" className="mt-4 min-w-0 border-t border-line pt-3">
      <h4 className="font-medium">Web search for the chat</h4>
      <p className="text-sm text-pretty text-fg-3">Without an address the chat can read web pages you name, but not search. What it searches for leaves your network: it goes to this address and from there to a search engine.</p>
      <div className="mt-2 flex flex-col gap-3">
        <div role="status">
          <Status tone={now ? "ok" : "neutral"} className="whitespace-normal [overflow-wrap:anywhere]">
            {now ? `Set${now.token.set ? `, token ends in ${now.token.hint}` : ", without a token"}, tested ${new Date(now.tested * 1000).toLocaleString()}` : "No search address set"}
          </Status>
          {now?.sources.length ? <p className="text-sm text-pretty text-fg-3">The chat can choose: {now.sources.join(", ")}. The first is used when it names none.</p> : null}
          {silent.length ? <p className="text-sm text-pretty text-fg-3">Not offered, as they gave an error: {silent.map((t) => t.source).join(", ")}.</p> : null}
        </div>
        <form onSubmit={save} className="flex flex-col gap-3">
          <div className="flex flex-wrap items-start gap-2">
          <Field label="Search address" error={wrong.url} hint="Such as https://router.example/v1; searches go to /search below it." className="min-w-56 flex-1">
            {(c) => <Input {...c} spellCheck={false} value={url} onChange={(e) => setTyped(e.target.value)} />}
          </Field>
          <Field label="Search token" error={wrong.token} hint={now?.token.set && url === now.url ? "One is kept. Type another to replace it." : "Kept on the server in a private file and sent only to this address."} className="min-w-56 flex-1">
            {(c) => <Input {...c} type="password" autoComplete="new-password" spellCheck={false} className="font-mono text-sm" value={token} onChange={(e) => setToken(e.target.value)} />}
          </Field>
          </div>
          <div className="flex flex-wrap gap-2">
          <Button type="submit" size="sm" disabled={!url.trim() || !!busy || (url === now?.url && !token.trim())}>{busy === "save" ? "Asking every source…" : "Test and save"}</Button>
          {now ? <Button size="sm" disabled={!!busy} onClick={() => void run("test", () => api.webSearch.test(), "Tested the web search")}>{busy === "test" ? "Asking every source…" : "Test again"}</Button> : null}
          {now ? <Button size="sm" variant="ghost" disabled={!!busy} onClick={() => setRemoving(true)}>Remove search</Button> : null}
          </div>
        </form>
        <p className="text-sm text-pretty text-fg-3">A test asks each source of the address once, which can take half a minute and count against a paid source. Those that answer are offered to the chat.</p>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
      {removing ? <Confirm open onOpenChange={setRemoving} title="Remove the web search?" action="Remove search" description="Its address and token are forgotten. The chat can still read web pages you name."
        onConfirm={async () => { await api.webSearch.save({ url: null }); setTried([]); feed.refresh() }} /> : null}
    </section>
  )
}
