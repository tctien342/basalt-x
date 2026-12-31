import { useEffect, useLayoutEffect, useRef } from "react"
import { useNavigate, useParams, useSearchParams } from "react-router"

import { Page } from "@/app/page"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { Side, Way } from "./cockpit"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { DropHere } from "./files"
import { NewChat, ThreadColumn, ThreadsButton } from "./thread-list"
import { threads, useChat, useThreads } from "./threads"

/** The address names the open chat, `/chat/<id>`; an empty one has none yet. Either side may change: the address (a link, Back) or the open chat (the list, New chat). */
function useAddress() {
  const { id = "" } = useParams(), [params] = useSearchParams(), navigate = useNavigate(), asksNew = params.get("new") === "1"
  const shown = useThreads((t) => (t.rows.some((r) => r.id === t.current) ? t.current : "")), was = useRef(""), going = useRef("")
  useEffect(() => {
    const to = (name: string, replace: boolean) => void navigate(name ? `/chat/${name}` : "/chat", { replace })
    if (asksNew) { threads.fresh(); return to("", true) }
    const news = id !== was.current
    was.current = id
    if (news && id && id !== threads.get().current) {
      going.current = id
      void threads.go(id).then(() => {
        if (going.current !== id) return
        going.current = ""
        const { current, rows } = threads.get()
        if (current !== id) to(rows.some((r) => r.id === current) ? current : "", true)
      })
    } else if (id !== shown && !going.current) to(shown, !id)
  }, [id, shown, asksNew, navigate])
  // the page is gone: what still opens must not call the user back
  useEffect(() => () => { going.current = "" }, [])
}

export default function ChatPage() {
  const current = useThreads((t) => t.current), busy = useChat((s) => s.busy)
  const wide = useMediaQuery("(min-width: 80rem)"), widest = useMediaQuery("(min-width: 100rem)")
  useAddress()
  // nothing moves behind the text: the 3D picture is away on this page, the flat one stands in the panel at the right. Only while it is shown: the page stays in the document
  const plain = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => { const box = plain.current!; box.dataset.stage = "off"; return () => { delete box.dataset.stage } }, [])
  return (
    <Page title="Chat" fill actions={<>{widest ? null : <ThreadsButton />}<NewChat /></>}>
      <div ref={plain} className="flex h-full min-h-0 gap-6">
        {widest ? <ThreadColumn /> : null}
        <div key={current} className="relative flex min-w-0 flex-1 flex-col">
          <Conversation />
          <div className="mx-auto w-full max-w-184">
            {busy && !wide ? <div className="arrive px-1 pb-2.5"><Way strip /></div> : null}
            <Composer />
          </div>
          <DropHere />
        </div>
        {wide ? <Side /> : null}
      </div>
    </Page>
  )
}
