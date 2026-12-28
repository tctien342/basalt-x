import { useEffect } from "react"
import { useSearchParams } from "react-router"

import { Page } from "@/app/page"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { Side, Way } from "./cockpit"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { DropHere } from "./files"
import { NewChat, ThreadColumn, ThreadsButton } from "./thread-list"
import { threads, useChat, useThreads } from "./threads"

export default function ChatPage() {
  const [params, setParams] = useSearchParams(), current = useThreads((t) => t.current), busy = useChat((s) => s.busy)
  const wide = useMediaQuery("(min-width: 80rem)"), widest = useMediaQuery("(min-width: 100rem)")
  useEffect(() => {
    if (params.get("new") !== "1") return
    threads.fresh()
    setParams({}, { replace: true })
  }, [params, setParams])
  return (
    <Page title="Chat" fill actions={<>{widest ? null : <ThreadsButton />}<NewChat /></>}>
      {/* nothing moves behind the text: the 3D picture is away on this page, the flat one stands in the panel at the right */}
      <div data-stage="off" className="flex h-full min-h-0 gap-6">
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
