import { useEffect } from "react"
import { useSearchParams } from "react-router"
import { IconPlus } from "@tabler/icons-react"

import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { Side, Way } from "./cockpit"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { startOver, useChat } from "./store"

export default function ChatPage() {
  const [params, setParams] = useSearchParams(), empty = useChat((s) => !s.messages.length), busy = useChat((s) => s.busy)
  const wide = useMediaQuery("(min-width: 80rem)")
  useEffect(() => {
    if (params.get("new") !== "1") return
    startOver()
    setParams({}, { replace: true })
  }, [params, setParams])
  return (
    <Page title="Chat" fill actions={<Button size="sm" onClick={startOver} disabled={empty}><IconPlus />New chat</Button>}>
      {/* nothing moves behind the text: the 3D picture is away on this page, the flat one stands in the panel at the right */}
      <div data-stage="off" className="flex h-full min-h-0 gap-6">
        <div className="flex min-w-0 flex-1 flex-col">
          <Conversation />
          <div className="mx-auto w-full max-w-184">
            {busy && !wide ? <div className="arrive px-1 pb-2.5"><Way strip /></div> : null}
            <Composer />
          </div>
        </div>
        {wide ? <Side /> : null}
      </div>
    </Page>
  )
}
