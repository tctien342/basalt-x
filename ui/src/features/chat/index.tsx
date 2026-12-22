import { useEffect } from "react"
import { useSearchParams } from "react-router"
import { IconPlus } from "@tabler/icons-react"

import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { startOver, useChat } from "./store"

export default function ChatPage() {
  const [params, setParams] = useSearchParams(), empty = useChat((s) => !s.messages.length)
  useEffect(() => {
    if (params.get("new") !== "1") return
    startOver()
    setParams({}, { replace: true })
  }, [params, setParams])
  return (
    <Page title="Chat" fill actions={<Button size="sm" onClick={startOver} disabled={empty}><IconPlus />New chat</Button>}>
      <div className="flex h-full min-h-0 flex-col">
        <Conversation />
        <div className="mx-auto w-full max-w-184"><Composer /></div>
      </div>
    </Page>
  )
}
