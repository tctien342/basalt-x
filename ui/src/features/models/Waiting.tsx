import { IconStack2 } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import type { UsePollResult } from "@/lib/usePoll"
import { errorText, isMissing } from "./domain"

/** Before the first reading: loading, no library on this model, or why it failed. */
export function Waiting({ feed }: { feed: UsePollResult<unknown> }) {
  if (isMissing(feed.error)) return <Panel><Empty icon={<IconStack2 />} title="This model has no library">Its entry in the server configuration names no alias, adapter or skill library.</Empty></Panel>
  if (feed.error) return <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load: {errorText(feed.error)}</ErrorNote>
  return (
    <div className="grid gap-4" aria-busy="true">
      <p className="text-sm text-fg-3">Reading the library. A busy engine can take half a minute to answer.</p>
      <Skeleton className="h-9 max-w-96" /><Skeleton className="h-96" />
    </div>
  )
}
