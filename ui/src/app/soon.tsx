import { IconTools } from "@tabler/icons-react"

import { Empty } from "@/components/ui/panel"
import { Page } from "./page"

/** A page still being rebuilt. */
export function Soon({ title }: { title: string }) {
  return <Page title={title}><Empty icon={<IconTools />} title="Being rebuilt">This page is not ready yet.</Empty></Page>
}
