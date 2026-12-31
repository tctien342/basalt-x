/** The sources, a view of the Knowledge page: the list, and one of them. */
import { useParams } from "react-router"

import { Page } from "@/app/page"
import { AddSource } from "./Add"
import { useOverview } from "./bits"
import { KnowledgeList } from "./List"
import { SourcePage } from "./Source"

export default function SourcesPage() {
  const { id } = useParams()
  return id ? <SourcePage key={id} id={id} /> : <Sources />
}

function Sources() {
  const { data } = useOverview()
  return <Page title="Sources" note="Documentation and files the server keeps up to date, for a model to look up or to learn" actions={<AddSource />} counts={{ "/knowledge": data?.sources?.length }}><KnowledgeList /></Page>
}
