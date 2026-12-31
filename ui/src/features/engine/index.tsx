import type { ReactNode } from "react"
import { useParams } from "react-router"

import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Empty } from "@/components/ui/panel"
import CacheView from "@/features/cache"
import BenchmarkView from "./benchmark"
import ControlView from "./control"
import LogView from "./log"
import ProfileView from "./profile"
import SettingsView from "./settings"

const VIEWS: Record<string, () => ReactNode> = { "": ControlView, settings: SettingsView, cache: CacheView, benchmark: BenchmarkView, profile: ProfileView, log: LogView }

export default function EnginePage() {
  const { section = "" } = useParams(), { frame, live } = useEngine(), View = VIEWS[section]
  return (
    <Page title="Engine" fill={section === "log"} note={frame && !live ? "Connection lost, showing the last readings" : undefined}>
      {View ? <View /> : <Empty title="There is no view here">Pick Control, Settings, Cache, Benchmark, Profile or Log.</Empty>}
    </Page>
  )
}
