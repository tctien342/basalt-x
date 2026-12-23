import { NavLink, useParams } from "react-router"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Empty } from "@/components/ui/panel"
import BenchmarkView from "./benchmark"
import ControlView from "./control"
import LogView from "./log"
import SettingsView from "./settings"

const VIEWS = [
  { section: "", label: "Control", view: ControlView },
  { section: "settings", label: "Settings", view: SettingsView },
  { section: "benchmark", label: "Benchmark", view: BenchmarkView },
  { section: "log", label: "Log", view: LogView },
]

export default function EnginePage() {
  const { section = "" } = useParams(), { frame, live } = useEngine()
  const here = VIEWS.find((v) => v.section === section), View = here?.view
  return (
    <Page title="Engine" fill={section === "log"} note={frame && !live ? "Connection lost, showing the last readings" : undefined} actions={<Views />}>
      {View ? <View /> : <Empty title="There is no view here">Pick Control, Settings, Benchmark or Log.</Empty>}
    </Page>
  )
}

/** Looks like the kit's Segmented, but each view is a link so that it has its own address. */
function Views() {
  return (
    <nav aria-label="Engine views" className="inline-flex gap-0.5 rounded-md bg-raised p-0.5">
      {VIEWS.map((v) => (
        <NavLink key={v.section} to={v.section ? `/engine/${v.section}` : "/engine"} end
          className={({ isActive }) => cn("flex h-8 items-center rounded-sm px-3 text-sm font-medium transition-colors", isActive ? "bg-surface text-fg shadow-[0_0_0_1px_var(--line-strong)]" : "text-fg-2 hover:text-fg")}>
          {v.label}
        </NavLink>
      ))}
    </nav>
  )
}
