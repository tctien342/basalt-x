import { NavLink, useParams } from "react-router"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Glider, Swap } from "@/components/motion"
import { Empty } from "@/components/ui/panel"
import BenchmarkView from "./benchmark"
import ControlView from "./control"
import LogView from "./log"
import ProfileView from "./profile"
import SettingsView from "./settings"

const VIEWS = [
  { section: "", label: "Control", view: ControlView },
  { section: "settings", label: "Settings", view: SettingsView },
  { section: "benchmark", label: "Benchmark", view: BenchmarkView },
  { section: "profile", label: "Profile", view: ProfileView },
  { section: "log", label: "Log", view: LogView },
]

export default function EnginePage() {
  const { section = "" } = useParams(), { frame, live } = useEngine()
  const here = VIEWS.find((v) => v.section === section), View = here?.view
  return (
    <Page title="Engine" fill={section === "log"} note={frame && !live ? "Connection lost, showing the last readings" : undefined} actions={<Views at={section} />}>
      {View ? <Swap id={section} order={VIEWS.indexOf(here!)} className={cn(section === "log" && "h-full min-h-0")}><View /></Swap> : <Empty title="There is no view here">Pick Control, Settings, Benchmark, Profile or Log.</Empty>}
    </Page>
  )
}

/** Looks like the kit's Segmented, but each view is a link so that it has its own address. */
function Views({ at }: { at: string }) {
  return (
    <nav aria-label="Engine views" className="relative inline-flex gap-0.5 rounded-md bg-raised p-0.5 max-sm:w-[calc(100vw-2rem)]">
      <Glider className="rounded-sm bg-surface shadow-[0_0_0_1px_var(--line-strong)]" />
      {VIEWS.map((v) => (
        <NavLink key={v.section} to={v.section ? `/engine/${v.section}` : "/engine"} end data-on={v.section === at ? "" : undefined}
          className={({ isActive }) => cn("relative flex h-8 items-center justify-center rounded-sm px-3 text-sm font-medium transition-colors max-sm:flex-1 max-sm:px-1", isActive ? "text-fg" : "text-fg-2 hover:text-fg")}>
          {v.label}
        </NavLink>
      ))}
    </nav>
  )
}
