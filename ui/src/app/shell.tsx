import { useEffect, useRef, useState } from "react"
import { NavLink, Outlet, useLocation } from "react-router"
import { IconLayoutSidebarLeftCollapse, IconLayoutSidebarLeftExpand, IconSearch } from "@tabler/icons-react"
import { cn } from "cn"

import { Glider } from "@/components/motion"
import { watchHidden } from "@/components/motion/clock"
import { DOTS, Status } from "@/components/ui/badge"
import { IconButton } from "@/components/ui/button"
import { Toaster } from "@/components/ui/toast"
import { Tip, TooltipProvider } from "@/components/ui/tooltip"
import { fixed } from "@/lib/format"
import { QuickChat } from "@/features/chat/quick"
import { getSidebar, setSidebar } from "@/lib/storage"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { watchSystemTheme } from "@/lib/theme"
import { perf } from "@/lib/perf"
import { Backdrop } from "@/scene/backdrop"
import { EngineProvider, engineState, useEngine } from "./engine"
import { LockScreen } from "./lock"
import { Palette } from "./palette"
import { PerfPanel } from "./perf-panel"
import { NAV } from "./routes"
import { ThemeButton } from "./theme"

export function Shell() {
  return <TooltipProvider delayDuration={350}><EngineProvider><Frame /></EngineProvider></TooltipProvider>
}

/** Basalt columns seen from above. */
function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className={className}>
      <path d="M12 1.8 16.4 4.3v5L12 11.8 7.6 9.3v-5Z" fill="var(--ember)" />
      <path d="M7 10.4l4.4 2.5v5L7 20.4l-4.4-2.5v-5Z" fill="currentColor" opacity=".85" />
      <path d="M17 10.4l4.4 2.5v5L17 20.4l-4.4-2.5v-5Z" fill="currentColor" opacity=".45" />
    </svg>
  )
}

const isAt = (to: string, path: string) => (to === "/" ? path === "/" : path === to || path.startsWith(`${to}/`))

function Frame() {
  const [palette, setPalette] = useState(false), { pathname } = useLocation(), engine = useEngine()
  useEffect(watchSystemTheme, [])
  useEffect(watchHidden, [])
  const here = NAV.find((n) => isAt(n.to, pathname)), state = engineState(engine), rate = engine.frame?.live.state === "generating" ? engine.frame.live.tok_s : null
  useEffect(() => { document.title = here ? `${here.label} · Basalt-X` : "Basalt-X" }, [here])
  const roomy = useMediaQuery("(min-width: 80rem)"), [chosen, setChosen] = useState(getSidebar), open = chosen ?? roomy
  const toggle = () => { setChosen(!open); setSidebar(!open) }
  const active = engine.frame?.live.slots?.active ?? 0
  // the pages do not all fit into the bar of a phone: the one that is open is brought into sight
  const bar = useRef<HTMLElement>(null)
  useEffect(() => { bar.current?.querySelector("[data-on]")?.scrollIntoView({ inline: "center", block: "nearest" }) }, [here])

  return (
    <>
    <div className="relative isolate flex h-dvh flex-col md:flex-row">
      <Backdrop />
      <a href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus() }} className="sr-only focus:not-sr-only focus:absolute focus:z-60 focus:m-2 focus:rounded-md focus:bg-solid focus:px-3 focus:py-2 focus:text-on-solid">Skip to content</a>

      <aside className={cn("hud m-4 mr-0 hidden shrink-0 flex-col overflow-hidden transition-[width] duration-200 md:flex", open ? "w-52" : "w-15")}>
        <div className={cn("flex items-center gap-2.5 py-3", open ? "h-14 pr-2.5 pl-4" : "flex-col gap-1.5 px-2.5")}><Mark className="size-6 shrink-0" />{open ? <span className="flex-1 text-lg font-semibold tracking-tight">Basalt-X</span> : null}<IconButton label={open ? "Collapse the menu" : "Expand the menu"} aria-expanded={open} onClick={toggle}>{open ? <IconLayoutSidebarLeftCollapse /> : <IconLayoutSidebarLeftExpand />}</IconButton></div>
        <nav aria-label="Pages" className="relative flex flex-1 flex-col gap-0.5 px-2.5">
          <Glider className="rounded-md bg-raised/80 before:absolute before:inset-y-1.5 before:left-0 before:w-0.5 before:bg-ember" />
          {NAV.map((n) => {
            const on = n === here
            return (
              <NavLink key={n.to} to={n.to} data-on={on ? "" : undefined} aria-label={n.label} title={open ? undefined : n.label}
                className={cn("relative flex h-9 items-center gap-3 rounded-md px-2.5 font-medium transition-colors [&_svg]:size-5 [&_svg]:shrink-0", on ? "text-fg" : "text-fg-2 hover:bg-hover hover:text-fg")}>
                {n.icon}{open ? <span className="flex-1">{n.label}</span> : null}
                {n.to === "/requests" && active ? <span className={cn("num text-ember", open ? "text-sm" : "absolute top-0 right-0.5 text-xs font-semibold")} aria-label={`${active} running`}>{active}</span> : null}
              </NavLink>
            )
          })}
        </nav>
        <div className="border-t border-line p-2.5">
          <Tip side="right" label={`${state.word}${state.detail ? `\n${state.detail}` : ""}`}>
            <NavLink to="/engine" aria-label={`Engine: ${state.word}. ${state.detail}`} className={cn("flex min-h-11 items-center rounded-md py-1.5 hover:bg-hover", open ? "px-2.5" : "flex-col justify-center gap-0.5")}>
              {open ? null : <><i aria-hidden="true" className={cn("size-2.5 rounded-full", DOTS[state.tone], state.busy && "ping")} />{rate != null ? <span className="num text-xs text-fg-2" aria-hidden="true">{fixed(rate, 0)}</span> : null}</>}
              <span className={open ? "min-w-0 flex-1" : "hidden"}>
                <span className="flex items-center justify-between gap-2"><Status tone={state.tone} live={state.busy} className="font-medium">{state.word}</Status>{rate != null ? <span className="num text-sm text-fg-2">{fixed(rate, 0)} tok/s</span> : null}</span>
                <span className="block truncate pl-4 text-sm text-fg-3">{state.detail}</span>
              </span>
            </NavLink>
          </Tip>
          <div className={cn("mt-1 flex items-center gap-0.5", !open && "flex-col")}>
            {open ? <button type="button" onClick={() => setPalette(true)} className="flex h-9 flex-1 items-center gap-2 rounded-md px-2.5 text-fg-3 hover:bg-hover hover:text-fg"><IconSearch className="size-4.5" />Go to<kbd className="ml-auto font-sans text-xs">Ctrl K</kbd></button>
              : <IconButton label="Go to (Ctrl K)" onClick={() => setPalette(true)}><IconSearch /></IconButton>}
            <ThemeButton />
          </div>
        </div>
      </aside>

      <header className="flex h-13 shrink-0 items-center gap-2.5 border-b border-line bg-bg/70 px-4 md:hidden">
        <Mark className="size-6" /><span className="text-lg font-semibold">Basalt-X</span>
        <span className="ml-auto text-sm text-fg-2"><Status tone={state.tone} live={state.busy}>{state.word}</Status></span>
        <IconButton label="Go to" onClick={() => setPalette(true)}><IconSearch /></IconButton><ThemeButton />
      </header>

      <main id="main" tabIndex={-1} className="relative min-h-0 min-w-0 flex-1 overflow-y-auto outline-none"><Outlet /></main>

      <nav ref={bar} aria-label="Pages" className="relative flex shrink-0 overflow-x-auto border-t border-line bg-surface/95 pb-[env(safe-area-inset-bottom)] [scrollbar-width:none] md:hidden">
        <Glider className="before:absolute before:inset-x-4 before:top-0 before:h-0.5 before:bg-ember" />
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} data-on={n === here ? "" : undefined} className={cn("flex h-14 min-w-14 flex-auto flex-col items-center justify-center gap-0.5 px-1.5 text-xs [&_svg]:size-5.5", n === here ? "font-medium text-fg [&_svg]:text-ember" : "text-fg-3")}>{n.icon}{n.short ?? n.label}</NavLink>
        ))}
      </nav>

      <Palette open={palette} onOpenChange={setPalette} />
      <LockScreen />
      <Toaster />
    </div>
    {/* not in the box above: it has to stand over a dialog that leaves it usable */}
    <QuickChat />
    {perf.on ? <PerfPanel /> : null}
    </>
  )
}
