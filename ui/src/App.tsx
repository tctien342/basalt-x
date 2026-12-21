// Scaffold placeholder: proves the Tailwind 4 token pipeline and the glass
// recipe render end to end. The AppShell (TopBar, TabNav, router) replaces
// this in the Task 1 shell step — no shell/router work lives here yet.
export default function App() {
  return (
    <main className="min-h-dvh bg-bg p-4 font-sans text-fg">
      <div className="glass-panel mx-auto max-w-md p-4">
        <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-accent">
          BASALT-X
        </p>
        <p className="mt-2 text-sm text-fg-2">
          Javis scaffold — glass tokens active. Shell lands in the next task.
        </p>
        <p className="tnum mt-2 font-mono text-xs text-fg-3">
          dark default · theme-light variant · Geist self-hosted
        </p>
      </div>
    </main>
  )
}