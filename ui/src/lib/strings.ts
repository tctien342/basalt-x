// English-first strings (plan Global Constraints): every string lives under a
// BTI18N key name so Task 10 ports the 7 dictionaries without touching a
// component. Key names follow serve/web/i18n-*.js where the vanilla app had
// one ("ui.offline", "topbar.menu"-style); new shell keys use the same dotted
// convention and get folded into the dictionaries later.
const STRINGS = {
  "app.wordmark": "Basalt-X",
  "app.home": "BASALT-X home",

  "shell.sections": "Sections",
  "shell.menu": "Menu",
  "shell.tab.overview": "Overview",
  "shell.tab.monitor": "API Monitor",
  "shell.tab.notes": "Notes",
  "shell.tab.lora": "LoRA",
  "shell.tab.aliases": "Aliases",
  "shell.tab.chat": "Chat",
  "shell.status.label": "Engine status",

  "ui.offline": "Offline",
  "ui.connecting": "Connecting",
  "ui.loaded": "Loaded",
  "ui.failed": "Failed",

  "theme.switch": "Theme: {choice}. Switch to {next}",

  "palette.open": "Command palette (Ctrl+K)",
  "palette.title": "Command palette",
  "palette.description": "Jump to a tab, switch theme, or run a flow",
  "palette.placeholder": "Jump to… or type a command",
  "palette.goTo": "Go to",
  "palette.goToTab": "Go to {tab}",
  "palette.flows": "Flows",
  "palette.themeGroup": "Theme",
  "palette.theme": "Switch theme: {from} → {to}",
  "palette.empty": "No matching command",
  "palette.kind.tab": "Tab",
  "palette.kind.theme": "Theme",
  "palette.kind.flow": "Flow",
  "palette.hint": "↑↓ navigate · ⏎ run · esc close (focus returns)",
  "palette.flow.bench": "Run bench — review fixtures first",
  "palette.flow.serveAlias": "Serve alias — review stack",

  "flow.bench.title": "Run bench",
  "flow.bench.body": "Review the four fixtures before the pass runs. The bench panel lands with the console-extras task.",
  "flow.serveAlias.title": "Serve alias",
  "flow.serveAlias.body": "Review the alias stack before serving. The alias editor lands with the LoRA + Aliases task.",

  "stub.inProgress": "In progress",
  "stub.caption": "Shell placeholder — the {tab} feature replaces this panel.",

  "notfound.title": "Not on the console",
  "notfound.body": "This page is not part of BASALT-X.",
  "notfound.home": "Back to Overview",

  "confirm.ok": "Confirm",
  "confirm.cancel": "Cancel",

  "info.details": "Details",
} as const satisfies Record<string, string>

export type StringKey = keyof typeof STRINGS

/** Interpolates {name} placeholders; every string stays lookupable by key. */
export function t(key: StringKey, vars?: Record<string, string | number>): string {
  let s: string = STRINGS[key]
  if (vars) {
    for (const [name, value] of Object.entries(vars)) s = s.replaceAll(`{${name}}`, String(value))
  }
  return s
}