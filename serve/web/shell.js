"use strict";
/* The shell: five tabs (Overview, API Monitor, Notes, LoRA, Aliases) in one page, deep-linkable as #overview / #monitor / #notes (the notes view owns what follows: #notes/<category>/<id>) / #lora / #aliases; the old
   paths (/, /api-monitor, /monitor.html, /notes) land on their tab. Also the light/dark theme switch. No data polling here:
   each tab's script asks basaltTab() and listens for "basalt:tab". */
const TABS = ["overview", "monitor", "notes", "lora", "aliases"];
const TITLES = { overview: "Overview", monitor: "API Monitor", notes: "Notes", lora: "LoRA", aliases: "Aliases" };
const ALIASES = { "api-monitor": "monitor", requests: "monitor", console: "overview" };

// the tab for a location: the hash wins, then the path's last segment, else Overview
function routeOf(pathname, hash) {
  const h = String(hash || "").replace(/^#\/?/, "").split("/")[0].toLowerCase();   // #notes/mistakes/3 is the notes tab
  const fromHash = ALIASES[h] || h;
  if (TABS.includes(fromHash)) return fromHash;
  const seg = String(pathname || "").replace(/\/+$/, "").split("/").pop().toLowerCase();
  if (seg === "api-monitor" || seg === "monitor.html") return "monitor";
  if (seg === "notes" || seg === "notes.html") return "notes";
  return "overview";
}
// the URL a tab link points at: the page root next to the current path (works behind a path prefix), plus the hash
function hrefOf(pathname, tab) {
  const p = String(pathname || "/");
  const seg = p.split("/").pop();
  const dir = ["api-monitor", "monitor.html", "notes", "notes.html", "index.html"].includes(seg) ? p.slice(0, p.length - seg.length) : p.endsWith("/") ? p : p + "/";
  return `${dir}#${tab}`;
}
// theme: the stored choice (auto / light / dark) and what it resolves to
const THEMES = ["auto", "light", "dark"];
const nextTheme = t => THEMES[(THEMES.indexOf(t) + 1) % THEMES.length];
const resolveTheme = (choice, prefersLight) => choice === "light" || choice === "dark" ? choice : prefersLight ? "light" : "dark";

if (typeof document !== "undefined" && document.querySelector(".shell-tabs")) {
  let current = null;
  const root = document.documentElement;
  const links = Array.from(document.querySelectorAll(".shell-tab"));
  const show = (tab, focus) => {
    if (tab === current) return;
    current = tab;
    root.dataset.tab = tab;
    for (const a of links) {
      const on = a.dataset.tab === tab;
      a.setAttribute("aria-selected", String(on)); a.tabIndex = on ? 0 : -1;
      if (on && focus) a.focus();
    }
    for (const v of document.querySelectorAll(".view")) v.classList.toggle("on", v.id === `view-${tab}`);
    document.title = `BASALT-X · ${TITLES[tab]}`;
    window.dispatchEvent(new CustomEvent("basalt:tab", { detail: tab }));
  };
  window.basaltTab = () => current;
  for (const a of links) {
    a.href = hrefOf(location.pathname, a.dataset.tab);
    a.addEventListener("click", e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;   // new tab / window: let the browser follow the link
      e.preventDefault();
      if (a.dataset.tab !== current) history.pushState(null, "", a.href);
      show(a.dataset.tab);
    });
    a.addEventListener("keydown", e => {
      const i = links.indexOf(a);
      const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: links.length - 1 }[e.key];
      if (j == null) return;
      e.preventDefault();
      const t = links[(j + links.length) % links.length];
      history.pushState(null, "", t.href); show(t.dataset.tab, true);
    });
  }
  const sync = () => show(routeOf(location.pathname, location.hash));
  window.addEventListener("popstate", sync);
  window.addEventListener("hashchange", sync);
  sync();

  // theme
  const media = matchMedia("(prefers-color-scheme: light)");
  const btn = document.getElementById("theme");
  let choice = "auto";
  try { choice = THEMES.includes(localStorage.getItem("basalt.theme")) ? localStorage.getItem("basalt.theme") : "auto"; } catch (e) { /* restricted storage */ }
  const applyTheme = () => {
    const t = resolveTheme(choice, media.matches);
    if (root.dataset.theme !== t) { root.dataset.theme = t; window.dispatchEvent(new CustomEvent("basalt:theme", { detail: t })); }
    if (btn) {
      btn.dataset.choice = choice;
      const label = `Theme: ${choice === "auto" ? `auto (${t})` : choice}. Switch to ${nextTheme(choice)}`;
      btn.setAttribute("aria-label", label); btn.title = label;
    }
  };
  media.addEventListener("change", applyTheme);
  if (btn) btn.addEventListener("click", () => {
    choice = nextTheme(choice);
    try { localStorage.setItem("basalt.theme", choice); } catch (e) { /* restricted storage */ }
    applyTheme();
  });
  applyTheme();
  const host = document.getElementById("host");
  if (host) host.textContent = location.host;
}
if (typeof module !== "undefined") module.exports = { routeOf, hrefOf, nextTheme, resolveTheme, TABS };
