"use strict";
// serve/web/shell.js: tab routing (deep links and the old page URLs), tab links behind a path prefix, the theme cycle,
// and the tab switch in a fake DOM (one view shown, aria-selected, the basalt:tab event, history entries).
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/shell.js"), "utf8");
const { routeOf, hrefOf, nextTheme, resolveTheme, TABS } = require("../web/shell.js");

assert.deepEqual(TABS, ["overview", "monitor", "notes", "lora", "aliases"]);
// the hash wins
for (const [p, h, want] of [["/", "#overview", "overview"], ["/", "#monitor", "monitor"], ["/", "#notes", "notes"], ["/", "#/notes", "notes"],
  ["/", "#api-monitor", "monitor"], ["/", "#NOTES", "notes"], ["/", "#aliases", "aliases"], ["/notes", "#monitor", "monitor"], ["/api-monitor", "#overview", "overview"]])
  assert.equal(routeOf(p, h), want, `${p}${h}`);
// old URLs land on their tab
for (const [p, want] of [["/", "overview"], ["", "overview"], ["/api-monitor", "monitor"], ["/monitor.html", "monitor"], ["/notes", "notes"],
  ["/notes/", "notes"], ["/proxy/basalt/notes", "notes"], ["/proxy/basalt/api-monitor", "monitor"], ["/proxy/basalt/", "overview"], ["/index.html", "overview"]])
  assert.equal(routeOf(p, ""), want, p);
// unknown hashes fall back to the path
assert.equal(routeOf("/notes", "#nope"), "notes");
// notes sub-routes belong to the notes tab (the first hash segment decides); the aliases still work
for (const h of ["#notes/mistakes/3", "#notes/all", "#notes/deleted/12", "#/notes/a%2Fb/9", "#NOTES/x"]) assert.equal(routeOf("/", h), "notes", h);
assert.equal(routeOf("/", "#notes/mistakes/3"), "notes"); assert.equal(routeOf("/api-monitor", "#notes/mistakes/3"), "notes");
assert.equal(routeOf("/", "#api-monitor/x"), "monitor"); assert.equal(routeOf("/", "#overview"), "overview");
assert.equal(routeOf("/", "#x"), "overview");
// tab links: the page root next to the current path, plus the hash
for (const [p, want] of [["/", "/#notes"], ["/notes", "/#notes"], ["/api-monitor", "/#notes"], ["/monitor.html", "/#notes"],
  ["/proxy/basalt/notes", "/proxy/basalt/#notes"], ["/proxy/basalt/", "/proxy/basalt/#notes"], ["/proxy/basalt", "/proxy/basalt/#notes"]])
  assert.equal(hrefOf(p, "notes"), want, p);
// theme: auto -> light -> dark -> auto; auto follows the OS
assert.equal(nextTheme("auto"), "light"); assert.equal(nextTheme("light"), "dark"); assert.equal(nextTheme("dark"), "auto");
assert.equal(nextTheme("bogus"), "auto");
assert.equal(resolveTheme("auto", true), "light"); assert.equal(resolveTheme("auto", false), "dark");
assert.equal(resolveTheme("dark", true), "dark"); assert.equal(resolveTheme("light", false), "light");

// the shell in a fake DOM
function page(pathname, hash, stored) {
  const listeners = {}, win = {};
  const mk = (cls, ds = {}, id = "") => ({ className: cls, id, dataset: ds, attrs: {}, classList: { on: false, toggle(c, v) { this.on = v; } },
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; }, addEventListener(t, f) { (this.l ||= {})[t] = f; }, focus() { win.focused = this; } });
  const links = TABS.map(t => mk("shell-tab", { tab: t }));
  const views = TABS.map(t => mk("view", {}, `view-${t}`));
  const theme = mk("icon-btn", {}, "theme"), host = mk("where", {}, "host");
  const root = { dataset: {} };
  const loc = { pathname, hash, host: "h:1" };
  const events = [];
  const store = { "basalt.theme": stored };
  const ctx = {
    document: { documentElement: root, title: "", querySelector: s => s === ".shell-tabs" ? {} : null,
      querySelectorAll: s => s === ".shell-tab" ? links : s === ".view" ? views : [], getElementById: id => id === "theme" ? theme : id === "host" ? host : null },
    location: loc,
    history: { entries: [], pushState(_, __, url) { this.entries.push(url); const u = new URL(url, "http://x" + loc.pathname); loc.pathname = u.pathname; loc.hash = u.hash; } },
    window: { addEventListener: (t, f) => { listeners[t] = f; }, dispatchEvent: e => events.push([e.type, e.detail]) },
    CustomEvent: class { constructor(type, o) { this.type = type; this.detail = o && o.detail; } },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    localStorage: { getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; } },
    URL, console,
  };
  vm.createContext(ctx);
  vm.runInContext(src, ctx);
  return { ctx, links, views, root, events, listeners, theme, store, loc, host };
}
const shown = p => p.views.filter(v => v.classList.on).map(v => v.id);
let p = page("/notes", "", null);
assert.deepEqual(shown(p), ["view-notes"]);
assert.equal(p.root.dataset.tab, "notes");
assert.equal(p.ctx.document.title, "BASALT-X · Notes");
assert.equal(p.links[2].attrs["aria-selected"], "true"); assert.equal(p.links[0].attrs["aria-selected"], "false");
assert.equal(p.links[0].href, "/#overview");
assert.equal(p.ctx.window.basaltTab(), "notes");
assert.deepEqual(p.events.filter(e => e[0] === "basalt:tab"), [["basalt:tab", "notes"]]);
assert.equal(p.root.dataset.theme, "dark"); assert.equal(p.host.textContent, "h:1");
// clicking a tab: one history entry, the view switches, one event; clicking it again does nothing
const click = (a, extra = {}) => { let prevented = false; a.l.click({ preventDefault() { prevented = true; }, button: 0, ...extra }); return prevented; };
assert.equal(click(p.links[1]), true);
assert.deepEqual(p.ctx.history.entries, ["/#monitor"]);
assert.deepEqual(shown(p), ["view-monitor"]);
click(p.links[1]);
assert.deepEqual(p.ctx.history.entries, ["/#monitor"]);
assert.equal(p.events.filter(e => e[0] === "basalt:tab").length, 2);
// a ctrl/cmd click is left to the browser (new tab)
assert.equal(click(p.links[0], { ctrlKey: true }), false);
assert.deepEqual(shown(p), ["view-monitor"]);
// back button / hash edit
p.loc.hash = "#overview"; p.listeners.popstate();
assert.deepEqual(shown(p), ["view-overview"]);
p.loc.hash = "#notes"; p.listeners.hashchange();
assert.deepEqual(shown(p), ["view-notes"]);
// a notes sub-route change does not switch tab on its own (no new basalt:tab event)
const tabEvents = p.events.filter(e => e[0] === "basalt:tab").length;
p.loc.hash = "#notes/mistakes/3"; p.listeners.hashchange(); p.listeners.popstate();
assert.deepEqual(shown(p), ["view-notes"]);
assert.equal(p.events.filter(e => e[0] === "basalt:tab").length, tabEvents);
// arrow keys move between tabs (wrapping) and focus the tab
p.links[2].l.keydown({ key: "ArrowRight", preventDefault() {} });
assert.deepEqual(shown(p), ["view-lora"]);
p.links[3].l.keydown({ key: "ArrowRight", preventDefault() {} });
assert.deepEqual(shown(p), ["view-aliases"]);
p.links[4].l.keydown({ key: "ArrowRight", preventDefault() {} });
assert.deepEqual(shown(p), ["view-overview"]);
p.links[0].l.keydown({ key: "ArrowLeft", preventDefault() {} });
assert.deepEqual(shown(p), ["view-aliases"]);
p.links[4].l.keydown({ key: "ArrowLeft", preventDefault() {} });
assert.deepEqual(shown(p), ["view-lora"]);
// theme button cycles and stores the choice
p.theme.l.click(); assert.equal(p.store["basalt.theme"], "light"); assert.equal(p.root.dataset.theme, "light");
assert.deepEqual(p.events.at(-1), ["basalt:theme", "light"]);
p.theme.l.click(); assert.equal(p.root.dataset.theme, "dark");
p.theme.l.click(); assert.equal(p.store["basalt.theme"], "auto"); assert.match(p.theme.attrs["aria-label"], /auto \(dark\)/);
// stored choice wins at load; the old monitor URL lands on the monitor
p = page("/api-monitor", "", "light");
assert.deepEqual(shown(p), ["view-monitor"]); assert.equal(p.root.dataset.theme, "light");
p = page("/monitor.html", "", null); assert.deepEqual(shown(p), ["view-monitor"]);
p = page("/", "", null); assert.deepEqual(shown(p), ["view-overview"]);
p = page("/", "#aliases", null); assert.deepEqual(shown(p), ["view-aliases"]); assert.equal(p.ctx.document.title, "BASALT-X · Aliases");
console.log("ok");
