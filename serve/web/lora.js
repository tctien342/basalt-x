"use strict";
// BASALT-X LoRA tab: the adapter library (GET /v1/lora), check for updates, update, add, load / unload.
// Every data field is shown as text: textContent and created elements only, never markup strings.
// The pure functions take data; the boot code at the bottom runs only on the page.
const $ = s => document.querySelector(s);
const num = v => typeof v === "number" && Number.isFinite(v);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = String(text); return e; };
const button = (label, cls, onclick) => { const b = el("button", "btn" + (cls ? " " + cls : ""), label); b.type = "button"; if (onclick) b.onclick = onclick; return b; };

// one sentence per key (English here, the dictionary's when it has the key), {name} placeholders
function T(key, en, params) {
  const i18n = typeof window !== "undefined" && window.BTI18N;
  let s = i18n && i18n.t(key) !== key ? i18n.t(key) : en;
  for (const k of Object.keys(params || {})) s = s.replace(new RegExp(`\\{${k}\\}`, "g"), params[k]);
  return s;
}

/* ---- pure functions ---- */
const size = n => !num(n) ? "-" : n >= 1073741824 ? `${(n / 1073741824).toFixed(2)} GiB` : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MiB` : `${Math.round(n / 1024)} KiB`;
const shortRev = r => String(r || "").slice(0, 8) || "-";
const SERVED = ["live", "testing"];
// the rows a view shows: "served" (live and testing) or "all" (planned, removed and rejected too)
const visible = (rows, mode) => (rows || []).filter(a => mode === "all" || SERVED.includes(a.status));
// how long ago the adapter was last used: engine idle seconds -> "3 min ago", "-" when never or unknown
function ago(idle) {
  if (!num(idle)) return "-";
  return idle < 90 ? `${Math.round(idle)} s ago` : idle < 5400 ? `${Math.round(idle / 60)} min ago` : idle < 129600 ? `${Math.round(idle / 3600)} h ago` : `${Math.round(idle / 86400)} d ago`;
}
// the chip of an engine state: label and level (ok = loaded, info = unloaded, warn = retired, plain otherwise)
function engineChip(a) {
  const s = a.engine && a.engine.state;
  if (s === "loaded") return { label: T("lora.loaded", "loaded"), level: "ok" };
  if (s === "unloaded") return { label: T("lora.unloaded", "unloaded"), level: "" };
  if (s === "retired" || s === "retiring") return { label: T("lora.retired", "retired"), level: "warn" };
  return { label: s === "absent" ? T("lora.absent", "not in engine") : T("lora.notServed", "not served"), level: "" };
}
const statusLevel = s => s === "live" ? "ok" : s === "testing" ? "warn" : s === "rejected" ? "err" : "";
const canUpdate = (a, busy) => !!(a.update && a.update.available && a.kind === "lora" && SERVED.includes(a.status) && !busy);
const canLoad = (a, busy) => a.kind === "lora" && SERVED.includes(a.status) && !!a.engine && a.engine.state === "unloaded" && !busy;
const canUnload = (a, busy) => a.kind === "lora" && SERVED.includes(a.status) && !!a.engine && a.engine.state === "loaded" && !a.engine.pinned && !busy;
const running = op => !!op && op.state === "running";
// "repo/subfolder" of an adapter's source
const where = a => !a.source || !a.source.repo ? T("lora.local", "local") : a.source.subfolder ? `${a.source.repo} · ${a.source.subfolder}` : a.source.repo;
const addBody = f => {
  const out = {};
  for (const k of ["repo", "id", "revision", "subfolder", "file", "alias"]) { const v = String(f[k] || "").trim(); if (v) out[k] = v; }
  return out;
};

/* ---- render ---- */
function chip(c, title) {
  const b = el("span", "badge" + (c.level ? " " + c.level : ""), c.label);
  if (title) b.title = title;
  return b;
}
function opLine(op) {
  const t = op.kind === "check" ? T("lora.opCheck", "Checking for updates") : op.kind === "update" ? T("lora.opUpdate", "Updating {id}", { id: op.adapter }) : T("lora.opAdd", "Adding {id}", { id: op.adapter });
  if (op.state === "running") return `${t} · ${op.step}`;
  return op.state === "done" ? `${t} · ${T("lora.done", "done")}` : `${t} · ${T("lora.failed", "failed")}: ${op.error}`;
}
function drawOp(box, op) {
  box.hidden = !op;
  if (!op) return;
  box.dataset.s = op.state;
  const list = el("ol", "lr-steps");
  for (const s of op.steps || []) list.append(el("li", "", s));
  box.replaceChildren(el("div", "lr-opline", opLine(op)), list);
}
function drawTable(body, rows, S, on) {
  const busy = running(S.op);
  body.replaceChildren(...rows.map(a => {
    const tr = el("tr", "lr-row");
    tr.dataset.id = a.id;
    const name = el("td", "lr-name");
    name.append(el("b", "", a.id), el("div", "lr-about", a.about || a.kind));
    const src = el("td", "lr-src");
    src.append(el("div", "", where(a)), el("div", "num lr-rev", shortRev(a.revision) + (a.rank ? ` · r${a.rank}` : "")));
    const st = el("td"); st.append(chip({ label: a.status, level: statusLevel(a.status) }), " ", chip(engineChip(a)));
    if (a.engine && a.engine.pinned) st.append(" ", chip({ label: T("lora.pinned", "pinned"), level: "" }));
    const mem = el("td", "num", a.engine && a.engine.state === "loaded" ? size(a.engine.vram_bytes) : "-");
    const used = el("td", "num", ago(a.engine && a.engine.idle_s));
    const al = el("td", "lr-alias", (a.aliases || []).length ? "" : "-");
    (a.aliases || []).forEach((n, i) => {   // an alias that serves NAME:looped too carries a looped chip
      al.append(i ? ", " : "", n);
      if ((a.looped || []).includes(n)) al.append(" ", chip({ label: T("lora.looped", "looped"), level: "" }));
    });
    const act = el("td", "lr-act");
    if (a.update && a.update.available) {
      const u = canUpdate(a, busy);
      act.append(button(T("lora.update", "Update to {rev}", { rev: shortRev(a.update.latest) }), "primary", () => on.update(a)));
      act.lastChild.disabled = !u;
    }
    if (canLoad(a, busy)) act.append(button(T("lora.load", "Load"), "", () => on.load(a)));
    if (canUnload(a, busy)) act.append(button(T("lora.unload", "Unload"), "", () => on.unload(a)));
    if (a.update && a.update.error) act.append(el("div", "lr-err", a.update.error));
    tr.append(name, src, st, mem, used, al, act);
    return tr;
  }));
}

/* ---- page ---- */
function boot() {
  const S = { rows: [], op: null, mode: "served", up: false, checked: null };
  let apiKey = "", timer = 0;
  try { apiKey = sessionStorage.getItem("basalt.key") || ""; } catch (e) { /* restricted storage */ }
  const shown = () => !document.hidden && !(window.basaltTab && window.basaltTab() !== "lora");
  const say = (t, bad) => { const s = $("#lr-status"); s.textContent = t; s.dataset.s = bad ? "err" : ""; };

  async function call(path, body) {
    const o = { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} };
    if (body !== undefined) { o.method = "POST"; o.headers["Content-Type"] = "application/json"; o.body = JSON.stringify(body); }
    const r = await fetch(path, o);
    if (r.status === 401) { $("#auth").hidden = false; throw Object.assign(new Error("locked"), { locked: true }); }
    $("#auth").hidden = true;
    let data = null;
    try { data = await r.json(); } catch (e) { /* no body */ }
    return { ok: r.ok, status: r.status, data };
  }
  const errText = r => (r.data && r.data.error && r.data.error.message) || `HTTP ${r.status}`;

  function draw() {
    const rows = visible(S.rows, S.mode);
    drawOp($("#lr-op"), S.op);
    drawTable($("#lr-body"), rows, S, { update: askUpdate, load: a => act(a, "load"), unload: a => act(a, "unload") });
    $("#lr-empty").hidden = rows.length > 0;
    $("#lr-count").textContent = `${rows.length} / ${S.rows.length}`;
    const busy = running(S.op);
    $("#lr-check").disabled = busy || !S.up && !S.rows.length;
    $("#lr-add-go").disabled = busy;
    for (const b of document.querySelectorAll("#lr-mode button")) b.setAttribute("aria-pressed", String(b.dataset.m === S.mode));
    if (!S.up && S.rows.length) say(T("lora.engineDown", "The engine is not up: its state is unknown."), true);
    else if (S.checked) say(T("lora.checked", "Checked {when}", { when: S.checked }));
  }
  async function refresh() {
    try {
      const r = await call("v1/lora");
      if (!r.ok) { say(r.status === 404 ? T("lora.none", "This model has no LoRA library.") : errText(r), true); return; }
      S.rows = r.data.adapters || []; S.op = r.data.operation; S.up = !!r.data.engine_up; S.checked = r.data.checked_at;
      draw();
    } catch (e) { if (!e.locked) say(String(e.message || e), true); }
  }
  function tick() {
    clearTimeout(timer);
    if (!shown()) return;
    refresh().finally(() => { timer = setTimeout(tick, running(S.op) ? 1000 : 5000); });
  }
  async function post(path, body, what) {
    const r = await call(path, body);
    if (!r.ok) say(`${what}: ${errText(r)}`, true);
    else { say(what); if (r.data && r.data.operation) S.op = r.data.operation; draw(); tick(); }
    return r.ok;
  }
  const act = (a, verb) => post(`v1/lora/${encodeURIComponent(a.id)}/${verb}`, {}, `${verb} ${a.id}`);

  // the confirm dialog of an update: what happens, and that the old version stays if anything fails
  function askUpdate(a) {
    const text = T("lora.confirm", "Update {id} from {from} to {to}? The new version is downloaded, checked and tested on a hidden alias before any alias switches to it. If anything fails the old version stays.",
      { id: a.id, from: shortRev(a.revision), to: shortRev(a.update.latest) });
    const go = () => post(`v1/lora/${encodeURIComponent(a.id)}/update`, {}, `update ${a.id}`);
    const d = $("#lr-confirm");
    if (!d || typeof d.showModal !== "function") { if (window.confirm(text)) go(); return; }
    $("#lr-confirm-text").textContent = text;
    d.returnValue = "";
    d.onclose = () => { if (d.returnValue === "yes") go(); };
    d.showModal();
  }

  $("#auth").onsubmit = e => {
    e.preventDefault(); apiKey = $("#key").value.trim();
    try { sessionStorage.setItem("basalt.key", apiKey); } catch (x) { /* restricted storage */ }
    tick();
  };
  $("#lr-check").onclick = () => post("v1/lora/check", {}, T("lora.checking", "Checking for updates"));
  $("#lr-add-toggle").onclick = () => { const f = $("#lr-add"); f.hidden = !f.hidden; $("#lr-add-toggle").setAttribute("aria-expanded", String(!f.hidden)); };
  $("#lr-add").onsubmit = async e => {
    e.preventDefault();
    const body = addBody(Object.fromEntries(["repo", "id", "revision", "subfolder", "file", "alias"].map(k => [k, $(`#lr-f-${k}`).value])));
    if (await post("v1/lora/add", body, T("lora.adding", "Adding {id}", { id: body.id || "" }))) $("#lr-add").hidden = true;
  };
  for (const b of document.querySelectorAll("#lr-mode button")) b.onclick = () => { S.mode = b.dataset.m; draw(); };
  $("#lr-confirm-no").onclick = () => $("#lr-confirm").close("no");
  document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); else clearTimeout(timer); });
  window.addEventListener("basalt:tab", e => { if (e.detail === "lora") tick(); else clearTimeout(timer); });
  if (shown()) tick();
}

if (typeof document !== "undefined" && document.querySelector && document.querySelector("#lr-body")) boot();
if (typeof module !== "undefined") module.exports = { size, shortRev, visible, ago, engineChip, statusLevel, canUpdate, canLoad, canUnload, running, where, addBody, opLine, drawTable, drawOp };
