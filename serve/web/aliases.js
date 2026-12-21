"use strict";
// BASALT-X Aliases tab: build, edit and delete model aliases from the LoRA library's adapters, and test-chat or
// compare them with the base model. Every data field is shown as text (created elements and textContent only);
// replies go through md.js (window.BasaltMD). Mutating calls use the console's API key / lock, as the LoRA page does.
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
const SERVED = ["live", "testing"];
// the aliases the test panel offers: served by the running engine (testing ones included, though hidden from /v1/models)
const testAliases = rows => (rows || []).filter(a => a && a.served && SERVED.includes(a.status));
// the base alias used by "compare with base": the registry's base alias, else the first served alias with no adapters
function baseAlias(rows, base) {
  if (typeof base === "string" && base) return base;
  const r = (rows || []).find(a => a && a.served && !a.hidden && a.status === "live" && (!a.adapters || !a.adapters.length));
  return r ? r.name : "";
}
const stackSize = (ids, map) => (ids || []).reduce((n, id) => n + ((map[id] && (map[id].engine_bytes || (map[id].engine && map[id].engine.table_bytes))) || 0), 0);
const rankText = a => num(a && a.rank) ? `r${a.rank}` : "-";
const targetsText = a => String((a && a.targets) || (a && a.kind) || "-");
const adapterLabel = a => `${a.id} · ${rankText(a)} · ${targetsText(a)} · ${size(a.engine_bytes || (a.engine && a.engine.table_bytes))}`;
const statusLabel = a => a.status === "testing" ? T("aliases.statusTesting", "testing · hidden") : String(a.status || "-");
const protectedText = a => String(a && a.protected || "");
const WEIGHT_DEFAULTS = { stem: 0.5 };
const defaultWeight = id => Object.prototype.hasOwnProperty.call(WEIGHT_DEFAULTS, id) ? WEIGHT_DEFAULTS[id] : 1.0;
const weightText = w => String(Number(Number(w).toFixed(3)));
const clampWeight = v => !num(v) ? 1.0 : Math.min(4, Math.max(0, Math.round(v * 1000) / 1000));
const draftWeights = d => {
  const out = {};
  for (const id of (d.adapters || [])) {
    const w = d.weights && d.weights[id];
    if (num(w) && w !== 1.0) out[id] = w;
  }
  return out;
};
const draftBody = d => ({
  name: String(d.name || "").trim(),
  adapters: (d.adapters || []).slice(),
  weights: draftWeights(d),
  display: String(d.display || "").trim(),
  purpose: String(d.purpose || "").trim(),
  about: String(d.about || "").trim(),
  status: d.status === "testing" ? "testing" : "live",
  looped: !!d.looped,
});
const maxPacked = v => {
  let best = null;
  for (const [m, n] of Object.entries(v || {})) if (num(n) && (!best || n > best[1])) best = [m, n];
  return best;
};

/* ---- render ---- */
function chip(c, title) {
  const b = el("span", "badge" + (c.level ? " " + c.level : ""), c.label);
  if (title) b.title = title;
  return b;
}
function drawTable(body, rows, S, on) {
  body.replaceChildren(...(rows || []).map(a => {
    const tr = el("tr", "al-row");
    tr.dataset.name = a.name;
    const name = el("td", "al-name");
    name.append(el("b", "", a.name));
    const sub = [a.display, a.about || a.purpose].filter(Boolean).join(" · ");
    if (sub) name.append(el("div", "al-about", sub));
    if (a.protected) name.append(el("div", "al-prot", protectedText(a)));
    const ads = el("td", "al-ads");
    if ((a.adapters || []).length) {
      (a.adapters || []).forEach(id => {
        const ad = S.adapters[id] || {}, w = a.weights && a.weights[id];
        const weighted = num(w) && w !== 1.0;
        const label = weighted ? `${id} ×${weightText(w)}` : id;
        ads.append(chip({ label, level: weighted ? "weight" : "" }, adapterLabel({ id, ...ad })));
      });
    } else ads.append(el("span", "al-none", "-"));
    const st = el("td", "al-st");
    st.append(chip({ label: statusLabel(a), level: a.status === "live" ? "ok" : a.status === "testing" ? "warn" : "" }));
    if (a.served) st.append(" ", chip({ label: T("aliases.served", "served"), level: "" }));
    const fl = el("td", "al-flags");
    if (a.prefill === "ucen") fl.append(chip({ label: T("aliases.prefillUcen", "prefill ucen"), level: "" }));
    if (a.looped) fl.append(" ", chip({ label: T("aliases.looped", "looped"), level: "" }, T("aliases.loopedHint", "This alias also serves NAME:looped")));
    if (!fl.childNodes.length) fl.append("-");
    const act = el("td", "al-act");
    const editable = !a.protected;
    const edit = button(T("aliases.edit", "Edit"), "", () => on.edit(a));
    edit.disabled = !editable;
    const del = button(T("aliases.delete", "Delete"), "danger", () => on.delete(a));
    del.disabled = !editable;
    if (a.protected) { edit.title = protectedText(a); del.title = protectedText(a); }
    act.append(edit, del);
    tr.append(name, ads, st, fl, act);
    return tr;
  }));
}
function drawStack(box, ids, adapters, weights, on, busy) {
  if (!(ids || []).length) {
    box.replaceChildren(el("p", "al-empty", T("aliases.stackEmpty", "No adapters selected: add one from the list below.")));
    return;
  }
  box.replaceChildren(...ids.map((id, i) => {
    const a = adapters[id] || { id };
    const row = el("div", "al-stack-row");
    row.dataset.id = id;
    const ord = el("span", "al-ord", i + 1);
    const w = num(weights && weights[id]) ? weights[id] : 1.0;
    if (w !== 1.0) row.className += " weighted";
    row.dataset.weight = weightText(w);
    const name = el("div", "al-stack-name");
    name.append(el("b", "", id), el("span", "al-targets", targetsText(a)));
    const meta = el("span", "al-meta", `${rankText(a)} · ${size(a.engine_bytes || (a.engine && a.engine.table_bytes))}`);
    const wbox = el("span", "al-stack-w");
    const label = T("aliases.weight", "Weight for {id}", { id });
    const rng = el("input", "al-w-range");
    rng.type = "range"; rng.min = "0"; rng.max = "2"; rng.step = "0.05"; rng.value = String(Math.min(2, w));
    rng.disabled = busy; rng.setAttribute("aria-label", label);
    const numBox = el("input", "al-w-num");
    numBox.type = "number"; numBox.min = "0"; numBox.max = "4"; numBox.step = "0.05"; numBox.value = weightText(w);
    numBox.disabled = busy; numBox.setAttribute("aria-label", label);
    const sync = cw => {
      rng.value = String(Math.min(2, cw));
      if (on.weight) on.weight(id, cw);
    };
    const mark = cw => { row.className = "al-stack-row" + (cw !== 1.0 ? " weighted" : ""); row.dataset.weight = weightText(cw); };
    rng.addEventListener("input", () => { const cw = clampWeight(parseFloat(rng.value)); numBox.value = weightText(cw); mark(cw); sync(cw); });
    numBox.addEventListener("input", () => {
      const v = parseFloat(numBox.value);
      if (!Number.isFinite(v)) return;
      const cw = clampWeight(v);
      if (cw !== v) numBox.value = weightText(cw);
      mark(cw); sync(cw);
    });
    numBox.addEventListener("change", () => { const cw = clampWeight(parseFloat(numBox.value)); numBox.value = weightText(cw); mark(cw); sync(cw); });
    wbox.append(el("span", "al-w-x", "×"), rng, numBox);
    const controls = el("span", "al-stack-btns");
    const up = button("↑", "ghost", () => on.move(i, -1));
    up.setAttribute("aria-label", T("aliases.moveUp", "Move {id} up", { id }));
    up.disabled = busy || i === 0;
    const down = button("↓", "ghost", () => on.move(i, 1));
    down.setAttribute("aria-label", T("aliases.moveDown", "Move {id} down", { id }));
    down.disabled = busy || i === ids.length - 1;
    const rm = button("×", "ghost danger", () => on.remove(i));
    rm.setAttribute("aria-label", T("aliases.remove", "Remove {id}", { id }));
    rm.disabled = busy;
    controls.append(up, down, rm);
    row.append(ord, name, meta, wbox, controls);
    return row;
  }));
}
function drawPicker(sel, ids, adapters) {
  const cur = sel.value;
  const options = Object.values(adapters).filter(a => a && !(ids || []).includes(a.id));
  sel.replaceChildren(...options.map(a => {
    const o = el("option", "", adapterLabel(a));
    o.value = a.id;
    return o;
  }));
  if (cur && options.some(a => a.id === cur)) sel.value = cur;
  sel.disabled = !options.length;
}
function drawMessages(box, res) {
  if (!res) { box.replaceChildren(); return; }
  const nodes = [];
  for (const e of res.errors || []) nodes.push(el("div", "al-msg err", e));
  for (const w of res.warnings || []) nodes.push(el("div", "al-msg warn", w));
  if (!nodes.length && res.ok) {
    const p = maxPacked(res.packed_rank);
    const rank = p ? T("aliases.rankOk", "packed {mod} rank {n} / {cap}", { mod: p[0], n: p[1], cap: res.r_cap }) : T("aliases.rankNone", "no packed module ranks");
    nodes.push(el("div", "al-msg ok", T("aliases.valid", "OK · {rank}", { rank })));
  }
  box.replaceChildren(...nodes);
}
function drawPrompts(box, prompts, onPick) {
  box.hidden = !(prompts || []).length;
  if (!(prompts || []).length) { box.replaceChildren(); return; }
  const head = el("div", "al-prompts-hd", T("aliases.prompts", "Generated test prompts"));
  const list = el("div", "al-prompt-list");
  prompts.forEach((p, i) => {
    const b = el("button", "al-prompt", p);
    b.type = "button";
    b.title = T("aliases.runPrompt", "Run on base and alias");
    b.onclick = () => onPick(p);
    list.append(b);
  });
  box.replaceChildren(head, list);
}

/* ---- page ---- */
function boot() {
  const S = { rows: [], adapters: {}, rCap: null, arena: [], base: "", editing: null, draft: null, val: null, valTimer: 0, valSeq: 0,
    test: { alias: "", prompts: [], busy: false, ctl: null, hist: {}, baseHist: [] } };
  let timer = 0;
  const key = () => { try { if (typeof BTLock !== "undefined" && BTLock) return BTLock.key() || ""; return sessionStorage.getItem("basalt.key") || ""; } catch (e) { return ""; } };
  const shown = () => !document.hidden && !(window.basaltTab && window.basaltTab() !== "aliases");
  const say = (t, bad) => { const s = $("#al-status"); if (s) { s.textContent = t; s.dataset.s = bad ? "err" : ""; } };
  const testSay = (t, bad) => { const s = $("#al-t-status"); if (s) { s.textContent = t; s.dataset.s = bad ? "err" : ""; } };
  const errText = r => (r.data && r.data.error && r.data.error.message) || `HTTP ${r.status}`;

  async function call(path, body) {
    const headers = key() ? { Authorization: `Bearer ${key()}` } : {};
    const o = { cache: "no-store", headers };
    if (body !== undefined) { o.method = "POST"; o.headers = { ...headers, "Content-Type": "application/json" }; o.body = JSON.stringify(body); }
    const r = await fetch(path, o);
    if (r.status === 401) { $("#auth").hidden = false; throw Object.assign(new Error("locked"), { locked: true }); }
    $("#auth").hidden = true;
    let data = null;
    try { data = await r.json(); } catch (e) { /* no body */ }
    return { ok: r.ok, status: r.status, data };
  }

  function rowMap() { return Object.fromEntries(S.rows.map(a => [a.name, a])); }
  function drawBar() {
    $("#al-count").textContent = `${S.rows.filter(a => a.served).length} / ${S.rows.length}`;
    const lim = [];
    if (S.rCap != null) lim.push(`r cap ${S.rCap}`);
    if (S.arena && S.arena.length) lim.push(S.arena.map(a => `CUDA${a.dev} ${a.total_mib} MiB`).join(" · "));
    $("#al-limits").textContent = lim.join(" · ");
  }
  function draw() {
    drawTable($("#al-body"), S.rows, S, { edit: openEdit, delete: askDelete });
    $("#al-empty").hidden = S.rows.length > 0;
    drawBar();
    if (S.draft) {
      const busy = false;
      drawStack($("#al-stack"), S.draft.adapters, S.adapters, S.draft.weights, { move: moveAdapter, remove: removeAdapter, weight: setWeight }, busy);
      const picker = $("#al-add-adapter");
      drawPicker(picker, S.draft.adapters, S.adapters);
      $("#al-add-btn").disabled = picker.disabled;
      drawMessages($("#al-msgs"), S.val);
      $("#al-f-looped").disabled = S.draft.status !== "live";
      if (S.draft.status !== "live") { S.draft.looped = false; $("#al-f-looped").checked = false; }
    }
    drawTest();
  }

  async function load() {
    try {
      const [lr, la] = await Promise.all([call("v1/lora"), call("v1/lora/aliases")]);
      if (!la.ok) { say(la.status === 404 ? T("aliases.none", "This model has no LoRA library.") : errText(la), true); return; }
      if (lr.ok && lr.data && Array.isArray(lr.data.adapters)) S.adapters = Object.fromEntries(lr.data.adapters.map(a => [a.id, a]));
      S.rows = la.data.aliases || [];
      S.rCap = la.data.r_cap;
      S.arena = la.data.arena || [];
      S.base = baseAlias(S.rows, la.data.base);
      if (S.draft && !S.draft.editingName) { /* keep a new form open across a refresh */ }
      draw();
    } catch (e) { if (!e.locked) say(String(e.message || e), true); }
  }
  function tick() {
    clearTimeout(timer);
    if (!shown()) return;
    load().finally(() => { timer = setTimeout(tick, 10000); });
  }
  function reloadSoon() {
    clearTimeout(timer);
    if (!shown()) return;
    load();
  }

  /* ---- editor ---- */
  const valInputs = ["name", "display", "status", "purpose", "about"];
  function readDraft() {
    if (!S.draft) return;
    S.draft.name = $("#al-f-name").value;
    S.draft.display = $("#al-f-display").value;
    S.draft.status = $("#al-f-status").value === "testing" ? "testing" : "live";
    S.draft.looped = $("#al-f-looped").checked;
    S.draft.purpose = $("#al-f-purpose").value;
    S.draft.about = $("#al-f-about").value;
  }
  function writeDraft() {
    const d = S.draft;
    $("#al-f-name").value = d.name || "";
    $("#al-f-name").readOnly = !!d.editingName;
    $("#al-f-display").value = d.display || "";
    $("#al-f-status").value = d.status === "testing" ? "testing" : "live";
    $("#al-f-looped").checked = !!d.looped;
    $("#al-f-purpose").value = d.purpose || "";
    $("#al-f-about").value = d.about || "";
    $("#al-editor-title").textContent = d.editingName ? T("aliases.editTitle", "Edit {name}", { name: d.editingName }) : T("aliases.newTitle", "New alias");
    $("#al-save").textContent = d.editingName ? T("aliases.save", "Save alias") : T("aliases.create", "Create alias");
  }
  function openNew() {
    S.draft = { name: "", adapters: [], weights: {}, display: "", purpose: "", about: "", status: "live", looped: false, editingName: null };
    S.val = null;
    $("#al-editor").hidden = false;
    writeDraft();
    draw();
    scheduleValidate(0);
    $("#al-f-name").focus();
  }
  function openEdit(a) {
    S.draft = { name: a.name, adapters: (a.adapters || []).slice(), weights: { ...(a.weights || {}) }, display: a.display || "", purpose: a.purpose || "",
      about: a.about || "", status: a.status === "testing" ? "testing" : "live", looped: !!a.looped, editingName: a.name };
    S.val = null;
    $("#al-editor").hidden = false;
    writeDraft();
    draw();
    scheduleValidate(0);
    $("#al-f-name").focus();
  }
  function closeEditor() {
    S.draft = null; S.val = null;
    clearTimeout(S.valTimer);
    $("#al-editor").hidden = true;
    draw();
  }
  function moveAdapter(i, d) {
    if (!S.draft) return;
    const j = i + d, a = S.draft.adapters;
    if (j < 0 || j >= a.length) return;
    [a[i], a[j]] = [a[j], a[i]];
    draw();
    scheduleValidate(200);
  }
  function removeAdapter(i) {
    if (!S.draft) return;
    const [id] = S.draft.adapters.splice(i, 1);
    if (S.draft.weights) delete S.draft.weights[id];
    draw();
    scheduleValidate(200);
  }
  function addAdapter() {
    if (!S.draft) return;
    const id = $("#al-add-adapter").value;
    if (!id || S.draft.adapters.includes(id)) return;
    S.draft.adapters.push(id);
    S.draft.weights = S.draft.weights || {};
    if (defaultWeight(id) !== 1.0) S.draft.weights[id] = defaultWeight(id); else delete S.draft.weights[id];
    draw();
    scheduleValidate(200);
  }
  function setWeight(id, w) {
    if (!S.draft) return;
    S.draft.weights = S.draft.weights || {};
    if (w === 1.0) delete S.draft.weights[id]; else S.draft.weights[id] = w;
    readDraft();
    clearTimeout(S.valTimer);
    S.valTimer = setTimeout(validateNow, 300);
  }
  function scheduleValidate(ms = 250, redraw = true) {
    if (!S.draft) return;
    readDraft();
    if (redraw) draw();
    clearTimeout(S.valTimer);
    S.valTimer = setTimeout(validateNow, ms);
  }
  async function validateNow() {
    if (!S.draft) return;
    readDraft();
    const seq = ++S.valSeq;
    const body = { ...draftBody(S.draft), creating: !S.draft.editingName };
    try {
      const r = await call("v1/lora/aliases/validate", body);
      if (seq !== S.valSeq || !S.draft) return;
      if (!r.ok) { S.val = { ok: false, errors: [errText(r)], warnings: [] }; drawMessages($("#al-msgs"), S.val); return; }
      S.val = r.data;
      drawMessages($("#al-msgs"), S.val);
    } catch (e) { if (!e.locked) say(String(e.message || e), true); }
  }
  async function save() {
    if (!S.draft) return;
    readDraft();
    const body = draftBody(S.draft);
    const editing = S.draft.editingName;
    const path = editing ? `v1/lora/aliases/${encodeURIComponent(editing)}` : "v1/lora/aliases";
    const btn = $("#al-save");
    btn.disabled = true;
    try {
      const r = await call(path, body);
      if (!r.ok) {
        S.val = { ok: false, errors: [errText(r)], warnings: [] };
        drawMessages($("#al-msgs"), S.val);
        say(r.status === 409 ? errText(r) : T("aliases.saveFailed", "Save failed: {why}", { why: errText(r) }), true);
        return;
      }
      say(editing ? T("aliases.savedEdit", "Saved {name}", { name: editing }) : T("aliases.savedNew", "Created {name}", { name: body.name }));
      closeEditor();
      await load();
      if (S.test.alias === (editing || body.name)) selectTestAlias(S.test.alias);
    } catch (e) { if (!e.locked) say(String(e.message || e), true); }
    finally { btn.disabled = false; }
  }
  function askDelete(a) {
    const text = T("aliases.confirmDelete", "Delete alias {name}? Requests that name it will stop working until another model alias is chosen.", { name: a.name });
    const d = $("#al-confirm");
    if (!d || typeof d.showModal !== "function") { if (window.confirm(text)) doDelete(a); return; }
    $("#al-confirm-text").textContent = text;
    d.returnValue = "";
    d.onclose = () => { if (d.returnValue === "yes") doDelete(a); };
    d.showModal();
  }
  async function doDelete(a) {
    try {
      const r = await call(`v1/lora/aliases/${encodeURIComponent(a.name)}/delete`, {});
      if (!r.ok) { say(T("aliases.deleteFailed", "Delete failed: {why}", { why: errText(r) }), true); return; }
      say(T("aliases.deleted", "Deleted {name}", { name: a.name }));
      if (S.test.alias === a.name) clearTest();
      await load();
    } catch (e) { if (!e.locked) say(String(e.message || e), true); }
  }

  /* ---- test panel ---- */
  function drawTest() {
    const sel = $("#al-t-alias");
    const rows = testAliases(S.rows);
    if (!rows.some(a => a.name === S.test.alias)) {
      const pick = rows.find(a => !a.protected) || rows[0];
      S.test.alias = pick ? pick.name : "";
      S.test.hist = {}; S.test.baseHist = [];
    }
    const keep = sel.value;
    sel.replaceChildren(...rows.map(a => { const o = el("option", "", `${a.name}${a.protected ? " (protected)" : ""}`); o.value = a.name; return o; }));
    if (S.test.alias) sel.value = S.test.alias;
    else if (keep) sel.value = keep;
    const base = S.base;
    $("#al-t-alias-hd").textContent = T("aliases.aliasCol", "Alias · {name}", { name: S.test.alias || "-" });
    $("#al-t-base-hd").textContent = T("aliases.baseCol", "Base · {name}", { name: base || "-" });
    const cmp = $("#al-t-compare").checked;
    $("#al-t-base-col").hidden = !cmp;
    $("#al-t-chat").dataset.compare = String(cmp);
    logHint($("#al-t-alias-log"));
    logHint($("#al-t-base-log"));
    $("#al-t-send").disabled = S.test.busy || !S.test.alias;
    $("#al-t-stop").hidden = !S.test.busy;
    $("#al-t-prompts-btn").disabled = S.test.busy || !S.test.alias;
    $("#al-t-prompts-btn").textContent = T("aliases.genPrompts", "Generate test prompts from base");
    drawPrompts($("#al-t-prompts"), S.test.prompts, runPrompt);
  }
  function selectTestAlias(name) {
    if (!name) return;
    S.test.alias = name;
    S.test.hist = {};
    S.test.baseHist = [];
    clearLogs();
    drawTest();
  }
  function logHint(log) {
    if (log && !log.childNodes.length) log.replaceChildren(el("p", "al-log-empty", T("aliases.logEmpty", "Nothing yet. Send a prompt to test this alias.")));
  }
  function clearLogs() {
    for (const id of ["#al-t-alias-log", "#al-t-base-log"]) { const log = $(id); if (log) log.replaceChildren(); }
  }
  function clearTest() {
    if (S.test.ctl) S.test.ctl.abort();
    S.test.busy = false; S.test.ctl = null;
    S.test.hist = {}; S.test.baseHist = []; S.test.prompts = [];
    clearLogs();
    drawTest();
  }
  function mdView(container) {
    const md = typeof window !== "undefined" && window.BasaltMD;
    if (md && md.view) { const v = md.view(container, document); return t => v.update(t); }
    return t => { container.textContent = t; };
  }
  function addBubble(log, cls, text) {
    if (log.firstElementChild && log.firstElementChild.className === "al-log-empty") log.firstElementChild.remove();
    const b = el("div", "al-bubble " + cls, text);
    log.append(b);
    log.scrollTop = log.scrollHeight;
    return b;
  }
  function addAssistant(log) {
    const box = el("div", "al-bubble al-assistant");
    const think = el("details", "al-think");
    const thinkBody = el("div", "al-think-body md");
    think.append(el("summary", "", T("aliases.thinking", "Reasoning")), thinkBody);
    think.hidden = true;
    const body = el("div", "al-answer md");
    box.append(think, body);
    log.append(box);
    const drawThink = mdView(thinkBody), drawAnswer = mdView(body);
    let r = "", c = "", timer = 0, dirty = false;
    const flush = () => {
      clearTimeout(timer); timer = 0;
      if (!dirty) return;
      dirty = false;
      think.hidden = !r;
      drawThink(r); drawAnswer(c);
      log.scrollTop = log.scrollHeight;
    };
    return {
      box, flush,
      set(reason, content) { r = reason; c = content; dirty = true; if (!timer) timer = setTimeout(flush, 50); },
    };
  }
  async function streamOne(model, prompt, messages, signal, log) {
    const headers = { "Content-Type": "application/json", ...(key() ? { Authorization: "Bearer " + key() } : {}) };
    const temp = Math.min(2, Math.max(0, parseFloat($("#al-t-temp").value)));
    const req = { model, stream: true, temperature: Number.isFinite(temp) ? temp : 0.7, max_tokens: 1024,
      reasoning_effort: "none", messages: [...messages, { role: "user", content: prompt }] };
    const r = await fetch("/v1/chat/completions", { method: "POST", headers, body: JSON.stringify(req), signal });
    if (!r.ok) {
      let d = null;
      try { d = await r.json(); } catch (e) { /* no JSON */ }
      if (r.status === 401) $("#auth").hidden = false;
      throw new Error(r.status === 401 ? T("aliases.locked", "Locked: enter the API key above, then try again.") : errText({ status: r.status, data: d }));
    }
    const view = addAssistant(log);
    let content = "", reasoning = "", buf = "";
    const eat = line => {
      if (!line.startsWith("data:")) return;
      const d = line.slice(5).trim();
      if (!d || d === "[DONE]") return;
      let j;
      try { j = JSON.parse(d); } catch (e) { return; }
      if (j.error) throw new Error(j.error.message || "stream error");
      const ch = j.choices && j.choices[0];
      if (!ch) return;
      const x = ch.delta || {};
      reasoning += x.reasoning_content || x.reasoning || "";
      content += x.content || "";
      view.set(reasoning, content);
    };
    const reader = r.body.getReader(), dec = new TextDecoder();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      for (let i = buf.indexOf("\n"); i >= 0; i = buf.indexOf("\n")) { eat(buf.slice(0, i).replace(/\r$/, "")); buf = buf.slice(i + 1); }
    }
    eat(buf.trim());
    view.flush();
    if (!content && !reasoning) throw new Error(T("aliases.emptyReply", "Empty reply"));
    messages.push({ role: "user", content: prompt }, { role: "assistant", content });
    return content;
  }
  async function runPrompt(prompt) {
    const text = String(prompt || "").trim();
    if (!text || S.test.busy) return;
    if (!S.test.alias) { testSay(T("aliases.pickAlias", "Pick an alias first."), true); return; }
    const alias = S.test.alias, base = S.base, cmp = $("#al-t-compare").checked;
    if (cmp && !base) { testSay(T("aliases.noBase", "This registry has no base alias to compare with."), true); return; }
    S.test.busy = true;
    S.test.ctl = new AbortController();
    const signal = S.test.ctl.signal;
    drawTest();
    testSay(T("aliases.thinkingStatus", "Generating…"));
    const aliasLog = $("#al-t-alias-log"), baseLog = $("#al-t-base-log");
    addBubble(aliasLog, "al-user", text);
    if (cmp) addBubble(baseLog, "al-user", text);
    const aliasHist = S.test.hist[alias] || (S.test.hist[alias] = []);
    const jobs = [streamOne(alias, text, aliasHist, signal, aliasLog)];
    if (cmp) jobs.push(streamOne(base, text, S.test.baseHist, signal, baseLog));
    try {
      const results = await Promise.allSettled(jobs);
      const bad = results.find(x => x.status === "rejected");
      if (bad) {
        if (bad.reason && bad.reason.name !== "AbortError") { S.test.ctl.abort(); throw bad.reason; }
        testSay(T("aliases.stopped", "Stopped."));
      } else testSay(T("aliases.done", "Done"));
    } catch (e) {
      if (e.name === "AbortError") testSay(T("aliases.stopped", "Stopped."));
      else testSay(e.message || String(e), true);
    } finally {
      S.test.busy = false; S.test.ctl = null;
      drawTest();
    }
  }
  async function generatePrompts() {
    if (S.test.busy) return;
    if (!S.test.alias) { testSay(T("aliases.pickAlias", "Pick an alias first."), true); return; }
    $("#al-t-prompts-btn").disabled = true;
    testSay(T("aliases.generating", "Asking the base model for test prompts…"));
    try {
      const r = await call("v1/lora/aliases/test-prompts", { name: S.test.alias, n: 5 });
      if (!r.ok) { testSay(errText(r), true); return; }
      S.test.prompts = r.data.prompts || [];
      drawPrompts($("#al-t-prompts"), S.test.prompts, runPrompt);
      testSay(S.test.prompts.length ? T("aliases.promptsReady", "{n} test prompts ready from {base}", { n: S.test.prompts.length, base: r.data.base }) : T("aliases.noPrompts", "No prompts returned."), !S.test.prompts.length);
    } catch (e) { if (!e.locked) testSay(String(e.message || e), true); }
    finally { drawTest(); }
  }

  /* ---- wiring ---- */
  $("#al-new").onclick = openNew;
  $("#al-refresh").onclick = () => { say(""); load(); };
  $("#al-cancel").onclick = closeEditor;
  $("#al-form").onsubmit = e => { e.preventDefault(); save(); };
  for (const id of ["#al-f-name", "#al-f-display", "#al-f-status", "#al-f-purpose", "#al-f-about", "#al-f-looped"]) {
    const node = $(id);
    node.addEventListener("input", () => scheduleValidate(250));
    node.addEventListener("change", () => scheduleValidate(150));
  }
  $("#al-add-btn").onclick = addAdapter;
  $("#al-t-alias").onchange = () => selectTestAlias($("#al-t-alias").value);
  $("#al-t-compare").onchange = drawTest;
  $("#al-t-form").onsubmit = e => { e.preventDefault(); const input = $("#al-t-input"); const t = input.value; input.value = ""; runPrompt(t); };
  $("#al-t-input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!S.test.busy) $("#al-t-form").requestSubmit ? $("#al-t-form").requestSubmit() : $("#al-t-form").onsubmit(e); } });
  $("#al-t-stop").onclick = () => { if (S.test.ctl) S.test.ctl.abort(); };
  $("#al-t-clear").onclick = clearTest;
  $("#al-t-prompts-btn").onclick = generatePrompts;
  $("#al-confirm-no").onclick = () => $("#al-confirm").close("no");
  // the shared #auth form is owned by earlier tab scripts; refresh once a submitted key is stored
  const auth = $("#auth");
  if (auth) auth.addEventListener("submit", () => setTimeout(() => { if (!shown()) return; reloadSoon(); }, 0));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); else clearTimeout(timer); });
  window.addEventListener("basalt:tab", e => { if (e.detail === "aliases") tick(); else clearTimeout(timer); });
  if (typeof window !== "undefined" && window.BTI18N && window.BTI18N.onChange) {
    window.BTI18N.onChange(() => draw());
  }
  if (shown()) tick();
}

if (typeof document !== "undefined" && document.querySelector && document.querySelector("#al-body")) boot();
if (typeof module !== "undefined") module.exports = { size, testAliases, baseAlias, stackSize, rankText, targetsText, adapterLabel, statusLabel, protectedText, draftBody, draftWeights, defaultWeight, weightText, clampWeight, maxPacked, chip, drawTable, drawStack, drawPicker, drawMessages, drawPrompts };
