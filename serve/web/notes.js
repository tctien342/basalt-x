"use strict";
// BASALT-X notes page. Every data field is shown as text: textContent and created elements only, never markup strings.
// The render functions take data and fill elements; the boot code at the bottom runs only on the notes page.
const $ = s => document.querySelector(s);
const num = v => typeof v === "number" && Number.isFinite(v);
const p2 = n => String(n).padStart(2, "0");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = String(text);
  return e;
}
function btn(label, cls, onclick) {
  const b = el("button", "btn" + (cls ? " " + cls : ""), label);
  b.type = "button";
  if (onclick) b.onclick = onclick;
  return b;
}
function field(label, input, id) {
  const f = el("div", "nt-field"), l = el("label", "", label);
  input.id = id; l.htmlFor = id;
  f.append(l, input);
  return f;
}
const when = s => {
  if (!num(s)) return "-";
  const d = new Date(s * 1000);
  return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())} ${p2(d.getHours())}:${p2(d.getMinutes())}`;
};
const size = n => !num(n) ? "-" : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MiB` : n >= 1024 ? `${(n / 1024).toFixed(1)} KiB` : `${n} B`;
const json = v => v == null ? "null" : JSON.stringify(v);
const total = o => Object.values(o && typeof o === "object" ? o : {}).reduce((t, n) => t + (num(n) ? n : 0), 0);
const parts = o => Object.entries(o && typeof o === "object" ? o : {}).map(([k, n]) => `${k} ${n}`).join(", ");
// the dream run id is its UTC start: 20261216T031200Z
function runTime(id) {
  const m = /^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/.exec(String(id));
  return m ? when(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) / 1000) : String(id);
}
function runLine(r) {
  const out = [runTime(r.run), `applied ${total(r.applied)}${parts(r.applied) ? ` (${parts(r.applied)})` : ""}`,
    `refused ${total(r.refused)}${parts(r.refused) ? ` (${parts(r.refused)})` : ""}`,
    `notes ${r.notes_before ?? "-"} → ${r.notes_after ?? "-"}`, `global ${r.global_before ?? "-"} → ${r.global_after ?? "-"} tok`];
  if (r.cancelled) out.push("cancelled");
  if (r.undone) out.push("undone");
  return out.join(" · ");
}
function resultLine(res) {
  if (!res || typeof res !== "object") return "";
  if (res.error) return `Refused: ${typeof res.error === "string" ? res.error : json(res.error)}`;
  const extra = Array.isArray(res.similar) ? ` · similar: ${res.similar.map(x => (x && x.id) || x).join(", ")}` : "";
  return [res.status, res.id].filter(Boolean).join(" ") + extra;
}

/* ---- render functions ---- */
function gbar(tokens, cap, target) {
  const bar = el("div", "meter nt-gbar"), fill = el("i"), mark = el("b");
  if (tokens > cap) bar.dataset.level = "warn";
  fill.style.width = `${cap > 0 ? Math.min(100, tokens / cap * 100) : 0}%`;
  mark.style.left = `${cap > 0 ? Math.min(100, target / cap * 100) : 0}%`;
  mark.title = `dream target ${target}`;
  bar.title = `${tokens} of ${cap} tokens; the dream shrinks the block to ${target}`;
  bar.append(fill, mark);
  return bar;
}
function fig(label, value) {
  const f = el("div", "nt-fig");
  f.append(el("span", "k", label), el("span", "v", value));
  return f;
}
// ov = /notes/overview, last = newest dream run summary or null, pickCat(slug) filters the list
function renderOverview(box, ov, last, pickCat, activeCat) {
  const st = (ov && ov.stats) || {}, g = (ov && ov.global) || {};
  const kids = [fig("Live notes", st.live ?? "-"), fig("Deleted", st.deleted ?? "-"), fig("Store size", size(st.bytes))];
  const gl = el("div", "nt-fig");
  gl.append(el("span", "k", "Global block tokens"), el("span", "v", `${g.tokens ?? "-"} / ${g.cap ?? "-"}`));
  if (num(g.tokens) && num(g.cap)) gl.append(gbar(g.tokens, g.cap, g.target));
  kids.push(gl);
  if ((st.categories || []).length) {
    const cats = el("div", "seg nt-cats");
    cats.setAttribute("role", "group"); cats.setAttribute("aria-label", "Filter by category");
    for (const c of st.categories) {
      const b = el("button", "", c.slug);
      b.type = "button"; b.title = c.about || "";
      b.setAttribute("aria-pressed", String(c.slug === activeCat));
      b.append(el("em", "", c.deleted ? `${c.live} +${c.deleted}` : String(c.live)));
      if (pickCat) b.onclick = () => pickCat(c.slug);
      cats.append(b);
    }
    kids.push(cats);
  }
  const d = ov && ov.dream;
  kids.push(el("div", "nt-last", last ? `Last dream: ${runLine(last)}` : d && d.last_night ? `Last dream night: ${d.last_night}` : "No dream run yet."));
  box.replaceChildren(...kids);
}

function renderNoteRow(n, selected, pick) {
  const row = el("button", "nt-row" + (n.deleted ? " gone" : ""));
  row.type = "button";
  row.setAttribute("aria-current", String(!!selected));
  const head = el("div", "nt-rh");
  head.append(el("span", "nt-title", n.title), el("span", "badge" + (n.kind === "mistake" ? " warn" : ""), `${n.category} · ${n.kind}`));
  if (n.deleted) head.append(el("span", "badge err", n.replaced_by ? `replaced by ${n.replaced_by}` : "deleted"));
  row.append(head, el("div", "nt-text", n.text),
    el("div", "nt-meta", `${n.id} · updated ${when(n.updated)} · ${n.hits ?? 0} hits · ${n.revs ?? 0} rev`));
  if (pick) row.onclick = () => pick(n.id);
  return row;
}
function renderList(box, data, selId, pick) {
  const notes = (data && data.notes) || [];
  box.replaceChildren(...(notes.length ? notes.map(n => renderNoteRow(n, n.id === selId, pick)) : [el("div", "nt-empty", "No notes.")]));
}
function renderPager(box, totalN, offset, limit, go) {
  if (!(totalN > limit)) { box.replaceChildren(); return; }
  const prev = btn("Prev", "", () => go(Math.max(0, offset - limit))), next = btn("Next", "", () => go(offset + limit));
  prev.disabled = offset <= 0; next.disabled = offset + limit >= totalN;
  box.replaceChildren(prev, el("span", "", `${offset + 1}–${Math.min(totalN, offset + limit)} of ${totalN}`), next);
}

function revItem(h, revert) {
  const r = el("div", "nt-rev"), head = el("div", "nt-rh");
  head.append(el("span", "nt-id", `rev ${h.rev}`), el("span", "badge", h.op), el("span", "nt-meta", `${h.source ?? ""} · ${when(h.at)} · ${h.batch ?? ""}`));
  r.append(head);
  if (h.before != null) r.append(el("div", "nt-meta", `before: ${json(h.before)}`));
  if (h.after != null) r.append(el("div", "nt-meta", `after: ${json(h.after)}`));
  if (revert) r.append(btn("Revert", "", () => revert(h.rev)));
  return r;
}
// note = a /notes/note row with history, or null for the create form
// h = { cats: [slug], save(fields), create(fields), del(why), restore(), revert(rev) }
function renderDetail(box, note, h) {
  const gone = !!(note && note.deleted);
  const title = el("input"), cat = el("input"), kind = el("select"), text = el("textarea"), list = el("datalist");
  title.maxLength = 80; text.maxLength = 1000; text.rows = 7;
  cat.setAttribute("list", "nt-cats");
  list.id = "nt-cats";
  for (const c of h.cats || []) list.append(el("option", "", c));
  for (const k of ["fact", "pref", "decision", "mistake"]) { const o = el("option", "", k); o.value = k; kind.append(o); }
  title.value = note ? note.title : ""; cat.value = note ? note.category : ""; kind.value = note ? note.kind : "fact"; text.value = note ? note.text : "";
  for (const i of [title, cat, kind, text]) { i.disabled = gone; i.oninput = i.onchange = () => h.touch && h.touch(); }
  const msg = el("div", "nt-msg");
  const two = el("div", "nt-two");
  two.append(field("Category", cat, "f-ecat"), field("Kind", kind, "f-ekind"));
  const kids = [list, field("Title", title, "f-etitle"), two, field("Text", text, "f-etext")];
  const acts = el("div", "nt-actions"), read = () => ({ title: title.value.trim(), text: text.value, category: cat.value.trim(), kind: kind.value });
  kids.push(acts);
  if (!note) {
    acts.append(btn("Create", "primary", () => h.create(read(), msg)));
  } else if (gone) {
    acts.append(btn("Restore", "primary", () => h.restore(msg)));
  } else {
    const why = el("input"), ask = el("div", "nt-actions");
    why.placeholder = "Why delete?"; why.maxLength = 200; ask.hidden = true;
    ask.append(why, btn("Confirm delete", "danger", () => h.del(why.value.trim(), msg)), btn("Cancel", "", () => { ask.hidden = true; }));
    acts.append(btn("Save", "primary", () => h.save(read(), msg)), btn("Delete", "danger", () => { ask.hidden = false; }));
    kids.push(ask);
  }
  kids.push(msg);
  if (gone) kids.push(el("div", "nt-msg", `Deleted ${when(note.deleted)}${note.replaced_by ? `, replaced by ${note.replaced_by}` : ""}.`));
  if (note) {
    kids.push(el("div", "nt-meta", `${note.id} · created ${when(note.created)} · updated ${when(note.updated)} · ${note.hits ?? 0} hits · ${note.revs ?? 0} revisions`));
    const hist = el("div", "nt-hist");
    hist.append(el("div", "nt-sub", "History"));
    for (const x of note.history || []) hist.append(revItem(x, h.revert));
    if (!(note.history || []).length) hist.append(el("div", "nt-empty", "No revisions."));
    kids.push(hist);
  }
  box.replaceChildren(...kids);
}

function renderGlobal(box, g) {
  const kids = [];
  if (num(g.tokens) && num(g.cap)) kids.push(gbar(g.tokens, g.cap, g.target));
  kids.push(el("div", "nt-meta", `rev ${g.rev ?? "-"} · ${g.tokens ?? "-"} / ${g.cap ?? "-"} tokens · dream target ${g.target ?? "-"}`),
    el("pre", "nt-pre global", g.text || "(empty)"),
    el("div", "nt-msg", "Changes apply to NEW conversations; running conversations keep the block they started with."));
  if (g.placement) kids.push(el("div", "nt-meta", `Placement: ${g.placement}`));
  box.replaceChildren(...kids);
}

// state = ov.dream or null; the controls are built by renderDream, the run list by renderDreamLog
function dreamLabel(d) {
  if (!d) return "not configured";
  if (!d.active) return `idle · window ${d.window ?? "-"} ${d.tz ?? ""} · idle ${d.idle_min ?? "-"} min`;
  return `running${d.step ? ` · ${d.step}` : ""}${num(d.started) ? ` · since ${when(d.started)}` : ""}`;
}
function renderDream(box, d, h) {
  const run = btn("Run now", "primary", () => h.run(msg)), cancel = btn("Cancel", "danger", () => h.cancel(msg));
  const msg = el("div", "nt-msg"), acts = el("div", "nt-actions");
  run.disabled = !d || d.active; cancel.disabled = !d || !d.active;
  acts.append(run, cancel);
  const log = el("div", "nt-ops");
  box.replaceChildren(el("div", "nt-meta", `State: ${dreamLabel(d)}`), acts, msg, el("div", "nt-sub", "Runs"), log);
  return { log, msg };
}
// runs = /notes/dream/log .runs; h = { ops(run, slot), undo(run) }
function renderDreamLog(log, runs, h) {
  const kids = [];
  for (const r of runs || []) {
    const row = el("div", "nt-run"), slot = el("div", "nt-ops");
    row.append(el("div", "nt-meta", runLine(r)));
    const acts = el("div", "nt-actions"), undo = btn("Undo run", "danger", () => h.undo(r.run, slot));
    undo.disabled = !!r.undone;
    acts.append(btn("Ops", "", () => h.ops(r.run, slot)), undo);
    row.append(acts, slot);
    kids.push(row);
  }
  log.replaceChildren(...(kids.length ? kids : [el("div", "nt-empty", "No dream runs yet.")]));
}
function renderBatch(slot, b) {
  const revs = (b && b.revs) || [];
  slot.replaceChildren(...(revs.length ? revs.map(r => {
    const x = revItem(r, null);
    if (r.note_id) x.firstChild.append(el("span", "nt-id", r.note_id));
    return x;
  }) : [el("div", "nt-empty", "No ops.")]));
}

/* ---- page ---- */
function boot() {
  const S = { cat: "", del: false, q: "", offset: 0, limit: 50, sel: null, cats: [], last: null, ov: null, glob: null, dreamActive: false, rev: null, stamp: null, dirty: false, dsig: null, runs: [], note: null };
  let apiKey = "", timer = 0, qTimer = 0, ticking = false;
  try { apiKey = sessionStorage.getItem("basalt.key") || ""; } catch (e) { /* restricted storage */ }
  // the stamp poll runs only while the Notes tab is on screen (no shell = always)
  const shown = () => !document.hidden && !(typeof window !== "undefined" && window.basaltTab && window.basaltTab() !== "notes");
  const status = (t, bad) => { $("#nt-status").textContent = t; $("#nt-status").dataset.s = bad ? "err" : ""; };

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
  async function get(path) {
    const r = await call(path);
    if (!r.ok) throw new Error((r.data && r.data.error && r.data.error.message) || `HTTP ${r.status}`);
    return r.data;
  }
  const errText = r => (r.data && r.data.error && (r.data.error.message || r.data.error)) || (r.data && r.data.skipped) || `HTTP ${r.status}`;
  function say(msg, text, bad) { if (msg) { msg.textContent = String(text); msg.className = "nt-msg" + (bad ? " err" : ""); } }

  /* the "Saved · Undo" strip */
  function toast(label, batch) {
    const t = $("#toast");
    if (!batch) { t.hidden = true; return; }
    const undo = btn("Undo", "", async () => {
      const r = await call("notes/undo", { batch });
      t.replaceChildren(el("span", "", r.ok ? `Undone (${r.data.reverted} reverted)` : `Undo failed: ${errText(r)}`));
      refreshAll();
    });
    t.replaceChildren(el("span", "", label), undo);
    t.hidden = false;
  }

  /* overview, polled */
  function drawOverview() { renderOverview($("#ov"), S.ov, S.last, slug => { S.cat = S.cat === slug ? "" : slug; S.offset = 0; $("#f-cat").value = S.cat; loadList(); drawOverview(); }, S.cat); }
  function drawCats() {
    const sel = $("#f-cat"), cur = S.cat, opts = [el("option", "", "All categories")];
    opts[0].value = "";
    for (const c of S.cats) { const o = el("option", "", c); o.value = c; opts.push(o); }
    sel.replaceChildren(...opts); sel.value = cur;
  }
  async function loadOverview() {
    try {
      S.ov = await get("notes/overview");
      status("");
      S.cats = ((S.ov.stats || {}).categories || []).map(c => c.slug);
      const live = (S.ov.stats || {}).live;
      $("#tab-count-notes").textContent = num(live) ? String(live) : "";
      drawCats(); drawOverview();
      const d = S.ov.dream, was = S.dreamActive;
      S.dreamActive = !!(d && d.active);
      const sig = json(d);
      if (sig !== S.dsig) { S.dsig = sig; renderDreamHead(); }
      $("#dream-sub").textContent = dreamLabel(d);
      if (was && !S.dreamActive) refreshAll();
      if (S.ov.global && S.ov.global.rev !== S.rev) { S.rev = S.ov.global.rev; loadGlobal(); }
    } catch (e) { if (!e.locked) status(`Offline · ${e.message}`, true); }
  }
  // /notes/stamp every 3 s (2 s while a dream runs); the rest is fetched only when it moved
  async function tick() {
    clearTimeout(timer);
    if (!shown() || ticking) return;
    ticking = true;
    try {
      const st = await get("notes/stamp");
      status("");
      if (st.stamp !== S.stamp || st.dream_active !== S.dreamActive) {
        const first = S.stamp === null;
        S.stamp = st.stamp;
        await loadOverview();
        if (!first) { loadList(); loadGlobal(); loadDreamLog(); refreshDetail(); }
      } else if (S.dreamActive) await loadOverview();
    } catch (e) { if (!e.locked) status(`Offline · ${e.message}`, true); }
    ticking = false;
    clearTimeout(timer);
    if (shown()) timer = setTimeout(tick, S.dreamActive ? 2000 : 3000);
  }
  // the open note changed under the user: reload it, or when the form was edited say so
  async function refreshDetail() {
    const n = S.note;
    if (!n) return;
    try {
      const cur = await get(`notes/note?id=${encodeURIComponent(n.id)}`);
      if (cur.revs === n.revs && cur.updated === n.updated && cur.deleted === n.deleted) return;
      if (S.dirty) {
        const stale = $("#stale");
        stale.replaceChildren(el("span", "", "This note changed elsewhere — reload"), btn("Reload", "", () => openNote(n.id)));
        stale.hidden = false;
      } else openNote(n.id);
    } catch (e) { /* the stamp poll reports */ }
  }

  /* list and detail */
  async function loadList() {
    const q = new URLSearchParams({ limit: String(S.q ? 20 : S.limit), offset: String(S.offset), deleted: S.del ? "1" : "0" });
    if (S.cat) q.set("category", S.cat);
    if (S.q) q.set("q", S.q);
    try {
      const d = await get(`notes/list?${q}`);
      renderList($("#nt-rows"), d, S.sel, id => openNote(id, true));
      $("#list-count").textContent = S.q ? `${d.notes.length} of ${d.total} match` : `${d.total} note${d.total === 1 ? "" : "s"}`;
      renderPager($("#pager"), S.q ? 0 : d.total, S.offset, S.limit, o => { S.offset = o; loadList(); });
    } catch (e) { if (!e.locked) $("#list-count").textContent = e.message; }
  }
  const handlers = () => ({
    cats: S.cats,
    touch() { S.dirty = true; },
    async create(f, msg) {
      const body = { category: f.category, text: f.text, kind: f.kind };
      if (f.title) body.title = f.title;
      const r = await call("notes/create", body);
      if (!r.ok) return say(msg, errText(r), true);
      const res = r.data.result || {};
      say(msg, resultLine(res), !!res.error);
      if (!res.error) { toast(`Saved ${res.id || ""}`, r.data.batch); refreshAll(); if (res.id) openNote(res.id); }
    },
    async save(f, msg) {
      const n = S.note, body = { id: n.id };
      for (const k of ["title", "text", "kind", "category"]) if (f[k] !== n[k]) body[k] = f[k];
      if (Object.keys(body).length === 1) return say(msg, "Nothing changed.");
      const r = await call("notes/edit", body);
      if (!r.ok) return say(msg, errText(r), true);
      S.dirty = false;
      const bad = (r.data.results || []).find(x => x && x.error);
      say(msg, bad ? resultLine(bad) : "", !!bad);
      if (!bad) toast("Saved", r.data.batch);
      refreshAll(); openNote((r.data.results || []).map(x => x && x.id).find(Boolean) || n.id);
    },
    async del(why, msg) {
      const r = await call("notes/delete", { id: S.note.id, why: why || "deleted in the notes page" });
      if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
      toast("Deleted", r.data.batch); refreshAll(); openNote(S.note.id);
    },
    async restore(msg) {
      const r = await call("notes/restore", { id: S.note.id });
      if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
      toast("Restored", r.data.batch); refreshAll(); openNote(S.note.id);
    },
    async revert(rev) {
      const r = await call("notes/revert", { rev });
      if (!r.ok || (r.data.result || {}).error) return toastText(r.ok ? resultLine(r.data.result) : errText(r));
      toast(`Reverted rev ${rev}`, r.data.batch); refreshAll(); openNote(S.note.id);
    },
  });
  function toastText(t) { const x = $("#toast"); x.replaceChildren(el("span", "", t)); x.hidden = false; }
  const narrow = () => typeof matchMedia === "function" && matchMedia("(max-width: 860px)").matches;
  const toDetail = () => { if (narrow()) { const d = $("#nt-detail"); if (d && d.scrollIntoView) d.scrollIntoView({ block: "start", behavior: "smooth" }); } };
  async function openNote(id, scroll) {
    S.sel = id;
    try {
      S.note = await get(`notes/note?id=${encodeURIComponent(id)}`);
      S.dirty = false; $("#stale").hidden = true;
      $("#detail-title").textContent = S.note.title;
      $("#detail-sub").textContent = S.note.id;
      renderDetail($("#detail"), S.note, handlers());
      loadList();
      if (scroll) toDetail();
    } catch (e) { if (!e.locked) toastText(e.message); }
  }
  function newNote(scroll) {
    S.sel = null; S.note = null; S.dirty = false; $("#stale").hidden = true;
    $("#detail-title").textContent = "New note"; $("#detail-sub").textContent = "";
    renderDetail($("#detail"), null, handlers());
    loadList();
    if (scroll) toDetail();
  }

  /* global block and dream */
  async function loadGlobal() {
    try { const g = await get("notes/global"); renderGlobal($("#glob"), g); $("#glob-sub").textContent = `rev ${g.rev} · ${g.tokens} / ${g.cap} tokens`; } catch (e) { /* the overview poll reports */ }
  }
  function dreamHandlers() {
    return {
      async run(msg) {
        const r = await call("notes/dream/run", {});
        say(msg, r.ok ? "Dream started." : `Not started: ${(r.data && (r.data.skipped || (r.data.error && r.data.error.message))) || r.status}`, !r.ok);
        loadOverview();
      },
      async cancel(msg) { const r = await call("notes/dream/cancel", {}); say(msg, r.ok ? (r.data.cancelled ? "Cancelling." : "Nothing to cancel.") : errText(r), !r.ok); loadOverview(); },
    };
  }
  function renderDreamHead() {
    if (!S.ov) return;
    renderDreamLog(renderDream($("#dream"), S.ov.dream, dreamHandlers()).log, S.runs, logHandlers());
  }
  function logHandlers() {
    return {
      async ops(run, slot) {
        if (slot.children.length) { slot.replaceChildren(); return; }
        const r = await call(`notes/batch?id=${encodeURIComponent(run)}`);
        if (r.ok) renderBatch(slot, r.data); else slot.replaceChildren(el("div", "nt-msg err", errText(r)));
      },
      async undo(run, slot) {
        if (!confirm(`Undo dream run ${run}?`)) return;
        const r = await call("notes/undo", { batch: run });
        slot.replaceChildren(el("div", r.ok ? "nt-msg" : "nt-msg err", r.ok ? `Undone (${r.data.reverted} reverted)` : errText(r)));
        refreshAll();
      },
    };
  }
  async function loadDreamLog() {
    try {
      S.runs = (await get("notes/dream/log?limit=20")).runs || [];
      S.last = S.runs[0] || null;
      renderDreamHead(); drawOverview();
    } catch (e) { /* the overview poll reports */ }
  }
  function refreshAll() { loadList(); loadGlobal(); loadDreamLog(); loadOverview(); }

  /* wiring */
  $("#auth").onsubmit = e => {
    e.preventDefault(); apiKey = $("#key").value.trim();
    try { sessionStorage.setItem("basalt.key", apiKey); } catch (x) { /* restricted storage */ }
    start();
  };
  $("#f-cat").onchange = () => { S.cat = $("#f-cat").value; S.offset = 0; loadList(); drawOverview(); };
  $("#f-del").onchange = () => { S.del = $("#f-del").checked; S.offset = 0; loadList(); };
  $("#f-q").oninput = () => { clearTimeout(qTimer); qTimer = setTimeout(() => { S.q = $("#f-q").value.trim(); S.offset = 0; loadList(); }, 300); };
  $("#new-note").onclick = () => newNote(true);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); else clearTimeout(timer); });
  if (typeof window !== "undefined" && window.addEventListener) window.addEventListener("basalt:tab", e => { if (e.detail === "notes") tick(); else clearTimeout(timer); });
  function start() { S.stamp = null; tick(); loadList(); loadGlobal(); loadDreamLog(); newNote(); if (!shown()) loadOverview(); }
  start();
}

if (typeof document !== "undefined" && document.querySelector && document.querySelector("#notes-root")) boot();
