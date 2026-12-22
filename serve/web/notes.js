"use strict";
// BASALT-X notes tab: rail | list | detail, search, dream drawer, keyboard, hash routing.
// Every data field is shown as text: textContent and created elements only, never markup strings.
// The pure functions and render functions take data and fill elements; the boot code at the bottom runs only on the page.
const $ = s => document.querySelector(s);
const num = v => typeof v === "number" && Number.isFinite(v);
const p2 = n => String(n).padStart(2, "0");
const PAGE = 50, SEARCH_MAX = 20, STALE_DAYS = 14, TOKEN_CAP = 2048, TEXT_MAX = 1000;
const KINDS = ["fact", "pref", "decision", "mistake"], FILTER_KINDS = ["pref", "fact", "decision", "mistake"];
const MAX_TAGS = 3, ABOUT_MAX = 120, MISTAKES = "all:mistake";   // MISTAKES: the rail's "All mistakes" view (All notes + the kind filter)
const SORTS = ["updated", "hits", "created"];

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
function link(label, onclick) {
  const b = el("button", "nt-link", label);
  b.type = "button"; b.onclick = onclick;
  return b;
}
// one sentence per key (English here, the dictionary's when it has the key), {name} placeholders
function T(key, en, params) {
  const i18n = typeof window !== "undefined" && window.BTI18N;
  let s = i18n && i18n.t(key) !== key ? i18n.t(key) : en;
  for (const k of Object.keys(params || {})) s = s.replace(new RegExp(`\\{${k}\\}`, "g"), params[k]);
  return s;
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
const noteNum = id => { const n = Number(String(id ?? "").split("#").pop()); return Number.isInteger(n) && n > 0 ? n : null; };
// a server with tags (and kind/tag filters, project aliases); without it the page shows none of them
const isNew = ov => !!ov && Array.isArray(ov.tags);
const kindLabel = k => T("notes.kind." + k, String(k));
const capital = s => String(s ?? "").charAt(0).toUpperCase() + String(s ?? "").slice(1);
// "#Git, testing" -> ["git", "testing"]: the slugs typed into a tag or alias field
const slugs = s => [...new Set(String(s ?? "").split(/[\s,]+/).map(x => x.replace(/^#+/, "").toLowerCase()).filter(Boolean))];
// the kind badge and tag chips of a note that has tags; pick(kind, tag) makes them filters (null = leave as it is)
function chips(n, pick, tagName = "span") {
  if (!n || !Array.isArray(n.tags)) return [];
  const one = (cls, label, kind, tag) => {
    const c = el(tagName, cls, label);
    if (tagName === "button") c.type = "button";
    if (pick) { c.className += " nt-pick"; c.onclick = ev => { if (ev && ev.stopPropagation) ev.stopPropagation(); pick(kind, tag); }; }
    return c;
  };
  return [...(n.kind ? [one("badge", kindLabel(n.kind), n.kind, null)] : []), ...n.tags.map(t => one("nt-tag", `#${t}`, null, t))];
}
function chipBox(list) { const b = el("div", "nt-chips"); b.append(...list); return b; }

/* ---- pure functions ---- */
// #notes[/<cat>[/<n>]] -> { cat, id }: cat is "" (default), a slug, "all" or "deleted"; id the note number or null
function parseRoute(hash) {
  const parts = String(hash || "").replace(/^#\/?/, "").split("/");
  if (parts[0].toLowerCase() !== "notes") return { cat: "", id: null };
  let cat = parts[1] || "";
  try { cat = decodeURIComponent(cat); } catch (e) { /* keep the raw segment */ }
  const n = parts[2] && /^\d+$/.test(parts[2]) ? Number(parts[2]) : null;
  return { cat, id: n > 0 ? n : null };
}
function routeHash(cat, id) {
  const n = noteNum(id);
  return !cat ? "#notes" : `#notes/${encodeURIComponent(cat)}${n ? `/${n}` : ""}`;
}
// ctx: { tab, drawer, typing (focus in a form field), chat (focus in the chat panel), editing, q (search text), searchFocus,
//   canEdit, narrow, open (a note is shown over the list) } -> the action name or null
function keyAction(ev, c) {
  if (!ev || !c || c.tab !== "notes" || c.chat || ev.defaultPrevented || ev.isComposing) return null;
  const k = ev.key;
  if (k === "Escape") {
    if (c.drawer) return "close-drawer";
    if (c.editing) return "cancel-edit";
    if (c.q || c.searchFocus) return "clear-search";
    return c.narrow && c.open ? "back" : null;
  }
  if (k === "Enter" && (ev.ctrlKey || ev.metaKey) && !ev.altKey) return c.editing && !c.drawer ? "save" : null;
  if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.shiftKey || c.typing || c.drawer) return null;
  if (k === "/") return "focus-search";
  if (c.editing) return null;
  if (k === "j") return "next";
  if (k === "k") return "prev";
  if (k === "e") return c.canEdit ? "edit" : null;
  if (k === "n") return "new";
  return null;
}
const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const queryWords = q => [...new Set(String(q || "").toLowerCase().split(/\s+/).filter(w => w.length >= 2))].sort((a, b) => b.length - a.length);
// fills `box` with text nodes and <mark> elements: each query word, case-insensitive, regex characters escaped
function highlight(box, text, query) {
  const s = String(text ?? ""), words = queryWords(query);
  if (!words.length) { box.textContent = s; return; }
  const re = new RegExp(words.map(escRe).join("|"), "gi"), out = [];
  let at = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > at) out.push(document.createTextNode(s.slice(at, m.index)));
    out.push(el("mark", "", m[0]));
    at = m.index + m[0].length;
  }
  if (at < s.length) out.push(document.createTextNode(s.slice(at)));
  box.replaceChildren(...out);
}
// a one-line window of `text` that shows the first query match (the row preview is clipped to one line)
function snippet(text, query) {
  const s = String(text ?? "").replace(/\s+/g, " "), words = queryWords(query);
  if (!words.length) return s;
  const i = s.search(new RegExp(words.map(escRe).join("|"), "i"));
  return i > 48 ? "…" + s.slice(i - 24) : s;
}
const isStale = (n, nowSec) => !!n && !n.deleted && !(n.hits > 0) && num(n.created) && n.created < nowSec - STALE_DAYS * 86400;
function relTime(sec, nowSec) {
  if (!num(sec)) return "-";
  const d = Math.max(0, nowSec - sec);
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  if (d < 30 * 86400) return `${Math.floor(d / 86400)}d ago`;
  if (d < 365 * 86400) return `${Math.floor(d / (30 * 86400))}mo ago`;
  return `${Math.floor(d / (365 * 86400))}y ago`;
}
// rows grouped by category in `order`; a category not in order follows, by slug; relevance order kept inside a group
function groupResults(rows, order) {
  const by = new Map();
  for (const r of rows || []) { if (!by.has(r.category)) by.set(r.category, []); by.get(r.category).push(r); }
  const known = (order || []).filter(c => by.has(c)), rest = [...by.keys()].filter(c => !known.includes(c)).sort();
  return [...known, ...rest].map(cat => ({ cat, rows: by.get(cat) }));
}
// search rows with a literal match of a query word (title or text) go in category groups; the rest (vector neighbours) are "related by meaning"
function splitResults(rows, query) {
  const words = queryWords(query);
  if (!words.length) return { literal: rows || [], related: [] };
  const hit = n => { const s = `${n.title ?? ""}\n${n.text ?? ""}`.toLowerCase(); return words.some(w => s.includes(w)); };
  const literal = [], related = [];
  for (const n of rows || []) (hit(n) ? literal : related).push(n);
  return { literal, related };
}
// the id `delta` away from `cur` in `ids`, stopping at both ends; no current note -> the first (j) / last (k)
function moveSel(ids, cur, delta) {
  if (!ids || !ids.length) return null;
  const i = ids.indexOf(cur);
  if (i < 0) return delta > 0 ? ids[0] : ids[ids.length - 1];
  return ids[Math.min(ids.length - 1, Math.max(0, i + delta))];
}
function zoned(ms, tz) {
  const f = new Intl.DateTimeFormat("en-US", { timeZone: tz || undefined, hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric", second: "numeric" });
  const o = {};
  for (const p of f.formatToParts(new Date(ms))) o[p.type] = Number(p.value);
  o.hour %= 24;
  return o;
}
const zoneOffset = (ms, tz) => { const p = zoned(ms, tz); return Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second) - Math.floor(ms / 1000) * 1000; };
// the next start of "HH:MM-HH:MM" (wall clock in `tz`) after nowMs, as epoch ms; null when unknown
function nextWindow(window, tz, nowMs) {
  const m = /^\s*(\d{1,2}):(\d{2})\s*-/.exec(String(window ?? ""));
  if (!m || !num(nowMs) || +m[1] > 23 || +m[2] > 59) return null;
  try {
    const p = zoned(nowMs, tz);
    for (let add = 0; add < 3; add++) {
      const wall = Date.UTC(p.year, p.month - 1, p.day + add, +m[1], +m[2]);
      const t = wall - zoneOffset(wall - zoneOffset(nowMs, tz), tz);
      if (t > nowMs) return t;
    }
  } catch (e) { /* unknown time zone */ }
  return null;
}
// "01:00 GMT+7": the next window start as wall-clock time in the DREAM's zone (not the viewer's), with Intl's short zone name (the tz id if it has none)
function windowLabel(window, tz, nowMs) {
  const nx = nextWindow(window, tz, nowMs);
  if (nx == null) return null;
  try {
    const parts = new Intl.DateTimeFormat("en-US", { timeZone: tz || undefined, hourCycle: "h23", hour: "2-digit", minute: "2-digit", timeZoneName: "short" }).formatToParts(new Date(nx));
    const o = {};
    for (const p of parts) o[p.type] = p.value;
    return `${o.hour === "24" ? "00" : o.hour}:${o.minute} ${o.timeZoneName || tz || ""}`.trim();
  } catch (e) { return null; }
}
// the dream chip text: "Dream idle · next 01:00 · last: 3 ops"
function chipText(d, last, nowMs) {
  if (!d) return "";
  let t;
  if (d.active) t = `Dream running${d.step ? ` · ${d.step}` : ""}`;
  else {
    const nx = windowLabel(d.window, d.tz, nowMs);
    t = `Dream idle · ${nx ? `next ${nx}` : `window ${d.window ?? "-"}${d.tz ? ` ${d.tz}` : ""}`}`;
  }
  if (last) t += last.cancelled ? " · last: cancelled" : last.nothing ? " · last: nothing to tidy" : ` · last: ${total(last.applied)} ops`;
  return t;
}
// one rule for every place a category is named: first letter capitalized (ids like mistakes#3 stay as they are)
const catLabel = c => c === "all" ? "All notes" : c === "inbox" ? T("notes.inbox", "Inbox") : c === MISTAKES ? T("notes.allMistakes", "All mistakes") : capital(c);
// rail order: global, general, then the projects by slug (a server without tags: global, mistakes, the others)
function railOrder(ov) {
  const first = isNew(ov) ? ["global", "general"] : ["global", "mistakes"];
  const cats = (((ov && ov.stats) || {}).categories || []).map(c => c.slug).filter(s => !first.includes(s)).sort();
  return [...first, ...cats];
}
function emptyText(cat, q, filtered) {
  // a replacer function keeps `$` in the query literal
  if (filtered) return q ? T("notes.noMatchQuery", "No notes match “{q}” with this filter.", { q: () => q }) : T("notes.noMatch", "No notes match this filter.");
  if (q) return `No notes match “${q}”.`;
  if (cat === "deleted") return "Nothing deleted.";
  if (cat === "inbox") return T("notes.inboxEmpty", "Nothing in the inbox: no note is waiting for review.");
  return `${cat === "all" ? "No notes" : `No notes in ${catLabel(cat)}`} yet. The model saves notes with internal_take_notes; press n to add one.`;
}
function runTime(id) {   // the dream run id is its UTC start: 20261216T031200Z
  const m = /^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/.exec(String(id));
  return m ? when(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) / 1000) : String(id);
}
const stepsOf = r => Array.isArray(r && r.steps) ? r.steps : null;
// time · steps run/considered · calls · tokens in/out · applied/refused · notes A → B · global X → Y tok  (older runs lack steps)
function runLine(r) {
  const out = [runTime(r.run)], st = stepsOf(r);
  if (st) out.push(`steps ${st.filter(x => x && x.status !== "skipped").length}/${st.length}`);
  if (r.calls > 0) out.push(`${r.calls} call${r.calls === 1 ? "" : "s"}`);
  if (r.tokens_in > 0 || r.tokens_out > 0) out.push(`tokens ${r.tokens_in ?? 0}/${r.tokens_out ?? 0}`);
  if (r.nothing) out.push(`Nothing to tidy: ${r.nothing}`);
  else out.push(`applied ${total(r.applied)}`, `refused ${total(r.refused)}`);
  if (num(r.notes_before) && num(r.notes_after)) out.push(`notes ${r.notes_before} → ${r.notes_after}`);
  if (num(r.global_before) && num(r.global_after)) out.push(`global ${r.global_before} → ${r.global_after} tok`);
  return out.join(" · ");
}
const STEP_MARK = { done: "✓ done", skipped: "– skipped", cancelled: "■ cancelled", failed: "✕ failed" };
const counts = o => Object.entries(o && typeof o === "object" ? o : {}).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(", ");
// one compact row per step: name, status word + glyph, why, calls, tokens, ms, applied counts
function stepRow(x) {
  const row = el("div", "nt-step"), st = x && x.status;
  row.dataset.s = String(st);
  row.append(el("span", "nt-sn", x.name), el("span", "nt-ss", STEP_MARK[st] || String(st)));
  const bits = [];
  if (x.why) bits.push(x.why);
  if (x.calls > 0) bits.push(`${x.calls} call${x.calls === 1 ? "" : "s"}`);
  if (x.tokens_in > 0 || x.tokens_out > 0) bits.push(`tokens ${x.tokens_in ?? 0}/${x.tokens_out ?? 0}`);
  if (num(x.ms)) bits.push(x.ms >= 1000 ? `${(x.ms / 1000).toFixed(1)} s` : `${x.ms} ms`);
  if (counts(x.applied)) bits.push(`applied ${counts(x.applied)}`);
  if (counts(x.refused)) bits.push(`refused ${counts(x.refused)}`);
  if (bits.length) row.append(el("span", "nt-sm", bits.join(" · ")));
  return row;
}

/* ---- render functions ---- */
function gmeter(tokens, cap, target, tag) {
  const bar = el(tag || "div", "meter nt-gbar"), fill = el("i"), mark = el("b");
  if (tokens > cap) bar.dataset.level = "warn";
  fill.style.width = `${cap > 0 ? Math.min(100, tokens / cap * 100) : 0}%`;
  mark.style.left = `${cap > 0 ? Math.min(100, target / cap * 100) : 0}%`;
  mark.title = `dream target ${target}`;
  bar.title = `${tokens} of ${cap} tokens; the dream shrinks the block to ${target}`;
  bar.append(fill, mark);
  return bar;
}
function railCounts(ov) {
  const st = (ov && ov.stats) || {}, by = {};
  for (const c of st.categories || []) by[c.slug] = c;
  return { st, by };
}
// the inbox rail count: the notes still processing plus the rejected ones kept for review
function inboxCount(ov) {
  const ib = (ov && ov.stats && ov.stats.inbox) || {};
  return (num(ib.processing) ? ib.processing : 0) + (num(ib.rejected) ? ib.rejected : 0);
}
// ov = /notes/overview; cat = selected; pick(cat)
function renderRail(box, ov, cat, pick) {
  const { st, by } = railCounts(ov), g = (ov && ov.global) || {};
  const item = (slug, count, label) => {
    const b = el("button", "nt-ri"), name = el("span", "nt-rn", label ?? catLabel(slug));
    b.type = "button";
    b.setAttribute("aria-current", String(slug === cat));
    const c = by[slug], aka = c && c.aliases && c.aliases.length ? T("notes.aka", "Also: {names}", { names: c.aliases.join(", ") }) : "";
    if (c && (c.about || aka)) b.title = [c.about, aka].filter(Boolean).join("\n");
    b.append(name, el("span", "num", count ?? 0));
    if (isNew(ov) && c && !c.reserved) for (const line of [c.about, aka]) if (line) b.append(el("span", "nt-rs", line));
    if (pick) b.onclick = () => pick(slug);
    return b;
  };
  const kids = [];
  for (const slug of railOrder(ov)) {
    const it = item(slug, by[slug] ? by[slug].live : 0);
    if (slug === "global" && num(g.tokens) && num(g.cap)) {   // the meter is part of the item: selection covers it
      it.className += " has-meter";
      it.append(gmeter(g.tokens, g.cap, g.target, "span"), el("span", "nt-rt", `${g.tokens} / ${g.cap} tok`));
    }
    kids.push(it);
    if (isNew(ov) && slug === "general") kids.push(el("hr", "nt-sep"));
  }
  kids.push(el("hr", "nt-sep"), item("inbox", inboxCount(ov), catLabel("inbox")),
    ...(isNew(ov) ? [item(MISTAKES, (ov.kinds || {}).mistake)] : []),
    item("all", st.live, T("notes.allNotes", "All notes")), item("deleted", st.deleted, T("notes.deleted", "Deleted")));
  kids.push(el("div", "nt-foot", `${st.live ?? "-"} live · ${st.deleted ?? "-"} deleted · ${size(st.bytes)}`));
  box.replaceChildren(...kids);
}
// the narrow category <select>: "Mistakes (2)"
function renderCatSelect(sel, ov, cat) {
  const { st, by } = railCounts(ov), opts = [];
  const add = (slug, count) => { const o = el("option", "", `${catLabel(slug)} (${count ?? 0})`); o.value = slug; opts.push(o); };
  for (const slug of railOrder(ov)) add(slug, by[slug] ? by[slug].live : 0);
  add("inbox", inboxCount(ov));
  if (isNew(ov)) add(MISTAKES, (ov.kinds || {}).mistake);
  add("all", st.live); add("deleted", st.deleted);
  sel.replaceChildren(...opts);
  sel.value = cat;
}
// o = { cat, count, about, aliases, edit, q }
function renderListHead(box, o) {
  const top = el("div", "nt-lt");
  if (o.q) top.append(el("b", "", "Search results"), el("span", "num", o.count ?? 0));
  else top.append(el("b", "", catLabel(o.cat)), el("span", "num", `${o.count ?? 0} note${o.count === 1 ? "" : "s"}`));
  const kids = [top];
  if (o.q) kids.push(el("div", "nt-la", `for “${o.q}” across all notes`));
  else {
    if (o.edit) {
      const e = link(T("notes.editProject", "Edit project"), o.edit);
      e.className += " nt-pedit"; e.title = T("notes.editProjectHint", "Edit the line and aliases");
      top.append(e);
    }
    if (o.about) kids.push(el("div", "nt-la", o.about));
    if (o.aliases && o.aliases.length) kids.push(el("div", "nt-la", T("notes.aka", "Also: {names}", { names: o.aliases.join(", ") })));
  }
  box.replaceChildren(...kids);
}
// the kind buttons and the tag select; built once, then updated in place so focus stays. o = { kind, tag, pick(kind, tag) }
function renderFilters(box, ov, o) {
  if (!box.firstChild) {
    const seg = el("div", "seg"), sel = el("select");
    seg.setAttribute("role", "group");
    seg.append(...["", ...FILTER_KINDS].map(k => { const b = el("button"); b.type = "button"; b.dataset.k = k; return b; }));
    box.append(seg, sel);
  }
  const [seg, sel] = box.children;
  seg.setAttribute("aria-label", T("notes.kindFilter", "Kind"));
  for (const b of seg.children) {
    const k = b.dataset.k;
    b.textContent = k ? capital(kindLabel(k)) : T("notes.anyKind", "All");
    b.setAttribute("aria-pressed", String(k === o.kind));
    b.onclick = () => o.pick(k, o.tag);
  }
  const tags = [...((ov && ov.tags) || [])];
  if (o.tag && !tags.some(t => t.tag === o.tag)) tags.push({ tag: o.tag, notes: 0 });   // the active filter stays visible
  const opt = (v, label) => { const x = el("option", "", label); x.value = v; return x; };
  sel.setAttribute("aria-label", T("notes.tagFilter", "Tag"));
  sel.replaceChildren(opt("", T("notes.allTags", "All tags")), ...tags.map(t => opt(t.tag, `#${t.tag} (${t.notes})`)));
  sel.value = o.tag;
  sel.onchange = () => o.pick(o.kind, sel.value);
}
// the collapsible Global block preview; the meter, the exact block text and the "new conversations" line
function renderGlobalPreview(box, g) {
  const was = box.firstChild && box.firstChild.open, d = el("details", "nt-gp");
  d.open = !!was;
  d.append(el("summary", "", `Block preview · rev ${g.rev ?? "-"} · ${g.tokens ?? "-"} / ${g.cap ?? TOKEN_CAP} tok`));
  const body = el("div", "nt-gpb");
  if (num(g.tokens) && num(g.cap)) body.append(gmeter(g.tokens, g.cap, g.target));
  body.append(el("pre", "nt-pre", g.text || "(empty)"),
    el("div", "nt-la", "Changes apply to NEW conversations; running conversations keep the block they started with."));
  d.append(body);
  box.replaceChildren(d);
}
function noteRow(n, o) {
  const row = el("button", "nt-row" + (n.deleted ? " gone" : "")), now = o.now ?? Date.now() / 1000;
  row.type = "button";
  row.setAttribute("aria-current", String(n.note === o.sel));
  const t = el("div", "nt-t"), p = el("div", "nt-p"), m = el("div", "nt-m");
  highlight(t, n.title, o.q);
  highlight(p, o.q ? snippet(n.text, o.q) : String(n.text ?? "").replace(/\s+/g, " "), o.q);
  if (o.showCat) m.append(el("span", "nt-mc", catLabel(n.category)));
  const at = el("span", "", relTime(n.updated, now));
  at.title = `updated ${when(n.updated)}`;
  m.append(at, el("span", "", `${n.hits ?? 0} hits`));
  const tags = el("span", "nt-tags");
  if (n.deleted) tags.append(el("span", "badge err", "deleted"));
  if (isStale(n, now)) tags.append(el("span", "badge warn", "stale"));
  if (n.near) tags.append(el("span", "badge", "similar"));
  if (tags.children.length) m.append(tags);
  row.append(t, p, m);
  if (Array.isArray(n.tags)) row.append(chipBox(chips(n, o.filter)));   // spans: a button cannot hold buttons (the filter bar is the keyboard path)
  if (o.pick) row.onclick = () => o.pick(n);
  return row;
}
// data = /notes/list; o = { sel, q, cat, order, grouped, showCat, filtered, now, pick(row), filter(kind, tag) }
function renderList(box, data, o) {
  const rows = (data && data.notes) || [];
  if (!rows.length) { box.replaceChildren(el("p", "nt-none", emptyText(o.cat, o.q, o.filtered))); return; }
  if (!o.grouped) { box.replaceChildren(...rows.map(n => noteRow(n, o))); return; }
  const kids = [], { literal, related } = splitResults(rows, o.q), group = (label, list, cls) => {
    const h = el("div", "nt-gh" + (cls ? " " + cls : ""));
    h.append(el("span", "", label), el("span", "num", list.length));
    kids.push(h, ...list.map(n => noteRow(n, { ...o, showCat: !!cls })));
  };
  for (const g of groupResults(literal, o.order)) group(catLabel(g.cat), g.rows);
  if (related.length) group("Related by meaning", related, "quiet");
  box.replaceChildren(...kids);
}
/* ---- inbox: notes waiting for the curator's review, or rejected and kept for the owner ---- */
const inboxBadge = s => s === "rejected" ? "err" : s === "accepted" || s === "merged" ? "ok" : "accent";
const inboxOpen = item => !!item && (item.status === "processing" || item.status === "rejected");
const inboxStatusText = s => T("notes.status." + s, String(s ?? ""));
// what the curator changed between the raw note the model wrote and the final fields it left: [{ field, raw, final }]
function inboxChanges(item) {
  const r = item && item.revised && typeof item.revised === "object" ? item.revised : null;
  if (!r) return [];
  const out = [];
  for (const f of ["category", "title", "kind", "tags", "text"]) if (r[f] != null && String(r[f]) !== String(item[f] ?? "")) out.push({ field: f, raw: item[f], final: r[f] });
  return out;
}
function inboxRow(n, o) {
  const row = el("button", "nt-row"), now = o.now ?? Date.now() / 1000;
  row.type = "button";
  row.setAttribute("aria-current", String(noteNum(n.id) === o.sel));
  const t = el("div", "nt-t", n.title || String(n.text ?? "").split("\n")[0]);
  const p = el("div", "nt-p", String(n.text ?? "").replace(/\s+/g, " "));
  const m = el("div", "nt-m");
  m.append(el("span", "nt-mc", catLabel(n.category)));
  const at = el("span", "", relTime(n.created, now));
  at.title = `created ${when(n.created)}`;
  m.append(at);
  const tags = el("span", "nt-tags");
  tags.append(el("span", "badge " + inboxBadge(n.status), inboxStatusText(n.status)));
  m.append(tags);
  row.append(t, p, m);
  if (Array.isArray(n.tags)) row.append(chipBox(chips(n)));
  if (o.pick) row.onclick = () => o.pick(n);
  return row;
}
// items = /notes/inbox .items; o = { sel (inbox number), now, pick(item) }
function renderInbox(box, items, o) {
  const list = items || [];
  if (!list.length) { box.replaceChildren(el("p", "nt-none", T("notes.inboxEmpty", "Nothing in the inbox: no note is waiting for review."))); return; }
  box.replaceChildren(...list.map(n => inboxRow(n, o)));
}
// item = one /notes/inbox row; h = { restore(msg), dismiss(msg), open(note id) }
function renderInboxDetail(box, item, h) {
  const kids = [], msg = el("div", "nt-msg"), acts = el("div", "nt-actions"), dh = el("div", "nt-dh");
  const title = el("h2", "nt-dt", item.title || T("notes.untitled", "(untitled)"));
  if (h.restore && inboxOpen(item)) acts.append(btn(T("notes.restore", "Restore"), "primary", () => h.restore(msg)));
  if (h.dismiss) acts.append(btn(T("notes.dismiss", "Dismiss"), "danger", () => h.dismiss(msg)));
  dh.append(title, acts);
  kids.push(dh, msg);
  const meta = [item.id, catLabel(item.category), item.kind, `created ${when(item.created)}`,
    item.alias ? `${T("notes.alias", "alias")} ${item.alias}` : null, item.conv ? `${T("notes.conv", "conv")} ${item.conv}` : null,
    item.replaces ? `${T("notes.replaces", "replaces")} ${item.replaces}` : null].filter(Boolean);
  kids.push(el("div", "nt-dm", meta.join(" · ")));
  const st = el("div", "nt-hint");
  st.append(el("span", "badge " + inboxBadge(item.status), inboxStatusText(item.status)));
  if (item.status === "rejected" && item.reason) st.append(el("span", "", " " + T("notes.reasonLine", "Rejected: {reason}", { reason: item.reason })));
  if (item.status === "merged" && item.reason) st.append(el("span", "", " " + item.reason));
  if (item.note) st.append(el("span", "", " " + T("notes.finalNote", "Final note") + ": "), link(String(item.note), () => h.open(item.note)));
  kids.push(st);
  kids.push(el("div", "nt-sub", T("notes.rawNote", "Raw note")));
  kids.push(el("div", "nt-dm", [catLabel(item.category), item.kind, item.title, (item.tags || []).map(t => `#${t}`).join(" ")].filter(Boolean).join(" · ")));
  kids.push(el("div", "nt-dx", item.text));
  if (item.revised && typeof item.revised === "object") {
    const changed = inboxChanges(item);
    kids.push(el("div", "nt-sub", T("notes.finalFields", "Final note fields")));
    if (changed.length) {
      const diff = el("div", "nt-diff");
      for (const c of changed) {
        const show = v => Array.isArray(v) ? v.join(", ") : v ?? "";
        diff.append(el("div", "nt-df del", `${c.field}: ${show(c.raw)}`), el("div", "nt-df add", `${c.field}: ${show(c.final)}`));
      }
      kids.push(diff);
    } else kids.push(el("div", "nt-la", T("notes.unchanged", "Unchanged by the curator.")));
  }
  kids.push(el("div", "nt-la", T("notes.inboxHint", "Restore saves the raw note as written into the store (undoable); Dismiss hides it from the inbox and keeps it in the database.")));
  box.replaceChildren(...kids);
}
function renderPager(box, totalN, offset, limit, go) {
  if (!(totalN > limit)) { box.replaceChildren(); return; }
  const prev = btn("Prev", "", () => go(Math.max(0, offset - limit))), next = btn("Next", "", () => go(offset + limit));
  prev.disabled = offset <= 0; next.disabled = offset + limit >= totalN;
  box.replaceChildren(prev, el("span", "num", `${offset + 1}–${Math.min(totalN, offset + limit)} of ${totalN}`), next);
}

// one revision's change: edit = the changed fields as `key: before` / `key: after`; others show what they hold
function revDiff(r) {
  const b = r.before && typeof r.before === "object" ? r.before : {}, a = r.after && typeof r.after === "object" ? r.after : {};
  const show = (k, v) => k === "deleted" && num(v) ? when(v) : typeof v === "string" ? v : Array.isArray(v) ? v.join(", ") : json(v);
  const box = el("div", "nt-diff");
  for (const k of [...new Set([...Object.keys(b), ...Object.keys(a)])]) {
    if (json(b[k]) === json(a[k])) continue;
    if (k in b && b[k] != null) box.append(el("div", "nt-df del", `${k}: ${show(k, b[k])}`));
    if (k in a && a[k] != null) box.append(el("div", "nt-df add", `${k}: ${show(k, a[k])}`));
  }
  return box;
}
function revItem(h, revert) {
  const r = el("div", "nt-rev"), head = el("div", "nt-rh");
  head.append(el("b", "", `rev ${h.rev}`), el("span", "badge", h.op), el("span", "nt-mq", `${h.source ?? ""} · ${when(h.at)}`));
  r.append(head, revDiff(h));
  if (revert) r.append(btn("Revert", "", () => revert(h.rev)));
  return r;
}
// note = /notes/note (with history); h = { cats, edit(), del(why, msg), restore(msg), revert(rev), open(id), filter(kind, tag), q }
function renderDetail(box, note, h) {
  const gone = !!note.deleted, now = Date.now() / 1000, kids = [];
  const dh = el("div", "nt-dh"), title = el("h2", "nt-dt"), acts = el("div", "nt-actions"), msg = el("div", "nt-msg"), ask = el("div", "nt-ask");
  highlight(title, note.title, h.q);
  if (gone) acts.append(btn("Restore", "primary", () => h.restore(msg)));
  else {
    const why = el("input");
    why.placeholder = "Why delete? (optional)"; why.maxLength = 200; why.setAttribute("aria-label", "Reason for deleting");
    ask.hidden = true;
    ask.append(why, btn("Confirm delete", "danger", () => h.del(why.value.trim(), msg)), btn("Cancel", "", () => { ask.hidden = true; }));
    acts.append(btn("Edit", "primary", h.edit), btn("Delete", "danger", () => { ask.hidden = false; if (why.focus) why.focus(); }));
  }
  dh.append(title, acts);
  kids.push(dh, ...(gone ? [] : [ask]), msg);
  if (gone) {
    const g = el("div", "nt-hint");
    g.append(el("span", "", `Deleted ${when(note.deleted)}${note.replaced_by ? ", replaced by " : "."}`));
    if (note.replaced_by) g.append(link(String(note.replaced_by), () => h.open(note.replaced_by)));
    kids.push(g);
  }
  const tagged = Array.isArray(note.tags);                       // then the kind is a badge beside the tags
  kids.push(el("div", "nt-dm", [note.id, ...(tagged ? [] : [note.kind]), `created ${when(note.created)}`, `updated ${when(note.updated)}`, `${note.hits ?? 0} hits`, `${note.revs ?? 0} revs`].join(" · ")));
  if (tagged) kids.push(chipBox(chips(note, h.filter, "button")));
  const text = el("div", "nt-dx");
  highlight(text, note.text, h.q);
  kids.push(text);
  const hints = [];
  if (note.near) {
    const x = el("div", "nt-hint");
    x.append(el("span", "", `Similar to ${note.near.id} “${note.near.title}” (${note.near.score}) `), link("open", () => h.open(note.near.id)));
    hints.push(x);
  }
  if (isStale(note, now)) hints.push(el("div", "nt-hint", `Never used in ${STALE_DAYS}+ days.`));
  kids.push(...hints);
  const hist = note.history || [], d = el("details", "nt-hist");
  d.append(el("summary", "", `History (${hist.length})`));
  for (const x of hist) d.append(revItem(x, h.revert));
  if (!hist.length) d.append(el("div", "nt-la", "No revisions."));
  kids.push(d);
  box.replaceChildren(...kids);
}
// note = /notes/note or null (new); h = { cats, tags: known tags | null (no tag support), defaults: {category, kind}, save(fields, msg), cancel(), touch() }
// returns { save(), focus() } for Ctrl+Enter and the `e` / `n` keys
function renderEditor(box, note, h) {
  const title = el("input"), cat = el("input"), kind = el("select"), text = el("textarea"), list = el("datalist"), count = el("div", "nt-count"), msg = el("div", "nt-msg");
  title.maxLength = 80; text.maxLength = TEXT_MAX; text.rows = 9;
  cat.setAttribute("list", "nt-cats");
  list.id = "nt-cats";
  for (const c of h.cats || []) list.append(el("option", "", c));
  for (const k of KINDS) { const o = el("option", "", k); o.value = k; kind.append(o); }
  const d = h.defaults || {};
  title.value = note ? note.title : ""; cat.value = note ? note.category : d.category || ""; kind.value = note ? note.kind : d.kind || "fact"; text.value = note ? note.text : "";
  const recount = () => { count.textContent = `${text.value.length} / ${TEXT_MAX}`; };
  recount();
  const tagInputs = [], tagRow = [];
  if (h.tags) {   // one input per tag: the datalist suggests existing tags in each
    const f = el("div", "nt-field"), l = el("label", "", T("notes.tags", "Tags (up to 3)")), three = el("div", "nt-three"), known = el("datalist");
    known.id = "nt-taglist";
    for (const t of h.tags) known.append(el("option", "", t));
    for (let i = 0; i < MAX_TAGS; i++) {
      const x = el("input");
      x.id = `f-etag${i}`; x.value = (note && note.tags && note.tags[i]) || "";
      x.setAttribute("list", "nt-taglist"); x.setAttribute("aria-label", `${T("notes.tagFilter", "Tag")} ${i + 1}`);
      tagInputs.push(x);
    }
    l.htmlFor = "f-etag0";
    three.append(...tagInputs);
    f.append(l, three, known);
    tagRow.push(f);
  }
  for (const i of [title, cat, kind, text, ...tagInputs]) i.oninput = i.onchange = () => { recount(); if (h.touch) h.touch(); };
  const two = el("div", "nt-two");
  two.append(field(h.tags ? T("notes.project", "Project") : "Category", cat, "f-ecat"), field("Kind", kind, "f-ekind"));
  const read = () => ({ title: title.value.trim(), text: text.value, category: cat.value.trim(), kind: kind.value,
    ...(h.tags ? { tags: slugs(tagInputs.map(x => x.value).join(",")) } : {}) });
  const save = () => h.save(read(), msg);
  const tf = field("Text", text, "f-etext");
  tf.append(count);
  const acts = el("div", "nt-actions");
  acts.append(btn("Save", "primary", save), btn("Cancel", "", () => h.cancel()));
  box.replaceChildren(list, el("h2", "nt-dt", note ? "Edit note" : "New note"), field("Title", title, "f-etitle"), two, ...tagRow, tf, acts, msg);
  return { save, focus: () => { if (title.focus) title.focus(); } };
}
// c = the overview's row of a project; h = { save(fields, msg), cancel(), touch() } -> { save(), focus() }
function renderProjectEditor(box, c, h) {
  const about = el("input"), aka = el("input"), msg = el("div", "nt-msg");
  about.maxLength = ABOUT_MAX;
  about.value = c.about || ""; aka.value = (c.aliases || []).join(", ");
  for (const i of [about, aka]) i.oninput = () => { if (h.touch) h.touch(); };
  const save = () => h.save({ about: about.value.trim(), aliases: slugs(aka.value) }, msg);
  const acts = el("div", "nt-actions");
  acts.append(btn("Save", "primary", save), btn("Cancel", "", () => h.cancel()));
  const af = field(T("notes.aliases", "Aliases"), aka, "f-paliases");
  af.append(el("div", "nt-la", T("notes.aliasesHint", "Other names for this project, separated by commas. A note filed under one of them lands here.")));
  box.replaceChildren(el("h2", "nt-dt", T("notes.projectTitle", "Project {name}", { name: catLabel(c.slug) })),
    field(T("notes.projectLine", "Line"), about, "f-pabout"), af, acts, msg);
  return { save, focus: () => { if (about.focus) about.focus(); } };
}

// the dream drawer: d = ov.dream or null; h = { run(msg), cancel(msg), close() } -> { runs, msg }
function dreamLabel(d, nowMs) {
  if (!d) return "not configured";
  if (!d.active) { const nx = windowLabel(d.window, d.tz, nowMs ?? Date.now()); return `idle${nx ? ` · next ${nx}` : ""} · window ${d.window ?? "-"} ${d.tz ?? ""} · idle ${d.idle_min ?? "-"} min`; }
  return `running${d.step ? ` · ${d.step}` : ""}${num(d.started) ? ` · since ${when(d.started)}` : ""}`;
}
function renderDrawer(box, d, h) {
  const hd = el("div", "nt-dwh"), msg = el("div", "nt-msg"), acts = el("div", "nt-actions"), runs = el("div", "nt-runs");
  const close = btn("Close", "ghost", h.close);
  close.setAttribute("aria-label", "Close the dream panel"); close.dataset.close = "1";
  hd.append(el("h2", "", "Dream"), close);
  const run = btn("Run now", "primary", () => h.run(msg)), cancel = btn("Cancel", "danger", () => h.cancel(msg));
  run.disabled = !d || !!d.active; cancel.disabled = !d || !d.active;
  acts.append(run, cancel);
  box.replaceChildren(hd, el("div", "nt-dm", `State: ${dreamLabel(d)}`), acts, msg, el("div", "nt-sub", "Runs"), runs);
  return { runs, msg };
}
// runs = /notes/dream/log .runs; h = { ops(run, slot), undo(run, slot) }
function renderRuns(box, runs, h) {
  const kids = [];
  for (const r of runs || []) {
    const d = el("details", "nt-run"), sum = el("summary"), slot = el("div", "nt-ops"), acts = el("div", "nt-actions");
    sum.append(el("span", "nt-rl", runLine(r)));
    if (r.cancelled) sum.append(el("span", "badge warn", "cancelled"));
    if (r.undone) sum.append(el("span", "badge", "undone"));
    const undo = btn("Undo run", "danger", () => h.undo(r.run, slot)), st = stepsOf(r);
    undo.disabled = !!r.undone;
    if (total(r.applied) > 0) acts.append(undo);     // nothing applied = nothing to undo
    let loaded = false;
    d.ontoggle = () => { if (d.open && !loaded) { loaded = true; h.ops(r.run, slot); } };
    d.append(sum);
    if (st && st.length) { const list = el("div", "nt-steps"); list.append(...st.map(stepRow)); d.append(list); }
    if (acts.children.length) d.append(acts);
    d.append(slot);
    kids.push(d);
  }
  box.replaceChildren(...(kids.length ? kids : [el("p", "nt-none", "No dream runs yet.")]));
}
function renderBatch(slot, b) {
  const revs = (b && b.revs) || [];
  slot.replaceChildren(...(revs.length ? revs.map(r => {
    const x = el("div", "nt-rev"), head = el("div", "nt-rh");
    head.append(el("b", "", r.op), el("span", "nt-mq", r.note_id ?? (r.after && r.after.slug) ?? (r.before && r.before.slug) ?? ""));
    x.append(head);
    const a = r.after && typeof r.after === "object" ? r.after : {}, bf = r.before && typeof r.before === "object" ? r.before : {};
    const ttl = a.title ?? bf.title;   // category-row revisions (rename / describe) have slug + about instead
    if (ttl) x.append(el("div", "nt-bt", ttl));
    x.append(revDiff(r));
    return x;
  }) : [el("p", "nt-none", "No ops.")]));
}

/* ---- page ---- */
function boot() {
  const S = { cat: "", sel: null, q: "", kind: "", tag: "", fsig: null, sort: "updated", offset: 0, ov: null, list: null, glob: null, runs: [], note: null, editing: null, editor: null,
    dirty: false, gen: 0, stamp: null, dreamActive: false, gsig: null, dsig: null, missing: false };
  let apiKey = "", timer = 0, qTimer = 0, ticking = false, opener = null;
  try { apiKey = sessionStorage.getItem("basalt.key") || ""; } catch (e) { /* restricted storage */ }
  try { const s = localStorage.getItem("basalt.notes.sort"); if (SORTS.includes(s)) S.sort = s; } catch (e) { /* restricted storage */ }
  // the stamp poll runs only while the Notes tab is on screen (no shell = always)
  const shown = () => !document.hidden && !(typeof window !== "undefined" && window.basaltTab && window.basaltTab() !== "notes");
  const status = (t, bad) => { $("#nt-status").textContent = t; $("#nt-status").dataset.s = bad ? "err" : ""; };
  const narrow = () => typeof matchMedia === "function" && matchMedia("(max-width: 860px)").matches;
  const now = () => Date.now() / 1000;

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
    if (!r.ok) throw Object.assign(new Error((r.data && r.data.error && r.data.error.message) || `HTTP ${r.status}`), { status: r.status });
    return r.data;
  }
  const errText = r => (r.data && r.data.error && (r.data.error.message || r.data.error)) || (r.data && r.data.skipped) || `HTTP ${r.status}`;
  const resultLine = x => x && x.error ? String(x.error) : "";
  function say(msg, text, bad) { if (msg) { msg.textContent = String(text); msg.className = "nt-msg" + (bad ? " err" : ""); } }

  /* the "Saved · Undo" strip at the top of the detail pane */
  function toast(label, batch) {
    const t = $("#toast");
    if (!batch) { t.hidden = true; return; }
    const undo = btn("Undo", "", async () => {
      const r = await call("notes/undo", { batch });
      t.replaceChildren(el("span", "", r.ok ? `Undone (${r.data.reverted} reverted)` : `Undo failed: ${errText(r)}`));
      reloadAll(true);
    });
    t.replaceChildren(el("span", "", label), undo);
    t.hidden = false;
  }
  function toastText(text) { const x = $("#toast"); x.replaceChildren(el("span", "", text)); x.hidden = false; }

  /* routing */
  const catRow = slug => ((S.ov && S.ov.stats && S.ov.stats.categories) || []).find(c => c.slug === slug) || null;
  const cats = () => ((S.ov && S.ov.stats && S.ov.stats.categories) || []).map(c => c.slug);
  const view = () => `${S.cat}|${S.q}|${S.kind}|${S.tag}`;          // what a list answer was asked for
  const railAt = () => isNew(S.ov) && S.cat === "all" && S.kind === "mistake" && !S.tag ? MISTAKES : S.cat;
  const defaultCat = () => { const c = cats(); return c.includes("global") ? "global" : c[0] || "all"; };
  function nav(cat, id, replace) {
    if (S.dirty && !(S.editing && confirm("Discard unsaved changes?"))) return false;
    const h = routeHash(cat, id);
    if (location.hash !== h) history[replace ? "replaceState" : "pushState"](null, "", h);
    applyRoute();
    return true;
  }
  // a rail or select choice. "All mistakes" is All notes with the kind filter; "All notes" drops the kind filter again
  function pickCat(c) {
    const was = [S.kind, S.tag];
    if (c === MISTAKES) { S.kind = "mistake"; S.tag = ""; c = "all"; }
    else if (c === "all") S.kind = "";
    const changed = was[0] !== S.kind || was[1] !== S.tag, same = c === S.cat;
    if (changed) S.offset = 0;
    if (!nav(c, null)) { [S.kind, S.tag] = was; drawRail(); return; }
    if (changed) { drawRail(); drawFilters(); if (same) loadList(); }
  }
  // the filter bar and the chips; null leaves that filter as it is
  function setFilter(kind, tag) {
    S.kind = kind ?? S.kind; S.tag = tag ?? S.tag; S.offset = 0;
    drawRail(); drawFilters(); loadList();
    if (narrow() && S.sel && !S.editing) nav(S.cat, null);       // show the filtered list, not the note over it
  }
  function applyRoute() {
    const r = parseRoute(location.hash), cat = r.cat || defaultCat();
    let changed = !S.drawn;
    if (cat !== S.cat) { changed = true; S.cat = cat; S.offset = 0; S.glob = null; $("#toast").hidden = true; loadList(); if (cat === "global") loadGlobal(); drawRail(); drawHead(); }
    if (!S.drawn) S.drawn = true;
    if (changed || r.id !== S.sel || (r.id === null && S.editing === null && S.note)) {
      S.sel = r.id; S.note = null; S.inboxItem = null; S.editing = null; S.dirty = false;
      if (r.id) openItem(r.id); else { drawDetail(); drawList(); }
    } else drawList();
    drawLayout();
    autoOpen();
  }
  // desktop: a category or inbox route without an id opens its first row (narrow keeps the list)
  function autoOpen() {
    if (S.sel || S.editing || S.q || S.missing || narrow() || parseRoute(location.hash).id !== null) return;
    if (S.cat === "inbox") {
      const first = S.inbox && S.inbox[0];
      if (first) nav("inbox", noteNum(first.id), true);
      return;
    }
    if (!S.list || S.listKey !== view()) return;
    const first = S.list.notes[0];
    if (first) nav(S.cat, first.note, true);
  }
  const drawLayout = () => { $("#notes-root").dataset.open = S.sel || S.editing ? "1" : "0"; };

  /* drawing */
  function drawRail() {
    renderRail($("#nt-rail"), S.ov, railAt(), pickCat);
    renderCatSelect($("#f-cat"), S.ov, railAt());
    const g = (S.ov && S.ov.global) || {}, m = $("#nt-nmeter");
    m.replaceChildren(...(S.cat === "global" && num(g.tokens) && num(g.cap) ? [gmeter(g.tokens, g.cap, g.target), el("div", "nt-rt", `${g.tokens} / ${g.cap} tok`)] : []));
  }
  function drawFilters() {
    const box = $("#nt-filter");
    box.hidden = !isNew(S.ov) || S.missing || (S.cat === "inbox" && !S.q);
    if (box.hidden) return;
    const sig = json([S.ov.tags, S.kind, S.tag]);          // unchanged = leave an open tag menu alone
    if (sig === S.fsig) return;
    S.fsig = sig;
    renderFilters(box, S.ov, { kind: S.kind, tag: S.tag, pick: setFilter });
  }
  function chipUpdate() {
    const chip = $("#dream-chip"), d = S.ov && S.ov.dream;
    chip.hidden = !d;
    if (!d) return;
    chip.dataset.s = d.active ? "run" : "idle";
    $("#dream-chip-t").textContent = chipText(d, S.runs[0] || null, Date.now());
  }
  function drawHead() {
    drawFilters();
    if (S.missing) { $("#nt-lh").replaceChildren(); return; }
    const row = catRow(S.cat);
    const inboxView = S.cat === "inbox" && !S.q;
    const count = inboxView ? (num(S.inboxTotal) ? S.inboxTotal : (S.inbox || []).length) : S.list ? (S.q ? S.list.notes.length : S.list.total) : 0;
    renderListHead($("#nt-lh"), { cat: S.cat, q: S.q, count,        // always the box's current query
      about: inboxView ? T("notes.inboxAbout", "Notes the model wrote, checked by the curator before they enter the store.") : row && row.about,
      aliases: row && row.aliases, edit: isNew(S.ov) && row && !row.reserved ? editProject : null });
    $("#nt-gprev").hidden = S.q || S.cat !== "global";
  }
  function drawList() {
    const box = $("#nt-rows");
    if (S.missing) { box.replaceChildren(el("p", "nt-none", "This model has no notes (--mini-tools-notes).")); renderPager($("#pager"), 0, 0, PAGE); return; }
    if (!S.q && S.cat === "inbox") {
      S.ids = (S.inbox || []).map(n => noteNum(n.id));
      renderInbox(box, S.inbox, { sel: S.sel, now: now(), pick: n => nav("inbox", noteNum(n.id)) });
      renderPager($("#pager"), num(S.inboxTotal) ? S.inboxTotal : 0, S.offset, PAGE, o => { S.offset = o; loadInbox(); box.scrollTop = 0; });
      drawHead();
      return;
    }
    if (!S.list) return;
    const lq = S.listQ, order = railOrder(S.ov);   // rows are shown for the query they were fetched with
    if (lq) { const sp = splitResults(S.list.notes, lq); S.ids = [...groupResults(sp.literal, order).flatMap(g => g.rows), ...sp.related].map(n => n.note); }
    else S.ids = S.list.notes.map(n => n.note);
    renderList(box, S.list, { sel: S.sel, q: lq, cat: S.cat, order, grouped: !!lq, showCat: S.cat === "all" || S.cat === "deleted", now: now(),
      filtered: !!(S.kind || S.tag), filter: isNew(S.ov) ? setFilter : null,
      pick: n => nav(lq || S.cat === "all" || S.cat === "deleted" ? (lq ? n.category : S.cat) : S.cat, n.note) });
    renderPager($("#pager"), lq ? 0 : S.list.total, S.offset, PAGE, o => { S.offset = o; loadList(); $("#nt-rows").scrollTop = 0; });
    drawHead();
  }
  function drawDetail() {
    const box = $("#detail"), d = { category: ["all", "deleted", "inbox"].includes(S.cat) ? "" : S.cat, kind: S.kind || (S.cat === "mistakes" ? "mistake" : S.cat === "global" ? "pref" : "fact") };
    S.editor = null;
    if (S.missing) { box.replaceChildren(); return; }
    if (S.editing === "project" && catRow(S.cat)) {
      S.editor = renderProjectEditor(box, catRow(S.cat), projectHandlers(catRow(S.cat)));
      S.editor.focus();
      return;
    }
    if (S.cat === "inbox" && !S.q) {
      if (S.inboxItem) renderInboxDetail(box, S.inboxItem, inboxHandlers());
      else box.replaceChildren(el("p", "nt-none", T("notes.inboxPick", "Select an inbox note to review it.")));
      return;
    }
    if (S.editing === "new") S.editor = renderEditor(box, null, handlers(d));
    else if (S.note && S.editing === "edit") S.editor = renderEditor(box, S.note, handlers(d));
    else if (S.note) renderDetail(box, S.note, { ...handlers(d), q: S.q });
    else box.replaceChildren(el("p", "nt-none", "Select a note to read it. Press n to write one, / to search."));
    if (S.editor) S.editor.focus();
  }

  /* loading */
  async function loadOverview() {
    try {
      S.ov = await get("notes/overview");
      S.missing = false;
      status("");
      if (!isNew(S.ov)) S.kind = S.tag = "";
      const live = S.ov.stats && S.ov.stats.live;
      $("#tab-count-notes").textContent = num(live) ? String(live) : "";
      const d = S.ov.dream, was = S.dreamActive;
      S.dreamActive = !!(d && d.active);
      drawRail(); chipUpdate();
      if (S.routed) drawHead();                     // the project's line and aliases, the tag list
      if (!S.routed) { S.routed = true; applyRoute(); loadDreamLog(); }
      const sig = json(d);
      if (sig !== S.dsig) { S.dsig = sig; if (!$("#nt-drawer").hidden) drawDrawer(); }
      if (was && !S.dreamActive) reloadAll(true);
      const g = S.ov.global;
      if (g && json(g.rev) !== S.gsig && S.cat === "global") loadGlobal();
    } catch (e) {
      if (e.locked) return;
      if (e.status === 404) { S.missing = true; status(""); chipUpdate(); $("#dream-chip").hidden = true; drawFilters(); drawList(); drawDetail(); $("#nt-lh").replaceChildren(); return; }
      status(`Offline · ${e.message}`, true);
    }
  }
  // /notes/stamp every 3 s (2 s while a dream runs); the rest is fetched only when it moved
  async function tick() {
    clearTimeout(timer);
    if (!shown() || ticking || S.missing) return;
    ticking = true;
    try {
      const st = await get("notes/stamp");
      status("");
      if (st.stamp !== S.stamp || st.dream_active !== S.dreamActive) {
        const first = S.stamp === null;
        S.stamp = st.stamp;
        await loadOverview();
        if (!first) { loadList(); if (S.cat === "global") loadGlobal(); loadDreamLog(); refreshDetail(); }
      } else if (S.dreamActive) await loadOverview();
    } catch (e) {
      if (e.status === 404) await loadOverview(); else if (!e.locked) status(`Offline · ${e.message}`, true);
    }
    ticking = false;
    clearTimeout(timer);
    if (shown() && !S.missing) timer = setTimeout(tick, S.dreamActive ? 2000 : 3000);
  }
  // the open note changed under the user: reload it, or when the form was edited say so
  async function refreshDetail() {
    const n = S.note;
    if (!n || S.sel !== n.note) return;
    const gen = S.gen;
    try {
      const cur = await get(`notes/note?id=${n.note}`);
      if (gen !== S.gen) return;     // the note was opened or written meanwhile
      if (cur.revs === n.revs && cur.updated === n.updated && cur.deleted === n.deleted) return;
      if (S.editing === "project") { S.note = cur; return; }     // the form stays; the note shows on leaving it
      if (S.dirty) {
        const stale = $("#stale");
        stale.replaceChildren(el("span", "", "This note changed elsewhere — "), btn("Reload", "", () => openNote(n.note)));
        stale.hidden = false;
      } else { S.note = cur; drawDetail(); }
    } catch (e) { /* the stamp poll reports */ }
  }
  async function loadInbox() {
    const want = `${S.cat}|${S.q}`;
    try {
      const d = await get(`notes/inbox?limit=${PAGE}&offset=${S.offset}`);
      if (want !== `${S.cat}|${S.q}`) return;                 // another category or query is on its way
      S.inbox = d.items || [];
      S.inboxTotal = num(d.total) ? d.total : S.inbox.length;
      S.listQ = ""; S.listKey = view();
      S.inboxItem = S.sel == null ? null : (S.inbox || []).find(n => noteNum(n.id) === S.sel) || null;
      drawList();
      autoOpen();
      if (S.cat === "inbox" && !S.q && !S.editing) drawDetail();
    } catch (e) { if (!e.locked && e.status !== 404) status(e.message, true); }
  }
  async function loadList() {
    if (S.cat === "inbox" && !S.q) return loadInbox();
    const q = new URLSearchParams({ limit: String(S.q ? SEARCH_MAX : PAGE), offset: String(S.q ? 0 : S.offset) });
    if (S.q) q.set("q", S.q);
    else {
      q.set("deleted", S.cat === "deleted" ? "1" : "0"); q.set("sort", S.sort);
      if (S.cat && S.cat !== "all" && S.cat !== "deleted") q.set("category", S.cat);
    }
    if (S.kind) q.set("kind", S.kind);
    if (S.tag) q.set("tag", S.tag);
    const asked = S.q, want = view();
    try {
      const d = await get(`notes/list?${q}`);
      if (want !== view()) return;       // a newer category, query or filter is on its way
      S.list = d; S.listQ = asked; S.listKey = want;
      drawList();
      autoOpen();
    } catch (e) { if (!e.locked && e.status !== 404) status(e.message, true); }
  }
  async function loadGlobal() {
    try {
      const g = await get("notes/global");
      S.glob = g; S.gsig = json(g.rev);
      renderGlobalPreview($("#nt-gprev"), g);
    } catch (e) { /* the overview poll reports */ }
  }
  async function loadDreamLog() {
    try { S.runs = (await get("notes/dream/log?limit=20")).runs || []; chipUpdate(); if (!$("#nt-drawer").hidden) drawRuns(); } catch (e) { /* the overview poll reports */ }
  }
  function openInbox(id) {
    S.sel = id; S.note = null; S.dirty = false; S.editing = null; $("#stale").hidden = true;
    S.inboxItem = (S.inbox || []).find(n => noteNum(n.id) === id) || null;
    drawDetail(); drawList(); drawLayout();
  }
  function openItem(id) {
    if (S.cat === "inbox" && !S.q) openInbox(id);
    else openNote(id);
  }
  async function openNote(id) {
    S.sel = noteNum(id);
    try {
      const gen = ++S.gen, n = await get(`notes/note?id=${S.sel}`);
      if (S.sel !== n.note || gen !== S.gen) return;
      // an old link to a category that is gone (mistakes/8) or to an alias: show the note where it lives now
      if (isNew(S.ov) && !["all", "deleted", "inbox", n.category].includes(S.cat) && !railOrder(S.ov).includes(S.cat)) { nav(n.category, n.note, true); return; }
      S.note = n; S.dirty = false; S.editing = null; $("#stale").hidden = true;
      drawDetail(); drawList(); drawLayout();
      if (narrow() && typeof window !== "undefined" && window.scrollTo) window.scrollTo(0, 0);
    } catch (e) { if (!e.locked) { toastText(e.message); S.note = null; drawDetail(); } }
  }
  function reloadAll(withNote) {
    loadOverview(); loadList(); loadDreamLog();
    if (S.cat === "global") loadGlobal();
    if (withNote && S.sel) refreshDetail();
  }

  /* writes */
  // the inbox view's actions: Restore writes the raw note into the store (a ui batch, undoable); Dismiss hides it
  function inboxHandlers() {
    return {
      open(id) { const c = String(id).split("#")[0]; nav(c, noteNum(id)); },
      async restore(msg) {
        const id = S.inboxItem && S.inboxItem.id;
        if (!id) return;
        const r = await call("notes/inbox/restore", { id });
        if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
        toast(T("notes.restoredNote", "Restored {note}", { note: (r.data.result || {}).note || id }), r.data.batch);
        reloadAll();
      },
      async dismiss(msg) {
        const id = S.inboxItem && S.inboxItem.id;
        if (!id) return;
        const r = await call("notes/inbox/dismiss", { id });
        if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
        reloadAll();
      },
    };
  }
  function editProject() {
    if (S.dirty && !confirm("Discard unsaved changes?")) return;
    S.editing = "project"; S.dirty = false;
    drawDetail(); drawLayout();
  }
  function projectHandlers(row) {
    return {
      touch() { S.dirty = true; },
      cancel() { cancelEdit(); },
      async save(f, msg) {
        const body = { category: row.slug };
        if (f.about !== (row.about || "")) body.about = f.about;
        if (json(f.aliases) !== json(row.aliases || [])) body.aliases = f.aliases;
        if (Object.keys(body).length === 1) return say(msg, "Nothing changed.");
        const r = await call("notes/project", body);
        if (!r.ok || ((r.data && r.data.result) || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
        S.dirty = false; S.editing = null;
        const saved = `Saved ${catLabel(row.slug)}`;
        if (r.data && r.data.batch) toast(saved, r.data.batch); else toastText(saved);
        drawDetail(); drawLayout(); reloadAll();
      },
    };
  }
  function handlers(defaults) {
    return {
      cats: isNew(S.ov) ? railOrder(S.ov) : cats(), tags: isNew(S.ov) ? S.ov.tags.map(t => t.tag) : null, defaults, q: S.q,
      filter: isNew(S.ov) ? setFilter : null,
      touch() { S.dirty = true; },
      edit() { S.editing = "edit"; S.dirty = false; drawDetail(); drawLayout(); },
      cancel() { cancelEdit(); },
      open(id) { const n = noteNum(id), c = String(id).split("#")[0]; nav(c && String(id).includes("#") ? c : S.cat, n); },
      async save(f, msg) {
        if (S.editing === "new") {
          const body = { category: f.category, text: f.text, kind: f.kind };
          if (f.title) body.title = f.title;
          if (f.tags && f.tags.length) body.tags = f.tags;
          const r = await call("notes/create", body);
          if (!r.ok) return say(msg, errText(r), true);
          const res = r.data.result || {};
          if (res.error) return say(msg, resultLine(res), true);
          S.dirty = false; S.editing = null;
          toast(`Saved ${res.id || ""}`, r.data.batch); reloadAll();
          if (res.id) nav(String(res.id).split("#")[0], noteNum(res.id)); else { drawDetail(); drawLayout(); }
          return;
        }
        const n = S.note, body = { id: n.id };
        for (const k of ["title", "text", "kind", "category"]) if (f[k] !== n[k]) body[k] = f[k];
        if (f.tags && json(f.tags) !== json(n.tags || [])) body.tags = f.tags;
        if (Object.keys(body).length === 1) return say(msg, "Nothing changed.");
        const r = await call("notes/edit", body);
        if (!r.ok) return say(msg, errText(r), true);
        const bad = (r.data.results || []).find(x => x && x.error);
        if (bad) return say(msg, resultLine(bad), true);
        S.dirty = false; S.editing = null;
        toast(`Saved ${n.id}`, r.data.batch); reloadAll();
        await openNote(n.note);
        if (S.note && !["all", "deleted"].includes(S.cat) && S.note.category !== S.cat) nav(S.note.category, S.note.note, true);
      },
      async del(why, msg) {
        const r = await call("notes/delete", { id: S.note.id, why: why || "deleted in the notes page" });
        if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
        toast("Deleted", r.data.batch); reloadAll(); openNote(S.note.note);
      },
      async restore(msg) {
        const r = await call("notes/restore", { id: S.note.id });
        if (!r.ok || (r.data.result || {}).error) return say(msg, r.ok ? resultLine(r.data.result) : errText(r), true);
        toast("Restored", r.data.batch); reloadAll(); openNote(S.note.note);
      },
      async revert(rev) {
        const r = await call("notes/revert", { rev });
        if (!r.ok || (r.data.result || {}).error) return toastText(r.ok ? resultLine(r.data.result) : errText(r));
        toast(`Reverted rev ${rev}`, r.data.batch); reloadAll(); openNote(S.note.note);
      },
    };
  }
  function cancelEdit() {
    if (S.dirty && !confirm("Discard unsaved changes?")) return;
    S.dirty = false;
    if (S.editing === "new") { S.editing = null; S.note = null; nav(S.cat, null, true); return; }
    S.editing = null; drawDetail(); drawLayout();
  }
  function newNote() {
    if (S.dirty && !confirm("Discard unsaved changes?")) return;
    S.editing = "new"; S.dirty = false; S.sel = null; S.note = null;
    if (location.hash !== routeHash(S.cat)) history.replaceState(null, "", routeHash(S.cat));
    $("#stale").hidden = true;
    drawDetail(); drawList(); drawLayout();
  }

  /* dream drawer */
  let drawerRefs = null;
  function drawDrawer() {
    const keep = (m, t, bad) => { S.dmsg = { t, bad }; say(m, t, bad); };    // the message survives the redraw when the state moves
    drawerRefs = renderDrawer($("#nt-drawer"), S.ov && S.ov.dream, {
      close: closeDrawer,
      async run(msg) {
        const r = await call("notes/dream/run", {});
        keep(msg, r.ok ? "Dream started." : `Not started: ${(r.data && (r.data.skipped || (r.data.error && r.data.error.message))) || r.status}`, !r.ok);
        loadOverview();
      },
      async cancel(msg) { const r = await call("notes/dream/cancel", {}); keep(msg, r.ok ? (r.data.cancelled ? "Cancelling." : "Nothing to cancel.") : errText(r), !r.ok); loadOverview(); },
    });
    if (S.dmsg) say(drawerRefs.msg, S.dmsg.t, S.dmsg.bad);
    drawRuns();
  }
  function drawRuns() {
    if (!drawerRefs) return;
    renderRuns(drawerRefs.runs, S.runs, {
      async ops(run, slot) {
        const r = await call(`notes/batch?id=${encodeURIComponent(run)}`);
        if (r.ok) renderBatch(slot, r.data); else slot.replaceChildren(el("div", "nt-msg err", errText(r)));
      },
      async undo(run, slot) {
        if (!confirm(`Undo dream run ${run}?`)) return;
        const r = await call("notes/undo", { batch: run });
        slot.replaceChildren(el("div", r.ok ? "nt-msg" : "nt-msg err", r.ok ? `Undone (${r.data.reverted} reverted)` : errText(r)));
        reloadAll(true);
      },
    });
  }
  function openDrawer() {
    if (!S.ov || !S.ov.dream) return;
    opener = document.activeElement;
    S.dmsg = null; drawDrawer(); loadDreamLog();
    $("#nt-drawer").hidden = false; $("#nt-scrim").hidden = false;
    const c = $("#nt-drawer").querySelector("[data-close]");
    if (c && c.focus) c.focus();
  }
  function closeDrawer() {
    $("#nt-drawer").hidden = true; $("#nt-scrim").hidden = true;
    const o = $("#dream-chip");
    if (o && o.focus) o.focus();
    opener = null;
  }

  /* search, sort, keyboard */
  function setQuery(v) {
    S.q = v.trim(); S.offset = 0;
    $("#f-sort").disabled = !!S.q;
    drawHead(); loadList();
  }
  function clearSearch() {
    const f = $("#f-q");
    clearTimeout(qTimer);
    f.value = "";
    if (f.blur) f.blur();
    if (S.q) setQuery("");
  }
  function ctxNow() {
    const a = document.activeElement, tag = a && a.tagName;
    return { tab: typeof window !== "undefined" && window.basaltTab ? window.basaltTab() : "notes", drawer: !$("#nt-drawer").hidden,
      typing: !!a && (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || a.isContentEditable === true),
      chat: !!(a && a.closest && a.closest(".bxc")), editing: !!S.editing, q: S.q, searchFocus: a === $("#f-q"),
      canEdit: !!S.note && !S.note.deleted && S.cat !== "inbox", narrow: narrow(), open: !!(S.sel || S.editing) };
  }
  function onKey(ev) {
    const act = keyAction(ev, ctxNow());
    if (!act) return;
    const step = d => { const id = moveSel(S.ids || [], S.sel, d); if (id != null && id !== S.sel) { const row = (S.list.notes || []).find(n => n.note === id); nav(S.q && row ? row.category : S.cat, id, true); } };
    ev.preventDefault();
    if (act === "focus-search") { $("#f-q").focus(); $("#f-q").select && $("#f-q").select(); }
    else if (act === "next") step(1);
    else if (act === "prev") step(-1);
    else if (act === "edit") { S.editing = "edit"; S.dirty = false; drawDetail(); drawLayout(); }
    else if (act === "new") newNote();
    else if (act === "save") { if (S.editor) S.editor.save(); }
    else if (act === "close-drawer") closeDrawer();
    else if (act === "cancel-edit") cancelEdit();
    else if (act === "clear-search") clearSearch();
    else if (act === "back") nav(S.cat, null);
  }
  function trapTab(ev) {
    if (ev.key !== "Tab") return;
    const f = Array.from($("#nt-drawer").querySelectorAll("button:not(:disabled), summary, input, select, textarea"));
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last.focus(); }
    else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
  }

  /* wiring */
  $("#auth").onsubmit = e => {
    e.preventDefault(); apiKey = $("#key").value.trim();
    try { sessionStorage.setItem("basalt.key", apiKey); } catch (x) { /* restricted storage */ }
    start();
  };
  $("#f-cat").onchange = () => pickCat($("#f-cat").value);
  $("#f-sort").value = S.sort;
  $("#f-sort").onchange = () => {
    const v = $("#f-sort").value;
    if (!SORTS.includes(v)) return;
    S.sort = v; S.offset = 0;
    try { localStorage.setItem("basalt.notes.sort", v); } catch (e) { /* restricted storage */ }
    loadList();
  };
  $("#f-q").oninput = () => {
    clearTimeout(qTimer);
    const v = $("#f-q").value.trim();
    if (v !== S.q) { S.q = v; $("#f-sort").disabled = !!v; drawHead(); }   // the header names exactly what the box holds
    qTimer = setTimeout(() => setQuery($("#f-q").value), 300);
  };
  $("#new-note").onclick = newNote;
  $("#nt-back").onclick = () => S.editing === "project" ? cancelEdit() : nav(S.cat, null);
  $("#dream-chip").onclick = openDrawer;
  $("#nt-scrim").onclick = closeDrawer;
  $("#nt-drawer").onkeydown = trapTab;
  document.addEventListener("keydown", onKey);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); else clearTimeout(timer); });
  if (typeof window !== "undefined" && window.addEventListener) {
    window.addEventListener("basalt:tab", e => { if (e.detail === "notes") { tick(); applyRoute(); } else clearTimeout(timer); });
    const onHash = () => { if (shown() && S.ov) applyRoute(); };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
  }
  function start() {
    S.stamp = null; S.missing = false; S.routed = false;
    tick();
    if (!shown()) loadOverview();
  }
  start();
}

if (typeof document !== "undefined" && document.querySelector && document.querySelector("#notes-root")) boot();
