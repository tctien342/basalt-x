"use strict";
// serve/web/notes.js: the pure functions, every data field shown as text (never markup), and the page in a fake DOM.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/notes.js"), "utf8");
for (const bad of ["innerHTML", "insertAdjacentHTML", "outerHTML", "document.write"]) assert.ok(!src.includes(bad), `notes.js uses ${bad}`);

// a tiny fake DOM: elements keep their children, text and attributes; text nodes are their own kind; setting textContent drops the children
class Txt { constructor(t) { this.nodeType = 3; this.tagName = "#text"; this.data = String(t); this.children = []; } get textContent() { return this.data; } }
class El {
  constructor(tag) { this.nodeType = 1; this.tagName = tag.toUpperCase(); this.children = []; this.dataset = {}; this.style = {}; this.attrs = {}; this._text = ""; this.className = ""; this.hidden = false; this.value = ""; this.open = false; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...xs) { this.children.push(...xs); }
  replaceChildren(...xs) { this.children = xs; this._text = ""; }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
  querySelector() { return null; }
  focus() {}
}
const all = e => [e, ...e.children.flatMap(all)];
const mk = () => ({ createElement: t => new El(t), createTextNode: t => new Txt(t), querySelector: () => null, addEventListener() {}, hidden: false });
const ctx = { document: mk(), console, Date, Intl, URLSearchParams };
vm.createContext(ctx);
vm.runInContext(src + `\nthis.api = { parseRoute, routeHash, keyAction, highlight, snippet, isStale, relTime, nextWindow, chipText, groupResults, windowLabel, dreamLabel, splitResults, catLabel, moveSel, railOrder, emptyText,
  renderRail, renderCatSelect, renderListHead, renderGlobalPreview, renderList, renderPager, renderDetail, renderEditor, renderDrawer, renderRuns, renderBatch, runLine, runTime,
  renderInbox, renderInboxDetail, inboxChanges, inboxCount, inboxBadge, inboxRow, isNew, slugs, renderFilters, renderProjectEditor, revItem };`, ctx);
const api = ctx.api;
const J = x => JSON.parse(JSON.stringify(x));   // across the vm realm
assert.ok(api.renderList, "render functions load without the page root (no boot)");

const EVIL = "<img src=x onerror=alert(1)>", SCRIPT = "<script>alert(1)</script>";
const hasTag = (root, tag) => all(root).some(e => e.tagName === tag.toUpperCase());
const NOW = 1.8e9;
const note = (over = {}) => ({ id: "mistakes#7", note: 7, category: "mistakes", title: EVIL, kind: "mistake", text: EVIL, created: NOW - 100, updated: NOW - 60, hits: 3,
  deleted: null, replaced_by: null, revs: 2, near: null, ...over });

/* ---- routing ---- */
for (const [hash, want] of [["#notes", { cat: "", id: null }], ["", { cat: "", id: null }], ["#notes/mistakes", { cat: "mistakes", id: null }],
  ["#notes/mistakes/3", { cat: "mistakes", id: 3 }], ["#notes/all", { cat: "all", id: null }], ["#notes/deleted/12", { cat: "deleted", id: 12 }],
  ["#/notes/infra/5", { cat: "infra", id: 5 }], ["#notes/a%2Fb%20c/9", { cat: "a/b c", id: 9 }], ["#notes/mistakes/x", { cat: "mistakes", id: null }],
  ["#notes/mistakes/0", { cat: "mistakes", id: null }], ["#notes/%E0%A4%A", { cat: "%E0%A4%A", id: null }], ["#monitor", { cat: "", id: null }]])
  assert.deepEqual({ ...api.parseRoute(hash) }, want, hash);
assert.equal(api.routeHash("", null), "#notes");
assert.equal(api.routeHash("mistakes", null), "#notes/mistakes");
assert.equal(api.routeHash("mistakes", 3), "#notes/mistakes/3");
assert.equal(api.routeHash("mistakes", "mistakes#3"), "#notes/mistakes/3");
assert.equal(api.routeHash("all", 4), "#notes/all/4");
assert.equal(api.routeHash("deleted", null), "#notes/deleted");
for (const [cat, id] of [["a/b c", 9], ["é#?&", 1], ["all", 2], ["deleted", 3], ["x", null], ["", null]]) {
  const r = api.parseRoute(api.routeHash(cat, id));
  assert.equal(r.cat, cat); assert.equal(r.id, id, `${cat}/${id}`);
}

/* ---- keyboard ---- */
const base = { tab: "notes", drawer: false, typing: false, chat: false, editing: false, q: "", searchFocus: false, canEdit: true, narrow: false, open: false };
const K = (key, c = {}, ev = {}) => api.keyAction({ key, ...ev }, { ...base, ...c });
assert.equal(K("/"), "focus-search"); assert.equal(K("j"), "next"); assert.equal(K("k"), "prev"); assert.equal(K("e"), "edit"); assert.equal(K("n"), "new");
assert.equal(K("e", { canEdit: false }), null, "no edit for a deleted / no note");
assert.equal(K("x"), null);
// typing in a field, other tabs, chat, the drawer, modifiers: letters do nothing
for (const key of ["/", "j", "k", "e", "n"]) {
  assert.equal(K(key, { typing: true }), null, `typing ${key}`); assert.equal(K(key, { tab: "monitor" }), null); assert.equal(K(key, { chat: true }), null);
  assert.equal(K(key, { drawer: true }), null); assert.equal(K(key, {}, { ctrlKey: true }), null); assert.equal(K(key, {}, { metaKey: true }), null);
  assert.equal(K(key, {}, { altKey: true }), null); assert.equal(K(key, {}, { defaultPrevented: true }), null);
}
assert.equal(K("j", { editing: true }), null, "no j/k/e/n while the editor is open"); assert.equal(K("/", { editing: true }), "focus-search");
// Esc order: drawer, editor, search, back (narrow with a note open)
assert.equal(K("Escape", { drawer: true, editing: true, q: "x", narrow: true, open: true }), "close-drawer");
assert.equal(K("Escape", { editing: true, q: "x", narrow: true, open: true }), "cancel-edit");
assert.equal(K("Escape", { q: "x", narrow: true, open: true }), "clear-search");
assert.equal(K("Escape", { searchFocus: true, typing: true }), "clear-search");
assert.equal(K("Escape", { narrow: true, open: true }), "back");
assert.equal(K("Escape", { narrow: false, open: true }), null);
assert.equal(K("Escape", { typing: true, editing: true }), "cancel-edit", "Esc works inside the editor's fields");
assert.equal(K("Escape", { drawer: true, typing: true }), "close-drawer");
assert.equal(K("Escape", { tab: "overview", drawer: true }), null); assert.equal(K("Escape", { chat: true, editing: true }), null);
// Ctrl/Cmd+Enter saves the editor, also while typing
assert.equal(K("Enter", { editing: true, typing: true }, { ctrlKey: true }), "save"); assert.equal(K("Enter", { editing: true, typing: true }, { metaKey: true }), "save");
assert.equal(K("Enter", { editing: false }, { ctrlKey: true }), null); assert.equal(K("Enter", { editing: true }), null);
assert.equal(K("Enter", { editing: true, drawer: true }, { ctrlKey: true }), null);

/* ---- highlight: text nodes and MARK only ---- */
const hl = (text, q) => { const b = new El("div"); api.highlight(b, text, q); return b; };
const shape = b => b.children.map(c => (c.tagName === "MARK" ? `[${c.textContent}]` : c.data));
assert.deepEqual(shape(hl("Nested ssh quoting", "SSH")), ["Nested ", "[ssh]", " quoting"]);
assert.deepEqual(shape(hl("a ssh b ssh", "ssh")), ["a ", "[ssh]", " b ", "[ssh]"]);
assert.deepEqual(shape(hl("hello world", "wor hello")), ["[hello]", " ", "[wor]", "ld"]);
assert.equal(hl("plain", "").textContent, "plain"); assert.equal(hl("plain", "x").children.length, 0, "words under 2 chars are ignored");
assert.deepEqual(shape(hl("a.*(b) a.*( c", "a.*(")), ["[a.*(]", "b) ", "[a.*(]", " c"], "regex characters are literal");
assert.deepEqual(shape(hl("aXb a.b", "a.b")), ["aXb ", "[a.b]"], "a dot is not a wildcard");
for (const [text, q] of [[SCRIPT, "script"], [EVIL, "img"], [`${SCRIPT} ${EVIL}`, EVIL], [`x ${SCRIPT}`, SCRIPT], ["a.*( [ \\ ^ $ | ? + {", "a.*( [ \\ ^ $ | ? + {"], [EVIL, "\\"]]) {
  const b = hl(text, q);
  assert.ok(b.children.every(c => c.tagName === "#text" || (c.tagName === "MARK" && c.children.length === 0)), `${text} / ${q}`);
  assert.equal(b.textContent, text, "the text is unchanged");
  assert.ok(!hasTag(b, "img") && !hasTag(b, "script"));
}
assert.equal(api.snippet("short text with ssh", "ssh"), "short text with ssh");
assert.ok(api.snippet("x".repeat(100) + " ssh here", "ssh").startsWith("…") && api.snippet("x".repeat(100) + " ssh here", "ssh").includes("ssh here"));
assert.equal(api.snippet("a\n\nb", ""), "a b");

/* ---- stale / relTime / sel / groups ---- */
const DAY = 86400;
assert.equal(api.isStale({ hits: 0, created: NOW - 15 * DAY, deleted: null }, NOW), true);
assert.equal(api.isStale({ hits: 0, created: NOW - 13 * DAY, deleted: null }, NOW), false);
assert.equal(api.isStale({ hits: 1, created: NOW - 99 * DAY, deleted: null }, NOW), false);
assert.equal(api.isStale({ hits: 0, created: NOW - 99 * DAY, deleted: NOW - 1 }, NOW), false);
assert.equal(api.isStale({ hits: 0, created: NOW - 14 * DAY - 1 }, NOW), true); assert.equal(api.isStale(null, NOW), false);
for (const [d, want] of [[5, "just now"], [120, "2m ago"], [7200, "2h ago"], [3 * DAY, "3d ago"], [65 * DAY, "2mo ago"], [800 * DAY, "2y ago"], [-50, "just now"]])
  assert.equal(api.relTime(NOW - d, NOW), want);
assert.equal(api.relTime(null, NOW), "-");
const ids = [5, 4, 3];
assert.equal(api.moveSel(ids, 5, 1), 4); assert.equal(api.moveSel(ids, 4, -1), 5); assert.equal(api.moveSel(ids, 3, 1), 3, "stops at the end");
assert.equal(api.moveSel(ids, 5, -1), 5, "stops at the start"); assert.equal(api.moveSel(ids, null, 1), 5); assert.equal(api.moveSel(ids, 99, -1), 3);
assert.equal(api.moveSel([], 1, 1), null); assert.equal(api.moveSel(null, 1, 1), null);
const rows = [{ id: "a#1", category: "projects" }, { id: "b#2", category: "mistakes" }, { id: "c#3", category: "zeta" }, { id: "d#4", category: "projects" }, { id: "e#5", category: "global" }, { id: "f#6", category: "alpha" }];
assert.deepEqual(J(api.groupResults(rows, ["global", "mistakes", "projects"]).map(g => [g.cat, g.rows.map(r => r.id.slice(0, 1))])),
  [["global", ["e"]], ["mistakes", ["b"]], ["projects", ["a", "d"]], ["alpha", ["f"]], ["zeta", ["c"]]], "rail order, then the rest by slug, relevance kept");
assert.deepEqual(J(api.groupResults([], ["global"])), []);
assert.deepEqual(J(api.railOrder({ stats: { categories: [{ slug: "zed" }, { slug: "global" }, { slug: "mistakes" }, { slug: "infra" }] } })), ["global", "mistakes", "infra", "zed"]);
assert.deepEqual(J(api.railOrder(null)), ["global", "mistakes"]);

/* ---- one category name rule, literal vs related ---- */
for (const [c, want] of [["global", "Global"], ["mistakes", "Mistakes"], ["infra", "Infra"], ["projects", "Projects"], ["all", "All notes"], ["deleted", "Deleted"], ["inbox", "Inbox"], ["éa", "Éa"], ["", ""]]) assert.equal(api.catLabel(c), want);
const sp = api.splitResults([{ id: 1, title: "Nested SSH", text: "x" }, { id: 2, title: "t", text: "use ssh keys" }, { id: 3, title: "other", text: "none" }, { id: 4, title: "a.*(", text: "b" }], "ssh");
assert.deepEqual(J([sp.literal.map(r => r.id), sp.related.map(r => r.id)]), [[1, 2], [3, 4]]);
assert.deepEqual(J(api.splitResults([{ id: 1, title: "x", text: "y" }], "a").literal.map(r => r.id)), [1], "no usable word = everything is literal");
assert.equal(api.splitResults([{ id: 1, title: "x", text: "y" }, { id: 2, title: "a.*(", text: "" }], "a.*(").related.length, 1, "regex characters are literal here too");

/* ---- nextWindow: next start in the zone, across midnight and with a tz ---- */
const T = (s) => Date.parse(s);
assert.equal(api.nextWindow("01:00-06:00", "UTC", T("2026-12-16T00:30:00Z")), T("2026-12-16T01:00:00Z"));
assert.equal(api.nextWindow("01:00-06:00", "UTC", T("2026-12-16T01:00:00Z")), T("2026-12-17T01:00:00Z"), "a start that is now is the next day's");
assert.equal(api.nextWindow("23:00-04:00", "UTC", T("2026-12-16T23:30:00Z")), T("2026-12-17T23:00:00Z"), "inside a window that crosses midnight");
assert.equal(api.nextWindow("23:00-04:00", "UTC", T("2026-12-31T23:59:00Z")), T("2027-01-01T23:00:00Z"), "across the year end");
assert.equal(api.nextWindow("00:15-03:00", "UTC", T("2026-12-31T23:50:00Z")), T("2027-01-01T00:15:00Z"), "start just after midnight");
assert.equal(api.nextWindow("01:00-06:00", "Asia/Ho_Chi_Minh", T("2026-12-16T17:30:00Z")), T("2026-12-16T18:00:00Z"), "01:00 at +07 is 18:00Z");
assert.equal(api.nextWindow("01:00-06:00", "Asia/Ho_Chi_Minh", T("2026-12-16T18:30:00Z")), T("2026-12-17T18:00:00Z"));
assert.equal(api.nextWindow("02:00-05:00", "America/New_York", T("2026-07-01T00:00:00Z")), T("2026-07-01T06:00:00Z"), "DST offset");
assert.equal(api.nextWindow("02:30-05:00", "America/New_York", T("2026-03-07T12:00:00Z")), T("2026-03-08T06:30:00Z"), "the day before the spring-forward gap");
assert.equal(api.nextWindow("01:00-06:00", "Not/AZone", T("2026-12-16T00:00:00Z")), null);
assert.equal(api.nextWindow("garbage", "UTC", T("2026-12-16T00:00:00Z")), null); assert.equal(api.nextWindow("25:00-06:00", "UTC", 1), null);
assert.equal(api.nextWindow(null, "UTC", 1), null);
assert.ok(api.nextWindow("01:00-06:00", "", T("2026-12-16T00:00:00Z")) > T("2026-12-16T00:00:00Z"), "no tz = the viewer's zone");

/* ---- dream chip text and run lines ---- */
const idle = { active: false, window: "01:00-06:00", tz: "UTC", idle_min: 20 };
const nextTxt = api.chipText(idle, null, T("2026-12-16T00:30:00Z"));
assert.equal(nextTxt, "Dream idle · next 01:00 UTC");
// the label is the DREAM's wall clock + Intl's short zone name, whatever zone the viewer is in
const vnow = T("2026-12-16T00:30:00Z");
assert.equal(api.windowLabel("01:00-06:00", "Asia/Ho_Chi_Minh", vnow), "01:00 GMT+7", "a UTC viewer sees the dream's 01:00 GMT+7, not 18:00");
assert.equal(api.chipText({ ...idle, tz: "Asia/Ho_Chi_Minh" }, null, vnow), "Dream idle · next 01:00 GMT+7");
assert.equal(api.windowLabel("23:30-04:00", "America/New_York", T("2026-07-01T00:00:00Z")), "23:30 EDT");
assert.equal(api.windowLabel("00:00-04:00", "UTC", vnow), "00:00 UTC", "midnight is 00, not 24");
assert.equal(api.windowLabel("01:00-06:00", "Not/AZone", vnow), null); assert.equal(api.windowLabel("x", "UTC", vnow), null);
assert.ok(api.dreamLabel({ ...idle, tz: "Asia/Ho_Chi_Minh" }, vnow).startsWith("idle · next 01:00 GMT+7 · window 01:00-06:00 Asia/Ho_Chi_Minh"));
assert.equal(api.chipText({ ...idle, tz: "Not/AZone" }, null, 1), "Dream idle · window 01:00-06:00 Not/AZone", "falls back to the window text");
assert.equal(api.chipText({ active: true, step: "category infra" }, { applied: { edit: 3 } }, 1), "Dream running · category infra · last: 3 ops");
assert.ok(api.chipText(idle, { applied: { edit: 2, merge: 1 } }, 1).endsWith("· last: 3 ops"));
assert.ok(api.chipText(idle, { cancelled: true, applied: {} }, 1).endsWith("· last: cancelled"));
assert.ok(api.chipText(idle, { nothing: "all categories are small", applied: {} }, 1).endsWith("· last: nothing to tidy"));
assert.equal(api.chipText(null, null, 1), "");
const run = { run: "20261216T031200Z", done: ["category x"], skipped: [], applied: { edit: 3, merge: 2 }, refused: { delete: 1 }, cancelled: true, notes_before: 40, notes_after: 35,
  global_before: 1800, global_after: 1500, seconds: 12.5, undone: false };
const runNew = { ...run, run: "20261217T031200Z", cancelled: false, calls: 6, tokens_in: 5200, tokens_out: 900,
  steps: [{ name: "taxonomy", status: "done", why: null, calls: 1, tokens_in: 800, tokens_out: 120, ms: 4200, applied: { rename: 1 }, refused: {} },
    { name: "duplicates", status: "skipped", why: "fewer than 8 notes", calls: 0, tokens_in: 0, tokens_out: 0, ms: 2, applied: {}, refused: {} },
    { name: "category " + EVIL, status: "failed", why: EVIL, calls: 2, tokens_in: 100, tokens_out: 5, ms: 900, applied: {}, refused: { edit: 1 } },
    { name: "mistakes", status: "cancelled", why: null, calls: 1, tokens_in: 1, tokens_out: 1, ms: 10, applied: { edit: 2 }, refused: {} },
    { name: "global 1800", status: "done", why: null, calls: 2, tokens_in: 3000, tokens_out: 700, ms: 7000, applied: { edit: 3, merge: 2 }, refused: {} }] };
assert.equal(api.runLine(run).slice(16), " · applied 5 · refused 1 · notes 40 → 35 · global 1800 → 1500 tok", "older run: no steps, no calls");
const line = api.runLine(runNew);
assert.ok(line.includes("steps 4/5 · 6 calls · tokens 5200/900 · applied 5 · refused 1 · notes 40 → 35 · global 1800 → 1500 tok"), line);
const nothing = api.runLine({ run: "20261218T031200Z", steps: [{ name: "taxonomy", status: "skipped" }], calls: 0, tokens_in: 0, tokens_out: 0, applied: {}, refused: {}, nothing: "too few notes" });
assert.ok(nothing.includes("steps 0/1") && nothing.includes("Nothing to tidy: too few notes") && !nothing.includes("applied"), nothing);
assert.equal(api.runTime("20261216T031200Z").slice(0, 4), "2026"); assert.equal(api.runTime(EVIL), EVIL);

/* ---- rail / select / head / global preview ---- */
const cats = [{ slug: "global", about: "", live: 4, deleted: 0 }, { slug: EVIL, about: EVIL, live: 8, deleted: 3 }, { slug: "mistakes", about: "bad habits", live: 2, deleted: 1 }, { slug: "infra", about: "", live: 1, deleted: 0 }];
const ov = { stats: { live: 15, deleted: 4, bytes: 20480, inbox: { processing: 1, rejected: 2 }, categories: cats }, global: { rev: 2, tokens: 1700, cap: 2048, target: 1536 },
  dream: { active: false, run: null, step: null, started: null, window: "02:00-05:00", tz: "UTC", idle_min: 20, last_night: "2026-12-15" } };
const rail = new El("nav"), picked = [];
api.renderRail(rail, ov, "mistakes", c => picked.push(c));
const items = all(rail).filter(e => e.tagName === "BUTTON");
assert.deepEqual(items.map(b => b.children[0].textContent), ["Global", "Mistakes", EVIL, "Infra", "Inbox", "All notes", "Deleted"], "order: global, mistakes, others by slug, inbox, all, deleted");
assert.deepEqual(items.map(b => b.children[1].textContent), ["4", "2", "8", "1", "3", "15", "4"], "inbox = processing + rejected; Deleted shows the deleted count");
assert.deepEqual(items.map(b => b.attrs["aria-current"]), ["false", "true", "false", "false", "false", "false", "false"]);
assert.equal(items[1].title, "bad habits"); items[2].onclick(); items[5].onclick(); items[4].onclick(); assert.deepEqual(picked, [EVIL, "all", "inbox"]);
assert.ok(!hasTag(rail, "img") && rail.textContent.includes("15 live · 4 deleted · 20.0 KiB") && rail.textContent.includes("1700 / 2048 tok"));
assert.ok(all(rail).some(e => e.className.includes("nt-gbar") && e.children[1].style.left === "75%"), "dream target marked at 1536 / 2048");
assert.equal(api.inboxCount({ stats: {} }), 0); assert.equal(api.inboxCount({ stats: { inbox: { processing: 2, rejected: 1 } } }), 3);
api.renderRail(rail, { stats: {}, global: {} }, "global", null);
assert.equal(all(rail).filter(e => e.tagName === "BUTTON").length, 5);
const sel = new El("select");
api.renderCatSelect(sel, ov, "deleted");
assert.equal(sel.value, "deleted"); assert.equal(sel.children[1].textContent, "Mistakes (2)"); assert.equal(sel.children[4].textContent, "Inbox (3)"); assert.equal(sel.children.at(-1).textContent, "Deleted (4)");
assert.ok(!hasTag(sel, "img"));
const head = new El("div");
api.renderListHead(head, { cat: "mistakes", count: 2, about: EVIL, q: "" });
assert.ok(head.textContent.includes("Mistakes") && head.textContent.includes("2 notes") && head.textContent.includes(EVIL) && !hasTag(head, "img"));
api.renderListHead(head, { cat: "mistakes", count: 1, q: EVIL });
assert.ok(head.textContent.includes("Search results") && head.textContent.includes(`for “${EVIL}” across all notes`) && !hasTag(head, "img"));
const gp = new El("div");
api.renderGlobalPreview(gp, { rev: 3, text: EVIL + "\n- line", tokens: 1700, cap: 2048, target: 1536 });
assert.equal(gp.children[0].tagName, "DETAILS"); assert.equal(gp.children[0].open, false, "closed by default");
assert.ok(gp.textContent.includes("Block preview · rev 3 · 1700 / 2048 tok") && all(gp).some(e => e.tagName === "PRE" && e.textContent === EVIL + "\n- line") && !hasTag(gp, "img"));
assert.ok(gp.textContent.includes("Changes apply to NEW conversations; running conversations keep the block they started with."));
gp.children[0].open = true; api.renderGlobalPreview(gp, { rev: 4, text: "", tokens: 1, cap: 2048, target: 1536 });
assert.equal(gp.children[0].open, true, "stays open across a refresh"); assert.ok(gp.textContent.includes("(empty)"));

/* ---- list rows: strings as text, MARK only from highlight ---- */
const list = new El("div"), picks = [];
const o0 = { sel: 7, q: "", cat: "all", order: ["global", "mistakes"], grouped: false, showCat: true, now: NOW, pick: n => picks.push(n.note) };
api.renderList(list, { total: 4, notes: [note(), note({ id: "x#1", note: 1, category: EVIL, title: "t", deleted: NOW - 5, replaced_by: EVIL }),
  note({ id: "y#2", note: 2, hits: 0, created: NOW - 30 * DAY, near: { id: "y#3", title: EVIL, score: 0.95 } }), note({ id: "y#3", note: 3, text: "line one\nline two" })] }, o0);
assert.equal(list.children.length, 4);
const row = list.children[0];
assert.equal(row.attrs["aria-current"], "true"); assert.equal(list.children[1].attrs["aria-current"], "false");
assert.equal(all(row).filter(e => e.textContent === EVIL && e.children.length === 0).length, 2, "title and preview as text");
assert.ok(!hasTag(list, "img") && !hasTag(list, "script") && !hasTag(list, "mark"), "no mark without a query");
assert.ok(list.children[1].textContent.includes(EVIL) && list.children[1].textContent.includes("deleted"), "category shown as a quiet prefix, deleted badge");
assert.ok(all(list.children[2]).some(e => e.className.includes("badge") && e.textContent === "stale") && all(list.children[2]).some(e => e.className.includes("badge") && e.textContent === "similar"));
assert.ok(!all(row).some(e => e.textContent === "stale"), "a note with hits is not stale");
assert.ok(row.textContent.includes("1m ago") && row.textContent.includes("3 hits") && row.textContent.includes("Mistakes"));
assert.ok(list.children[3].textContent.includes("line one line two"), "the preview is one line");
row.onclick(); assert.deepEqual(picks, [7]);
// search: grouped, marks only from highlight
api.renderList(list, { total: 3, notes: [note({ id: "g#1", note: 1, category: "global", title: "Nested ssh " + SCRIPT, text: EVIL + " ssh" }), note({ id: "m#2", note: 2, category: "mistakes", title: "ssh two", text: "x" }),
  note({ id: "g#3", note: 3, category: "global", title: "no hit", text: "none" })] }, { ...o0, q: "ssh img", grouped: true, showCat: false });
assert.deepEqual(list.children.filter(c => c.className.startsWith("nt-gh")).map(c => c.textContent), ["Global1", "Mistakes1", "Related by meaning1"], "literal matches by category, then the vector neighbours");
assert.equal(list.children.length, 6); assert.equal(list.children.at(-2).className, "nt-gh quiet");
assert.ok(list.children.at(-1).textContent.includes("no hit") && list.children.at(-1).textContent.includes("Global"), "a related row names its category");
const marks = all(list).filter(e => e.tagName === "MARK");
assert.ok(marks.length >= 4 && marks.every(m => m.children.length === 0 && ["ssh", "img"].includes(m.textContent.toLowerCase())), marks.map(m => m.textContent).join());
assert.ok(!hasTag(list, "script") && !hasTag(list, "img"), "no element made from data");
// the empty states say what to do
for (const [o, want] of [[{ cat: "mistakes", q: "" }, "No notes in Mistakes yet. The model saves notes with internal_take_notes; press n to add one."], [{ cat: "deleted", q: "" }, "Nothing deleted."],
  [{ cat: "all", q: "" }, "No notes yet. The model saves notes with internal_take_notes; press n to add one."], [{ cat: "x", q: "zz" }, "No notes match “zz”."],
  [{ cat: "inbox", q: "" }, "Nothing in the inbox: no note is waiting for review."]]) {
  api.renderList(list, { total: 0, notes: [] }, { ...o0, ...o });
  assert.equal(list.children[0].textContent, want);
}
const pager = new El("div");
api.renderPager(pager, 120, 50, 50, () => {});
assert.ok(pager.textContent.includes("51–100 of 120"));
api.renderPager(pager, 50, 0, 50, () => {});
assert.equal(pager.children.length, 0, "no pager when everything fits");

/* ---- detail ---- */
const box = new El("div"), calls = [];
const hist = [{ rev: 5, op: "edit", before: { title: EVIL, text: "same" }, after: { title: "ok", text: "same" }, at: NOW, source: "ui", batch: "b" },
  { rev: 4, op: "add", before: null, after: { text: EVIL }, at: NOW, source: EVIL, batch: EVIL }, { rev: 3, op: "merge", before: { replaced_by: null }, after: { replaced_by: "x#9" }, at: NOW, source: "dream", batch: "d" }];
const h = { cats: ["global", EVIL], edit: () => calls.push("edit"), del: why => calls.push("del:" + why), restore: () => calls.push("restore"), revert: r => calls.push("revert:" + r), open: id => calls.push("open:" + id), q: "" };
api.renderDetail(box, note({ history: hist, near: { id: "mistakes#8", title: EVIL, score: 0.93 }, hits: 0, created: Date.now() / 1000 - 20 * DAY }), h);
assert.ok(!hasTag(box, "img") && !hasTag(box, "script") && !hasTag(box, "mark"));
assert.ok(all(box).some(e => e.tagName === "H2" && e.textContent === EVIL) && all(box).filter(e => e.className === "nt-dx").every(e => e.textContent === EVIL));
assert.ok(box.textContent.includes("mistakes#7 · mistake · created") && box.textContent.includes("0 hits · 2 revs"));
assert.ok(box.textContent.includes(`Similar to mistakes#8 “${EVIL}” (0.93)`) && box.textContent.includes("Never used in 14+ days."));
const btns = t => all(box).filter(e => e.tagName === "BUTTON" && e.textContent === t);
assert.equal(btns("Edit").length, 1); assert.equal(btns("Delete").length, 1); assert.equal(btns("Revert").length, 3);
btns("Edit")[0].onclick(); btns("open")[0].onclick(); btns("Revert")[0].onclick(); btns("Confirm delete")[0].onclick();
assert.deepEqual(calls, ["edit", "open:mistakes#8", "revert:5", "del:"]);
assert.ok(box.textContent.includes("History (3)"));
const diffs = all(box).filter(e => e.className.startsWith("nt-df")).map(e => e.textContent);
assert.deepEqual(diffs.slice(0, 2), ["title: " + EVIL, "title: ok"], "an edit shows only the changed fields");
assert.ok(diffs.includes("replaced_by: x#9") && diffs.includes("text: " + EVIL));
assert.ok(!all(box).some(e => e.className.startsWith("nt-df") && e.textContent.startsWith("text: same")));
// highlighted detail text keeps marks to MARK elements
api.renderDetail(box, note({ title: "Nested ssh", text: "use ssh " + EVIL, history: [] }), { ...h, q: "ssh" });
assert.ok(all(box).filter(e => e.tagName === "MARK").length === 2 && !hasTag(box, "img") && box.textContent.includes("No revisions."));
// a deleted note: Restore + when/replaced by, no Edit
api.renderDetail(box, note({ deleted: NOW, replaced_by: "mistakes#9", history: [] }), h);
assert.equal(btns("Restore").length, 1); assert.equal(btns("Edit").length, 0);
assert.ok(box.textContent.includes("Deleted ") && all(box).some(e => e.tagName === "BUTTON" && e.textContent === "mistakes#9"));
btns("Restore")[0].onclick(); btns("mistakes#9")[0].onclick(); assert.deepEqual(calls.slice(-2), ["restore", "open:mistakes#9"]);

/* ---- editor ---- */
const eh = { cats: ["global", EVIL], defaults: { category: "mistakes", kind: "mistake" }, save: (f, m) => calls.push(["save", f]), cancel: () => calls.push("cancel"), touch: () => calls.push("touch") };
const ed = api.renderEditor(box, null, eh);
const field = id => all(box).find(e => e.id === id);
assert.equal(field("f-ecat").value, "mistakes"); assert.equal(field("f-ekind").value, "mistake"); assert.equal(field("f-etitle").value, "");
assert.ok(all(box).some(e => e.tagName === "OPTION" && e.textContent === EVIL) && !hasTag(box, "img"));
assert.equal(all(box).find(e => e.className === "nt-count").textContent, "0 / 1000");
field("f-etext").value = "hello"; field("f-etext").oninput();
assert.equal(all(box).find(e => e.className === "nt-count").textContent, "5 / 1000"); assert.equal(calls.at(-1), "touch");
field("f-etitle").value = "  T  "; ed.save();
assert.deepEqual(JSON.parse(JSON.stringify(calls.at(-1))), ["save", { title: "T", text: "hello", category: "mistakes", kind: "mistake" }]);
all(box).find(e => e.tagName === "BUTTON" && e.textContent === "Cancel").onclick(); assert.equal(calls.at(-1), "cancel");
api.renderEditor(box, note({ title: "t", text: EVIL, category: "infra", kind: "pref" }), eh);
assert.equal(field("f-etext").value, EVIL); assert.equal(field("f-ecat").value, "infra"); assert.equal(field("f-ekind").value, "pref"); assert.ok(!hasTag(box, "img"));

/* ---- inbox: rows, notes waiting for review, raw vs final ---- */
const inboxItem = (over = {}) => ({ id: "inbox#7", category: "ops", title: "deploy key", text: EVIL, kind: "fact", replaces: null, alias: "qwen4-base", conv: "conv-1",
  created: NOW - 30, status: "processing", note: null, reason: null, revised: null, batch: null, tries: 1, tried: NOW - 20, at: null, ...over });
assert.deepEqual(J(api.inboxChanges(inboxItem())), []);
assert.deepEqual(J(api.inboxChanges(inboxItem({ revised: { category: "ops", title: "new title", text: EVIL, kind: "fact" } }))),
  [{ field: "title", raw: "deploy key", final: "new title" }]);
assert.deepEqual(J(api.inboxChanges(inboxItem({ revised: { category: "infra", title: "deploy key", text: EVIL, kind: "pref" } })).map(c => c.field)),
  ["category", "kind"], "every changed field, text too when it differs");
assert.equal(api.inboxBadge("processing"), "accent"); assert.equal(api.inboxBadge("rejected"), "err"); assert.equal(api.inboxBadge("accepted"), "ok"); assert.equal(api.inboxBadge("merged"), "ok");
const ibox = new El("div"), ibPick = [];
api.renderInbox(ibox, [inboxItem(), inboxItem({ id: "inbox#2", status: "rejected", reason: EVIL, title: "junk" })], { sel: 2, now: NOW, pick: n => ibPick.push(n.id) });
assert.equal(ibox.children.length, 2);
assert.equal(ibox.children[0].attrs["aria-current"], "false"); assert.equal(ibox.children[1].attrs["aria-current"], "true");
assert.ok(ibox.children[0].textContent.includes("processing") && ibox.children[1].textContent.includes("rejected"));
assert.ok(ibox.children[0].textContent.includes("Ops") && ibox.children[0].textContent.includes("just now") && ibox.children[0].textContent.includes(EVIL));
assert.ok(!hasTag(ibox, "img") && !hasTag(ibox, "script"));
ibox.children[0].onclick(); assert.deepEqual(ibPick, ["inbox#7"]);
api.renderInbox(ibox, [], {}); assert.equal(ibox.textContent, "Nothing in the inbox: no note is waiting for review.");
const idbox = new El("div"), ih = { calls: [], open: id => ih.calls.push("open:" + id), restore: () => ih.calls.push("restore"), dismiss: () => ih.calls.push("dismiss") };
const ibtns = t => all(idbox).filter(e => e.tagName === "BUTTON" && e.textContent === t);
const showInbox = (item) => api.renderInboxDetail(idbox, item, { ...ih, open: id => ih.calls.push("open:" + id), restore: m => ih.calls.push("restore"), dismiss: m => ih.calls.push("dismiss") });
showInbox(inboxItem());
assert.ok(!hasTag(idbox, "img") && !hasTag(idbox, "script") && !hasTag(idbox, "mark"));
assert.ok(all(idbox).some(e => e.tagName === "H2" && e.textContent === "deploy key") && all(idbox).some(e => e.className === "nt-dx" && e.textContent === EVIL));
assert.ok(idbox.textContent.includes("inbox#7") && idbox.textContent.includes("qwen4-base") && idbox.textContent.includes("conv-1") && idbox.textContent.includes("Raw note"));
assert.equal(ibtns("Restore").length, 1); assert.equal(ibtns("Dismiss").length, 1); assert.equal(ibtns("Edit").length, 0);
assert.ok(idbox.textContent.includes("Select an inbox note") === false && !idbox.textContent.includes("Final note"));
ibtns("Restore")[0].onclick(); ibtns("Dismiss")[0].onclick(); assert.deepEqual(ih.calls, ["restore", "dismiss"]);
showInbox(inboxItem({ status: "rejected", reason: EVIL }));
assert.ok(idbox.textContent.includes(`Rejected: ${EVIL}`) && ibtns("Restore").length === 1 && !idbox.textContent.includes("Final note"));
showInbox(inboxItem({ status: "accepted", note: "ops#9", revised: { category: "ops", title: "Rotated key", text: "new text", kind: "pref" } }));
assert.equal(ibtns("Restore").length, 0); assert.equal(ibtns("Dismiss").length, 1);
const fin = all(idbox).find(e => e.tagName === "BUTTON" && e.textContent === "ops#9");
assert.ok(fin && idbox.textContent.includes("Final note") && idbox.textContent.includes("Final note fields"));
fin.onclick(); assert.deepEqual(ih.calls.slice(-1), ["open:ops#9"]);
const idiffs = all(idbox).filter(e => e.className.startsWith("nt-df"));
assert.ok(idiffs.some(e => e.textContent === "title: deploy key") && idiffs.some(e => e.textContent === "title: Rotated key") &&
  idiffs.some(e => e.textContent === "text: new text") && idiffs.some(e => e.textContent === "kind: pref"), "raw vs final for every changed field");
assert.ok(!hasTag(idbox, "img") && !hasTag(idbox, "script"));
showInbox(inboxItem({ status: "merged", note: "ops#9", reason: "near duplicate (cosine 0.96)", revised: { category: "ops", title: "deploy key", text: EVIL, kind: "fact" } }));
assert.ok(idbox.textContent.includes("near duplicate (cosine 0.96)") && idbox.textContent.includes("Unchanged by the curator."));
showInbox(inboxItem({ status: "merged", note: "ops#9" }));
assert.ok(idbox.textContent.includes("Final note") && !idbox.textContent.includes("Final note fields"));

/* ---- drawer, runs, batch ---- */
const dbox = new El("div"), closed = [];
const refs = api.renderDrawer(dbox, ov.dream, { run() {}, cancel() {}, close: () => closed.push(1) });
assert.ok(dbox.textContent.includes("idle")); assert.equal(dbox.attrs["aria-modal"], undefined);
assert.ok(all(dbox).some(e => e.tagName === "BUTTON" && e.dataset.close === "1")); all(dbox).find(e => e.dataset.close === "1").onclick(); assert.deepEqual(closed, [1]);
const bt = (r, t) => all(r).find(e => e.tagName === "BUTTON" && e.textContent === t);
assert.equal(bt(dbox, "Run now").disabled, false); assert.equal(bt(dbox, "Cancel").disabled, true);
api.renderDrawer(dbox, { active: true, step: "category " + EVIL, started: NOW }, {});
assert.ok(dbox.textContent.includes("running · category " + EVIL) && !hasTag(dbox, "img")); assert.equal(bt(dbox, "Run now").disabled, true); assert.equal(bt(dbox, "Cancel").disabled, false);
api.renderDrawer(dbox, null, {}); assert.ok(dbox.textContent.includes("not configured"));
const opsAsked = [], undone = [];
api.renderRuns(refs.runs, [runNew, { ...run, undone: true }, { ...run, run: EVIL, steps: [], applied: {}, refused: null }], { ops: (r, slot) => opsAsked.push(r), undo: r => undone.push(r) });
assert.equal(refs.runs.children.length, 3);
const r0 = refs.runs.children[0];
assert.equal(r0.tagName, "DETAILS"); assert.ok(r0.children[0].textContent.includes("steps 4/5 · 6 calls · tokens 5200/900"));
const stepRows = all(r0).filter(e => e.className === "nt-step");
assert.equal(stepRows.length, 5);
assert.deepEqual(stepRows.map(e => e.children[1].textContent), ["✓ done", "– skipped", "✕ failed", "■ cancelled", "✓ done"], "status words and glyphs, never colour alone");
assert.ok(stepRows[0].textContent.includes("taxonomy") && stepRows[0].textContent.includes("1 call · tokens 800/120 · 4.2 s · applied rename 1"));
assert.ok(stepRows[1].textContent.includes("fewer than 8 notes") && stepRows[1].textContent.includes("2 ms"));
assert.ok(stepRows[2].textContent.includes(EVIL) && stepRows[2].textContent.includes("refused edit 1") && !hasTag(r0, "img"));
assert.ok(stepRows[4].textContent.includes("applied edit 3, merge 2"));
assert.ok(r0.children.indexOf(all(r0).find(e => e.className === "nt-steps")) < r0.children.indexOf(r0.children.find(e => e.className === "nt-actions")) && r0.children.at(-1).className === "nt-ops", "steps, then undo, then the ops");
const r1 = refs.runs.children[1];
assert.equal(all(r1).filter(e => e.className === "nt-step").length, 0, "an older run has no step list");
assert.ok(r1.textContent.includes("undone") && bt(r1, "Undo run").disabled === true && r1.textContent.includes("cancelled"), "undone: Undo run stays, disabled");
assert.equal(bt(refs.runs.children[2], "Undo run"), undefined, "a run that applied nothing has no Undo run");
assert.equal(bt(r0, "Undo run").disabled, false); bt(r0, "Undo run").onclick(); assert.deepEqual(undone, [runNew.run]);
assert.ok(refs.runs.children[2].textContent.includes(EVIL));
assert.deepEqual(opsAsked, []); r0.open = true; r0.ontoggle(); r0.ontoggle(); assert.deepEqual(opsAsked, [runNew.run], "ops are fetched on the first open only");
api.renderRuns(refs.runs, [], {});
assert.equal(refs.runs.textContent, "No dream runs yet.");
const slot = new El("div");
api.renderBatch(slot, { undone: false, revs: [{ rev: 9, op: "edit", before: { text: EVIL, title: "T" }, after: { text: "x", title: "T" }, at: NOW, source: "dream", batch: "b", note_id: EVIL },
  { rev: 10, op: "move", before: { category: "a" }, after: { category: "b" }, at: NOW, source: "dream", batch: "b", note_id: "b#2" },
  { rev: 11, op: "rename", before: { slug: "old", about: "" }, after: { slug: "new", about: EVIL }, at: NOW, source: "dream", batch: "b", note_id: null },
  { rev: 12, op: "describe", before: null, after: { slug: "new", about: "x" }, at: NOW, source: "dream", batch: "b", note_id: null }] });
assert.equal(slot.children.length, 4);
assert.ok(slot.textContent.includes(EVIL) && !hasTag(slot, "img"));
assert.ok(slot.children[2].textContent.includes("rename") && slot.children[2].textContent.includes("new") && slot.children[2].textContent.includes("slug: old") && slot.children[2].textContent.includes("slug: new"), "category-row revision without a note id");
assert.ok(slot.children[3].textContent.includes("describe") && slot.children[3].textContent.includes("about: x"));
assert.ok(slot.children[0].textContent.includes("text: x") && slot.children[0].textContent.includes("T"));
api.renderBatch(slot, { revs: [] });
assert.equal(slot.textContent, "No ops.");

/* ---- a server with tags: rail, head, filters, chips, editors ---- */
const ov2 = { stats: { live: 6, deleted: 1, bytes: 10, inbox: { processing: 0, rejected: 0 }, categories: [
  { slug: "global", about: "owner rules", live: 1, deleted: 0, aliases: [], reserved: true },
  { slug: "quizlm", about: EVIL, live: 3, deleted: 0, aliases: ["mai-tools", "quiz"], reserved: false },
  { slug: "basalt", about: "", live: 2, deleted: 1, aliases: [], reserved: false },
  { slug: "general", about: "shared lessons", live: 0, deleted: 0, aliases: [], reserved: true }] },
  tags: [{ tag: "testing", notes: 4 }, { tag: "git", notes: 2 }], kinds: { pref: 1, fact: 3, mistake: 2 },
  global: { rev: "r", tokens: 1, cap: 2048, target: 1536 } };
assert.equal(api.isNew(ov2), true); assert.equal(api.isNew(ov), false); assert.equal(api.isNew(null), false);
assert.deepEqual(J(api.railOrder(ov2)), ["global", "general", "basalt", "quizlm"], "global, general, then the projects by name");
assert.deepEqual(J(api.slugs(" #Git, testing  git,,")), ["git", "testing"]);
const rail2 = new El("nav"), picked2 = [];
api.renderRail(rail2, ov2, "all:mistake", c => picked2.push(c));
const items2 = all(rail2).filter(e => e.tagName === "BUTTON");
assert.deepEqual(items2.map(b => b.children[0].textContent), ["Global", "General", "Basalt", "Quizlm", "Inbox", "All mistakes", "All notes", "Deleted"]);
assert.equal(items2[5].children[1].textContent, "2"); assert.equal(items2[5].attrs["aria-current"], "true");
assert.ok(items2[3].textContent.includes(EVIL) && items2[3].textContent.includes("Also: mai-tools, quiz") && !hasTag(rail2, "img"), "the project's line and aliases, as text");
assert.ok(!items2[1].textContent.includes("shared lessons") && items2[1].title === "shared lessons", "a reserved category keeps the compact row");
items2[5].onclick(); assert.deepEqual(picked2, ["all:mistake"]);
api.renderCatSelect(sel, ov2, "all:mistake");
assert.equal(sel.value, "all:mistake"); assert.ok(sel.children.some(o => o.textContent === "All mistakes (2)"));
let edits = 0;
api.renderListHead(head, { cat: "quizlm", count: 3, about: EVIL, aliases: ["mai-tools"], edit: () => edits++, q: "" });
assert.ok(head.textContent.includes("Also: mai-tools") && !hasTag(head, "img"));
all(head).find(e => e.tagName === "BUTTON" && e.textContent === "Edit project").onclick(); assert.equal(edits, 1);
api.renderListHead(head, { cat: "global", count: 1, about: "owner rules", aliases: [], edit: null, q: "" });
assert.ok(!head.textContent.includes("Edit project") && !head.textContent.includes("Also:"));

const fbox = new El("div"), fpicks = [];
const draw = (kind, tag) => api.renderFilters(fbox, ov2, { kind, tag, pick: (k, t) => fpicks.push([k, t]) });
draw("", "");
const [seg, tsel] = fbox.children, kinds = seg.children;
assert.deepEqual(kinds.map(b => b.textContent), ["All", "Pref", "Fact", "Decision", "Mistake"]);
assert.deepEqual(tsel.children.map(o => o.textContent), ["All tags", "#testing (4)", "#git (2)"]);
kinds[4].onclick(); tsel.value = "git"; tsel.onchange();
assert.deepEqual(J(fpicks), [["mistake", ""], ["", "git"]]);
draw("mistake", "gone");
assert.equal(fbox.children[0], seg, "updated in place: focus stays"); assert.equal(fbox.children[1], tsel);
assert.deepEqual(kinds.map(b => b.attrs["aria-pressed"]), ["false", "false", "false", "false", "true"]);
assert.equal(tsel.value, "gone"); assert.ok(tsel.textContent.includes("#gone (0)"), "a filter whose tag is gone stays visible");
kinds[2].onclick(); assert.deepEqual(J(fpicks.at(-1)), ["fact", "gone"], "kind and tag combine");

const chipPicks = [], cf = (k, t) => chipPicks.push([k, t]);
api.renderList(list, { total: 1, notes: [note({ category: "quizlm", tags: ["testing", EVIL] })] }, { ...o0, filter: cf });
const chipsOf = root => all(root).filter(e => e.className.includes("nt-tag") && !e.className.includes("nt-tags") || (e.className.startsWith("badge") && e.textContent === "mistake"));
assert.deepEqual(chipsOf(list).map(e => e.textContent), ["mistake", "#testing", "#" + EVIL]);
assert.ok(!hasTag(list, "img") && all(list).filter(e => e.tagName === "BUTTON").length === 1, "no button inside the row button");
let stopped = 0;
for (const c of chipsOf(list).slice(0, 2)) c.onclick({ stopPropagation: () => stopped++ });
assert.deepEqual(J(chipPicks), [["mistake", null], [null, "testing"]]); assert.equal(stopped, 2, "a chip click does not open the note");
api.renderList(list, { total: 1, notes: [note()] }, { ...o0, filter: cf });
assert.equal(chipsOf(list).length, 0, "a note without tags (old server) has no chips");
for (const [o, want] of [[{ q: "" }, "No notes match this filter."], [{ q: "a$&b" }, "No notes match “a$&b” with this filter."]]) {
  api.renderList(list, { total: 0, notes: [] }, { ...o0, ...o, filtered: true });
  assert.equal(list.textContent, want);
}
api.renderDetail(box, note({ tags: ["git"], history: [{ rev: 2, op: "edit", before: { tags: [] }, after: { tags: ["git", "testing"] }, at: NOW, source: "ui" }] }), { ...h, filter: cf });
assert.ok(box.textContent.includes("mistakes#7 · created"), "the kind moved from the meta line to its badge");
assert.deepEqual(chipsOf(box).map(e => [e.tagName, e.textContent]), [["BUTTON", "mistake"], ["BUTTON", "#git"]]);
chipsOf(box)[1].onclick(); assert.deepEqual(J(chipPicks.at(-1)), [null, "git"]);
assert.deepEqual(all(box).filter(e => e.className.startsWith("nt-df")).map(e => e.textContent), ["tags: ", "tags: git, testing"], "history shows tags");

api.renderEditor(box, note({ title: "t", text: "x", category: "quizlm", tags: ["git", "testing"] }), { ...eh, tags: ["testing", EVIL] });
assert.deepEqual([0, 1, 2].map(i => field(`f-etag${i}`).value), ["git", "testing", ""]);
assert.equal(all(box).filter(e => e.tagName === "INPUT" && e.id && e.id.startsWith("f-etag")).length, 3, "at most three tags");
assert.ok(all(box).some(e => e.tagName === "LABEL" && e.textContent === "Project") && !hasTag(box, "img"));
const ed2 = api.renderEditor(box, null, { ...eh, tags: [] });
field("f-etag0").value = " #Prisma "; field("f-etag2").value = "prisma"; ed2.save();
assert.deepEqual(J(calls.at(-1)[1].tags), ["prisma"]);
api.renderEditor(box, note(), eh);
assert.equal(field("f-etag0"), undefined, "no tag fields without tag support");

let saved = null;
const pe = api.renderProjectEditor(box, ov2.stats.categories[1], { save: f => { saved = f; }, cancel() {}, touch() {} });
assert.equal(field("f-pabout").value, EVIL); assert.equal(field("f-pabout").maxLength, 120); assert.equal(field("f-paliases").value, "mai-tools, quiz"); assert.ok(!hasTag(box, "img"));
field("f-paliases").value = "mai-tools Quiz-LM,"; pe.save();
assert.deepEqual(J(saved), { about: EVIL, aliases: ["mai-tools", "quiz-lm"] });

api.renderInbox(ibox, [inboxItem({ tags: ["deploy"] })], { now: NOW });
assert.ok(ibox.textContent.includes("#deploy") && all(ibox).filter(e => e.tagName === "BUTTON").length === 1);
showInbox(inboxItem({ status: "accepted", note: "ops#9", tags: ["deploy"], revised: { category: "ops", title: "deploy key", text: EVIL, kind: "fact", tags: ["git", "deploy"] } }));
assert.ok(idbox.textContent.includes("#deploy") && all(idbox).some(e => e.textContent === "tags: deploy") && all(idbox).some(e => e.textContent === "tags: git, deploy"));

/* ---- boot on a fake page: routing, the stamp poll, keys, search, sort, the editor guard ---- */
(async () => {
  const els = new Map(), q = sel => { if (!els.has(sel)) els.set(sel, new El("div")); return els.get(sel); };
  const urls = [], posts = [], timers = [], listeners = {}, winL = {}, store = {};
  const loc = { hash: "" }, hist = [];
  let stamp = 1, noteRevs = 1, active = null, confirmed = true, narrowNow = false;
  const allNotes = [note({ id: "mistakes#7", note: 7, title: "Seven" }), note({ id: "mistakes#6", note: 6, title: "Six", category: "mistakes" }), note({ id: "global#1", note: 1, category: "global", title: "One" })];
  const fx = u => {
    if (u.startsWith("notes/stamp")) return { stamp, dream_active: false };
    if (u.startsWith("notes/overview")) return { stamp, stats: { live: 3, deleted: 0, bytes: 10, inbox: { processing: 1, rejected: 1 }, categories: [{ slug: "global", about: "", live: 1, deleted: 0 }, { slug: "mistakes", about: "", live: 2, deleted: 0 }] },
      global: { rev: "r", tokens: 1, cap: 2048, target: 1536 }, dream: ov.dream };
    if (u.startsWith("notes/inbox?")) return { total: 2, items: [inboxItem({ id: "inbox#2", title: "Rejected one", status: "rejected", reason: "filler" }), inboxItem({ id: "inbox#1", title: "Pending one", text: "pending text" })] };
    if (u.startsWith("notes/list")) {
      const p = new URLSearchParams(u.split("?")[1]);
      const rows = p.get("q") ? allNotes.map(n => ({ ...n, score: 1 })) : allNotes.filter(n => !p.get("category") || n.category === p.get("category"));
      return { total: rows.length, notes: rows };
    }
    if (u.startsWith("notes/note")) { const n = allNotes.find(x => x.note === Number(new URLSearchParams(u.split("?")[1]).get("id"))); return { ...n, revs: noteRevs, history: [] }; }
    if (u.startsWith("notes/global")) return { rev: "r", text: "g", tokens: 1, cap: 2048, target: 1536 };
    if (u.startsWith("notes/dream/log")) return { runs: [run] };
    throw new Error("unexpected " + u);
  };
  const bctx = { document: { ...mk(), querySelector: sel => q(sel), addEventListener: (t, f) => { listeners[t] = f; }, get activeElement() { return active; } },
    window: { addEventListener: (t, f) => { winL[t] = f; }, basaltTab: () => "notes", scrollTo() {} },
    location: loc, history: { pushState: (_, __, h) => { loc.hash = h; hist.push(["push", h]); }, replaceState: (_, __, h) => { loc.hash = h; hist.push(["replace", h]); } },
    localStorage: { getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; } }, sessionStorage: { getItem: () => null, setItem() {} },
    confirm: () => confirmed, matchMedia: () => ({ matches: narrowNow }), console, Date, Intl, URLSearchParams, encodeURIComponent,
    setTimeout: fn => { timers.push(fn); return timers.length; }, clearTimeout() {},
    fetch: async (u, o) => {
      urls.push(u);
      if (o && o.method === "POST") { posts.push([u, JSON.parse(o.body || "{}")]); return { status: 200, ok: true, json: async () => ({ batch: "ui-1", result: { id: "inbox#2", status: "accepted", note: "ops#5" } }) }; }
      const d = fx(u); return { status: 200, ok: true, json: async () => d };
    } };
  q("#notes-root"); q("#nt-drawer").hidden = true; q("#nt-scrim").hidden = true; q("#toast").hidden = true; q("#stale").hidden = true; q("#dream-chip").hidden = true;
  vm.createContext(bctx);
  vm.runInContext(src, bctx);
  const settle = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); };
  const count = p => urls.filter(u => u.startsWith(p)).length;
  const press = (key, extra = {}) => { let pd = false; listeners.keydown({ key, preventDefault() { pd = true; }, ...extra }); return pd; };
  await settle();
  assert.equal(count("notes/stamp"), 1); assert.equal(count("notes/overview"), 1);
  assert.equal(q("#tab-count-notes").textContent, "3");
  assert.ok(urls.some(u => u.startsWith("notes/list?") && u.includes("category=global") && u.includes("sort=updated")), "no route: Global, sorted by updated");
  assert.ok(q("#nt-rows").textContent.includes("One") && q("#detail").textContent.includes("One"), "list as text; desktop opens the category's first note");
  assert.deepEqual(hist.at(-1), ["replace", "#notes/global/1"]);
  assert.ok(q("#nt-rail").textContent.includes("Mistakes") && q("#dream-chip").hidden === false && q("#dream-chip-t").textContent.startsWith("Dream idle · next"));
  assert.ok(q("#nt-gprev").textContent.includes("Block preview") && q("#nt-gprev").hidden === false, "Global shows the block preview");
  assert.equal(q("#notes-root").dataset.open, "1");
  // clicking a category pushes the route and opens its first note (replace); clicking a note pushes
  all(q("#nt-rail")).find(e => e.tagName === "BUTTON" && e.textContent.startsWith("Mistakes")).onclick(); await settle();
  assert.deepEqual(hist.slice(-2), [["push", "#notes/mistakes"], ["replace", "#notes/mistakes/7"]]); assert.ok(q("#nt-gprev").hidden === true);
  assert.ok(urls.some(u => u.includes("category=mistakes")));
  assert.ok(q("#detail").textContent.includes("Seven") && !hasTag(q("#detail"), "img"));
  all(q("#nt-rows")).filter(e => e.tagName === "BUTTON")[1].onclick(); await settle();
  assert.deepEqual(hist.at(-1), ["push", "#notes/mistakes/6"]); assert.ok(q("#detail").textContent.includes("Six"));
  assert.equal(press("k"), true); await settle(); assert.deepEqual(hist.at(-1), ["replace", "#notes/mistakes/7"]);
  // j / k replace the route; the ends stop
  assert.equal(press("j"), true); await settle(); assert.deepEqual(hist.at(-1), ["replace", "#notes/mistakes/6"]);
  const n = hist.length; press("j"); await settle(); assert.equal(hist.length, n, "stops at the last note");
  press("k"); await settle(); assert.deepEqual(hist.at(-1), ["replace", "#notes/mistakes/7"]);
  // typing in a field: no shortcut
  active = { tagName: "INPUT" }; assert.equal(press("j"), false); active = null;
  // e opens the editor, Ctrl+Enter saves (nothing changed -> a message), Esc cancels without asking when clean
  press("e"); await settle();
  assert.ok(all(q("#detail")).some(e => e.id === "f-etitle") && q("#notes-root").dataset.open === "1");
  const title = all(q("#detail")).find(e => e.id === "f-etitle");
  title.value = "my edit"; title.oninput();
  stamp = 3; noteRevs = 2; timers.shift()(); await settle();
  assert.equal(q("#stale").hidden, false); assert.ok(q("#stale").textContent.includes("changed elsewhere"));
  assert.equal(all(q("#detail")).find(e => e.id === "f-etitle").value, "my edit", "the edited form is not clobbered");
  confirmed = false; press("Escape"); await settle(); assert.ok(all(q("#detail")).some(e => e.id === "f-etitle"), "dirty: Esc asks and keeps the editor");
  confirmed = true; press("Escape"); await settle(); assert.ok(!all(q("#detail")).some(e => e.id === "f-etitle"));
  // n opens a new note with the category and kind prefilled; Esc leaves it
  press("n"); await settle();
  assert.equal(all(q("#detail")).find(e => e.id === "f-ecat").value, "mistakes"); assert.equal(all(q("#detail")).find(e => e.id === "f-ekind").value, "mistake");
  press("Escape"); await settle(); assert.equal(loc.hash, "#notes/mistakes/7", "leaving a new note on desktop reopens the first note"); assert.equal(q("#notes-root").dataset.open, "1");
  // the route from the address bar (back button / pasted link)
  loc.hash = "#notes/global/1"; winL.hashchange(); await settle();
  assert.ok(q("#detail").textContent.includes("One")); assert.equal(q("#notes-root").dataset.open, "1");
  // sort is remembered; search lists across categories, Esc clears it
  q("#f-sort").value = "hits"; q("#f-sort").onchange();
  assert.equal(store["basalt.notes.sort"], "hits"); await settle(); assert.ok(urls.at(-1).includes("sort=hits"));
  q("#f-q").value = "a.*( ssh"; q("#f-q").oninput();
  assert.ok(q("#nt-lh").textContent.includes("for “a.*( ssh” across all notes"), "the header follows the box at once");
  q("#f-q").value = "  ssh  "; q("#f-q").oninput();
  assert.ok(q("#nt-lh").textContent.includes("for “ssh” across all notes") && !q("#nt-lh").textContent.includes("a.*("), "exactly the current query, never an older one");
  timers.pop()(); await settle();
  assert.ok(q("#nt-lh").textContent.includes("for “ssh” across all notes"));
  assert.ok(urls.some(u => u.startsWith("notes/list?") && u.includes("q=ssh") && u.includes("limit=20") && !u.includes("category=")), "search ignores the category");
  assert.equal(q("#f-sort").disabled, true); assert.ok(q("#nt-rows").textContent.includes("Global"), "grouped by category");
  press("Escape"); await settle(); assert.equal(q("#f-q").value, ""); assert.equal(q("#f-sort").disabled, false);
  // the drawer: opens with the runs, Esc closes it before anything else
  q("#dream-chip").onclick(); await settle();
  assert.equal(q("#nt-drawer").hidden, false); assert.equal(q("#nt-scrim").hidden, false); assert.ok(q("#nt-drawer").textContent.includes("Runs"));
  assert.equal(press("j"), false, "no shortcuts under the drawer");
  press("Escape"); assert.equal(q("#nt-drawer").hidden, true); assert.equal(q("#nt-scrim").hidden, true);
  // the Inbox view: rail button with its count, rows, the selected item's detail, Restore posts the route
  const inboxBtn = all(q("#nt-rail")).find(e => e.tagName === "BUTTON" && e.textContent.startsWith("Inbox"));
  assert.ok(inboxBtn && inboxBtn.textContent.includes("2"), "the inbox rail count is processing + rejected");
  inboxBtn.onclick(); await settle();
  assert.ok(urls.some(u => u.startsWith("notes/inbox?limit=50")), "the inbox view fetches /notes/inbox");
  assert.deepEqual(hist.slice(-2), [["push", "#notes/inbox"], ["replace", "#notes/inbox/2"]], "desktop opens the first inbox item");
  assert.ok(q("#nt-rows").textContent.includes("Rejected one") && q("#nt-rows").textContent.includes("Pending one") && q("#nt-lh").textContent.includes("Inbox"));
  assert.ok(q("#detail").textContent.includes("filler") && q("#detail").textContent.includes("Rejected: filler") && q("#detail").textContent.includes("Raw note"));
  assert.equal(press("e"), false, "no edit key in the inbox view");
  assert.equal(press("j"), true); await settle(); assert.deepEqual(hist.at(-1), ["replace", "#notes/inbox/1"]);
  assert.ok(q("#detail").textContent.includes("Pending one") && q("#detail").textContent.includes("pending text"));
  const ibRestore = all(q("#detail")).find(e => e.tagName === "BUTTON" && e.textContent === "Restore");
  assert.ok(ibRestore, "a processing item can be restored as-is");
  ibRestore.onclick(); await settle();
  assert.ok(posts.some(p => p[0] === "notes/inbox/restore" && p[1].id === "inbox#1"), "Restore posts notes/inbox/restore");
  assert.equal(q("#toast").hidden, false); assert.ok(q("#toast").textContent.includes("Restored ops#5"));
  timers.shift()(); await settle();                                  // back on the regular routes after the toast
  // narrow: a category without a note keeps the list (no auto-open)
  narrowNow = true;
  all(q("#nt-rail")).find(e => e.tagName === "BUTTON" && e.textContent.startsWith("Global")).onclick(); await settle();
  assert.equal(loc.hash, "#notes/global"); assert.equal(q("#notes-root").dataset.open, "0");
  // another tab: no key handling
  bctx.window.basaltTab = () => "monitor"; assert.equal(press("j"), false);
  // a server without tags: no filter bar, no filter parameters, no "All mistakes"
  assert.equal(q("#nt-filter").hidden, true); assert.equal(q("#nt-filter").children.length, 0);
  assert.ok(!urls.some(u => u.includes("kind=") || u.includes("tag=")) && !q("#nt-rail").textContent.includes("All mistakes") && !q("#nt-lh").textContent.includes("Edit project"));
  await tagged();
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });

/* ---- the booted page against a server with tags: filters, All mistakes, project edit, note tags, an old link ---- */
async function tagged() {
  const els = new Map(), q = sel => { if (!els.has(sel)) els.set(sel, new El("div")); return els.get(sel); };
  const urls = [], posts = [], listeners = {}, winL = {}, timers = [];
  const loc = { hash: "" };
  let narrowNow = false, projectReply = [400, { error: { message: "“quiz” is a live project" } }];
  const notes = [note({ id: "global#1", note: 1, category: "global", title: "One", kind: "pref", tags: [] }),
    note({ id: "quizlm#2", note: 2, category: "quizlm", title: "Two", kind: "fact", tags: ["testing"] }),
    note({ id: "basalt#3", note: 3, category: "basalt", title: "Three", kind: "mistake", tags: ["git"] })];
  const fx = u => {
    const p = new URLSearchParams(u.split("?")[1]);
    if (u.startsWith("notes/stamp")) return { stamp: 1, dream_active: false };
    if (u.startsWith("notes/overview")) return ov2;
    if (u.startsWith("notes/list")) {
      const rows = notes.filter(n => (!p.get("category") || n.category === p.get("category")) && (!p.get("kind") || n.kind === p.get("kind")) && (!p.get("tag") || n.tags.includes(p.get("tag"))));
      return { total: rows.length, notes: rows };
    }
    if (u.startsWith("notes/note")) return { ...notes.find(x => x.note === Number(p.get("id"))), history: [] };
    if (u.startsWith("notes/global")) return { rev: "r", text: "g", tokens: 1, cap: 2048, target: 1536 };
    if (u.startsWith("notes/dream/log")) return { runs: [] };
    throw new Error("unexpected " + u);
  };
  const page = { document: { ...mk(), querySelector: sel => q(sel), addEventListener: (t, f) => { listeners[t] = f; }, activeElement: null },
    window: { addEventListener: (t, f) => { winL[t] = f; }, basaltTab: () => "notes", scrollTo() {} },
    location: loc, history: { pushState: (_, __, h) => { loc.hash = h; }, replaceState: (_, __, h) => { loc.hash = h; } },
    localStorage: { getItem: () => null, setItem() {} }, sessionStorage: { getItem: () => null, setItem() {} },
    confirm: () => true, matchMedia: () => ({ matches: narrowNow }), console, Date, Intl, URLSearchParams, encodeURIComponent,
    setTimeout: fn => { timers.push(fn); return timers.length; }, clearTimeout() {},
    fetch: async (u, o) => {
      urls.push(u);
      const reply = (status, d) => ({ status, ok: status < 300, json: async () => d });
      if (o && o.method === "POST") {
        posts.push([u, JSON.parse(o.body)]);
        return u === "notes/project" ? reply(...projectReply) : reply(200, { batch: "ui-2", results: [{ id: "quizlm#2" }], result: { id: "quizlm#2" } });
      }
      return reply(200, fx(u));
    } };
  q("#notes-root"); q("#nt-drawer").hidden = true; q("#nt-scrim").hidden = true;
  vm.createContext(page);
  vm.runInContext(src, page);
  const settle = async () => { for (let i = 0; i < 8; i++) await new Promise(r => setImmediate(r)); };
  const lastList = () => new URLSearchParams(urls.filter(u => u.startsWith("notes/list?")).at(-1).split("?")[1]);
  const press = (key, extra = {}) => listeners.keydown({ key, preventDefault() {}, ...extra });
  const button = (sel, text) => all(q(sel)).find(e => e.tagName === "BUTTON" && e.textContent.startsWith(text));
  const byId = id => all(q("#detail")).find(e => e.id === id);
  const rows = () => all(q("#nt-rows")).filter(e => e.className === "nt-t").map(e => e.textContent);
  await settle();
  assert.equal(q("#nt-filter").hidden, false); assert.deepEqual(rows(), ["One"]);
  const tagSelect = q("#nt-filter").children[1];
  // project + kind + tag combine
  button("#nt-rail", "Quizlm").onclick(); await settle();
  assert.ok(q("#nt-lh").textContent.includes("Also: mai-tools, quiz") && q("#nt-lh").textContent.includes("Edit project"));
  button("#nt-filter", "Fact").onclick(); await settle();
  tagSelect.value = "testing"; tagSelect.onchange(); await settle();
  assert.equal(lastList().get("category"), "quizlm"); assert.equal(lastList().get("kind"), "fact"); assert.equal(lastList().get("tag"), "testing");
  assert.deepEqual(rows(), ["Two"]);
  // one click: every mistake across projects
  button("#nt-rail", "All mistakes").onclick(); await settle();
  assert.equal(lastList().get("kind"), "mistake"); assert.equal(lastList().get("category"), null); assert.equal(lastList().get("tag"), null);
  assert.equal(loc.hash, "#notes/all/3", "opens the first mistake, not a row of the unfiltered list");
  assert.deepEqual(rows(), ["Three"]); assert.equal(button("#nt-rail", "All mistakes").attrs["aria-current"], "true");
  assert.equal(button("#nt-filter", "Mistake").attrs["aria-pressed"], "true");
  // "All mistakes" again from the same category after another filter, then "All notes" drops the kind
  button("#nt-filter", "Fact").onclick(); await settle(); assert.deepEqual(rows(), ["Two"]);
  button("#nt-rail", "All mistakes").onclick(); await settle(); assert.deepEqual(rows(), ["Three"]);
  button("#nt-rail", "All notes").onclick(); await settle();
  assert.equal(lastList().get("kind"), null); assert.deepEqual(rows(), ["One", "Two", "Three"]);
  // a chip in a row filters; the search keeps the filter
  all(q("#nt-rows")).find(e => e.className.startsWith("nt-tag nt-pick") && e.textContent === "#git").onclick({ stopPropagation() {} }); await settle();
  assert.equal(lastList().get("tag"), "git"); assert.deepEqual(rows(), ["Three"]);
  q("#f-q").value = "three"; q("#f-q").oninput(); timers.pop()(); await settle();
  assert.equal(lastList().get("q"), "three"); assert.equal(lastList().get("tag"), "git");
  press("Escape"); await settle();
  tagSelect.value = ""; tagSelect.onchange(); await settle(); assert.equal(lastList().get("tag"), null);
  // narrow: a chip in the open note goes back to the filtered list
  narrowNow = true; loc.hash = "#notes/all/2"; winL.hashchange(); await settle();
  assert.equal(q("#notes-root").dataset.open, "1");
  all(q("#detail")).find(e => e.tagName === "BUTTON" && e.textContent === "#testing").onclick(); await settle();
  assert.equal(q("#notes-root").dataset.open, "0"); assert.deepEqual(rows(), ["Two"]);
  narrowNow = false; tagSelect.value = ""; tagSelect.onchange(); await settle();
  // the project's line and aliases: a conflict is shown, a change is posted
  button("#nt-rail", "Quizlm").onclick(); await settle();
  button("#nt-lh", "Edit project").onclick(); await settle();
  assert.equal(byId("f-paliases").value, "mai-tools, quiz"); assert.equal(q("#notes-root").dataset.open, "1");
  byId("f-paliases").value = "mai-tools, basalt"; byId("f-paliases").oninput();
  press("Enter", { ctrlKey: true }); await settle();
  assert.deepEqual(posts.at(-1), ["notes/project", { category: "quizlm", aliases: ["mai-tools", "basalt"] }]);
  assert.ok(q("#detail").textContent.includes("is a live project") && byId("f-paliases").value === "mai-tools, basalt", "the form keeps what was typed");
  projectReply = [200, { batch: "ui-3" }];
  byId("f-pabout").value = "the quiz app"; byId("f-paliases").value = "mai-tools, quiz"; press("Enter", { ctrlKey: true }); await settle();
  assert.deepEqual(posts.at(-1), ["notes/project", { category: "quizlm", about: "the quiz app" }]);
  assert.ok(!byId("f-pabout") && q("#toast").textContent.includes("Saved Quizlm"));
  // note tags: only a change is sent, [] clears
  loc.hash = "#notes/quizlm/2"; winL.hashchange(); await settle();
  press("e"); await settle(); assert.equal(byId("f-etag0").value, "testing");
  press("Enter", { ctrlKey: true }); await settle(); assert.ok(q("#detail").textContent.includes("Nothing changed."));
  byId("f-etag0").value = ""; press("Enter", { ctrlKey: true }); await settle();
  assert.deepEqual(posts.at(-1), ["notes/edit", { id: "quizlm#2", tags: [] }]);
  press("n"); await settle();
  byId("f-etext").value = "new one"; byId("f-etag1").value = "git"; press("Enter", { ctrlKey: true }); await settle();
  assert.deepEqual(posts.at(-1), ["notes/create", { category: "quizlm", text: "new one", kind: "fact", tags: ["git"] }]);
  // a link from before the reorganisation lands where the note lives now
  loc.hash = "#notes/mistakes/3"; winL.hashchange(); await settle();
  assert.equal(loc.hash, "#notes/basalt/3"); assert.ok(q("#detail").textContent.includes("Three"));
}
