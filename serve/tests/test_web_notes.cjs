"use strict";
// serve/web/notes.js: every data field is shown as text (never markup), and the render functions take real-shaped data.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/notes.js"), "utf8");
for (const bad of ["innerHTML", "insertAdjacentHTML", "outerHTML", "document.write"]) assert.ok(!src.includes(bad), `notes.js uses ${bad}`);

// a tiny fake DOM: elements keep their children, text and a class list; setting textContent drops the children
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.dataset = {}; this.style = {}; this.attrs = {}; this._text = ""; this.className = ""; this.hidden = false; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...xs) { this.children.push(...xs); }
  replaceChildren(...xs) { this.children = xs; this._text = ""; }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
}
const all = e => [e, ...e.children.flatMap(all)];
const ctx = { document: { createElement: t => new El(t), querySelector: () => null, addEventListener() {}, hidden: false }, console, Date };
vm.createContext(ctx);
vm.runInContext(src + "\nthis.api = { renderOverview, renderList, renderNoteRow, renderPager, renderDetail, renderGlobal, renderDream, renderDreamLog, renderBatch, runLine, runTime };", ctx);
const api = ctx.api;
assert.ok(api.renderList, "render functions load without the page root (no boot)");

const EVIL = "<img src=x onerror=alert(1)>";
const note = (over = {}) => ({ id: "mistakes#7", note: 7, category: "mistakes", title: EVIL, kind: "mistake", text: EVIL, created: 1.8e9, updated: 1.8e9 + 60, hits: 3,
  deleted: null, replaced_by: null, revs: 2, ...over });
const hasTag = (root, tag) => all(root).some(e => e.tagName === tag.toUpperCase());

// list rows: the strings come out as text, no element is made from them
const list = new El("div");
api.renderList(list, { total: 1, notes: [note(), note({ id: "x#1", category: EVIL, title: "t", deleted: 1.8e9, replaced_by: EVIL })] }, "mistakes#7", () => {});
assert.equal(list.children.length, 2);
const row = list.children[0];
assert.ok(all(row).some(e => e.textContent === EVIL && e.children.length === 0), "title is its own text element");
assert.equal(all(row).filter(e => e.textContent === EVIL && e.children.length === 0).length, 2, "title and text");
assert.ok(!hasTag(list, "img") && !hasTag(list, "script"));
assert.ok(all(list.children[1]).some(e => e.textContent.includes(EVIL)), "category / replaced_by shown as text");
assert.equal(row.attrs["aria-current"], "true");
api.renderList(list, { total: 0, notes: [] }, null, () => {});
assert.equal(list.children[0].textContent, "No notes.");

// detail: form values hold the string, the history shows before/after as text
const box = new El("div");
const hist = [{ rev: 5, op: "edit", before: { title: EVIL }, after: { title: "ok" }, at: 1.8e9, source: "ui", batch: "ui-20261216T000000Z-ab12" },
  { rev: 4, op: "add", before: null, after: { text: EVIL }, at: 1.8e9, source: EVIL, batch: EVIL }];
api.renderDetail(box, note({ history: hist }), { cats: ["global", EVIL], save() {}, del() {}, restore() {}, revert() {} });
assert.ok(!hasTag(box, "img") && !hasTag(box, "script"));
const inputs = all(box).filter(e => ["INPUT", "SELECT", "TEXTAREA"].includes(e.tagName));
assert.ok(inputs.some(e => e.value === EVIL), "title / text sit in a form control value");
assert.ok(all(box).some(e => e.textContent.includes(EVIL) && e.tagName === "OPTION"), "category suggestion is text");
assert.ok(all(box).filter(e => e.textContent.startsWith("before:") || e.textContent.startsWith("after:")).length === 3);
assert.ok(all(box).some(e => e.tagName === "BUTTON" && e.textContent === "Revert"));
// a deleted note is read-only with Restore; no note = the create form
api.renderDetail(box, note({ deleted: 1.8e9, history: [] }), { cats: [] });
assert.ok(all(box).some(e => e.tagName === "BUTTON" && e.textContent === "Restore"));
assert.ok(!all(box).some(e => e.tagName === "BUTTON" && e.textContent === "Save"));
api.renderDetail(box, null, { cats: [] });
assert.ok(all(box).some(e => e.tagName === "BUTTON" && e.textContent === "Create"));

// overview, global block, dream state and log
const ov = { stats: { live: 12, deleted: 3, bytes: 20480, global_tokens: 1700, global_cap: 2048, global_target: 1536,
    categories: [{ slug: "global", about: "", live: 4, deleted: 0 }, { slug: EVIL, about: EVIL, live: 8, deleted: 3 }] },
  global: { rev: "ab12", tokens: 1700, cap: 2048, target: 1536 }, dream: { active: false, run: null, step: null, started: null, window: "02:00-05:00", tz: "UTC", idle_min: 20, last_night: "2026-12-15" } };
const run = { run: "20261216T031200Z", done: ["category x"], skipped: [], applied: { edit: 3, merge: 2 }, refused: { delete: 1 }, cancelled: true, notes_before: 40, notes_after: 35,
  global_before: 1800, global_after: 1500, seconds: 12.5, undone: false };
const ovBox = new El("div");
api.renderOverview(ovBox, ov, run, () => {}, "");
assert.ok(!hasTag(ovBox, "img"));
const ovText = ovBox.textContent;
assert.ok(ovText.includes("20.0 KiB") && ovText.includes("1700 / 2048") && ovText.includes(EVIL) && ovText.includes("notes 40 → 35") && ovText.includes("global 1800 → 1500") && ovText.includes("cancelled"));
assert.ok(all(ovBox).some(e => e.className.split(" ").includes("nt-gbar") && e.children[1].style.left === "75%"), "dream target marked at 1536 / 2048");
api.renderOverview(ovBox, { stats: {}, global: {}, dream: null }, null);
assert.ok(ovBox.textContent.includes("No dream run yet."));

const g = new El("div");
api.renderGlobal(g, { rev: "ab12", text: EVIL + "\n- line", tokens: 1700, cap: 2048, target: 1536, placement: "system message" });
assert.ok(all(g).some(e => e.tagName === "PRE" && e.textContent === EVIL + "\n- line") && !hasTag(g, "img"));
assert.ok(g.textContent.includes("Changes apply to NEW conversations; running conversations keep the block they started with."));
api.renderGlobal(g, { rev: null, text: "" });

const dbox = new El("div");
const refs = api.renderDream(dbox, ov.dream, { run() {}, cancel() {} });
assert.ok(dbox.textContent.includes("idle"));
api.renderDream(dbox, { active: true, step: "category " + EVIL, started: 1.8e9 }, {});
assert.ok(dbox.textContent.includes("running · category " + EVIL) && !hasTag(dbox, "img"));
api.renderDream(dbox, null, {});
assert.ok(dbox.textContent.includes("not configured"));
api.renderDreamLog(refs.log, [run, { ...run, run: EVIL, undone: true, applied: {}, refused: null }], { ops() {}, undo() {} });
assert.equal(refs.log.children.length, 2);
assert.ok(refs.log.textContent.includes("applied 5 (edit 3, merge 2)") && refs.log.textContent.includes("refused 1") && refs.log.textContent.includes(EVIL) && !hasTag(refs.log, "img"));
api.renderDreamLog(refs.log, [], {});
assert.equal(refs.log.textContent, "No dream runs yet.");

const slot = new El("div");
api.renderBatch(slot, { undone: false, revs: [{ rev: 9, op: "edit", before: { text: EVIL }, after: { text: "x" }, at: 1.8e9, source: "dream", batch: "b", note_id: EVIL }] });
assert.ok(slot.textContent.includes(EVIL) && !hasTag(slot, "img"));
api.renderBatch(slot, { revs: [] });
assert.equal(slot.textContent, "No ops.");

const pager = new El("div");
api.renderPager(pager, 120, 50, 50, () => {});
assert.ok(pager.textContent.includes("51–100 of 120"));
api.renderPager(pager, 10, 0, 50, () => {});
assert.equal(pager.children.length, 0);
assert.equal(api.runTime("20261216T031200Z").slice(0, 4), "2026");
assert.equal(api.runTime(EVIL), EVIL);

// boot on a fake page: the stamp poll refetches only when the stamp moves, and an edited form is not clobbered
(async () => {
  const els = new Map(), q = sel => { if (!els.has(sel)) els.set(sel, new El("div")); return els.get(sel); };
  const urls = [], timers = [];
  let stamp = 1, noteRevs = 1;
  const fx = u => {
    if (u.startsWith("notes/stamp")) return { stamp, dream_active: false };
    if (u.startsWith("notes/overview")) return { stamp, stats: { live: 1, deleted: 0, bytes: 10, categories: [{ slug: "mistakes", about: "", live: 1, deleted: 0 }] }, global: { rev: "r", tokens: 1, cap: 2048, target: 1536 }, dream: null };
    if (u.startsWith("notes/list")) return { total: 1, notes: [note()] };
    if (u.startsWith("notes/note")) return { ...note({ revs: noteRevs, history: [] }) };
    if (u.startsWith("notes/global")) return { rev: "r", text: "g", tokens: 1, cap: 2048, target: 1536 };
    if (u.startsWith("notes/dream/log")) return { runs: [] };
    throw new Error("unexpected " + u);
  };
  const bctx = { document: { createElement: t => new El(t), querySelector: sel => (sel === "#notes-root" ? q(sel) : q(sel)), addEventListener() {}, hidden: false },
    sessionStorage: { getItem: () => null, setItem() {} }, console, Date, URLSearchParams, encodeURIComponent,
    setTimeout: fn => { timers.push(fn); return timers.length; }, clearTimeout() {},
    fetch: async u => { urls.push(u); const d = fx(u); return { status: 200, ok: true, json: async () => d }; } };
  vm.createContext(bctx);
  vm.runInContext(src, bctx);
  const settle = () => new Promise(r => setImmediate(r));
  const count = p => urls.filter(u => u.startsWith(p)).length;
  await settle(); await settle();
  assert.equal(count("notes/stamp"), 1);
  assert.equal(count("notes/overview"), 1);
  assert.ok(q("#nt-rows").textContent.includes(EVIL) && !hasTag(q("#nt-rows"), "img"), "boot renders the list as text");
  const tick = async () => { timers.shift()(); await settle(); await settle(); await settle(); };
  await tick();
  assert.equal(count("notes/stamp"), 2); assert.equal(count("notes/overview"), 1, "same stamp: nothing refetched");
  const lists = count("notes/list");
  stamp = 2; await tick();
  assert.equal(count("notes/overview"), 2); assert.equal(count("notes/list"), lists + 1);
  // open a note, edit the form, then the note changes elsewhere: banner instead of overwriting
  q("#nt-rows").children[0].onclick(); await settle(); await settle(); await settle();
  const title = all(q("#detail")).find(e => e.tagName === "INPUT");
  title.value = "my edit"; title.oninput();
  stamp = 3; noteRevs = 2; await tick();
  assert.equal(q("#stale").hidden, false);
  assert.ok(q("#stale").textContent.includes("changed elsewhere"));
  assert.equal(all(q("#detail")).find(e => e.tagName === "INPUT").value, "my edit");
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
