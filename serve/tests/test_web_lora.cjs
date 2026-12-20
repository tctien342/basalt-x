"use strict";
// The LoRA tab (serve/web/lora.js): the pure functions, and the table drawn with only text nodes.
const assert = require("node:assert/strict");

class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ""; this.dataset = {}; this._text = ""; this.disabled = false; this.attrs = {}; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent ?? c).join(""); }
  set innerHTML(v) { throw new Error("innerHTML used"); }
  append(...n) { for (const x of n) this.children.push(typeof x === "string" ? { textContent: x } : x); }
  replaceChildren(...n) { this.children = []; this._text = ""; this.append(...n); }
  get lastChild() { return this.children[this.children.length - 1]; }
  all(pred, out = []) { if (pred(this)) out.push(this); for (const c of this.children) if (c.all) c.all(pred, out); return out; }
}
global.document = { createElement: t => new Node(t) };
const L = require("../web/lora.js");

assert.equal(L.size(1048576 * 17.7), "17.7 MiB");
assert.equal(L.size(null), "-");
assert.equal(L.shortRev("0123456789abcdef"), "01234567");
assert.equal(L.shortRev(""), "-");
assert.equal(L.ago(5), "5 s ago"); assert.equal(L.ago(600), "10 min ago"); assert.equal(L.ago(7200), "2 h ago"); assert.equal(L.ago(null), "-");
const rows = [{ id: "a", status: "live" }, { id: "b", status: "testing" }, { id: "c", status: "planned" }, { id: "d", status: "removed" }];
assert.deepEqual(L.visible(rows, "served").map(r => r.id), ["a", "b"]);
assert.equal(L.visible(rows, "all").length, 4);
const ad = (o = {}) => ({ id: "x", status: "live", kind: "lora", engine: { state: "loaded", pinned: false, vram_bytes: 2097152, idle_s: 3 },
  update: { available: true, latest: "f".repeat(40) }, aliases: ["al"], source: { repo: "o/r", subfolder: "" }, revision: "a".repeat(40), ...o });
assert.equal(L.canUpdate(ad(), false), true);
assert.equal(L.canUpdate(ad(), true), false);                                        // an operation is running
assert.equal(L.canUpdate(ad({ update: { available: false } }), false), false);
assert.equal(L.canUpdate(ad({ status: "planned" }), false), false);
assert.equal(L.canUnload(ad(), false), true);
assert.equal(L.canUnload(ad({ engine: { state: "loaded", pinned: true } }), false), false);
assert.equal(L.canLoad(ad({ engine: { state: "unloaded" } }), false), true);
assert.equal(L.canLoad(ad(), false), false);
assert.equal(L.engineChip(ad()).level, "ok");
assert.equal(L.engineChip(ad({ engine: { state: "retired" } })).level, "warn");
assert.equal(L.engineChip(ad({ engine: { state: "retiring" } })).level, "warn");
assert.equal(L.engineChip(ad({ engine: { state: "absent" } })).label, "not in engine");
assert.equal(L.where({ source: { repo: "o/r", subfolder: "run4" } }), "o/r · run4");
assert.equal(L.where({ source: { repo: "" } }), "local");
assert.deepEqual(L.addBody({ repo: " o/r ", id: "x", revision: "", subfolder: "  ", file: "w.gguf" }), { repo: "o/r", id: "x", file: "w.gguf" });
assert.match(L.opLine({ kind: "update", adapter: "x", state: "failed", error: "canary failed" }), /Updating x · failed: canary failed/);
assert.match(L.opLine({ kind: "check", adapter: "*", state: "running", step: "asking the HF API" }), /Checking for updates · asking/);

// the table: the Update button only where an update is available; evil strings stay text
const evil = "<img src=x onerror=alert(1)>";
const body = new Node("tbody");
const calls = [];
L.drawTable(body, [ad({ id: evil, about: evil, update: { available: true, latest: "f".repeat(40), error: evil } }), ad({ id: "n", update: { available: false } })],
  { op: null }, { update: a => calls.push(["update", a.id]), load: () => {}, unload: () => {} });
assert.equal(body.children.length, 2);
assert.ok(body.textContent.includes(evil));                                          // shown as text
const buttons = body.all(n => n.tag === "button");
const upd = buttons.filter(b => /^Update to ffffffff/.test(b.textContent));
assert.equal(upd.length, 1);                                                          // only the row with an update
upd[0].onclick();
assert.deepEqual(calls, [["update", evil]]);
L.drawTable(body, [ad()], { op: { state: "running" } }, { update() {}, load() {}, unload() {} });
assert.equal(body.all(n => n.tag === "button" && /^Update/.test(n.textContent))[0].disabled, true);   // busy: disabled
console.log("ok");
