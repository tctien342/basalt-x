"use strict";
// The Aliases tab (serve/web/aliases.js): pure helpers, the table / stack / validation drawing, and text-only DOM.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ""; this.dataset = {}; this._text = ""; this.disabled = false; this.attrs = {}; this.hidden = false; this.title = ""; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent ?? c).join(""); }
  set innerHTML(v) { throw new Error("innerHTML used"); }
  append(...n) { for (const x of n) this.children.push(typeof x === "string" ? { textContent: x } : x); }
  replaceChildren(...n) { this.children = []; this._text = ""; this.append(...n); }
  get childNodes() { return this.children; }
  get lastChild() { return this.children[this.children.length - 1]; }
  setAttribute(k, v) { this.attrs[k] = v; }
  all(pred, out = []) { if (pred(this)) out.push(this); for (const c of this.children) if (c.all) c.all(pred, out); return out; }
}
global.document = { createElement: t => new Node(t) };
const A = require("../web/aliases.js");

assert.equal(A.size(1048576 * 17.7), "17.7 MiB");
assert.equal(A.size(null), "-");
assert.equal(A.rankText({ rank: 32 }), "r32");
assert.equal(A.rankText({}), "-");
assert.equal(A.targetsText({ targets: "lm_head×1" }), "lm_head×1");
assert.equal(A.adapterLabel({ id: "multi", rank: 37, targets: "lm_head×1", engine_bytes: 18874368 }), "multi · r37 · lm_head×1 · 18.0 MiB");
assert.equal(A.statusLabel({ status: "testing" }), "testing · hidden");
assert.equal(A.protectedText({ protected: "a hidden alias" }), "a hidden alias");
assert.deepEqual(A.draftBody({ name: " n ", adapters: ["a"], display: " d ", purpose: "p", about: "a", status: "testing", looped: true }),
  { name: "n", adapters: ["a"], display: "d", purpose: "p", about: "a", status: "testing", looped: true });
assert.deepEqual(A.maxPacked({ q_proj: 64, o_proj: 128 }), ["o_proj", 128]);
assert.equal(A.maxPacked({}), null);
const rows = [
  { name: "base", status: "live", served: true, hidden: false, adapters: [] },
  { name: "mix", status: "live", served: true, hidden: false, adapters: ["a"] },
  { name: "test", status: "testing", served: true, hidden: true, adapters: ["a"] },
  { name: "gone", status: "removed", served: false, adapters: ["x"] },
];
assert.deepEqual(A.testAliases(rows).map(r => r.name), ["base", "mix", "test"]);
assert.equal(A.baseAlias(rows), "base");
assert.equal(A.baseAlias(rows, "qwen4-35b-base"), "qwen4-35b-base");
assert.equal(A.stackSize(["a", "b"], { a: { engine_bytes: 10 }, b: { engine: { table_bytes: 5 } } }), 15);

const evil = "<img src=x onerror=alert(1)>";
const adapters = { a: { id: "a", rank: 16, targets: "q_proj×10", engine_bytes: 1048576 }, b: { id: "b", rank: 32, targets: "lm_head×1", engine_bytes: 2097152 } };
const S = { adapters };
const body = new Node("tbody");
const calls = [];
A.drawTable(body, [{ name: evil, status: "live", served: true, adapters: ["a", "b"], prefill: "ucen", looped: true, display: evil, about: evil, protected: null },
  { name: "base", status: "live", served: true, adapters: [], protected: "the model's base alias" }], S,
  { edit: a => calls.push(["edit", a.name]), delete: a => calls.push(["delete", a.name]) });
assert.equal(body.children.length, 2);
assert.ok(body.textContent.includes(evil));
const buttons = body.all(n => n.tag === "button");
const edit = buttons.find(b => b.textContent === "Edit");
const del = buttons.find(b => b.textContent === "Delete");
edit.onclick(); del.onclick();
assert.deepEqual(calls, [["edit", evil], ["delete", evil]]);
const baseRow = body.children[1];
const baseButtons = baseRow.all(n => n.tag === "button");
assert.ok(baseButtons.every(b => b.disabled));
assert.ok(body.textContent.includes("prefill ucen") && body.textContent.includes("looped"));

const stack = new Node("div");
const moved = [];
A.drawStack(stack, ["a", "b"], adapters, { move: (i, d) => moved.push([i, d]), remove: i => moved.push(["rm", i]) }, false);
assert.equal(stack.children.length, 2);
const stackButtons = stack.all(n => n.tag === "button");
assert.equal(stackButtons[0].disabled, true);                 // up on the first
assert.equal(stackButtons[1].disabled, false);
assert.equal(stackButtons[4].disabled, true);                 // down on the last
stackButtons[1].onclick(); stackButtons[3].onclick(); stackButtons[5].onclick();
assert.deepEqual(moved, [[0, 1], [1, -1], ["rm", 1]]);
A.drawStack(stack, [], adapters, {}, false);
assert.match(stack.textContent, /No adapters selected/);

const sel = new Node("select");
A.drawPicker(sel, ["a"], adapters);
assert.deepEqual(sel.children.map(o => o.value), ["b"]);
assert.equal(sel.disabled, false);
A.drawPicker(sel, ["a", "b"], adapters);
assert.equal(sel.disabled, true);

const msgs = new Node("div");
A.drawMessages(msgs, { ok: false, errors: ["packed rank for q_proj is 1600, over the engine's --lora-r-cap 1536"], warnings: ["the engine reports no LoRA arena; the stack's table fit was not checked"] });
assert.equal(msgs.children.length, 2);
assert.ok(msgs.children[0].className.includes("err") && msgs.children[1].className.includes("warn"));
A.drawMessages(msgs, { ok: true, errors: [], warnings: [], packed_rank: { q_proj: 64 }, r_cap: 1536 });
assert.match(msgs.textContent, /packed q_proj rank 64 \/ 1536/);

const prompts = new Node("div");
const picked = [];
A.drawPrompts(prompts, ["Write a poem", evil], p => picked.push(p));
assert.equal(prompts.hidden, false);
const pbtns = prompts.all(n => n.tag === "button");
pbtns[0].onclick(); pbtns[1].onclick();
assert.deepEqual(picked, ["Write a poem", evil]);
assert.ok(prompts.textContent.includes(evil));

const src = fs.readFileSync(path.join(__dirname, "../web/aliases.js"), "utf8");
assert.ok(!/\.innerHTML\s*=/.test(src), "aliases.js must not assign innerHTML");
console.log("ok");
