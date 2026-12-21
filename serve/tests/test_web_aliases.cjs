"use strict";
// The Aliases tab (serve/web/aliases.js): pure helpers, the table / stack / validation drawing, and text-only DOM.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ""; this.dataset = {}; this._text = ""; this.disabled = false; this.attrs = {}; this.hidden = false; this.title = ""; this.on = {}; this.value = ""; }
  addEventListener(t, f) { (this.on[t] ||= []).push(f); }
  fire(t) { for (const f of this.on[t] || []) f({}); }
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
assert.deepEqual(A.draftBody({ name: " n ", adapters: ["a"], display: " d ", purpose: "p", about: "a", instructions: " be kind ", skills: ["s1", { id: "s2", force: true }, { id: "s3", force: false }, "s1"], status: "testing", looped: true }),
  { name: "n", adapters: ["a"], weights: {}, display: "d", purpose: "p", about: "a", instructions: "be kind", skills: ["s1", { id: "s2", force: true }, "s3"], status: "testing", looped: true });
assert.deepEqual(A.draftBody({ name: "w", adapters: ["a", "b"], weights: { a: 1.5, b: 1.0, gone: 0.5 } }),
  { name: "w", adapters: ["a", "b"], weights: { a: 1.5 }, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false });
assert.equal(A.instrCount("abc"), 3);
assert.equal(A.MAX_INSTR, 8000);
assert.deepEqual(A.draftSkillList([{ id: "a", force: true }, "a", { id: "b", force: false }]), [{ id: "a", force: true }, "b"]);
assert.deepEqual(A.normalizeSkill({ id: "a", force: true }), { id: "a", force: true });
assert.equal(A.normalizeSkill(""), null);
assert.equal(A.normalizeSkill(3), null);
assert.equal(A.defaultWeight("stem"), 0.5, "author-recommended default for stem");
assert.equal(A.defaultWeight("multi"), 1.0);
assert.equal(A.weightText(1.5), "1.5");
assert.equal(A.weightText(0.5), "0.5");
assert.equal(A.weightText(0.05000000000000001), "0.05");
assert.equal(A.clampWeight(-1), 0);
assert.equal(A.clampWeight(9), 4);
assert.equal(A.clampWeight(2.5), 2.5);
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
A.drawTable(body, [{ name: evil, status: "live", served: true, adapters: ["a", "b"], weights: { b: 1.5 }, prefill: "ucen", looped: true, display: evil, about: evil, protected: null },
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
assert.ok(body.textContent.includes("b ×1.5"), "weight chip");
assert.ok(!body.textContent.includes("a ×1"), "default weight not shown");

const stack = new Node("div");
const moved = [];
const weighted = [];
A.drawStack(stack, ["a", "b"], adapters, {}, { move: (i, d) => moved.push([i, d]), remove: i => moved.push(["rm", i]), weight: (id, w) => weighted.push([id, w]) }, false);
assert.deepEqual(stack.children[0].all(n => n.tag === "input").map(n => [n.className, n.type, n.min, n.max, n.step, n.value]),
  [["al-w-range", "range", "0", "2", "0.05", "1"], ["al-w-num", "number", "0", "4", "0.05", "1"]], "weight controls per adapter");
assert.equal(stack.children.length, 2);
const stackButtons = stack.all(n => n.tag === "button");
assert.equal(stackButtons[0].disabled, true);                 // up on the first
assert.equal(stackButtons[1].disabled, false);
assert.equal(stackButtons[4].disabled, true);                 // down on the last
stackButtons[1].onclick(); stackButtons[3].onclick(); stackButtons[5].onclick();
assert.deepEqual(moved, [[0, 1], [1, -1], ["rm", 1]]);
A.drawStack(stack, ["a", "b"], adapters, { a: 1.5 }, { move: () => {}, remove: () => {}, weight: (id, w) => weighted.push([id, w]) }, false);
assert.equal(stack.children[0].all(n => n.className === "al-w-num")[0].value, "1.5");
assert.equal(stack.children[1].all(n => n.className === "al-w-num")[0].value, "1");
const rowA = stack.children[0].all(n => n.tag === "input");
const rng = rowA.find(n => n.className === "al-w-range"), box = rowA.find(n => n.className === "al-w-num");
rng.value = "0.5"; rng.fire("input");
assert.equal(box.value, "0.5");
assert.equal(weighted.at(-1)[0], "a"); assert.equal(weighted.at(-1)[1], 0.5);
box.value = "3.25"; box.fire("input");
assert.equal(weighted.at(-1)[1], 3.25);
box.value = "9"; box.fire("change");
assert.equal(box.value, "4"); assert.equal(weighted.at(-1)[1], 4);
rng.value = "1.25"; rng.fire("input");
assert.equal(weighted.at(-1)[1], 1.25);
assert.equal(box.value, "1.25");
A.drawStack(stack, [], adapters, {}, {}, false);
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

// instructions/skills markers in the table
const body2 = new Node("tbody");
A.drawTable(body2, [{ name: "with-extras", status: "live", served: true, adapters: [], instructions: "Be brief", skills: ["s1", { id: "s2", force: true }] }], S, {});
assert.ok(body2.textContent.includes("instructions"));
assert.ok(body2.textContent.includes("2 skills"));

// skill chips: force toggle and detach; library sizes shown
const lib = [
  { id: "s1", name: "find-skills", description: "Find skills", skill_md_bytes: 2048, bytes: 4096, files: [{ path: "SKILL.md" }],
    source: { commit: "a".repeat(40) }, update: { available: true, latest: "b".repeat(40), checked_at: "now" }, pack: "o/r", users: [] },
  { id: "s2", name: "react", description: "React rules", skill_md_bytes: 1024, bytes: 2048, files: [{ path: "SKILL.md" }],
    source: { commit: "a".repeat(40) }, update: { available: false }, pack: "o/r", users: ["pol"] },
  { id: "s3", name: "next", description: "Next rules", skill_md_bytes: 512, bytes: 1024, files: [{ path: "SKILL.md" }],
    source: { commit: "a".repeat(40) }, update: { available: false }, pack: "o/r", users: [] },
];
const chips = new Node("div");
const chipEvents = [];
A.drawSkillChips(chips, ["s1", { id: "s2", force: true }], lib, { force: (id, f) => chipEvents.push(["force", id, f]), remove: id => chipEvents.push(["rm", id]) }, false);
assert.equal(chips.children.length, 2);
assert.ok(chips.textContent.includes("find-skills") && chips.textContent.includes("2 KiB"));
const chk0 = chips.children[0].all(n => n.tag === "input")[0];
assert.equal(chk0.checked, false);
chk0.checked = true; chk0.fire("change");
assert.deepEqual(chipEvents.at(-1), ["force", "s1", true]);
const chk1 = chips.children[1].all(n => n.tag === "input")[0];
assert.equal(chk1.checked, true);
chips.children[1].all(n => n.tag === "button")[0].onclick();
assert.deepEqual(chipEvents.at(-1), ["rm", "s2"]);
A.drawSkillChips(chips, [], lib, {}, false);
assert.match(chips.textContent, /No skills attached/);

const sp = new Node("select");
A.drawSkillPicker(sp, ["s1"], lib);
assert.deepEqual(sp.children.map(o => o.value), ["s2", "s3"]);
assert.ok(sp.textContent.includes("react"));
A.drawSkillPicker(sp, ["s1", "s2", "s3"], lib);
assert.equal(sp.disabled, true);

const libBox = new Node("div");
const libEvents = [];
A.drawSkillLibrary(libBox, lib, { update: id => libEvents.push(["update", id]), updatePack: id => libEvents.push(["pack", id]), remove: e => libEvents.push(["remove", e.id]) }, false);
assert.ok(libBox.textContent.includes("find-skills") && libBox.textContent.includes("o/r"));
assert.ok(libBox.textContent.includes("update available"));
assert.ok(libBox.textContent.includes("used by pol"));
const libBtns = libBox.all(n => n.tag === "button");
const upd = libBtns.find(b => b.textContent === "Update");
upd.onclick();
assert.deepEqual(libEvents.at(-1), ["update", "s1"]);
const upPack = libBtns.find(b => b.textContent === "Update pack");
assert.ok(upPack, "pack update when a member has an update");
const rmS2 = libBox.children.find(n => n.dataset && n.dataset.id === "s2").all(n => n.tag === "button").find(b => b.textContent === "Remove");
assert.equal(rmS2.disabled, true, "a skill in use cannot be removed");
const rmS3 = libBox.children.find(n => n.dataset && n.dataset.id === "s3").all(n => n.tag === "button").find(b => b.textContent === "Remove");
rmS3.onclick();
assert.deepEqual(libEvents.at(-1), ["remove", "s3"]);

const choices = new Node("div");
const pickedSkills = [];
A.drawSkillChoices(choices, [{ name: "a", path: "skills/a", description: "A" }, { name: "b", path: "skills/b", description: "B" }], { add: n => pickedSkills.push(n) });
const boxes = choices.all(n => n.tag === "input" && n.type === "checkbox");
assert.equal(boxes.length, 3);
boxes[2].checked = false;
choices.all(n => n.tag === "button" && n.className.includes("al-choice-add"))[0].onclick();
assert.deepEqual(pickedSkills.at(-1), ["a"]);
boxes[0].checked = false; boxes[0].fire("change");
assert.ok(boxes.every(b => b.checked === false));
A.drawSkillChoices(choices, [], {});
assert.equal(choices.hidden, true);

const src = fs.readFileSync(path.join(__dirname, "../web/aliases.js"), "utf8");
assert.ok(!/\.innerHTML\s*=/.test(src), "aliases.js must not assign innerHTML");
console.log("ok");
