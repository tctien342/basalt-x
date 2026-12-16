"use strict";
// serve/web/chat.js: the collapsed chat is an orb whose data-state / accessible name follow what the chat is doing:
// idle -> thinking -> streaming -> idle; a pending Approve wins until decided; a failed request shows until the panel opens.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web", f), "utf8");
const css = web("chat.css");

class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.dataset = {}; this.attrs = {}; this.on = {}; this._text = ""; this.className = ""; this.hidden = false; this.parent = null; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...xs) { for (const x of xs) { const n = typeof x === "string" ? Object.assign(new El("#text"), { _text: x }) : x; n.parent = this; this.children.push(n); } }
  replaceChildren(...xs) { this.children = []; this._text = ""; this.append(...xs); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(t, f) { (this.on[t] ||= []).push(f); }
  fire(t, ev = {}) { for (const f of this.on[t] || []) f({ defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...ev }); }
  click() { this.fire("click"); }
  focus() { focused.el = this; }
}
const focused = { el: null };
const all = e => [e, ...e.children.flatMap(all)];
const buttons = (root, label) => all(root).filter(e => e.tagName === "BUTTON" && e.textContent === label);
const tick = () => new Promise(r => setImmediate(r));
const until = async f => { for (let i = 0; i < 300 && !f(); i++) await tick(); assert.ok(f(), "timed out"); };

const d = (delta, finish = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] });
const line = c => `data: ${JSON.stringify(c)}\n\n`;
const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
const sse = (...chunks) => new Response(chunks.map(line).join("") + "data: [DONE]\n\n", { status: 200 });
const toolTurn = (id, name, args) => sse(d({ role: "assistant", content: "" }), d({ tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: args } }] }), d({}, "tool_calls"));
// a response whose body the test feeds by hand
function manual(getSignal) {
  let ctl;
  const enc = new TextEncoder();
  const body = new ReadableStream({ start(c) { ctl = c; } });
  return { res: new Response(body, { status: 200 }), abortWith: signal => signal.addEventListener("abort", () => ctl.error(Object.assign(new Error("aborted"), { name: "AbortError" }))), push: c => ctl.enqueue(enc.encode(line(c))), end: () => { ctl.enqueue(enc.encode("data: [DONE]\n\n")); ctl.close(); } };
}

function boot(net) {
  const seen = [];
  const ctx = {
    console, Date, URLSearchParams, TextDecoder, AbortController, Promise, setTimeout, clearTimeout,
    document: { body: new El("body"), createElement: t => new El(t), addEventListener() {} },
    sessionStorage: { getItem: () => null }, localStorage: { getItem: () => null, setItem() {} },
    fetch: async (url, init = {}) => { seen.push({ url, body: init.body ? JSON.parse(init.body) : null }); return net(url, init, seen); },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(web("md.js"), ctx);
  vm.runInContext(web("chat.js"), ctx);
  const chat = ctx.__basaltChat;
  const root = chat.root, panel = all(root).find(e => e.tagName === "SECTION");
  return { chat, seen, orb: chat.orb, root, panel, announce: all(root).find(e => e.attrs["aria-live"] === "polite"),
    state: () => chat.orb.dataset.state, name: () => chat.orb.attrs["aria-label"], llm: () => seen.filter(r => r.url === "/v1/chat/completions") };
}

(async () => {
  // 1. the pure state function
  const { orbState, orbName } = boot(() => json({})).chat;
  const S = (o = {}) => orbState({ busy: false, phase: null, approvals: 0, error: false, open: false, ...o });
  assert.equal(S(), "idle");
  assert.equal(S({ busy: true, phase: "wait" }), "thinking", "request sent, waiting for the first token");
  assert.equal(S({ busy: true, phase: "think" }), "thinking", "reasoning tokens");
  assert.equal(S({ busy: true, phase: "tool" }), "thinking", "running a tool between rounds");
  assert.equal(S({ busy: true, phase: "answer" }), "streaming");
  assert.equal(S({ approvals: 1 }), "approval");
  assert.equal(S({ approvals: 1, busy: true, phase: "answer" }), "approval", "approval wins over streaming");
  assert.equal(S({ approvals: 1, busy: true, phase: "wait", error: true }), "approval", "approval wins over thinking and error");
  assert.equal(S({ error: true }), "error");
  assert.equal(S({ error: true, open: true }), "idle", "an error is not shown once the panel is open");
  assert.equal(S({ error: true, busy: true, phase: "wait" }), "thinking", "a new request replaces the error");
  const names = ["idle", "thinking", "streaming", "approval", "error"].map(orbName);
  assert.equal(new Set(names).size, 5, "every state has its own accessible name");
  for (const n of names) assert.ok(n.startsWith("Open chat"), n);
  assert.equal(orbName("idle"), "Open chat");
  assert.match(orbName("approval"), /approval needed/);

  // 2. the orb is a real button, collapsed by default; the panel has a collapse button
  let p = boot(() => json({}));
  assert.equal(p.orb.tagName, "BUTTON");
  assert.equal(p.orb.type, "button");
  assert.equal(p.orb.className, "bxc-orb");
  assert.equal(p.root.dataset.open, "false");
  assert.equal(p.state(), "idle");
  assert.equal(p.name(), "Open chat");
  assert.equal(p.orb.attrs["aria-expanded"], "false");
  assert.equal(p.announce.attrs.role, "status");
  assert.equal(all(p.root).filter(e => e.tagName === "BUTTON" && e.attrs["aria-label"] === "Collapse chat").length, 1);

  // 3. idle -> thinking -> streaming -> idle, with the panel closed
  let m = manual(), n = 0;
  p = boot(u => (u === "/v1/chat/completions" && ++n === 1 ? m.res : json({})));
  const run = p.chat.send("hello");
  await until(() => p.llm().length === 1);
  await tick();
  assert.equal(p.state(), "thinking", "request sent, no token yet");
  assert.equal(p.name(), "Open chat, thinking");
  m.push(d({ role: "assistant", content: "" }));
  m.push(d({ reasoning_content: "hmm" }));
  await tick(); await tick();
  assert.equal(p.state(), "thinking", "reasoning tokens are still thinking");
  m.push(d({ content: "Hel" }));
  await until(() => p.state() === "streaming");
  assert.equal(p.name(), "Open chat, answering");
  m.push(d({ content: "lo" }));
  m.push(d({}, "stop"));
  m.end();
  await run;
  assert.equal(p.state(), "idle");
  assert.equal(p.name(), "Open chat");
  assert.equal(p.announce.textContent, "Chat: reply ready", "closed: the end of a reply is announced");

  // 4. approval: pending wins while the model waits, clears after Approve; thinking again for the next round, then idle
  n = 0;
  m = manual();
  p = boot(u => (u !== "/v1/chat/completions" ? json({ ok: 1 }) : ++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"sleep"}') : m.res));
  let run2 = p.chat.send("sleep please");
  await until(() => buttons(p.root, "Approve").length === 1);
  assert.equal(p.state(), "approval");
  assert.equal(p.name(), "Open chat, approval needed");
  assert.equal(p.announce.textContent, "Chat: approval needed");
  assert.equal(p.llm().length, 1, "the model waits");
  p.chat.approve();
  await until(() => p.llm().length === 2);
  await tick();
  assert.equal(p.state(), "thinking", "approval cleared, the next round is thinking");
  m.push(d({ role: "assistant", content: "" })); m.push(d({ content: "done" })); m.push(d({}, "stop")); m.end();
  await run2;
  assert.equal(p.state(), "idle");
  // Reject (the button) and a New chat while waiting also clear it
  n = 0;
  p = boot(r => (r === "/v1/chat/completions" ? (++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"wake"}') : sse(d({ content: "ok" }), d({}, "stop"))) : json({})));
  run2 = p.chat.send("x");
  await until(() => buttons(p.root, "Reject").length === 1);
  assert.equal(p.state(), "approval");
  buttons(p.root, "Reject")[0].click();
  await run2;
  assert.equal(p.state(), "idle");
  n = 0;
  p = boot(r => (r === "/v1/chat/completions" ? toolTurn("s1", "change_setting", '{"setting":"wake"}') : json({})));
  run2 = p.chat.send("x");
  await until(() => buttons(p.root, "Approve").length === 1);
  buttons(p.root, "New chat")[0].click();
  await run2;
  assert.equal(p.state(), "idle", "New chat dropped the approval");

  // approval wins while streaming answer text of the same turn is not possible (the tool waits), but busy+pending is approval
  n = 0;
  p = boot(r => (r === "/v1/chat/completions" ? (++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"load"}') : sse(d({ content: "ok" }), d({}, "stop"))) : json({})));
  run2 = p.chat.send("x");
  await until(() => p.state() === "approval");
  p.chat.open(true);
  assert.equal(p.state(), "approval", "still pending with the panel open");
  p.chat.open(false);
  assert.equal(p.state(), "approval", "and again after closing it");
  p.chat.reject();
  await run2;

  // 5. error: shown (closed) until the panel is opened
  p = boot(r => (r === "/v1/chat/completions" ? json({ error: { message: "boom" } }, 500) : json({})));
  await p.chat.send("hi");
  assert.equal(p.state(), "error");
  assert.equal(p.name(), "Open chat, last request failed");
  assert.equal(p.announce.textContent, "Chat: the request failed");
  p.chat.open(true);
  assert.equal(p.state(), "idle", "opening the panel clears it");
  p.chat.open(false);
  assert.equal(p.state(), "idle", "and it stays cleared");
  // a failure while the panel is open is not an orb error, and a new request replaces an old error
  p = boot(r => (r === "/v1/chat/completions" ? json({ error: { message: "boom" } }, 500) : json({})));
  p.chat.open(true);
  await p.chat.send("hi");
  assert.equal(p.state(), "idle");
  p.chat.open(false);
  assert.equal(p.state(), "idle", "seen while open");
  p = boot(r => (r === "/v1/chat/completions" ? json({ error: { message: "boom" } }, 401) : json({})));
  await p.chat.send("hi");
  assert.equal(p.state(), "error");
  // Stop is not an error
  m = manual();
  p = boot((r, init) => { if (r !== "/v1/chat/completions") return json({}); m.abortWith(init.signal); return m.res; });
  const run3 = p.chat.send("long one");
  await until(() => p.llm().length === 1);
  m.push(d({ content: "partial" }));
  await until(() => p.state() === "streaming");
  buttons(p.root, "Stop")[0].click();
  await run3;
  assert.equal(p.state(), "idle", "stopped by the user: idle, not error");

  // 6. focus: open moves it into the input, collapse (button / Escape) back to the orb; Escape elsewhere does nothing
  p = boot(() => json({}));
  const input = all(p.root).find(e => e.tagName === "TEXTAREA");
  p.orb.click();
  assert.equal(p.root.dataset.open, "true");
  assert.equal(p.orb.attrs["aria-expanded"], "true");
  assert.equal(focused.el, input, "focus moves into the message box");
  buttons(p.root, "−")[0].click();
  assert.equal(p.root.dataset.open, "false");
  assert.equal(focused.el, p.orb, "focus returns to the orb");
  p.orb.click();
  p.panel.fire("keydown", { key: "Enter" });
  assert.equal(p.root.dataset.open, "true");
  p.panel.fire("keydown", { key: "Escape", defaultPrevented: true });
  assert.equal(p.root.dataset.open, "true", "Escape already handled by a control (an open select) is left alone");
  p.panel.fire("keydown", { key: "Escape" });
  assert.equal(p.root.dataset.open, "false");
  assert.equal(focused.el, p.orb);

  // 7. the CSS: one rule set per state, reduced motion removes the animation but keeps the visible state
  for (const s of ["idle", "thinking", "streaming", "approval", "error"]) assert.ok(css.includes(`.bxc-orb[data-state="${s}"]`), s);
  assert.match(css, /width: 52px; height: 52px; border-radius: 50%/);
  assert.match(css, /right: var\(--s4\); bottom: var\(--s4\)/);
  const rm = css.slice(css.indexOf("prefers-reduced-motion"));
  assert.match(rm, /animation: none !important/);
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "chat.css uses tokens only, no raw hex");
  assert.match(css, /\.bxc-orb\[data-state="approval"\][^{]*\{[^}]*var\(--warn\)/);
  assert.match(css, /\.bxc-orb\[data-state="error"\] \.bxc-dot \{[^}]*var\(--err\)/);
  assert.match(css, /@media \(max-width: 519px\)/);
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
