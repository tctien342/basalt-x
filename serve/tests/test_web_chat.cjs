"use strict";
// serve/web/chat.js: the tool loop against a fake fetch (SSE) and a fake DOM; model text, reasoning, tool results and note
// fields only ever become text; change_setting sends nothing before Approve.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/chat.js"), "utf8");
const mdSrc = fs.readFileSync(path.join(__dirname, "../web/md.js"), "utf8");   // loaded before chat.js, as the page does
for (const bad of ["innerHTML", "insertAdjacentHTML", "outerHTML", "document.write"]) assert.ok(!src.includes(bad), `chat.js uses ${bad}`);

class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.dataset = {}; this.attrs = {}; this.on = {}; this._text = ""; this.className = ""; this.hidden = false; this.parent = null; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...xs) { for (const x of xs) { const n = typeof x === "string" ? Object.assign(new El("#text"), { _text: x }) : x; n.parent = this; this.children.push(n); } }
  replaceChildren(...xs) { this.children = []; this._text = ""; this.append(...xs); }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(t, f) { (this.on[t] ||= []).push(f); }
  click() { for (const f of this.on.click || []) f({}); }
  focus() {}
}
const all = e => [e, ...e.children.flatMap(all)];
const buttons = (root, label) => all(root).filter(e => e.tagName === "BUTTON" && e.textContent === label);
const tick = () => new Promise(r => setImmediate(r));
const until = async f => { for (let i = 0; i < 200 && !f(); i++) await tick(); assert.ok(f(), "timed out"); };

const EVIL = "<img src=x onerror=alert(1)>";
const d = (delta, finish = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] });
const sse = (...chunks) => new Response(chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n", { status: 200 });
const call = (id, name, args, index = 0) => d({ tool_calls: [{ index, id, type: "function", function: { name, arguments: args } }] });
const toolTurn = (id, name, args) => sse(d({ role: "assistant", content: "" }), call(id, name, ""), d({ tool_calls: [{ index: 0, function: { arguments: args } }] }), d({}, "tool_calls"));
const textTurn = (t, reasoning) => sse(d({ role: "assistant", content: "" }), ...(reasoning ? [d({ reasoning_content: reasoning })] : []), d({ content: t }), d({}, "stop"));
const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });

// a fresh page: `net(url, init)` answers every fetch; `seen` records them
function boot(net, stored) {
  const seen = [], store = new Map(stored ? [["basalt.chat.v1", JSON.stringify(stored)]] : []);
  const ctx = {
    console, Date, URLSearchParams, TextDecoder, AbortController, Promise, setTimeout, clearTimeout,
    document: { body: new El("body"), createElement: t => new El(t), addEventListener() {} },
    sessionStorage: { getItem: k => (k === "basalt.key" ? "sekret" : null) },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    fetch: async (url, init = {}) => { const r = { url, method: init.method || "GET", headers: init.headers || {}, body: init.body ? JSON.parse(init.body) : null }; seen.push(r); return net(r); },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(mdSrc, ctx);
  vm.runInContext(src, ctx);
  const chat = ctx.__basaltChat;
  return { chat, seen, store, log: () => all(chat.root).find(e => e.className === "bxc-log"), page: ctx.document.body,
    posts: p => seen.filter(r => r.method === "POST" && r.url === p), llm: () => seen.filter(r => r.url === "/v1/chat/completions") };
}

(async () => {
  // 1. the panel is built, collapsed, with the header controls
  let page = boot(() => json({}));
  assert.equal(page.chat.root.dataset.open, "false");
  const sels = all(page.chat.root).filter(e => e.tagName === "SELECT");
  assert.equal(sels.length, 2);
  assert.deepEqual(all(sels[1]).filter(e => e.tagName === "OPTION").map(e => e.textContent), ["max", "high", "medium", "low", "none"]);
  assert.equal(sels[1].value, "max");
  assert.equal(sels[0].value, "", "no model is named in the page: the served one is read from /v1/models");
  assert.ok(all(page.chat.root).some(e => e.tagName === "INPUT" && e.value === "0.7"));
  for (const b of ["New chat", "Send"]) assert.ok(buttons(page.chat.root, b).length, b);
  assert.equal(page.chat.orb.tagName, "BUTTON", "the collapsed chat is a real button (the orb)");
  assert.equal(page.chat.orb.attrs["aria-label"], "Open chat");
  assert.equal(page.chat.orb.dataset.state, "idle");

  // 2. tool loop: tool_call (arguments in pieces) -> stats fetched -> tool message in the next request -> final text
  let n = 0;
  page = boot(r => {
    if (r.url === "/health") return json({ status: "ok", model: EVIL });
    if (r.url === "/v1/models") return json({ object: "list", data: [{ id: "qwen4-35b-base" }, { id: "qwen4-35b-uncen" }] });
    if (r.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("c1", "get_stats", '{"section":"health"}') : textTurn("All good " + EVIL, "thinking " + EVIL);
    return json({}, 404);
  });
  await page.chat.send("how is it?");
  const req = page.llm();
  assert.equal(req.length, 2);
  assert.equal(page.seen.filter(r => r.url === "/health").length, 1);
  assert.equal(req[0].headers.Authorization, "Bearer sekret");
  assert.equal(req[0].body.stream, true);
  assert.equal(req[0].body.tool_choice, "auto");
  assert.equal(req[0].body.model, "qwen4-35b-base", "the first row of /v1/models: the served model's own alias");
  assert.ok(page.seen.findIndex(r => r.url === "/v1/models") < page.seen.findIndex(r => r.url === "/v1/chat/completions"), "read before the first request");
  assert.equal(page.seen.filter(r => r.url === "/v1/models").length, 1, "once: the chosen model is kept");
  assert.equal(JSON.parse(page.store.get("basalt.chat.v1")).model, "qwen4-35b-base");
  assert.equal(req[0].body.reasoning_effort, "max");
  assert.equal(req[0].body.temperature, 0.7);
  assert.equal(req[0].body.messages[0].role, "system");
  assert.deepEqual(req[0].body.tools.map(t => t.function.name), ["get_stats", "notes_list", "note_read", "note_create", "note_edit", "note_delete", "note_restore", "change_setting",
    "list_adapters", "list_aliases", "validate_alias", "create_alias", "update_alias", "delete_alias", "test_alias", "suggest_test_prompts",
    "list_skills", "add_skill", "search_skills"]);
  const m2 = req[1].body.messages;
  assert.deepEqual(m2.map(m => m.role), ["system", "user", "assistant", "tool"]);
  assert.equal(m2[2].tool_calls[0].id, "c1");
  assert.equal(m2[2].tool_calls[0].function.arguments, '{"section":"health"}');
  assert.equal(m2[3].tool_call_id, "c1");
  assert.equal(JSON.parse(m2[3].content).status, "ok");
  let items = all(page.log());
  const cls = e => String(e.className).split(" ");
  assert.ok(items.some(e => cls(e).includes("bxc-body") && e.textContent === "All good " + EVIL), "final text rendered, as text");
  assert.ok(items.some(e => cls(e).includes("bxc-think-body") && e.textContent === "thinking " + EVIL), "reasoning in the details block");
  assert.ok(items.some(e => e.tagName === "DETAILS"));
  assert.ok(items.some(e => e.tagName === "PRE" && e.textContent.includes(EVIL)), "tool result as text");
  assert.ok(!items.some(e => ["IMG", "SCRIPT"].includes(e.tagName)), "no element made from model text");
  const saved = JSON.parse(page.store.get("basalt.chat.v1"));
  assert.equal(saved.messages.length, 4);
  assert.equal(saved.messages[3].reasoning_content, "thinking " + EVIL);
  assert.equal(saved.messages[3].role, "assistant");

  // 3. get_stats with no section: the four endpoints, the result is trimmed under ~6 KB
  n = 0;
  const big = Array.from({ length: 300 }, (_, i) => ({ i, name: "x".repeat(300) }));
  page = boot(r => {
    if (r.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("c1", "get_stats", "{}") : textTurn("ok");
    if (r.url === "/health") return json({ status: "ok" });
    if (r.url === "/metrics") return json({ live: { state: "idle", tok_s: 12.3456, queue: big, slots: { running: 0 } }, engine: { model: "m", spill: big }, kv_pool: { used_cells: 1 }, hardware: { gpus: big }, requests: big, totals: { requests: 3 } });
    if (r.url === "/slots") return json(big);
    if (r.url === "/notes/overview") return json({ stats: { live: 3 }, stamp: 9 });
    return json({}, 404);
  });
  await page.chat.send("stats");
  for (const u of ["/health", "/metrics", "/slots", "/notes/overview"]) assert.equal(page.seen.filter(r => r.url === u).length, 1, u);
  const toolMsg = page.llm()[1].body.messages.at(-1);
  assert.equal(toolMsg.role, "tool");
  assert.ok(toolMsg.content.length < 6500, "trimmed: " + toolMsg.content.length);
  const stats = JSON.parse(toolMsg.content);
  assert.equal(stats.health.status, "ok");
  assert.equal(stats.metrics.live.tok_s, 12.35);
  assert.ok(!("requests" in stats.metrics) && !("queue" in stats.metrics.live));

  // 4. change_setting: nothing is sent before Approve; the card shows the endpoint and body
  n = 0;
  page = boot(r => {
    if (r.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"vram_reserve","value":2048}') : textTurn("done");
    if (r.url === "/v1/vram") return json({ status: "ok" });
    return json({}, 404);
  });
  let run = page.chat.send("reserve 2 GiB");
  await until(() => buttons(page.log(), "Approve").length === 1);
  await tick(); await tick();
  assert.equal(page.posts("/v1/vram").length, 0, "nothing sent before Approve");
  assert.ok(all(page.log()).some(e => e.tagName === "PRE" && e.textContent === 'POST /v1/vram\n{"reserve_mib":2048}'), "exact endpoint + body");
  assert.equal(page.llm().length, 1, "the model waits");
  page.chat.approve();
  await run;
  assert.equal(page.posts("/v1/vram").length, 1);
  assert.deepEqual(page.posts("/v1/vram")[0].body, { reserve_mib: 2048 });
  assert.equal(page.posts("/v1/vram")[0].headers.Authorization, "Bearer sekret");
  assert.equal(page.llm()[1].body.messages.at(-1).role, "tool");
  assert.equal(JSON.parse(page.llm()[1].body.messages.at(-1).content).ok, true);
  assert.equal(buttons(page.log(), "Approve").length, 0, "the card is settled");

  // 5. Reject (the button) returns {rejected: true}, nothing sent
  n = 0;
  page = boot(r => (r.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"sleep"}') : textTurn("ok")) : json({}, 404)));
  run = page.chat.send("sleep");
  await until(() => buttons(page.log(), "Reject").length === 1);
  buttons(page.log(), "Reject")[0].click();
  await run;
  assert.equal(page.posts("/sleep").length, 0);
  assert.deepEqual(JSON.parse(page.llm()[1].body.messages.at(-1).content), { rejected: true });

  // 6. a bad setting / value never reaches an Approve card or the network
  for (const [args, msg] of [['{"setting":"rm_rf"}', /setting must be one of/], ['{"setting":"vram_reserve","value":-3}', /whole MiB/],
    ['{"setting":"pricing","value":{"evil":1}}', /cost_input_per_million/], ['{"setting":"pricing"}', /cost_input_per_million/]]) {
    n = 0;
    page = boot(r => (r.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("b1", "change_setting", args) : textTurn("ok")) : json({}, 404)));
    await page.chat.send("x");
    assert.equal(buttons(page.log(), "Approve").length, 0);
    assert.match(JSON.parse(page.llm()[1].body.messages.at(-1).content).error, msg);
    assert.equal(page.seen.filter(r => r.method === "POST" && r.url !== "/v1/chat/completions").length, 0);
  }
  // the others map to the existing endpoints with the exact body
  const EP = { sleep: "/sleep", wake: "/wake", unload: "/unload", load: "/load", totals_reset: "/api/totals-reset", monitor_clear: "/api/monitor/clear", dream_run: "/notes/dream/run", dream_cancel: "/notes/dream/cancel" };
  for (const [setting, ep] of Object.entries(EP)) {
    n = 0;
    page = boot(r => (r.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("e1", "change_setting", JSON.stringify({ setting })) : textTurn("ok")) : json({ ok: 1 })));
    run = page.chat.send("x");
    await until(() => buttons(page.log(), "Approve").length === 1);
    page.chat.approve();
    await run;
    assert.deepEqual(page.posts(ep).map(r => r.body), [{}], setting);
  }
  n = 0;
  page = boot(r => (r.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("p1", "change_setting", '{"setting":"pricing","value":{"cost_input_per_million":1.5,"cost_cache_hit_per_million":null}}') : textTurn("ok")) : json({ status: "ok" })));
  run = page.chat.send("x");
  await until(() => buttons(page.log(), "Approve").length === 1);
  page.chat.approve();
  await run;
  assert.deepEqual(page.posts("/api/pricing")[0].body, { cost_input_per_million: 1.5, cost_cache_hit_per_million: null });

  // 7. a note write shows a card with Undo that posts /notes/undo with the batch; note fields stay text
  n = 0;
  page = boot(r => {
    if (r.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("n1", "note_create", JSON.stringify({ category: "mistakes", title: EVIL, text: EVIL })) : textTurn("saved");
    if (r.url === "/notes/create") return json({ batch: "ui-20261216T000000Z-ab12", result: { id: "mistakes#3", status: "added" } });
    if (r.url === "/notes/undo") return json({ reverted: 1 });
    return json({}, 404);
  });
  await page.chat.send("remember this");
  assert.deepEqual(page.posts("/notes/create")[0].body, { category: "mistakes", title: EVIL, text: EVIL });
  const card = all(page.log()).find(e => e.className === "bxc-card");
  assert.ok(card && card.textContent.startsWith("Note saved mistakes#3"), "card: " + (card && card.textContent));
  assert.equal(page.posts("/notes/undo").length, 0);
  buttons(card, "Undo")[0].click();
  await until(() => page.posts("/notes/undo").length === 1);
  assert.deepEqual(page.posts("/notes/undo")[0].body, { batch: "ui-20261216T000000Z-ab12" });
  await until(() => card.textContent.includes("undone (1)"));
  assert.ok(!all(page.log()).some(e => ["IMG", "SCRIPT"].includes(e.tagName)));

  // 8. read tools: a note with markup in every field comes back as text; a refused write has no Undo
  n = 0;
  page = boot(r => {
    if (r.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("r1", "note_read", '{"id":"mistakes#3"}') : n === 2 ? toolTurn("r2", "note_edit", '{"id":"mistakes#3","text":"x"}') : textTurn("ok");
    if (r.url.startsWith("/notes/note?id=")) return json({ id: "mistakes#3", title: EVIL, text: EVIL, history: Array.from({ length: 20 }, (_, i) => ({ rev: i })) });
    if (r.url === "/notes/edit") return json({ error: "refused", id: "mistakes#3" }, 409);
    return json({}, 404);
  });
  await page.chat.send("read");
  assert.equal(page.seen.find(r => r.url.startsWith("/notes/note?")).url, "/notes/note?id=mistakes%233");
  assert.equal(JSON.parse(page.llm()[1].body.messages.at(-1).content).history.length, 8);
  assert.equal(JSON.parse(page.llm()[2].body.messages.at(-1).content).http, 409);
  assert.ok(all(page.log()).some(e => e.tagName === "PRE" && e.textContent.includes(EVIL)));
  assert.ok(!all(page.log()).some(e => ["IMG", "SCRIPT"].includes(e.tagName) || e.className === "bxc-card"));

  // 9. at most 12 rounds per user message, every call answered; the 401 hint
  page = boot(r => (r.url === "/v1/chat/completions" ? toolTurn("loop" + page.llm().length, "get_stats", '{"section":"health"}') : json({ status: "ok" })));
  await page.chat.send("again");
  assert.equal(page.llm().length, 12);
  const sent = page.chat.state().messages;
  assert.equal(sent.filter(m => m.role === "assistant").length, 12);
  assert.equal(sent.filter(m => m.role === "tool").length, 12);
  page = boot(r => json({ error: { message: "unauthorized" } }, 401));
  await page.chat.send("hi");
  assert.ok(all(page.chat.root).some(e => e.className === "bxc-status" && e.textContent.startsWith("Locked: enter the API key")));

  // 10. a stored chat with an unanswered tool call is repaired; a long one is capped at a user turn
  const orphan = [{ role: "user", content: "q" }, { role: "assistant", content: "", tool_calls: [{ id: "z", type: "function", function: { name: "get_stats", arguments: "{}" } }] }];
  page = boot(() => json({}), { model: "m1", effort: "low", temp: 0.2, messages: orphan });
  assert.deepEqual([...page.chat.state().messages.map(m => m.role)], ["user", "assistant", "tool"]);
  assert.equal(JSON.parse(page.chat.state().messages[2].content).error, "interrupted");
  assert.equal(page.chat.state().model, "m1");
  let k = 0;
  page = boot(r => (r.url === "/v1/chat/completions" ? textTurn("r" + ++k) : json({})), { messages: Array.from({ length: 199 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: "m" + i })) });
  await page.chat.send("one"); await page.chat.send("two");
  const kept = JSON.parse(page.store.get("basalt.chat.v1")).messages;
  assert.ok(kept.length <= 200 && kept[0].role === "user", `capped: ${kept.length} ${kept[0].role}`);

  // 10b. the model: a stored one the server still serves is kept; one it no longer serves (the previous model) becomes its own
  const served = r => (r.url === "/v1/models" ? json({ data: [{ id: "qwen4-35b-base" }, { id: "m1" }] }) : r.url === "/v1/chat/completions" ? textTurn("ok") : json({}));
  page = boot(served, { model: "m1" });
  await page.chat.send("hi");
  assert.equal(page.llm()[0].body.model, "m1", "the stored model is served: kept");
  page = boot(served, { model: "qwen3.8-flash-next" });
  await page.chat.send("hi");
  assert.equal(page.llm()[0].body.model, "qwen4-35b-base", "a model the server does not list is replaced by the served one");
  assert.equal(page.llm()[0].body.reasoning_effort, "max", "the panel thinks at max by default");
  page = boot(r => (r.url === "/v1/chat/completions" ? textTurn("ok") : json({}, 404)));
  await page.chat.send("hi");
  assert.ok(!("model" in page.llm()[0].body), "no model list: no model named, the server chooses");

  // 11. New chat clears the conversation
  buttons(page.chat.root, "New chat")[0].click();
  assert.equal(page.chat.state().messages.length, 0);
  assert.equal(JSON.parse(page.store.get("basalt.chat.v1")).messages.length, 0);
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
