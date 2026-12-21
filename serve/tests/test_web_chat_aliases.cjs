"use strict";
// serve/web/chat.js alias tools against a fake fetch (SSE for the chat stream, JSON for the alias API and test_alias):
// the tools are offered only to the console chat, every call hits the right endpoint, server errors come back as tool
// results, delete_alias waits for the user's confirmation, and the i18n dictionary carries the new chat.* keys.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const src = fs.readFileSync(path.join(webDir, "chat.js"), "utf8");
const mdSrc = fs.readFileSync(path.join(webDir, "md.js"), "utf8");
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

const d = (delta, finish = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] });
const sse = (...chunks) => new Response(chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n", { status: 200 });
const call = (id, name, args, index = 0) => d({ tool_calls: [{ index, id, type: "function", function: { name, arguments: args } }] });
const toolTurn = (id, name, args) => sse(d({ role: "assistant", content: "" }), call(id, name, ""), d({ tool_calls: [{ index: 0, function: { arguments: args } }] }), d({}, "tool_calls"));
const textTurn = t => sse(d({ role: "assistant", content: "" }), d({ content: t }), d({}, "stop"));
const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
const streamed = r => r.url === "/v1/chat/completions" && r.body && r.body.stream === true;
const toolMsg = (page, i = 1) => JSON.parse(page.llm()[i].body.messages.at(-1).content);
const cards = page => all(page.log()).filter(e => e.className === "bxc-card");

const ALIASES = [
  { name: "base", adapters: [], status: "live", hidden: false, served: true, protected: "the model's base alias", display: "" },
  { name: "pol", adapters: ["a"], status: "live", hidden: false, served: true, protected: "", display: "Polished", about: "writes well" },
];
const ADAPTERS = [
  { id: "a", about: "style adapter", targets: "q_proj×10", rank: 16, status: "ok", source: { repo: "x/y" }, engine: { state: "unloaded" } },
  { id: "b", about: "head", targets: "lm_head×1", rank: 32, status: "ok", source: { repo: "x/z" }, engine: { state: "loaded" } },
];

// a fresh page; `llm(round, r)` answers streamed chat requests, `net(r)` the rest
function boot({ llm, net }) {
  const seen = [], store = new Map();
  const ctx = {
    console, Date, URLSearchParams, TextDecoder, AbortController, Promise, setTimeout, clearTimeout,
    document: { body: new El("body"), createElement: t => new El(t), addEventListener() {} },
    sessionStorage: { getItem: k => (k === "basalt.key" ? "sekret" : null) },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    fetch: async (url, init = {}) => {
      const r = { url, method: init.method || "GET", headers: init.headers || {}, body: init.body ? JSON.parse(init.body) : null };
      seen.push(r);
      if (streamed(r)) return llm(seen.filter(x => streamed(x)).length, r);
      return net ? net(r) : json({}, 404);
    },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(mdSrc, ctx);
  vm.runInContext(src, ctx);
  const chat = ctx.__basaltChat;
  return { chat, seen, log: () => all(chat.root).find(e => e.className === "bxc-log"),
    llm: () => seen.filter(streamed),
    posts: p => seen.filter(r => r.method === "POST" && r.url === p),
    gets: u => seen.filter(r => r.method === "GET" && r.url === u) };
}

(async () => {
  // 1. the alias tools are offered with the right schemas and the system prompt carries the stacking hint
  let page = boot({ llm: () => textTurn("hi") });
  await page.chat.send("hello");
  const body = page.llm()[0].body;
  const tools = body.tools.map(t => t.function);
  assert.deepEqual(tools.map(t => t.name), ["get_stats", "notes_list", "note_read", "note_create", "note_edit", "note_delete", "note_restore", "change_setting",
    "list_adapters", "list_aliases", "validate_alias", "create_alias", "update_alias", "delete_alias", "test_alias", "suggest_test_prompts",
    "list_skills", "add_skill", "search_skills"]);
  const sch = name => tools.find(t => t.name === name).parameters;
  assert.deepEqual(sch("list_adapters"), { type: "object", properties: {}, required: [] });
  assert.deepEqual(sch("list_aliases"), { type: "object", properties: {}, required: [] });
  assert.deepEqual(sch("validate_alias").required, ["name", "adapters"]);
  assert.deepEqual(sch("create_alias").required, ["name", "adapters"]);
  assert.deepEqual(sch("update_alias").required, ["name"]);
  assert.deepEqual(sch("delete_alias").required, ["name"]);
  assert.deepEqual(sch("test_alias").required, ["name", "prompt"]);
  assert.deepEqual(Object.keys(sch("test_alias").properties).sort(), ["compare_base", "max_tokens", "name", "prompt"]);
  assert.deepEqual(Object.keys(sch("validate_alias").properties).sort(), ["about", "adapters", "display", "instructions", "name", "purpose", "skills", "status", "weights"]);
  assert.deepEqual(sch("search_skills").required, ["query"]);
  assert.deepEqual(Object.keys(sch("search_skills").properties).sort(), ["limit", "query"]);
  assert.deepEqual(sch("add_skill").required, ["source"]);
  assert.deepEqual(Object.keys(sch("add_skill").properties).sort(), ["pick", "skill", "source"]);
  assert.deepEqual(sch("list_skills"), { type: "object", properties: {}, required: [] });
  for (const n of ["validate_alias", "create_alias", "update_alias"]) {
    const w = sch(n).properties.weights;
    assert.equal(w.type, "object", `${n} weights schema`);
    assert.deepEqual(w.additionalProperties, { type: "number", minimum: 0, maximum: 4 });
    assert.match(w.description, /0, 4\]/);
    assert.match(w.description, /ucen adapter has no weight/);
    assert.match(w.description, /above 1\.5 warns/);
    assert.match(w.description, /stem defaults to 0\.5/);
  }
  assert.deepEqual(sch("suggest_test_prompts").required, []);
  const sys = body.messages[0].content;
  for (const w of ["list_adapters", "list_aliases", "validate_alias", "delete_alias", "test_alias", "lm_head", "routed-expert", "rank", "protected", "weights", "0 to 4", "stem", "ucen", "1.5",
    "list_skills", "add_skill", "search_skills", "instructions", "force", "pick"])
    assert.ok(sys.includes(w), `system hint names ${w}`);
  assert.ok(!JSON.stringify(body.tools).includes("lm_head"), "server validation stays the source of truth");

  // 2. read tools and validate_alias hit the right endpoints; results reach the model trimmed
  const steps = [
    ["t1", "list_adapters", "{}"],
    ["t2", "list_aliases", "{}"],
    ["t3", "validate_alias", '{"name":"new-one","adapters":["a"],"status":"testing","display":" New "}'],
    ["t4", "validate_alias", '{"name":"pol","adapters":["a","b"]}'],
  ];
  page = boot({
    llm: i => (i <= steps.length ? toolTurn(steps[i - 1][0], steps[i - 1][1], steps[i - 1][2]) : textTurn("done")),
    net: r => {
      if (r.method === "GET" && r.url === "/v1/lora") return json({ adapters: ADAPTERS, registry: "/secret/path" });
      if (r.method === "GET" && r.url === "/v1/lora/aliases") return json({ aliases: ALIASES, base: "base", r_cap: 1536, arena: [] });
      if (r.method === "POST" && r.url === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: ["no arena"], packed_rank: { q_proj: 16 }, r_cap: 1536 });
      return json({}, 404);
    },
  });
  await page.chat.send("look around");
  assert.equal(page.llm().length, 5);
  const adapters = toolMsg(page, 1).adapters;
  assert.deepEqual(adapters, [{ id: "a", about: "style adapter", targets: "q_proj×10", rank: 16, status: "ok" },
    { id: "b", about: "head", targets: "lm_head×1", rank: 32, status: "ok" }], "id, about, targets, rank, status only");
  const listed = toolMsg(page, 2);
  assert.equal(listed.base, "base");
  assert.equal(listed.r_cap, 1536);
  assert.deepEqual(listed.aliases.map(a => [a.name, a.adapters, a.status, a.protected]), [["base", [], "live", "the model's base alias"], ["pol", ["a"], "live", ""]]);
  const v1 = toolMsg(page, 3);
  assert.deepEqual(v1, { ok: true, errors: [], warnings: ["no arena"], packed_rank: { q_proj: 16 }, r_cap: 1536 });
  const val = page.posts("/v1/lora/aliases/validate");
  assert.equal(val.length, 2);
  assert.deepEqual(val[0].body, { name: "new-one", adapters: ["a"], display: " New ", status: "testing", creating: true }, "new name validated as a create");
  assert.deepEqual(val[1].body, { name: "pol", adapters: ["a", "b"], creating: false }, "existing name validated as an edit");
  for (const r of [page.gets("/v1/lora")[0], page.gets("/v1/lora/aliases")[0], val[0]])
    assert.equal(r.headers.Authorization, "Bearer sekret");

  // 3. create_alias validates first, then creates; a failed validation never posts the create; a card shows the saved alias
  let saved = null;
  page = boot({
    llm: i => (i === 1 ? toolTurn("c1", "create_alias", '{"name":"pol2","adapters":["a"],"display":"Pol 2","status":"testing"}') : textTurn("created")),
    net: r => {
      if (r.url === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: [], packed_rank: { q_proj: 16 }, r_cap: 1536 });
      if (r.method === "POST" && r.url === "/v1/lora/aliases") { saved = r.body; return json({ alias: { name: "pol2", adapters: ["a"], status: "testing" } }); }
      return json({}, 404);
    },
  });
  await page.chat.send("make pol2");
  const order = page.seen.filter(r => r.method === "POST" && r.url.startsWith("/v1/lora")).map(r => r.url);
  assert.deepEqual(order, ["/v1/lora/aliases/validate", "/v1/lora/aliases"], "validate first");
  assert.deepEqual(saved, { name: "pol2", adapters: ["a"], display: "Pol 2", status: "testing" });
  assert.equal(toolMsg(page).ok, true);
  assert.equal(toolMsg(page).alias.name, "pol2");
  assert.ok(cards(page).some(c => c.textContent === "Alias created: pol2"), "visible tool card");

  page = boot({
    llm: i => (i === 1 ? toolTurn("c2", "create_alias", '{"name":"bad","adapters":["a","b"]}') : textTurn("not saved")),
    net: r => (r.url === "/v1/lora/aliases/validate" ? json({ ok: false, errors: ["packed rank for lm_head is 2048, over the engine's --lora-r-cap 1536"], warnings: [] }) : json({}, 404)),
  });
  await page.chat.send("make bad");
  assert.equal(page.posts("/v1/lora/aliases").length, 0, "no create after a failed validation");
  const badRes = toolMsg(page);
  assert.equal(badRes.ok, false);
  assert.match(badRes.errors[0], /packed rank/);
  assert.equal(cards(page).length, 0);
  assert.ok(all(page.log()).some(e => e.tagName === "PRE" && e.textContent.includes("packed rank")), "error visible in the collapsible result");

  // 4. update_alias posts to the alias path and returns the server result; a 409 becomes a tool result
  page = boot({
    llm: i => (i === 1 ? toolTurn("u1", "update_alias", '{"name":"pol","adapters":["a","b"],"display":"Pol 2","about":"new"}') : textTurn("updated")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/pol" ? json({ alias: { name: "pol", adapters: ["a", "b"], display: "Pol 2" } }) : json({}, 404)),
  });
  await page.chat.send("edit pol");
  const upd = page.posts("/v1/lora/aliases/pol");
  assert.equal(upd.length, 1);
  assert.deepEqual(upd[0].body, { adapters: ["a", "b"], display: "Pol 2", about: "new" }, "name is the path, not the body");
  assert.equal(upd[0].headers.Authorization, "Bearer sekret");
  assert.equal(toolMsg(page).alias.display, "Pol 2");
  assert.ok(cards(page).some(c => c.textContent === "Alias updated: pol"));

  page = boot({
    llm: i => (i === 1 ? toolTurn("u2", "update_alias", '{"name":"base","display":"x"}') : textTurn("refused")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/base" ? json({ error: { message: "alias 'base' is the model's base alias and cannot be edited" } }, 409) : json({}, 404)),
  });
  await page.chat.send("edit base");
  const refused = toolMsg(page);
  assert.equal(refused.http, 409);
  assert.match(refused.error.message, /base alias/);
  assert.equal(page.llm().length, 2, "the loop went on with the error as the tool result");
  assert.equal(cards(page).length, 0);

  // 5. delete_alias: nothing is sent until the user clicks Approve; Reject returns "declined by user" to the model
  page = boot({
    llm: i => (i === 1 ? toolTurn("d1", "delete_alias", '{"name":"pol"}') : textTurn("ok")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/pol/delete" ? json({ name: "pol", deleted: true }) : json({}, 404)),
  });
  let run = page.chat.send("delete pol");
  await until(() => buttons(page.log(), "Reject").length === 1);
  await tick(); await tick();
  assert.equal(page.llm().length, 1, "the model waits for the confirmation");
  assert.equal(page.posts("/v1/lora/aliases/pol/delete").length, 0, "nothing sent before the confirm");
  const confirm = all(page.log()).find(c => String(c.className).includes("bxc-ask"));
  assert.ok(confirm, "confirm card");
  assert.ok(confirm.textContent.includes("Delete alias pol? Requests that name it will stop working until another model alias is chosen."), confirm.textContent);
  assert.ok(all(confirm).some(e => e.tagName === "PRE" && e.textContent === 'POST /v1/lora/aliases/pol/delete\n{}'), "shows the endpoint and body");
  buttons(page.log(), "Reject")[0].click();
  await run;
  assert.equal(page.posts("/v1/lora/aliases/pol/delete").length, 0);
  assert.deepEqual(toolMsg(page), { declined: true, message: "declined by user" });
  assert.ok(page.llm()[1].body.messages.at(-1).content.includes("declined by user"));
  assert.equal(buttons(page.log(), "Approve").length, 0, "the card is settled");

  page = boot({
    llm: i => (i === 1 ? toolTurn("d2", "delete_alias", '{"name":"pol"}') : textTurn("deleted")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/pol/delete" ? json({ name: "pol", deleted: true }) : json({}, 404)),
  });
  run = page.chat.send("delete pol");
  await until(() => buttons(page.log(), "Approve").length === 1);
  page.chat.approve();
  await run;
  const del = page.posts("/v1/lora/aliases/pol/delete");
  assert.equal(del.length, 1);
  assert.deepEqual(del[0].body, {});
  assert.equal(del[0].headers.Authorization, "Bearer sekret");
  assert.deepEqual(toolMsg(page), { ok: true, name: "pol", deleted: true });
  assert.ok(cards(page).some(c => c.textContent === "Alias deleted: pol"));

  // 6. test_alias: one non-streamed completion at temperature 0, thinking off, bounded max_tokens
  const replies = model => json({ choices: [{ message: { role: "assistant", content: model === "pol" ? "polished reply" : "base reply" }, finish_reason: "stop" }] });
  page = boot({
    llm: i => (i === 1 ? toolTurn("x1", "test_alias", '{"name":"pol","prompt":"Say hi"}') : textTurn("tested")),
    net: r => {
      if (r.url === "/v1/chat/completions") return replies(r.body.model);
      return json({}, 404);
    },
  });
  await page.chat.send("test pol");
  const tests = page.seen.filter(r => r.url === "/v1/chat/completions" && r.body && r.body.stream === false);
  assert.equal(tests.length, 1);
  assert.deepEqual(tests[0].body, { model: "pol", stream: false, temperature: 0, max_tokens: 512, reasoning_effort: "none",
    messages: [{ role: "user", content: "Say hi" }] });
  assert.equal(tests[0].headers.Authorization, "Bearer sekret");
  assert.deepEqual(toolMsg(page), { alias: "pol", text: "polished reply", finish_reason: "stop" });

  // max_tokens is clamped to 2048; a bad value is a tool error without a call
  page = boot({
    llm: i => (i === 1 ? toolTurn("x2", "test_alias", '{"name":"pol","prompt":"x","max_tokens":9999}') : textTurn("ok")),
    net: r => (r.url === "/v1/chat/completions" ? replies(r.body.model) : json({}, 404)),
  });
  await page.chat.send("big");
  assert.equal(page.seen.find(r => r.url === "/v1/chat/completions" && r.body.stream === false).body.max_tokens, 2048);

  page = boot({
    llm: i => (i === 1 ? toolTurn("x3", "test_alias", '{"name":"pol","prompt":"x","max_tokens":0}') : textTurn("ok")),
    net: () => json({}, 404),
  });
  await page.chat.send("zero");
  assert.match(toolMsg(page).error, /max_tokens/);
  assert.equal(page.seen.filter(r => r.url === "/v1/chat/completions" && r.body && r.body.stream === false).length, 0);

  // compare_base runs the base alias from GET /v1/lora/aliases too and returns both
  page = boot({
    llm: i => (i === 1 ? toolTurn("x4", "test_alias", '{"name":"pol","prompt":"Say hi","compare_base":true,"max_tokens":64}') : textTurn("compared")),
    net: r => {
      if (r.url === "/v1/lora/aliases") return json({ aliases: ALIASES, base: "base", r_cap: 1536 });
      if (r.url === "/v1/chat/completions") return replies(r.body.model);
      return json({}, 404);
    },
  });
  await page.chat.send("compare");
  const pair = page.seen.filter(r => r.url === "/v1/chat/completions" && r.body && r.body.stream === false);
  assert.deepEqual(pair.map(r => [r.body.model, r.body.max_tokens, r.body.temperature, r.body.reasoning_effort, r.body.stream]),
    [["pol", 64, 0, "none", false], ["base", 64, 0, "none", false]]);
  assert.deepEqual(toolMsg(page), { alias: { alias: "pol", text: "polished reply", finish_reason: "stop" },
    base: { alias: "base", text: "base reply", finish_reason: "stop" } });

  // a server error is a tool result, not a thrown error: the loop continues to the final answer
  page = boot({
    llm: i => (i === 1 ? toolTurn("x5", "test_alias", '{"name":"nope","prompt":"Hi"}') : textTurn("it answered")),
    net: r => (r.url === "/v1/chat/completions" ? json({ error: { message: "no alias 'nope'" } }, 404) : json({}, 404)),
  });
  await page.chat.send("test missing");
  const miss = toolMsg(page);
  assert.equal(miss.http, 404);
  assert.match(miss.error.message, /no alias/);
  assert.equal(page.llm().length, 2);
  assert.ok(all(page.log()).some(e => String(e.className).includes("bxc-body") && e.textContent === "it answered"));

  // 7. suggest_test_prompts posts the draft spec with n=5; a missing draft is refused before any call
  page = boot({
    llm: i => (i === 1 ? toolTurn("s1", "suggest_test_prompts", '{"name":"pol2","adapters":["a"],"display":"Pol 2"}') : textTurn("ok")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/test-prompts"
      ? json({ alias: "pol2", base: "base", prompts: ["Write a joke", "Count to five"] }) : json({}, 404)),
  });
  await page.chat.send("prompts");
  assert.deepEqual(page.posts("/v1/lora/aliases/test-prompts")[0].body, { name: "pol2", adapters: ["a"], display: "Pol 2", n: 5 });
  assert.deepEqual(toolMsg(page).prompts, ["Write a joke", "Count to five"]);

  page = boot({
    llm: i => (i === 1 ? toolTurn("s2", "suggest_test_prompts", '{"display":"draft"}') : textTurn("ok")),
    net: () => json({}, 404),
  });
  await page.chat.send("nothing");
  assert.equal(page.posts("/v1/lora/aliases/test-prompts").length, 0);
  assert.match(toolMsg(page).error, /name or adapters/);

  // 7b. weights: list returns them; validate/create/update carry them (and {} clears)
  const WEIGHTED = [{ name: "pol", adapters: ["a"], weights: { a: 1.5 }, status: "live", hidden: false, served: true, protected: "", display: "" }];
  const wsteps = [
    ["w1", "list_aliases", "{}"],
    ["w2", "validate_alias", '{"name":"pol","adapters":["a"],"weights":{"a":1.5}}'],
    ["w3", "create_alias", '{"name":"fresh","adapters":["a"],"weights":{"a":1.5}}'],
    ["w4", "update_alias", '{"name":"pol","weights":{"a":0.5}}'],
    ["w5", "update_alias", '{"name":"pol","weights":{}}'],
  ];
  page = boot({
    llm: i => (i <= wsteps.length ? toolTurn(wsteps[i - 1][0], wsteps[i - 1][1], wsteps[i - 1][2]) : textTurn("weighted")),
    net: r => {
      if (r.method === "GET" && r.url === "/v1/lora/aliases") return json({ aliases: WEIGHTED, base: "base", r_cap: 1536 });
      if (r.method === "POST" && r.url === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: [], weights: { a: 1.5 }, r_cap: 1536 });
      if (r.method === "POST" && r.url === "/v1/lora/aliases") return json({ alias: { name: "fresh", adapters: ["a"], weights: { a: 1.5 } } });
      if (r.method === "POST" && r.url === "/v1/lora/aliases/pol") return json({ alias: { name: "pol", adapters: ["a"], weights: r.body.weights } });
      return json({}, 404);
    },
  });
  await page.chat.send("weights");
  assert.deepEqual(toolMsg(page, 1).aliases, [{ name: "pol", adapters: ["a"], weights: { a: 1.5 }, status: "live", hidden: false, served: true,
    looped: false, protected: "", instructions: "", skills: [] }]);
  assert.deepEqual(page.posts("/v1/lora/aliases/validate")[0].body, { name: "pol", adapters: ["a"], weights: { a: 1.5 }, creating: false });
  assert.deepEqual(page.posts("/v1/lora/aliases")[0].body, { name: "fresh", adapters: ["a"], weights: { a: 1.5 } });
  assert.deepEqual(page.posts("/v1/lora/aliases/pol").map(r => r.body), [{ weights: { a: 0.5 } }, { weights: {} }]);
  assert.equal(page.llm().length, 6);

  // 7c. skills tools: list_skills, add_skill (with pack choices and pick), search_skills; alias instructions/skills in create/update
  const SKILLS = [
    { id: "find-skills", name: "find-skills", description: "Find skills", pack: "vercel-labs/skills", bytes: 4096, files: [{ path: "SKILL.md" }], update: { available: true }, users: [] },
  ];
  const ssteps = [
    ["sk1", "list_skills", "{}"],
    ["sk2", "add_skill", '{"source":"https://skills.sh/vercel-labs/agent-skills/vercel-react-best-practices"}'],
    ["sk3", "add_skill", '{"source":"https://github.com/vercel-labs/agent-skills","pick":["vercel-react-best-practices"]}'],
    ["sk4", "search_skills", '{"query":"react","limit":3}'],
  ];
  page = boot({
    llm: i => (i <= ssteps.length ? toolTurn(ssteps[i - 1][0], ssteps[i - 1][1], ssteps[i - 1][2]) : textTurn("skills done")),
    net: r => {
      if (r.method === "GET" && r.url === "/v1/skills") return json({ skills: SKILLS });
      if (r.method === "POST" && r.url === "/v1/skills") {
        if (r.body.pick) return json({ added: [{ id: "vercel-react-best-practices", name: "vercel-react-best-practices" }] });
        if (String(r.body.source).includes("github.com")) return json({ choices: [{ name: "vercel-react-best-practices", description: "React", path: "skills/vercel-react-best-practices" }] });
        return json({ added: [{ id: "vercel-react-best-practices", name: "vercel-react-best-practices" }] });
      }
      if (r.method === "GET" && r.url.startsWith("/v1/skills/search?")) return json({ skills: [{ id: "vercel-labs/agent-skills/vercel-react-best-practices", source: "vercel-labs/agent-skills", skill: "vercel-react-best-practices", name: "React", installs: 100, url: "https://skills.sh/vercel-labs/agent-skills/vercel-react-best-practices", supported: true, added: null }], query: "react", count: 1 });
      return json({}, 404);
    },
  });
  await page.chat.send("skills please");
  const listedSkills = toolMsg(page, 1);
  assert.deepEqual(listedSkills.skills, [{ id: "find-skills", name: "find-skills", description: "Find skills", pack: "vercel-labs/skills", files: 1, bytes: 4096, update: true, users: [] }]);
  assert.equal(page.gets("/v1/skills")[0].headers.Authorization, "Bearer sekret");
  const addBody = page.posts("/v1/skills").map(r => r.body);
  assert.deepEqual(addBody, [{ source: "https://skills.sh/vercel-labs/agent-skills/vercel-react-best-practices" },
    { source: "https://github.com/vercel-labs/agent-skills", pick: ["vercel-react-best-practices"] }]);
  assert.deepEqual(toolMsg(page, 2).added[0].name, "vercel-react-best-practices");
  assert.equal(toolMsg(page, 3).added[0].id, "vercel-react-best-practices");
  const search = toolMsg(page, 4);
  assert.equal(search.skills[0].supported, true);
  assert.equal(search.skills[0].added, null);
  assert.equal(page.gets("/v1/skills/search?q=react&limit=3").length, 1);

  // alias create/update carry instructions and skills (object force form too)
  page = boot({
    llm: i => (i === 1 ? toolTurn("a1", "update_alias", '{"name":"pol","instructions":"Be brief.","skills":["s1",{"id":"s2","force":true}]}') : textTurn("saved")),
    net: r => (r.method === "POST" && r.url === "/v1/lora/aliases/pol" ? json({ alias: { name: "pol", instructions: "Be brief.", skills: ["s1", { id: "s2", force: true }] } }) : json({}, 404)),
  });
  await page.chat.send("add instructions");
  assert.deepEqual(page.posts("/v1/lora/aliases/pol")[0].body, { instructions: "Be brief.", skills: ["s1", { id: "s2", force: true }] });

  // 7d. find-skills preload: present -> third-party skill block + adapter note; absent -> skipped silently
  page = boot({
    llm: () => textTurn("hi"),
    net: r => {
      if (r.method === "GET" && r.url === "/v1/skills") return json({ skills: [{ id: "fk", name: "find-skills" }] });
      if (r.method === "GET" && r.url === "/v1/skills/fk") return json({ id: "fk", name: "find-skills", skill_md: "FIND SKILL BODY", preview: "FIND" });
      return json({}, 404);
    },
  });
  await page.chat.send("hello");
  const sysWith = page.llm()[0].body.messages[0].content;
  assert.ok(sysWith.includes("Third-party skill content: find-skills"));
  assert.ok(sysWith.includes("FIND SKILL BODY"));
  assert.ok(sysWith.includes("In this console you cannot run `npx skills`; use the `search_skills` tool instead of `npx skills find`, and `add_skill` (+ `update_alias` with `skills`) instead of `npx skills add`."));
  page = boot({ llm: () => textTurn("hi"), net: r => (r.method === "GET" && r.url === "/v1/skills" ? json({ skills: [] }) : json({}, 404)) });
  await page.chat.send("hello");
  assert.ok(!page.llm()[0].body.messages[0].content.includes("Third-party skill content: find-skills"));

  // 8. the alias tools run through the same bounded loop: 12 rounds at most, every call answered
  page = boot({
    llm: i => toolTurn("loop" + i, "list_aliases", "{}"),
    net: r => (r.url === "/v1/lora/aliases" ? json({ aliases: [], base: "base", r_cap: 1536 }) : json({}, 404)),
  });
  await page.chat.send("loop forever");
  assert.equal(page.llm().length, 12, "stops at the round bound");
  const sent = page.chat.state().messages;
  assert.equal(sent.filter(m => m.role === "assistant").length, 12);
  assert.equal(sent.filter(m => m.role === "tool").length, 12);
  assert.ok(sent.filter(m => m.role === "tool").every(m => JSON.parse(m.content).base === "base"));
  assert.ok(all(page.chat.root).some(e => e.className === "bxc-status" && e.textContent.includes("Stopped after 12 rounds")));

  // 9. the new chat.* dictionary keys are in all seven dictionaries with the same placeholders
  const codes = ["en", "es", "it", "ko", "ru", "tr", "zh"];
  const dicts = {};
  for (const code of codes) {
    const ctx = { window: {} };
    vm.runInNewContext(fs.readFileSync(path.join(webDir, `i18n-${code}.js`), "utf8"), ctx);
    dicts[code] = ctx.window.BASALT_LOCALES[code].strings;
  }
  const keys = ["chat.aliasCreated", "chat.aliasDeleted", "chat.aliasUpdated", "chat.deleteAlias", "aliases.skillChoicesTruncated"];
  const ph = v => [...v.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
  for (const code of codes) for (const k of keys) {
    assert.equal(typeof dicts[code][k], "string", `${code}.${k}`);
    assert.ok(!dicts[code][k].includes("<") && !dicts[code][k].includes("—"), `${code}.${k}`);
    assert.deepEqual(ph(dicts[code][k]), ph(dicts.en[k]), `${code}.${k} placeholders`);
  }
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
