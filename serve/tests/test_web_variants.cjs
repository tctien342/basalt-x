"use strict";
// variantParts of serve/web/basalt-x.js: how a request's model alias splits into variant, context and tag badges.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/basalt-x.js"), "utf8");
const body = /function variantParts[\s\S]*?\n}\n/.exec(src)[0];
const ctx = { M: null };
vm.createContext(ctx);
vm.runInContext(body + "\nthis.variantParts = variantParts;", ctx);
const split = (model, base) => JSON.parse(JSON.stringify(ctx.variantParts(model, base)));

const FN = "qwen3.8-flash-next";
assert.deepEqual(split(FN, FN), { name: "default", parts: ["default"], tag: "", ctx: "" });
assert.deepEqual(split(FN + "-uncen", FN), { name: "uncen", parts: ["uncen"], tag: "", ctx: "" });
assert.deepEqual(split(FN + "-512k", FN), { name: "default", parts: ["default"], tag: "", ctx: "512k" });
assert.deepEqual(split(FN + "-uncen-512k", FN), { name: "uncen", parts: ["uncen"], tag: "", ctx: "512k" });
assert.deepEqual(split("other-model", FN), { name: "other-model", parts: ["other-model"], tag: "", ctx: "" });

// Qwen4 aliases split exactly as before
const Q4 = "qwen4-35b-base";
assert.deepEqual(split("qwen4-35b-uncen-writer:looped", Q4), { name: "uncen-writer", parts: ["uncen", "writer"], tag: "looped", ctx: "" });
assert.deepEqual(split(Q4, Q4), { name: "base", parts: ["base"], tag: "", ctx: "" });
assert.deepEqual(split("qwen4", Q4), { name: "qwen4", parts: ["qwen4"], tag: "", ctx: "" });
assert.deepEqual(split("qwen4-35b-base:looped", Q4), { name: "base", parts: ["base"], tag: "looped", ctx: "" });
// Mistral 5 Nano aliases split the same way: the stem is the engine model's own
const M5 = "mistral5-nano-base";
assert.deepEqual(split(M5, M5), { name: "base", parts: ["base"], tag: "", ctx: "" });
assert.deepEqual(split("mistral5-nano-base-256k", M5), { name: "base", parts: ["base"], tag: "", ctx: "256k" });
assert.deepEqual(split("mistral5-nano-writer", M5), { name: "writer", parts: ["writer"], tag: "", ctx: "" });
assert.deepEqual(split("qwen4-35b-base", M5), { name: "qwen4-35b-base", parts: ["qwen4-35b-base"], tag: "", ctx: "" });
// no engine model yet: the id as it is
assert.deepEqual(split("qwen4-35b-multi", undefined), { name: "qwen4-35b-multi", parts: ["qwen4-35b-multi"], tag: "", ctx: "" });
console.log("ok");
