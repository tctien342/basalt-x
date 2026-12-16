"use strict";
// serve/web/md.js: the chat's Markdown renderer. It builds DOM nodes only (no HTML parsing), so markup in model text stays text;
// links are http/https/mailto only; images are never loaded; a growing message re-renders only its tail.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const web = f => path.join(__dirname, "../web", f);
for (const f of ["md.js", "chat.js"]) {
  const src = fs.readFileSync(web(f), "utf8");
  for (const bad of ["innerHTML", "insertAdjacentHTML", "outerHTML", "document.write", "DOMParser", "createContextualFragment", "srcdoc"]) assert.ok(!src.includes(bad), `${f} uses ${bad}`);
}
const md = require(web("md.js"));
assert.deepEqual(Object.keys(md).sort(), ["inline", "parse", "render", "safeUrl", "view"]);

// a tiny fake DOM: elements keep children, text nodes, attributes and a class name
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.on = {}; this._text = ""; this.className = ""; this.parent = null; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...xs) { for (const x of xs) { const n = typeof x === "string" ? Object.assign(new El("#text"), { _text: x }) : x; n.parent = this; this.children.push(n); } }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(t, f) { (this.on[t] ||= []).push(f); }
}
const doc = { createElement: t => new El(t) };
const all = e => [e, ...e.children.flatMap(all)];
const tags = (root, t) => all(root).filter(e => e.tagName === t.toUpperCase());
const html = text => md.render(text, doc);
const one = (root, t) => { const r = tags(root, t); assert.equal(r.length, 1, `${t} x${r.length}`); return r[0]; };

// headings, emphasis, inline code, strike
let r = html("# One\n## Two\n###### Six\n\nplain **bold** and *it* and _it2_ and ~~gone~~ and `a<b` ok");
assert.deepEqual(["H1", "H2", "H6"].map(t => one(r, t).textContent), ["One", "Two", "Six"]);
assert.equal(one(r, "strong").textContent, "bold");
assert.deepEqual(tags(r, "em").map(e => e.textContent), ["it", "it2"]);
assert.equal(one(r, "del").textContent, "gone");
assert.equal(one(r, "code").textContent, "a<b");
assert.equal(one(r, "code").className, "md-ic");
assert.equal(md.render("snake_case_name and 2 * 3 * 4 and a*b", doc).textContent, "snake_case_name and 2 * 3 * 4 and a*b", "no emphasis inside words / around spaces");
assert.equal(tags(html("***both***"), "strong").length, 1);
assert.equal(html("**not closed yet").textContent, "**not closed yet", "an unclosed marker stays literal while streaming");

// fenced code: monospace block with a Copy button; the text is kept verbatim (markup and all)
r = html("before\n```js\nlet a = 1 < 2;\n  <b>x</b>\n```\nafter");
const code = one(r, "pre");
assert.equal(code.textContent, "let a = 1 < 2;\n  <b>x</b>");
assert.equal(one(r, "code").textContent, code.textContent);
const copy = tags(r, "button").find(b => b.textContent === "Copy");
assert.ok(copy && copy.attrs.type === "button" && copy.on.click.length === 1, "Copy button");
assert.ok(all(r).some(e => e.className === "md-lang" && e.textContent === "js"));
assert.deepEqual(tags(r, "p").map(e => e.textContent), ["before", "after"]);
assert.equal(tags(html("~~~\ninside ``` here\n~~~"), "pre")[0].textContent, "inside ``` here", "a ~~~ fence is closed only by ~~~");
assert.equal(html("````\n```\nx\n```\n````").textContent.includes("```"), true, "a longer fence holds shorter ones");

// an unclosed fence while streaming renders as code, and closing it later keeps it one block
let text = "intro\n\n```python\nprint(1)";
assert.equal(md.parse(text).at(-1).open, true);
r = html(text);
assert.equal(one(r, "pre").textContent, "print(1)");
assert.equal(tags(html("```\nonly a fence"), "pre")[0].textContent, "only a fence");
assert.equal(md.parse(text + "\n```").at(-1).open, false);

// lists: ordered, unordered, nested (2 or 4 spaces), the number a list starts at, a code block inside an item
r = html("- a\n- b\n  - b1\n  - b2\n    1. deep\n- c");
assert.equal(tags(r, "ul").length, 2);
assert.equal(tags(r, "ol").length, 1);
assert.equal(one(tags(r, "ul")[0].children[1], "ul").children.length, 2, "b has two children");
assert.deepEqual(tags(r, "li").map(e => e.children[0].textContent), ["a", "b", "b1", "b2", "deep", "c"]);
assert.equal(tags(r, "li")[1].textContent, "bb1b2deep", "nested items sit inside their parent");
r = html("3. three\n4. four\n\nbreak\n\n1. one\n2. two");
assert.equal(tags(r, "ol")[0].attrs.start, "3");
assert.equal(tags(r, "ol")[1].attrs.start, undefined);
r = html("1. step\n    - sub (4 spaces)\n2. next\n   - sub (3 spaces)");
assert.equal(tags(r, "ol").length, 1);
assert.equal(tags(r, "ul").length, 2);
r = html("- item\n  ```sh\n  ls -l\n  ```\n- last");
assert.equal(tags(r, "ul").length, 1);
assert.equal(one(r, "pre").textContent, "ls -l");
assert.equal(tags(html("- a\n\n- b\n\ntext"), "li").length, 2, "a loose list is one list");
assert.equal(tags(html("-not a list\n-- nor this"), "li").length, 0);

// blockquote (nested content), hr, soft line breaks
r = html("> quoted **x**\n> second\n>\n> - in list\n\n---\n\nline1\nline2\n***\n___");
const q = one(r, "blockquote");
assert.ok(q.textContent.includes("quoted") && q.textContent.includes("in list"));
assert.equal(tags(q, "ul").length, 1);
assert.equal(tags(r, "hr").length, 3);
assert.equal(tags(r, "br").length, 1 + 1, "a newline inside a paragraph is a line break (the quote has one too)");

// GFM table: header, rows, alignment, a | inside a code span or escaped, short rows padded
r = html("| Name | Qty | Note |\n|:-----|----:|:----:|\n| a | 1 | `x|y` |\n| b \\| c | 2 |\n\nafter");
const table = one(r, "table");
assert.deepEqual(tags(table, "th").map(e => e.textContent), ["Name", "Qty", "Note"]);
assert.deepEqual(tags(table, "th").map(e => e.attrs["data-align"]), ["left", "right", "center"]);
const rows = tags(table, "tr").map(tr => tr.children.map(c => c.textContent));
assert.deepEqual(rows, [["Name", "Qty", "Note"], ["a", "1", "x|y"], ["b | c", "2", ""]]);
assert.equal(tags(table, "code").length, 1);
assert.equal(one(r, "p").textContent, "after");
assert.equal(tags(html("a | b\n--|--\n1 | 2"), "table").length, 1, "no outer pipes");
assert.equal(tags(html("| only | a header |\n"), "table").length, 0, "no delimiter row: not a table");
assert.equal(tags(html("| a | b |\n|---|\n| 1 | 2 |"), "table").length, 0, "column counts differ: not a table");
assert.equal(tags(html("| a |\n|---|\n| <b>x</b> |"), "b").length, 0);

// links: allowed schemes get target/rel; others are plain text
r = html("[ok](https://example.com/a_(b)?q=1 \"title\") [mail](mailto:a@b.co) <https://auto.link/x> see https://bare.url/p, and (https://in.paren/x).");
const links = tags(r, "a");
assert.deepEqual(links.map(a => a.attrs.href), ["https://example.com/a_(b)?q=1", "mailto:a@b.co", "https://auto.link/x", "https://bare.url/p", "https://in.paren/x"]);
for (const a of links) { assert.equal(a.attrs.target, "_blank"); assert.equal(a.attrs.rel, "noopener noreferrer"); }
assert.equal(links[0].textContent, "ok");
assert.ok(r.textContent.endsWith("(https://in.paren/x)."), "trailing punctuation stays outside the link");
assert.equal(md.render("[**b** x](https://e.co)", doc).children[0].children[0].children[0].tagName, "STRONG", "markup inside link text");

// SAFETY: raw HTML, javascript: links and images stay inert
const EVIL = [
  "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "<b onclick=alert(1)>x</b>", "<iframe src=//evil></iframe>",
  "[x](javascript:alert(1))", "[x](JaVaScRiPt:alert(1))", "[x](java\tscript:alert(1))", "[x](data:text/html,<script>alert(1)</script>)", "[x](vbscript:msgbox(1))",
  "[x](//evil.example/x)", "[x](/relative)", "[x](#frag)", "[x]( javascript:alert(1))", "[x](<javascript:alert(1)>)", "![a](https://evil/x.png)", "![a](javascript:alert(1))",
  "![](https://evil/y.png)", "<a href=\"javascript:alert(1)\">x</a>", "<javascript:alert(1)>", "[a](http:javascript:alert(1))", "[x](https://)", "&lt;script&gt;",
];
r = html(EVIL.join("\n\n"));
const bad = all(r).filter(e => ["SCRIPT", "IMG", "IFRAME", "OBJECT", "EMBED", "FORM", "STYLE", "SVG", "B"].includes(e.tagName));
assert.deepEqual(bad.map(e => e.tagName), [], "no element made from model text");
for (const e of all(r)) for (const k of Object.keys(e.attrs)) assert.ok(!/^on/i.test(k), "no event-handler attribute " + k);
for (const a of tags(r, "a")) assert.match(a.attrs.href, /^(https?:\/\/[^\s/?#]+|mailto:\S+)/, "only safe hrefs: " + a.attrs.href);
assert.deepEqual(tags(r, "a").map(a => a.attrs.href), ["https://evil/x.png", "https://evil/y.png"], "an image is at most a link, labelled with its alt text");
assert.equal(tags(r, "a")[0].textContent, "a");
assert.ok(r.textContent.includes("<script>alert(1)</script>") && r.textContent.includes("<img src=x onerror=alert(1)>"), "raw HTML is shown as text");
assert.equal(html("[x](javascript:alert(1))").textContent, "x", "a refused link keeps its label as plain text");
assert.equal(html("![alt text](javascript:alert(1))").textContent, "alt text");
assert.equal(md.safeUrl("javascript:alert(1)"), null);
assert.equal(md.safeUrl("java\u0000script:alert(1)"), null);
assert.equal(md.safeUrl("https://ok.example/x"), "https://ok.example/x");
assert.equal(md.safeUrl("HTTPS://OK.example"), "HTTPS://OK.example");
assert.equal(md.safeUrl("mailto:me@x.y"), "mailto:me@x.y");
assert.equal(md.safeUrl("ftp://x"), null);
// the same inside every container (quote, list item, table cell, heading, emphasis)
r = html("> <script>x</script> [j](javascript:1)\n\n- <img src=x onerror=1> [j](javascript:1)\n\n| h |\n|---|\n| <img src=x> [j](javascript:1) |\n\n# <script>h</script> **<img src=x onerror=1>**");
assert.deepEqual(all(r).filter(e => ["SCRIPT", "IMG", "A"].includes(e.tagName)).map(e => e.tagName), []);

// streaming: a growing message re-renders only its tail (finished blocks keep their element), every prefix renders without error
const full = "# T\n\nFirst para with `code`.\n\n- a\n- b\n\n| h | i |\n|---|---|\n| 1 | 2 |\n\n```js\nx()\n```\n\nlast **bold** [l](https://x.y)";
const host = new El("div");
const v = md.view(host, doc);
let seen = null;
for (let n = 0; n <= full.length; n++) {
  v.update(full.slice(0, n));
  if (n === full.indexOf("- a")) seen = host.children[1];            // the first paragraph, complete
}
assert.equal(host.children[1], seen, "an unchanged block is the same element across updates");
assert.equal(host.children.length, md.parse(full).length);
assert.equal(host.textContent, md.render(full, doc).textContent, "incremental result equals a fresh render");
v.update("");
assert.equal(host.children.length, 0);

// robustness: pathological input does not hang or throw
const t0 = Date.now();
for (const s of ["*".repeat(5000), "_a".repeat(5000), "[".repeat(3000), "`".repeat(4000), "- ".repeat(2000), "> ".repeat(500) + "x", "|".repeat(3000), "**a *b **c *d ".repeat(300), "[a](" + "(".repeat(2000), "<".repeat(3000), "![".repeat(2000), "# ".repeat(1000), "\n".repeat(5000) + "x"]) html(s);
assert.ok(Date.now() - t0 < 5000, "pathological input stays fast: " + (Date.now() - t0) + " ms");
assert.equal(html(null).children.length, 0);
assert.equal(html("a\r\nb").textContent, "ab");
console.log("ok");
