"use strict";
/* Small Markdown renderer for the chat. Model output is untrusted, so it only ever BUILDS DOM (createElement / textContent /
   append(string)); there is no HTML parsing anywhere. Raw HTML in the text shows as literal text. Links: http, https, mailto only
   (target=_blank, rel=noopener noreferrer); images are never loaded (an image becomes a link labelled with its alt text).
   Supported: headings, bold/italic/strike, inline code, fenced code (with Copy), nested lists, blockquotes, GFM tables, links,
   hr. Published as window.BasaltMD (page) and module.exports (node tests). No dependency, no import/export. */
(() => {
  const MAX_INLINE = 20000;                              // a longer paragraph skips emphasis (keeps the scan linear)

  /* ---- urls ---- */
  // an absolute http(s)/mailto url without whitespace or control characters (a tab inside "java\tscript:" is ignored by browsers)
  function safeUrl(u) {
    u = String(u == null ? "" : u).trim();
    if (!u || /[\x00-\x20\x7f-\x9f\u2028\u2029]/.test(u)) return null;
    const m = /^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$/s.exec(u);
    if (!m) return null;
    const scheme = m[1].toLowerCase();
    if (scheme === "mailto") return m[2] ? u : null;
    if ((scheme === "http" || scheme === "https") && /^\/\/[^/?#]+/.test(m[2])) return u;
    return null;
  }

  /* ---- inline ---- */
  const PUNCT = /[!-/:-@[-`{-~]/;
  const isAlnum = c => !!c && /[A-Za-z0-9]/.test(c);
  const isSpace = c => !c || /\s/.test(c);

  // the end of a code span that opens at i (a run of n backticks), or -1
  function codeEnd(s, i, n) {
    for (let j = s.indexOf("`", i + n); j >= 0; j = s.indexOf("`", j)) {
      let k = j;
      while (s[k] === "`") k++;
      if (k - j === n) return j;
      j = k;
    }
    return -1;
  }
  const tick = (s, i) => { let n = 0; while (s[i + n] === "`") n++; return n; };

  // the index of the closing `marker` for an emphasis opened before `from`, or -1
  function findClose(s, from, marker) {
    const c = marker[0];
    for (let j = from; j < s.length; j++) {
      const ch = s[j];
      if (ch === "\\") { j++; continue; }
      if (ch === "`") { const n = tick(s, j), e = codeEnd(s, j, n); j = e >= 0 ? e + n - 1 : j + n - 1; continue; }
      if (ch !== c) continue;
      let r = 0;
      while (s[j + r] === c) r++;
      if (r === marker.length && j > from && !isSpace(s[j - 1]) && !(c === "_" && isAlnum(s[j + r]))) return j;
      j += r - 1;
    }
    return -1;
  }

  // "[text](dest "title")" at s[i] === "[": { text, url, end } or null
  function parseLink(s, i) {
    let depth = 0, j = i;
    for (; j < s.length; j++) {
      const ch = s[j];
      if (ch === "\\") { j++; continue; }
      if (ch === "`") { const n = tick(s, j), e = codeEnd(s, j, n); j = e >= 0 ? e + n - 1 : j + n - 1; continue; }
      if (ch === "[") depth++;
      else if (ch === "]" && --depth === 0) break;
    }
    if (j >= s.length || s[j + 1] !== "(") return null;
    const text = s.slice(i + 1, j);
    let k = j + 2;
    while (s[k] === " ") k++;
    let url = "";
    if (s[k] === "<") {
      const e = s.indexOf(">", k);
      if (e < 0 || s.slice(k, e).includes("\n")) return null;
      url = s.slice(k + 1, e);
      k = e + 1;
    } else {
      let par = 0;
      for (; k < s.length; k++) {
        const ch = s[k];
        if (/\s/.test(ch)) break;
        if (ch === "\\" && k + 1 < s.length) { url += s[++k]; continue; }
        if (ch === "(") par++;
        else if (ch === ")") { if (!par) break; par--; }
        url += ch;
      }
    }
    while (s[k] === " ") k++;
    const q = s[k];
    if (q === '"' || q === "'" || q === "(") {            // an optional title, dropped
      const e = s.indexOf(q === "(" ? ")" : q, k + 1);
      if (e < 0) return null;
      k = e + 1;
      while (s[k] === " ") k++;
    }
    return s[k] === ")" ? { text, url, end: k + 1 } : null;
  }

  const plain = nodes => nodes.map(n => n.v != null ? n.v : n.c ? plain(n.c) : "").join("");

  // markdown text -> inline nodes: text, code, strong, em, del, a, br (links: a node with href, never nested)
  function inline(s, noLink) {
    const out = [];
    let buf = "", i = 0;
    const flush = () => { if (buf) { out.push({ t: "text", v: buf }); buf = ""; } };
    const emph = s.length <= MAX_INLINE;
    while (i < s.length) {
      const c = s[i];
      if (c === "\\" && i + 1 < s.length && PUNCT.test(s[i + 1])) { buf += s[i + 1]; i += 2; continue; }
      if (c === "\n") { flush(); out.push({ t: "br" }); i++; continue; }
      if (c === "`") {
        const n = tick(s, i), e = codeEnd(s, i, n);
        if (e < 0) { buf += s.slice(i, i + n); i += n; continue; }
        let v = s.slice(i + n, e).replace(/\n/g, " ");
        if (v.length > 2 && v[0] === " " && v[v.length - 1] === " " && v.trim()) v = v.slice(1, -1);
        flush(); out.push({ t: "code", v }); i = e + n; continue;
      }
      if (!noLink && (c === "[" || (c === "!" && s[i + 1] === "["))) {
        const img = c === "!", l = parseLink(s, img ? i + 1 : i);
        if (l) {
          const href = safeUrl(l.url);
          flush();
          if (img) {                                       // never loaded: a link labelled with the alt text, or the alt text
            const alt = plain(inline(l.text, true)).trim();
            out.push(href ? { t: "a", href, c: [{ t: "text", v: alt || href }] } : { t: "text", v: alt || "[image]" });
          } else if (href) out.push({ t: "a", href, c: inline(l.text, true) });
          else out.push(...inline(l.text, true));          // a link we do not follow is plain text
          i = l.end; continue;
        }
      }
      if (!noLink && c === "<") {
        const m = /^<((?:https?:\/\/|mailto:)[^\s<>]+)>/i.exec(s.slice(i, i + 2000));
        if (m && safeUrl(m[1])) { flush(); out.push({ t: "a", href: m[1], c: [{ t: "text", v: m[1] }] }); i += m[0].length; continue; }
      }
      if (!noLink && c === "h" && /^https?:\/\//i.test(s.slice(i, i + 8)) && !isAlnum(s[i - 1])) {
        const m = /^https?:\/\/[^\s<>]+/i.exec(s.slice(i, i + 2000));
        let u = m ? m[0] : "";
        for (;u;) {                                         // trailing punctuation and an unbalanced ")" are not part of the url
          const last = u[u.length - 1];
          if (/[.,;:!?'"\]*_~]/.test(last) || (last === ")" && (u.match(/\(/g) || []).length < (u.match(/\)/g) || []).length)) u = u.slice(0, -1);
          else break;
        }
        if (safeUrl(u)) { flush(); out.push({ t: "a", href: u, c: [{ t: "text", v: u }] }); i += u.length; continue; }
      }
      if (emph && (c === "*" || c === "_" || c === "~")) {
        let r = 0;
        while (s[i + r] === c) r++;
        const prev = s[i - 1];
        const tries = c === "~" ? (r >= 2 ? ["~~"] : []) : r >= 3 ? [c.repeat(3), c.repeat(2), c] : r === 2 ? [c.repeat(2), c] : [c];
        let done = false;
        for (const mk of tries) {
          if (c === "_" && isAlnum(prev)) break;           // snake_case stays text
          if (isSpace(s[i + mk.length])) continue;
          const e = findClose(s, i + mk.length, mk);
          if (e < 0) continue;
          const inner = inline(s.slice(i + mk.length, e), noLink);
          flush();
          out.push(mk.length === 3 ? { t: "strong", c: [{ t: "em", c: inner }] } : mk === "~~" ? { t: "del", c: inner } : { t: mk.length === 2 ? "strong" : "em", c: inner });
          i = e + mk.length; done = true; break;
        }
        if (!done) { buf += s.slice(i, i + r); i += r; }
        continue;
      }
      buf += c; i++;
    }
    flush();
    return out;
  }

  /* ---- blocks ---- */
  const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
  const HEAD = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$/;
  const HR = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
  const QUOTE = /^ {0,3}>/;
  const ITEM = /^( *)([-+*]|\d{1,9}[.)])( +|$)(.*)$/;
  const DELIM = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
  const indentOf = l => /^ */.exec(l)[0].length;

  function fenceOpen(l) {
    const m = FENCE.exec(l);
    if (!m || (m[1][0] === "`" && m[2].includes("`"))) return null;
    return { ch: m[1][0], n: m[1].length, indent: indentOf(l), lang: (m[2].trim().split(/\s+/)[0] || "").slice(0, 30) };
  }
  const isFenceClose = (l, f) => { const m = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(l); return !!m && m[1][0] === f.ch && m[1].length >= f.n; };

  // split a table row into its cells (the | inside a code span or after a backslash does not split)
  function cells(line) {
    let s = line.trim();
    const out = [];
    let cur = "";
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === "\\" && s[i + 1] === "|") { cur += "|"; i++; continue; }
      if (ch === "`") { const n = tick(s, i), e = codeEnd(s, i, n); if (e >= 0) { cur += s.slice(i, e + n); i = e + n - 1; continue; } }
      if (ch === "|") { out.push(cur); cur = ""; continue; }
      cur += ch;
    }
    out.push(cur);
    if (s[0] === "|") out.shift();
    if (out.length && /^\s*$/.test(out[out.length - 1]) && s[s.length - 1] === "|") out.pop();
    return out.map(x => x.trim());
  }
  const tableAt = (lines, i) => i + 1 < lines.length && lines[i].includes("|") && DELIM.test(lines[i + 1]) && lines[i + 1].includes("|") &&
    cells(lines[i]).length === cells(lines[i + 1]).length;

  // does this line start a block that ends a paragraph?
  function interrupts(lines, j) {
    const l = lines[j];
    if (fenceOpen(l) || HEAD.test(l) || HR.test(l) || QUOTE.test(l)) return true;
    const m = ITEM.exec(l);
    if (m && m[4].trim() && (!/\d/.test(m[2][0]) || parseInt(m[2], 10) === 1)) return true;
    return tableAt(lines, j);
  }

  function parseBlocks(lines) {
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const f = fenceOpen(line);
      if (f) {
        const body = [];
        let j = i + 1;
        while (j < lines.length && !isFenceClose(lines[j], f)) {
          let l = lines[j];
          for (let k = 0; k < f.indent && l[0] === " "; k++) l = l.slice(1);
          body.push(l); j++;
        }
        out.push({ t: "code", lang: f.lang, text: body.join("\n"), open: j >= lines.length });
        i = j + 1; continue;
      }
      let m = HEAD.exec(line);
      if (m) { out.push({ t: "h", n: m[1].length, c: inline((m[2] || "").trim()) }); i++; continue; }
      if (HR.test(line)) { out.push({ t: "hr" }); i++; continue; }
      if (QUOTE.test(line)) {
        const q = [];
        let j = i;
        while (j < lines.length && lines[j].trim()) {
          if (QUOTE.test(lines[j])) q.push(lines[j].replace(/^ {0,3}> ?/, ""));
          else if (q.length && q[q.length - 1].trim() && !interrupts(lines, j)) q.push(lines[j]);   // lazy continuation
          else break;
          j++;
        }
        out.push({ t: "quote", c: parseBlocks(q) });
        i = j; continue;
      }
      if (ITEM.test(line)) { i = parseList(lines, i, out); continue; }
      if (tableAt(lines, i)) {
        const head = cells(line), align = cells(lines[i + 1]).map(c => (c[0] === ":" ? (c.endsWith(":") ? "center" : "left") : c.endsWith(":") ? "right" : ""));
        const rows = [];
        let j = i + 2;
        while (j < lines.length && lines[j].trim() && lines[j].includes("|") && !fenceOpen(lines[j]) && !QUOTE.test(lines[j])) {
          const r = cells(lines[j]);
          while (r.length < head.length) r.push("");
          rows.push(r.slice(0, head.length).map(x => inline(x)));
          j++;
        }
        out.push({ t: "table", align, head: head.map(x => inline(x)), rows });
        i = j; continue;
      }
      const p = [line.replace(/^\s+/, "")];
      let j = i + 1;
      while (j < lines.length && lines[j].trim() && !interrupts(lines, j)) p.push(lines[j++].replace(/^\s+/, ""));
      out.push({ t: "p", c: inline(p.join("\n")) });
      i = j;
    }
    return out;
  }

  // a list starting at lines[i]; nested lists and indented lines belong to the item above them
  function parseList(lines, i, out) {
    const first = ITEM.exec(lines[i]);
    const base = first[1].length, ordered = /\d/.test(first[2][0]);
    const items = [];
    while (i < lines.length) {
      const m = ITEM.exec(lines[i]);
      if (!m || m[1].length < base || m[1].length - base >= 2 || /\d/.test(m[2][0]) !== ordered) break;
      const off = m[1].length + m[2].length + (m[3].length > 4 || !m[4] ? 1 : m[3].length);
      const body = [m[4]];
      i++;
      while (i < lines.length) {
        const l = lines[i];
        if (!l.trim()) {                                    // a blank line stays in the item only if the list goes on
          let k = i + 1;
          while (k < lines.length && !lines[k].trim()) k++;
          if (k >= lines.length) { i = k; break; }
          const n = ITEM.exec(lines[k]), ind = indentOf(lines[k]);
          const sibling = n && ind >= base && ind - base < 2 && /\d/.test(n[2][0]) === ordered;
          if (sibling || ind > base) { for (; i < k; i++) body.push(""); continue; }
          break;
        }
        const ind = indentOf(l), n = ITEM.exec(l);
        if (n && ind - base < 2) break;                     // the next sibling (or the end of this list)
        if (ind > base) { body.push(l.slice(Math.min(ind, off))); i++; continue; }
        if (body[body.length - 1].trim() && !interrupts(lines, i)) { body.push(l); i++; continue; }   // lazy continuation
        break;
      }
      items.push(parseBlocks(body));
    }
    const start = ordered ? parseInt(first[2], 10) : null;
    out.push({ t: ordered ? "ol" : "ul", start: start !== 1 ? start : null, items });
    return i;
  }

  const parse = text => parseBlocks(String(text == null ? "" : text).replace(/\r\n?/g, "\n").replace(/\t/g, "    ").split("\n"));

  /* ---- DOM ---- */
  const mk = (doc, tag, cls, text) => { const e = doc.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  function inlineDom(doc, nodes, parent) {
    for (const n of nodes) {
      if (n.t === "text") parent.append(n.v);
      else if (n.t === "br") parent.append(mk(doc, "br"));
      else if (n.t === "code") parent.append(mk(doc, "code", "md-ic", n.v));
      else if (n.t === "a") {
        const a = mk(doc, "a");
        a.setAttribute("href", n.href);
        a.setAttribute("target", "_blank");
        a.setAttribute("rel", "noopener noreferrer");
        a.setAttribute("title", n.href);
        inlineDom(doc, n.c, a);
        parent.append(a);
      } else { const e = mk(doc, n.t); inlineDom(doc, n.c, e); parent.append(e); }
    }
    return parent;
  }

  function copyText(text) {
    try { if (typeof navigator !== "undefined" && navigator.clipboard && navigator.clipboard.writeText) return navigator.clipboard.writeText(text); } catch (e) { /* fall through */ }
    return new Promise((resolve, reject) => {
      try {
        const t = document.createElement("textarea");
        t.value = text; t.setAttribute("readonly", ""); t.style.position = "fixed"; t.style.opacity = "0";
        document.body.append(t); t.select();
        const ok = document.execCommand("copy");
        t.remove();
        ok ? resolve() : reject(new Error("copy refused"));
      } catch (e) { reject(e); }
    });
  }

  function codeDom(doc, b) {
    const wrap = mk(doc, "div", "md-code"), hd = mk(doc, "div", "md-code-hd");
    const btn = mk(doc, "button", "md-copy", "Copy");
    btn.setAttribute("type", "button");
    btn.setAttribute("aria-label", "Copy code");
    let timer = null;
    btn.addEventListener("click", () => {
      const done = label => { btn.textContent = label; clearTimeout(timer); timer = setTimeout(() => { btn.textContent = "Copy"; }, 1400); };
      copyText(b.text).then(() => done("Copied"), () => done("Copy failed"));
    });
    hd.append(mk(doc, "span", "md-lang", b.lang), btn);
    const pre = mk(doc, "pre"), code = mk(doc, "code", "", b.text);
    pre.setAttribute("tabindex", "0");
    pre.append(code);
    wrap.append(hd, pre);
    return wrap;
  }

  function blockDom(doc, b) {
    switch (b.t) {
      case "p": return inlineDom(doc, b.c, mk(doc, "p"));
      case "h": return inlineDom(doc, b.c, mk(doc, "h" + b.n, "md-h"));
      case "hr": return mk(doc, "hr");
      case "code": return codeDom(doc, b);
      case "quote": { const q = mk(doc, "blockquote"); for (const x of b.c) q.append(blockDom(doc, x)); return q; }
      case "ul": case "ol": {
        const l = mk(doc, b.t);
        if (b.start != null) l.setAttribute("start", String(b.start));
        for (const it of b.items) { const li = mk(doc, "li"); for (const x of it) li.append(blockDom(doc, x)); l.append(li); }
        return l;
      }
      case "table": {
        const wrap = mk(doc, "div", "md-table"), t = mk(doc, "table"), th = mk(doc, "thead"), tb = mk(doc, "tbody");
        const row = (cellsOf, tag, into) => {
          const tr = mk(doc, "tr");
          cellsOf.forEach((c, k) => { const td = mk(doc, tag); if (b.align[k]) td.setAttribute("data-align", b.align[k]); inlineDom(doc, c, td); tr.append(td); });
          into.append(tr);
        };
        row(b.head, "th", th);
        for (const r of b.rows) row(r, "td", tb);
        t.append(th, tb);
        wrap.append(t);
        return wrap;
      }
      default: return mk(doc, "div");
    }
  }

  /* A view keeps the blocks that did not change between two updates (a growing reply re-renders only its tail) */
  function view(container, doc) {
    doc = doc || (typeof document !== "undefined" ? document : null);
    let prev = [];
    return {
      update(text) {
        const blocks = parse(text), keys = blocks.map(b => JSON.stringify(b));
        let k = 0;
        while (k < prev.length && k < keys.length && prev[k].key === keys[k]) k++;
        for (let j = prev.length - 1; j >= k; j--) prev[j].el.remove();
        prev.length = k;
        for (let j = k; j < blocks.length; j++) { const el = blockDom(doc, blocks[j]); container.append(el); prev.push({ key: keys[j], el }); }
      },
    };
  }
  function render(text, doc) {
    doc = doc || document;
    const el = mk(doc, "div", "md");
    view(el, doc).update(text);
    return el;
  }

  const api = { render, view, parse, inline, safeUrl };
  if (typeof window !== "undefined") window.BasaltMD = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
