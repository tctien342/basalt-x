"use strict";
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const num = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-";
const p2 = n => String(n).padStart(2, "0");
const clock = ms => { const d = new Date(ms); return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`; };
const gib = n => num(n) ? (n / 1024 ** 3).toFixed(1) : "-";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const drawn = new WeakMap();
const html = (el, h) => { if (drawn.get(el) !== h) { el.innerHTML = h; drawn.set(el, h); } };   // skip unchanged redraws
const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const HIST = 60;
const kt = n => n >= 100000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);   // 41.2k, 262k
const lim = n => n >= 10000 ? kt(n) : fmt(n);   // token limit: 8,192, 41.2k, 262k
const tick = n => n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n));
const API = { openai: "OpenAI", anthropic: "Anthropic" };
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();

let apiKey = sessionStorage.getItem("basalt.key") || "";
let M = null;          // latest /metrics and /slots readings
let catalog = [], catalogKey, health;

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} });
  if (r.status === 401) throw Object.assign(new Error("locked"), { locked: true });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/* ---- series and charts ---- */
// the last HIST samples, padded at the start with null (no line) so the newest sample sits at the right edge
const tail = a => { const v = (a || []).slice(-HIST).map(x => num(x) ? x : null); while (v.length < HIST) v.unshift(null); return v; };
const stats = a => {
  const v = a.filter(num);
  return v.length ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] } : null;
};
const busyStats = a => stats(a.map(x => x > 0 ? x : null));     // over the samples that ran
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000,
  8000, 10000, 16000, 20000, 32000, 50000];
const nice = v => STEPS.find(s => s >= v * 1.15) || Math.ceil(v * 1.15 / 10000) * 10000;
// polyline points in a 0..W x 0..100 box; a null sample breaks the line
function lines(a, y, W = 100) {
  const out = []; let cur = [];
  a.forEach((v, i) => {
    if (v == null) { if (cur.length) out.push(cur); cur = []; return; }
    cur.push(`${(i / (a.length - 1) * W).toFixed(2)},${y(v).toFixed(2)}`);
  });
  if (cur.length) out.push(cur);
  return out.map(c => c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, x => String(+x + .01))] : c);
}
const poly = (pts, attrs) => `<polyline points="${pts.join(" ")}" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" ${attrs}/>`;
const area = (pts, fill) => `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="${fill}"/>`;
const baseLine = `<line x1="0" y1="100" x2="100" y2="100" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
let gid = 0;
// a sidebar chart: filled line between lo and hi; `limit` draws a dashed line at the top
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "var(--accent)" : "var(--fg-2)";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" style="stop-color:${tint}" stop-opacity=".16"/><stop offset="1" style="stop-color:${tint}" stop-opacity=".02"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--axis)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
function spark(a, max) {
  const segs = lines(a.map(v => v == null ? null : v), v => 100 - Math.min(v, max) / max * 96 - 2);
  return `<div class="spark"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}`
    + segs.map(p => area(p, "rgba(154,164,173,.08)") + poly(p, `stroke="var(--fg-2)" stroke-width="1.4"`)).join("") + `</svg></div>`;
}
const gy = t => t ? 100 - t * 92 - 4 : 4;             // gridline height for a fraction of the axis
const grid = fr => fr.map(t => `<line x1="0" x2="100" y1="${gy(t)}" y2="${gy(t)}" stroke="var(--line-soft)" vector-effect="non-scaling-stroke"/>`).join("");
// small tick labels at the right edge, at the top and middle gridlines, skipped where an end label sits
const ticks = (max, labels) => [[4, max], [50, max / 2]].filter(t => !labels.some(l => Math.abs(l - t[0]) < 12))
  .map(t => `<span class="tk" style="top:${t[0]}%">${tick(t[1])}</span>`).join("");

/* ---- top bar ---- */
function setState(s, label) { $("#state").dataset.s = s; text($("#state"), label); }

/* ---- session figures ---- */
const big = n => !num(n) ? "-" : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : kt(n);
const dur = ms => !num(ms) || ms <= 0 ? "-" : ms < 60000 ? `${Math.round(ms / 1000)} s` : ms < 3600000 ? `${Math.round(ms / 60000)} min` : `${(ms / 3600000).toFixed(1)} h`;
// the state word, annotated by the phase: exactly one running request (with several, one request's phase would stand for all)
function stateWord(live, name) {
  const p = live.phase;
  if (live.state !== "generating" || (live.slots || {}).active !== 1 || !p) return [name, ""];
  if (p === "thinking") return ["Thinking", ""];
  if (p === "answering") return ["Answering", ""];
  if (p.startsWith("writing a tool call") || p === "tool call complete") return ["Tool call", p.replace(/^writing a tool call: /, "Tool call: ")];
  return [name, ""];
}
// one chip in the Speed footer, only when something is cached; the rest is its tooltip
function cacheChip(conv, live) {
  if (["unloaded", "asleep", "loading"].includes(live.state) || !conv || !num(conv.parked) || conv.parked < 1) return "";
  const tip = [`${conv.parked} conversations cached, ${gib(conv.bytes)} GiB`, num(conv.evictions) ? `${conv.evictions} evicted to make room` : "",
    num(conv.restored) ? `last restore: ${fmt(conv.restored)} tokens${num(conv.restored_ms) ? ` in ${Math.round(conv.restored_ms)} ms` : ""}` : ""].filter(Boolean).join("\n");
  return `<span class="cc" title="${esc(tip)}">${conv.parked} chat${conv.parked === 1 ? "" : "s"} cached · ${gib(conv.bytes)} GiB</span>`;
}
function drawTotals(t) {
  const n = t && num(t.requests) && t.requests > 0 ? t : null;
  text($("#totals"), n ? `${fmt(n.requests)} requests served · ${fmt(n.written)} tokens written` : "");
  $("#totals").hidden = !n;
  $("#totals").title = n ? `Since ${new Date(n.since * 1000).toLocaleString()}: ${fmt(n.prompt)} prompt tokens (${fmt(n.reused)} reused), ${dur(n.prompt_ms)} reading, ${dur(n.decode_ms)} generating` : "";
}

/* ---- sidebar ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = "Load") {
  const s = stats(h);
  return `<div class="sb-met grow">${sbRow(label, num(now) ? `${Math.round(now)}%` : "-", "", s ? `Min ${Math.round(s.min)} · Avg ${Math.round(s.avg)}%` : "")}${sbChart(h, 0, 100, true)}</div>`;
}
function sbPower(h, now, lim) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  return `<div class="sb-met grow">${sbRow("Power", `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? `Avg ${Math.round(s.avg)} W` : "")}${sbChart(h, 0, top, false, num(lim))}</div>`;
}
function sbTemp(h, now) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  return `<div class="sb-met grow">${sbRow("Temp", r0(now), "°C", s ? `Min ${Math.round(s.min)} · Max ${Math.round(s.max)} °C` : "")}${sbChart(h, lo, hi, false)}</div>`;
}
const link = g => num(g.pcie_gen) ? `Gen${g.pcie_gen}${num(g.pcie_width) ? ` ×${g.pcie_width}` : ""}` : "";
const vramRow = g => `<div class="sb-met">${sbRow("VRAM", num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, alone) {
  const right = alone ? `<span class="num">${esc(link(g))}</span>`
    : `<span class="num">${num(g.temp) ? `<b>${Math.round(g.temp)}</b><span class="u">°C</span>` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}</span>`;
  return `<div class="sb-gpu"><div class="sb-gt"><span>${esc(name)}</span>${right}</div>${vramRow(g)}`
    + sbLoad(tail(h.util), g.util) + sbPower(tail(h.power), g.power, g.power_limit) + (alone ? sbTemp(tail(h.temp), g.temp) : "") + `</div>`;
}
function sbTable(G, H, names) {
  let h = `<div class="sb-tbl"><div class="h l">Load</div><div class="h">VRAM GiB</div><div class="h">Power W</div><div class="h">°C</div>`;
  G.forEach(g => {
    h += `<div class="t"><span>${esc(names(g))}</span><span class="num">${esc(link(g))}</span></div>`
      + `<div class="c l">${num(g.util) ? `${Math.round(g.util)}%` : "-"}</div>`
      + `<div class="c"><span>${gib(g.mem_used)}<span class="u">/${gib(g.mem_total)}</span></span></div>`
      + `<div class="c"><span>${r0(g.power)}<span class="u">/${r0(g.power_limit)}</span></span></div>`
      + `<div class="c">${r0(g.temp)}</div>`;
  });
  // the mean load and total power of all cards, sample by sample
  const series = k => tail(H[0] ? H[0][k] : []).map((_, i) => {
    const v = H.map(x => tail(x[k])[i]).filter(num);
    return v.length ? v.reduce((t, x) => t + x, 0) / (k === "util" ? v.length : 1) : null;
  });
  const sum = k => G.reduce((t, g) => t + (num(g[k]) ? g[k] : 0), 0);
  const load = G.filter(g => num(g.util)), mean = load.length ? load.reduce((t, g) => t + g.util, 0) / load.length : null;
  return h + `</div><div class="sb-agg"><div class="sb-gt"><span>All ${G.length} GPUs</span></div>`
    + sbLoad(series("util"), mean, "Mean load") + sbPower(series("power"), sum("power"), sum("power_limit") || null) + `</div>`;
}
function drawSide(hw, st, hist) {
  gid = 0;
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  html($("#gpus"), !G.length ? `<div class="sb-none">No GPU readings.</div>`
    : G.length >= 3 ? sbTable(G, G.map(g => H[g.index] || {}), title)
    : G.map(g => sbGpu(g, H[g.index] || {}, G.length === 1 ? named[g.index] || title(g) : title(g), G.length === 1)).join(""));

  const cpu = shortCpu(st.cpu_name);
  text($("#cpu-name"), cpu); $("#cpu-name").title = st.cpu_name || "";
  html($("#sys"), sbRow("CPU", num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "-")
    + `<div class="sb-met">${sbRow("RAM", num(hw.ram_total) ? `${gib(hw.ram_used)} / ${gib(hw.ram_total)}` : "-", "GiB")}${bar(num(hw.ram_total) ? hw.ram_used / hw.ram_total : 0)}</div>`
    + sbRow("Disk read", num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-", "MiB/s")
    + (st.driver ? `<div class="sb-foot">Driver ${esc(st.driver)}${st.cuda ? ` · CUDA ${esc(st.cuda)}` : ""}</div>` : ""));

}

/* ---- Expert cube: the residency sample as BASALT-X's rotating lattice. Each sampled expert is a cell coloured by its
   home tier and lit by its recent lookups; while slots work, one wave per active model variant sweeps the cube. ---- */
const mapCanvas = $("#expert-map"), cube = mapCanvas.getContext("2d");
const tierNames = ["Local VRAM", "Other GPU VRAM", "Host RAM", "SSD"];
const rgbOf = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)).join(",");
// canvas / inline-SVG colours per theme (CSS tokens cannot reach a canvas); `<html data-theme>` picks the set
// variant colours (wave) follow the /v1/models order of variant names (base, uncen, multi, ...); `:looped` keeps its variant's hue
const PAL = {
  dark: { tier: ["#79f2d6", "#8fbeca", "#a4b1ad", "#ffb66c"], idle: "112,247,220", prefill: "255,182,102", ring: "105,218,205", empty: "83,105,100",
    wave: ["#a0ceff", "#ff94a2", "#abd481", "#e3cb76", "#d69ff3", "#ffb66c", "#82bfcc", "#f2f2a0"],
    slot: ["#79F2D6", "#FFB66C", "#A0CEFF", "#D69FF3", "#E3CB76", "#82BFCC", "#ABD481", "#FF94A2"] },
  light: { tier: ["#0b7a65", "#22708a", "#71807c", "#b0650a"], idle: "11,122,101", prefill: "176,101,10", ring: "11,122,101", empty: "150,165,160",
    wave: ["#2f6fd0", "#c43a5a", "#4f8a1f", "#9a7a00", "#8a4fc0", "#c0600a", "#1f7d93", "#7a7a10"],
    slot: ["#0b7a65", "#c0600a", "#2f6fd0", "#8a4fc0", "#9a7a00", "#1f7d93", "#4f8a1f", "#c43a5a"] },
};
const pal = () => PAL[document.documentElement.dataset.theme === "light" ? "light" : "dark"];
const motion = $("#tuner-motion"), reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const lattice = Array.from({ length: 9 }, (_, i) => (i - 4) / 4);
let angle = -.5, scan = 0, frame = 0, lastFrame = 0, paused = reducedMotion.matches, cubeVisible = false;
let cells = [], cellR = .06, waves = [];
function drawExperts(map) {
  const tiers = map?.tier || [], counts = [0, 0, 0, 0];
  for (const t of tiers) if (t in counts) counts[t]++;
  const label = tiers.length ? `${fmt(tiers.length)} of ${fmt(map.total)} experts sampled` : "No residency sample";
  text($("#exp-note"), label);
  html($("#experts"), `<div class="expert-tiers">${counts.map((n, i) => n ? `<div style="--c:${pal().tier[i]}"><span>${tierNames[i]}</span><b>${fmt(n)}</b></div>` : "").join("")}</div>`);
  mapCanvas.setAttribute("aria-label", [label, ...counts.map((n, i) => n ? `${tierNames[i]} ${n}` : "").filter(Boolean)].join("; "));
  // k x k cells a layer, stacked top to bottom in sample order
  const n = tiers.length, k = Math.max(2, Math.ceil(Math.cbrt(n))), layers = Math.max(2, Math.ceil(n / (k * k)));
  const at = (i, m) => (i - (m - 1) / 2) * 1.8 / m;
  cellR = .3 * 1.8 / Math.max(k, layers);
  cells = tiers.map((t, i) => ({ x: at(i % k, k), z: at(Math.floor(i / k) % k, k), y: at(Math.floor(i / (k * k)), layers),
    t, glow: 1 - Math.exp(-(map.recent?.[i] || 0) / 8) }));
}
function variantColor(model) {
  const v = variantParts(model), names = [...new Set(catalog.map(x => variantParts(x.id).name))];
  let i = names.indexOf(v.name);
  if (i < 0) i = [...v.name].reduce((h, ch) => h * 31 + ch.charCodeAt(0) >>> 0, 7);
  return rgbOf(pal().wave[i % pal().wave.length]);
}
// one wave per model the working slots named; a variant with any slot in prefill sweeps as prefill
function drawWaves(slots) {
  const by = new Map();
  for (const s of slots) {
    if (!s.model || (s.state !== "decoding" && s.state !== "prefill")) continue;
    const w = by.get(s.model) || { model: s.model, prefill: false, slots: 0 };
    w.prefill ||= s.state === "prefill"; w.slots++;
    by.set(s.model, w);
  }
  waves = [...by.values()].sort((a, b) => a.model < b.model ? -1 : 1).map(w => {
    const looped = variantParts(w.model).tag === "looped";
    return { ...w, looped, rgb: variantColor(w.model), label: variantLabel(w.model) || w.model };
  });
  const el = $("#cube-waves");
  el.hidden = !waves.length;
  html(el, waves.map(w => `<span style="--c:rgb(${w.rgb})"${w.looped ? ' class="looped"' : ""} title="${esc(w.model)} · ${w.slots} slot${w.slots > 1 ? "s" : ""} · ${w.prefill ? "prefill" : "decode"}"><i></i>${esc(w.label)}</span>`).join(""));
  if (!frame) paintCube();
}
function paintCube() {
  if (!cube) return;
  const { clientWidth: w, clientHeight: h } = mapCanvas;
  if (!w || !h || document.hidden) return;
  const dpr = Math.min(2, devicePixelRatio || 1);
  if (mapCanvas.width !== Math.round(w * dpr) || mapCanvas.height !== Math.round(h * dpr)) {
    mapCanvas.width = Math.round(w * dpr);
    mapCanvas.height = Math.round(h * dpr);
  }
  cube.setTransform(dpr, 0, 0, dpr, 0, 0);
  cube.clearRect(0, 0, w, h);
  const scale = Math.min(w * .237, h * .235), cx = w * .56, cy = h * .47;
  const c = Math.cos(angle), s = Math.sin(angle), tilt = .47;
  const P = pal(), tierRgb = P.tier.map(rgbOf);
  const rgb = $("#tuner").dataset.mode === "prefill" ? P.prefill : P.idle;
  const point = ([x, y, z]) => {
    const u = x * c - z * s, v = x * s + z * c;
    const depth = y * Math.sin(tilt) + v * Math.cos(tilt), p = scale * 5 / (5 + depth);
    return [cx + u * p, cy + (y * Math.cos(tilt) - v * Math.sin(tilt)) * p];
  };
  const path = vertices => {
    cube.beginPath();
    vertices.map(point).forEach(([x, y], i) => i ? cube.lineTo(x, y) : cube.moveTo(x, y));
  };
  const line = (vertices, alpha, width = 1, color = rgb) => {
    path(vertices);
    cube.strokeStyle = `rgba(${color},${alpha})`;
    cube.lineWidth = width;
    cube.stroke();
  };
  const square = y => [[-1,y,-1],[1,y,-1],[1,y,1],[-1,y,1],[-1,y,-1]];
  cube.save();
  cube.translate(cx, cy + scale * .59);
  cube.scale(1, .32);
  for (const r of [1.36, 1.59, 1.84]) {
    cube.beginPath();
    cube.arc(0, 0, scale * r, 0, Math.PI * 2);
    cube.strokeStyle = `rgba(${P.ring},.19)`;
    cube.setLineDash(r === 1.59 ? [2, 5] : []);
    cube.stroke();
  }
  cube.restore();
  for (const y of lattice) {
    const rim = Math.abs(y) === 1;
    line(square(y), rim ? .65 : .20, rim ? 1.3 : .75);
    for (const k of lattice) {
      line([[k,y,-1], [k,y,1]], rim ? .24 : .065, .7);
      line([[-1,y,k], [1,y,k]], rim ? .24 : .065, .7);
    }
  }
  for (const x of lattice) for (const z of lattice) {
    const surface = Math.abs(x) === 1 || Math.abs(z) === 1;
    line([[x,-1,z], [x,1,z]], surface ? .23 : .05, .75);
  }
  // every sampled expert: a dot in its tier colour, brighter with recent lookups
  const dot = Math.max(1.2, scale * cellR * .45);
  for (const cell of cells) {
    const [px, py] = point([cell.x, cell.y, cell.z]);
    cube.fillStyle = `rgba(${tierRgb[cell.t] || P.empty},${.16 + .7 * cell.glow})`;
    cube.fillRect(px - dot / 2, py - dot / 2, dot, dot);
  }
  const face = (vertices, color, alpha) => {
    path(vertices);
    cube.closePath();
    cube.fillStyle = `rgba(${color},${alpha})`;
    cube.fill();
  };
  // Y increases downwards: a decode wave falls through the cube, a prefill wave rises faster with a longer trail.
  waves.forEach((wave, i) => {
    const phase = paused ? .58 + i / (waves.length + 1) * .3 : (scan * (wave.prefill ? 1.6 : 1) + i / waves.length) % 1;
    const front = (wave.prefill ? -1 : 1) * (phase * 2.24 - 1.12), dir = wave.prefill ? -1 : 1;
    const trail = wave.prefill ? .8 : .5;
    const lit = cells.filter(cell => {
      const d = (front - cell.y) * dir;
      return d >= -.14 && d < trail && cell.glow > .04;
    }).sort((a, b) => (b.x - a.x) * s + (b.z - a.z) * c);
    for (const cell of lit) {
      const {x, y: level, z} = cell, r = cellR, a = Math.sign(s) * r, b = Math.sign(c) * r;
      const opacity = (.25 + .7 * cell.glow) * (1 - Math.abs(front - level) / (trail + .14));
      face([[x-a,level-r,z-r],[x-a,level-r,z+r],[x-a,level+r,z+r],[x-a,level+r,z-r]], wave.rgb, opacity * .55);
      face([[x-r,level-r,z-b],[x+r,level-r,z-b],[x+r,level+r,z-b],[x-r,level+r,z-b]], wave.rgb, opacity * .74);
      face([[x-r,level-r,z-r],[x+r,level-r,z-r],[x+r,level-r,z+r],[x-r,level-r,z+r]], wave.rgb, opacity);
    }
    if (Math.abs(front) <= 1) {
      cube.shadowColor = `rgba(${wave.rgb},.85)`;
      cube.shadowBlur = wave.looped ? 16 : 10;
      cube.setLineDash(wave.looped ? [6, 4] : []);
      line(square(front), wave.looped ? 1 : .8, wave.prefill ? 2 : 1.45, wave.rgb);
      cube.setLineDash([]);
      cube.shadowBlur = 0;
    }
  });
}
// about 30 frames a second while waves run; idle turns slowly at 10
function animateCube(now) {
  const busy = waves.length > 0;
  if (now - lastFrame >= (busy ? 33 : 100)) {
    const step = Math.min(120, now - lastFrame);
    lastFrame = now;
    angle += step * (busy ? .00023 : .00006);
    scan += step * .00048;
    paintCube();
  }
  frame = requestAnimationFrame(animateCube);
}
function syncCube() {
  motion.setAttribute("aria-pressed", String(paused));
  motion.setAttribute("aria-label", paused ? "Play cube motion" : "Pause cube motion");
  motion.title = motion.getAttribute("aria-label");
  text(motion, paused ? "▷" : "Ⅱ");
  const running = cube && cubeVisible && !document.hidden && !paused;
  if (running && !frame) frame = requestAnimationFrame(animateCube);
  if (!running && frame) { cancelAnimationFrame(frame); frame = 0; }
  if (!running) paintCube();
}
motion.onclick = () => { paused = !paused; syncCube(); };
reducedMotion.addEventListener("change", e => { paused = e.matches; syncCube(); });
document.addEventListener("visibilitychange", syncCube);
new ResizeObserver(() => { if (!frame) paintCube(); }).observe(mapCanvas);
new IntersectionObserver(([entry]) => { cubeVisible = entry.isIntersecting; syncCube(); }).observe($("#tuner"));
syncCube();

/* ---- Speed ---- */
const SD = ["", "7 3", "1.5 3", "8 3 1.5 3"];
const off = new Set();       // decode lines switched off: "t" (total) and slot numbers
let offFor = 0;              // the slot count `off` was set up for
let chip = "";
function drawHero(live, hist, reqs, best, slots, total) {
  const multi = total > 1, generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  const running = slots.filter(s => s.is_processing);
  const mode = liveDec && running.length === 1 ? slotDecodeMode(running[0]) : "";
  text($("#dec-k"), liveDec ? (mode ? `Decode · ${mode}` : multi ? "Decode · All slots" : "Decode") : last != null ? "Decode · Last request" : "Decode");
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);

  if (offFor !== total) { offFor = total; off.clear(); if (total >= 4) off.add("t"); }
  const ss = multi ? Array.from({ length: total }, (_, k) => tail((hist.slot_tok_s || [])[k])) : [tail(hist.tok_s)];
  const agg = tail(hist.tok_s);
  $("#chips").hidden = !multi;
  if (multi) {
    const filtersLeft = $("#chips .cks")?.scrollLeft || 0;
    const items = [["t", "Total", "var(--fg)", ""]].concat(ss.map((_, k) => [String(k), `s${k + 1}`, pal().slot[k % 8], SD[k % 4]]));
    html($("#chips"), `<div class="cks" role="group" aria-label="Decode lines">${items.map(x => `<button type="button" class="ck" data-k="${x[0]}" aria-pressed="${!off.has(x[0])}" style="color:${x[2]}"><i class="bx"></i>`
      + `<svg viewBox="0 0 12 6"><line x1="0" x2="12" y1="3" y2="3" stroke="${x[2]}" stroke-width="1.8" ${x[3] ? `stroke-dasharray="${x[3]}"` : ""}/></svg>${x[1]}</button>`).join("")}</div>`);
    $("#chips .cks").scrollLeft = filtersLeft;
  }
  const showT = multi && !off.has("t"), vis = ss.map((_, k) => !multi || !off.has(String(k)));
  const peak = a => Math.max(0, ...a.filter(num));
  const max = nice(Math.max(showT ? peak(agg) : 0, ...ss.map((a, k) => vis[k] ? peak(a) : 0), 40));
  const y = v => 100 - 4 - Math.min(v, max) / max * 92;
  let svg = grid([0, .25, .5, .75]);
  const labels = [];
  ss.forEach((a, k) => {
    if (!vis[k]) return;
    lines(a, y).forEach(p => { svg += poly(p, `stroke="${pal().slot[k % 8]}" stroke-width="${multi ? 1.3 : 1.7}" ${multi && SD[k % 4] ? `stroke-dasharray="${SD[k % 4]}"` : ""}`); });
  });
  const anyS = vis.some(Boolean) && multi;
  if (showT) lines(agg, y).forEach(p => { svg += poly(p, `stroke="${anyS ? "var(--fg)" : "var(--accent)"}" stroke-width="1.8"`); });
  let lab = "";
  const end = a => { const s = stats(a); return s ? y(s.last) : null; };
  if (showT && end(agg) != null) { labels.push(end(agg)); lab += `<span class="cl" style="top:${end(agg).toFixed(1)}%;color:${anyS ? "var(--fg)" : "var(--accent)"}">All</span>`; }
  if (!multi && end(ss[0]) != null) { labels.push(end(ss[0])); lab += `<span class="cl" style="top:${end(ss[0]).toFixed(1)}%;color:${pal().slot[0]}">s1</span>`; }
  html($("#dec-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Decode tokens per second, last 60 seconds">${svg}</svg>${lab}${ticks(max, labels)}`);

  // the live read rate while reading, else the newest finished request's that read part of its prompt
  const readOf = r => freshTokens(r.prompt_tokens, r.reused);
  const rp = reqs.find(x => x.prompt_ms > 0 && readOf(x) > 0), lastPre = rp ? readOf(rp) / (rp.prompt_ms / 1000) : null;
  const livePre = reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  text($("#pre-k"), livePre ? "Prefill" : lastPre != null ? "Prefill · Last request" : "Prefill");
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  const pa = tail(hist.prefill_tok_s_mean).map(v => v > 0 ? v : v === 0 ? 0 : null);
  const pmax = nice(Math.max(1000, ...pa.filter(num)));
  html($("#pre-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Prefill tokens per second, last 60 seconds">${grid([0, .5])}`
    + lines(pa, v => 100 - 4 - Math.min(v, pmax) / pmax * 92).map(p => poly(p, `stroke="var(--fg)" stroke-width="1.6"`)).join("") + `</svg>${ticks(pmax, [])}`);
  html($("#pre-last"), r && num(r.prompt_tokens) ? `<b>${fmt(r.prompt_tokens)}</b> tok${num(r.prompt_ms) ? ` in <b>${(r.prompt_ms / 1000).toFixed(2)}</b> s` : ""}` : "-");
  text($("#pre-hit"), r && r.prompt_tokens > 0 && num(r.reused) ? `${fmt(r.reused / r.prompt_tokens * 100, 2)}%` : "-");

  const bd = best.decode, bp = best.prefill;
  html($("#foot-dec"), bd ? `<span>Best <b>${fmt(bd.tok_s, 1)}</b> tok/s</span>` : "");
  html($("#k-cache"), chip ? ` · ${chip}` : "");
  html($("#foot-pre"), bp ? `Best <b>${fmt(bp.tok_s)}</b> tok/s` : "");   // no line until there is a best
  $("#foot-dec").title = bd ? `Best eligible decode this worker: ${bd.id}, ${fmt(bd.output_tokens)} tokens, ${clock(bd.time * 1000)}` : "";
  $("#foot-pre").title = bp ? `Best eligible prompt read this worker: ${bp.id}, ${fmt(bp.read_tokens)} tokens read, ${clock(bp.time * 1000)}` : "";
}
$("#chips").addEventListener("click", e => {
  const b = e.target.closest(".ck"); if (!b) return;
  off.has(b.dataset.k) ? off.delete(b.dataset.k) : off.add(b.dataset.k);
  draw();
});

/* ---- main card: Slots (Context for one slot) | Requests | Queue ---- */
let tab = sessionStorage.getItem("basalt.tab") || "slots";
$("#tabs").addEventListener("click", e => {
  const b = e.target.closest("button[data-t]"); if (!b) return;
  const pane = $("#pane");
  if (tab !== b.dataset.t) pane.scrollTo(0, 0);
  tab = b.dataset.t; try { sessionStorage.setItem("basalt.tab", tab); } catch (err) { /* private mode */ }
  if ($(".lay").classList.contains("stale")) drawMain(M?.history || {}, M?.requests || [], M?.slots || []);
  else draw();
  $(`#tab-${tab}`).focus();
});
$("#tabs").addEventListener("keydown", e => {
  const tabs = Array.from($("#tabs").querySelectorAll("[role=tab]"));
  if (!tabs.includes(e.target)) return;
  const i = tabs.indexOf(e.target);
  const next = {ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1}[e.key];
  if (next == null) return;
  e.preventDefault(); tabs[next].click();
});
const accept = s => s.drafts_offered > 0 && num(s.drafts_accepted) ? s.drafts_accepted / s.drafts_offered * 100 : null;
const acceptance = s => {
  const p = accept(s);
  return p == null ? "—" : `<span title="${fmt(s.drafts_accepted)} accepted / ${fmt(s.drafts_offered)} offered">${fmt(p, 1)}%</span>`;
};
const freshTokens = (seen, reused) => num(seen) && num(reused) ? Math.max(0, seen - reused) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
const ACC_NOTE = "Accepted / offered across draft sources. Running request if reported; otherwise idle slot’s last request.";
// thinking effort as the server reports it; max and default are levels, off means the request disabled thinking
const EFFORT_NOTE = { max: "widest thinking", default: "template's own level", off: "thinking disabled" };
const effortTip = v => v == null ? "Thinking effort not reported" : `Thinking effort: ${v}${EFFORT_NOTE[v] ? ` · ${EFFORT_NOTE[v]}` : ""}`;
// image encoding route; vision_encode_ms is the encoder's own metric, not the request's wall time
const VISION_NOTE = { cpu: "encoded on the CPU sidecar", gpu: "encoded on the GPU encoder", cache: "encoding reused from cache" };
function visionBadge(r) {
  const route = r.vision_route == null ? "" : String(r.vision_route);
  const ms = num(r.vision_encode_ms) && r.vision_encode_ms >= 0 ? r.vision_encode_ms : null;
  if (!route && ms == null) return "";
  const tip = [route ? `Image ${VISION_NOTE[route] || `route ${route}`}` : "Image encoding reported",
    ms == null ? "" : `encoder ${fmt(ms, 1)} ms (encoder time, not request wall time)`].filter(Boolean).join("; ");
  return `<span class="request-badge" title="${esc(tip)}" aria-label="Vision route ${esc(route || "image")}">${esc(route || "image")}</span>`;
}
const identityCell = r => `<span class="identity"><span class="identity-model" title="${esc(r.model || "Model unavailable")}">${esc(r.model ? variantLabel(r.model) : "—")}</span><span class="effort" title="${esc(effortTip(r.reasoning_effort))}">${esc(r.reasoning_effort ?? "—")}</span>${visionBadge(r)}</span>`;
const slotPhase = s => ({ prefill: "Prefill", decoding: "Decode", idle: "Idle", preempted: "Preempted" })[s.state] || "Unknown";
// decode_mode is the last dispatched native command for a decode: it says nothing while the slot is reading a prompt
const slotDecodeMode = s => s?.state === "decoding" && ["GEN", "SGEN", "BGEN"].includes(s.decode_mode) ? s.decode_mode : "";
function slotPhaseLabel(s, phase) {
  const mode = slotDecodeMode(s);
  if (!mode) return phase;
  const native = Number.isInteger(s.native_slot) && s.native_slot >= 0 ? ` · Native slot ${s.native_slot} (zero-based)` : "";
  return `${phase} · <span title="Last dispatched native command for this decode${native}">${mode}</span>`;
}
function slotRows(rows, series) {
  if (!rows.length) return '<div class="empty">Waiting for slot telemetry.</div>';
  const max = nice(Math.max(20, ...rows.map(s => Math.max(0, ...(series[s.id] || []).filter(num)))));
  return `<div class="slot-head slot-grid"><span>Slot / Model / Thinking / Vision</span><span>Rate</span><span class="slot-trend">Last 60 s</span><span>Output</span><span>Context</span><span class="slot-accept" title="${ACC_NOTE}">Accept</span></div>`
    + rows.map(s => {
      const phase = slotPhase(s), a = series[s.id] || [], pre = phase === "Prefill", dec = phase === "Decode";
      const rate = pre ? (num(s.prefill_done) && s.prompt_tokens ? `${Math.round(s.prefill_done / s.prompt_tokens * 100)}%` : "…") : dec ? fmt(s.tok_s, 1) : "—";
      const hit = prefixHit(s), recent = busyStats(a);
      return `<div class="slot-grid slot-row" data-phase="${phase.toLowerCase()}">
        <div class="slot-id"><div><b>Slot ${s.id + 1}</b><span class="slot-phase">${slotPhaseLabel(s, phase)}</span></div>${s.is_processing ? identityCell(s) : ""}</div>
        <div><b>${rate}</b><small>${pre ? "Read" : dec ? "tok/s" : !s.is_processing && recent ? `Recent avg ${Math.round(recent.avg)} tok/s` : ""}</small></div>
        <div class="slot-trend">${spark(a, max)}</div>
        <div><b>${s.is_processing ? fmt(s.generated) : "—"}</b><small>${s.is_processing && num(s.max_tokens) ? `/ ${lim(s.max_tokens)}` : ""}</small>${num(s.ttft_s) && s.is_processing ? `<small>TTFT ${fmt(s.ttft_s, 2)} s</small>` : ""}</div>
        <div><b>${fmt(s.ctx_used)}</b><small>/ ${fmt(s.n_ctx)}</small>${hit != null ? `<small>Hit ${hit}%</small>` : ""}${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</div>
        <div class="slot-accept"><b>${acceptance(s)}</b><small>${num(s.draft_len) ? `${s.draft_len.toFixed(2)} tok/window` : ""}</small></div>
      </div>`;
    }).join("");
}
/* the aliases /v1/models lists with their adapters or a loop depth (a configured model), else the legacy `<model>-ucen` alias */
function adapterAliases(base) {
  return catalog.filter(x => x.id !== base && (Array.isArray(x.adapters) ? x.adapters.length || x.loop : x.id === `${base}-ucen`))
    .map(x => ({id: x.id, adapters: Array.isArray(x.adapters) ? x.adapters : ["ucen"], loop: x.loop}));
}
function adapterTip(model) {
  const row = catalog.find(x => x.id === model);
  const parts = [...(Array.isArray(row?.adapters) ? row.adapters : []), row?.loop ? `loop ${row.loop}` : ""].filter(Boolean);
  return parts.length ? `${model} · ${parts.join(" + ")}` : `${model} · no adapters`;
}
/* "qwen4-35b-uncen-writer:looped" -> {name: "uncen-writer", parts: ["uncen", "writer"], tag: "looped", ctx: ""}: drops the
   engine model's stem ("qwen4-35b-" of "qwen4-35b-base", "mistral5-nano-" of "mistral5-nano-base"; a base without "-base" is
   its own stem: "qwen3.8-flash-next-")
   and splits a ":tag" suffix and a trailing "-512k" context suffix (`ctx`) off; the base itself is "base" or, without a
   "-base" name, "default"; ids outside the stem keep their full name */
function variantParts(model, base = M?.engine?.model) {
  const id = String(model ?? ""), at = id.indexOf(":");
  const full = at < 0 ? id : id.slice(0, at), tag = at < 0 ? "" : id.slice(at + 1);
  const ck = /-(\d+k)$/.exec(full), ctx = ck ? ck[1] : "", head = ck ? full.slice(0, ck.index) : full;
  const named = (base || "").endsWith("-base"), stem = named ? base.slice(0, -5) : base || "";
  let name = head, short = false;
  if (stem.includes("-")) {
    if (head === base || (head === stem && named)) { name = named ? "base" : "default"; short = true; }
    else if (head.startsWith(stem + "-") && head.length > stem.length + 1) { name = head.slice(stem.length + 1); short = true; }
  }
  return {name, parts: short ? name.split("-") : [name], tag, ctx};
}
const variantLabel = m => { const v = variantParts(m); return [...v.parts, v.ctx, v.tag].filter(Boolean).join(" · "); };
function requestIdentity(r) {
  const model = r.model, base = M.engine?.model;
  const ctx = r.n_ctx ?? catalog.find(x => x.id === model)?.meta?.n_ctx;
  const badge = (label, value, hint) => `<span class="request-badge" title="${esc(hint)}" aria-label="${esc(label)}: ${esc(value)}">${esc(value)}</span>`;
  const pieces = [];
  if (model) {
    const v = variantParts(model, base);
    for (const part of [...v.parts, v.tag].filter(Boolean)) pieces.push(badge("Variant", part, adapterTip(model)));
    if (v.ctx) pieces.push(badge("Context", v.ctx, `${model} · ${v.ctx} context alias`));
  }
  if (num(ctx) && !(model && variantParts(model, base).ctx)) pieces.push(badge("Context", ctx % 1024 === 0 ? `${ctx / 1024}K` : fmt(ctx), `${fmt(ctx)} tokens`));
  const vision = visionBadge(r);
  if (vision) pieces.push(vision);
  if (r.reasoning_effort != null) pieces.push(badge("Thinking", r.reasoning_effort, effortTip(r.reasoning_effort)));
  return pieces.length ? `<span class="request-badges">${pieces.join("")}</span>` : "—";
}
function requestsPane(reqs, slots) {
  const now = Date.now() / 1000;
  const active = slots.filter(s => s.is_processing).map(s => ({
    ...s, time: s.started, duration_s: s.started ? Math.max(0, now - s.started) : null,
    id: s.request_id || "Running", slot: s.id, finish: slotPhase(s),
    output_tokens: s.generated, decode_tok_s: s.state === "decoding" ? s.tok_s : null, active: true
  }));
  const rows = active.concat(reqs);
  if (!rows.length) return '<div class="empty">No requests yet.</div>';
  const endpoint = r => r.path ? r.path.replace("/v1/", "").replace("chat/completions", "chat") : API[r.api] || "—";
  return `<table class="request-table"><thead><tr><th>Request</th><th>Slot</th><th title="Model, context, vision route and thinking effort as reported; encoder time is not request wall time">Variant / Context</th><th>API</th><th class="r" title="Time to first generated token">TTFT</th><th class="r" title="Fresh prompt tokens read">Prefill tokens</th><th class="r" title="Fresh prompt tokens per second">Prefill rate</th><th class="r" title="Reused prefix tokens over prompt tokens">Cache hit</th><th class="r">Output</th><th class="r">Decode tok/s</th><th class="r" title="Drafts accepted / offered (combined sources)">Draft accept</th><th class="r">Duration</th></tr></thead><tbody>`
    + rows.map(r => {
      const state = r.active ? "live" : r.finish === "error" ? "err" : r.finish && r.finish !== "stop" ? "warn" : "dim";
      const seen = r.active ? r.prefill_done : r.prompt_tokens;
      const fresh = freshTokens(seen, r.reused);
      const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh * 1000 / r.prompt_ms : null;
      const hit = num(r.reused) && r.prompt_tokens > 0 ? 100 * r.reused / r.prompt_tokens : null;
      const hitDetail = hit == null ? "" : ` title="${fmt(r.reused)} of ${fmt(r.prompt_tokens)} prompt tokens reused"`;
      return `<tr${r.active ? ' class="live"' : ""}><td><span class="request-id" title="${esc(r.request_id || r.id)}">${esc(r.request_id || r.id)}</span><small class="${state}">${esc(r.finish || "—")}${num(r.time) ? ` · ${clock(r.time * 1000)}` : ""}</small></td>
        <td>${num(r.slot) ? `S${r.slot + 1}` : "—"}</td><td>${requestIdentity(r)}</td><td>${esc(endpoint(r))}</td>
        <td class="r">${num(r.ttft_s) ? `${fmt(r.ttft_s, 2)} s` : "—"}</td>
        <td class="r">${num(fresh) ? fmt(fresh) : "—"}</td>
        <td class="r">${num(prefillRate) ? `${fmt(prefillRate, 1)} tok/s` : "—"}</td>
        <td class="r"${hitDetail}>${num(hit) ? `${fmt(hit, 2)}%` : "—"}</td>
        <td class="r">${fmt(r.output_tokens)}</td><td class="r">${fmt(r.decode_tok_s, 1)}</td><td class="r">${acceptance(r)}</td>
        <td class="r">${num(r.duration_s) ? `${r.duration_s.toFixed(1)} s` : "—"}</td></tr>`;
    }).join("") + "</tbody></table>";
}
const reading = (value, unit = "", decimals = 0) => num(value) ? `${fmt(value, decimals)}${unit}` : "—";
const memorySize = value => !num(value) || value < 0 ? "—" : value >= 1024 ** 3
  ? `${fmt(value / 1024 ** 3, 2)} GiB` : `${fmt(value / 1024 ** 2, 1)} MiB`;
function box(title, items) {
  const rows = items.filter(([, value]) => value != null).map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`);
  return rows.length ? `<section class="sched-box"><h3>${esc(title)}</h3><dl>${rows.join("")}</dl></section>` : "";
}
const stateLabel = s => ({ idle: "Idle", reading: "Prefill", generating: "Decode", loading: "Loading",
  unloaded: "Unloaded", asleep: "Asleep" })[s] || "Unavailable";
// /metrics.kv_pool: the engine's physical K/V cells when it pools them across sessions; absent when unsupported
const kvPool = m => {
  const p = m.kv_pool;
  return p && num(p.used_cells) && num(p.free_cells) && num(p.total_cells) && p.total_cells > 0 ? p : null;
};
const kvRows = m => {
  const p = kvPool(m);
  return p ? [["Used / total cells", `${fmt(p.used_cells)} / ${fmt(p.total_cells)}`], ["Free cells", fmt(p.free_cells)],
    ["Used share", `${fmt(p.used_cells / p.total_cells * 100, 1)}%`]] : [];
};
function schedulerPane(m) {
  const e = m.engine || {}, live = m.live || {}, counts = live.slots || {}, q = live.queue || [];
  const contexts = new Set(m.slots.map(s => s.n_ctx));
  const ctx = contexts.size === 1 ? m.slots[0].n_ctx : e.max_context;
  const wide = startupWide && num(m.gaps?.engine_start) && Math.abs(startupWide.t - m.gaps.engine_start) < 30 ? startupWide : null;
  const gpu = m.hardware?.gpus || [];
  return `<div class="sched"><div class="sched-head"><strong>${stateLabel(live.state)}</strong></div><div class="sched-grid">
    ${box("Slots and admission", [
      ["Slot configuration", num(counts.total) && num(ctx) ? `${fmt(counts.total)} × ${fmt(ctx)} tokens` : null],
      ["Active slots", reading(counts.active)], ["Waiting", reading(counts.queue_depth)],
      ["Oldest reported waiter", q.length ? reading(Math.max(...q.map(r => r.waited_s)), " s", 1) : null],
      ["Preempted slots", num(e.preempted) ? fmt(e.preempted) : null],
      ["Preemptions this worker", num(e.preemptions) ? fmt(e.preemptions) : null],
    ])}
    ${box("KV pool · physical cells, separate from logical context", kvRows(m))}
    ${box("Engine policy", [
      ["Speculative window", num(e.spec) ? reading(e.spec, " tokens") : null],
      ["MTP limit", num(e.mtp_max) ? reading(e.mtp_max, " tokens") : null],
      ["Suffix lookup minimum", num(e.lookup) ? e.lookup ? reading(e.lookup, " tokens") : "Off" : null],
      ["Max thinking (startup)", wide ? `K=${wide.k} · layers ${wide.first}–${wide.last}` : null],
      ["Image input", health ? health.images ? "Enabled" : "Disabled" : null],
      ["Vision policy", typeof m.vision_policy === "string" && m.vision_policy.trim() ? m.vision_policy.trim() : null],
      ["LoRA aliases", adapterAliases(e.model).map(x => x.id).join(", ") || null],
    ])}
    ${box("PCIe · device observations", gpu.flatMap(g => [[`GPU ${g.index} current link`, link(g) || null],
      [`GPU ${g.index} RX / TX`, num(g.pcie_rx_mb) && num(g.pcie_tx_mb) ? `${fmt(g.pcie_rx_mb, 2)} / ${fmt(g.pcie_tx_mb, 2)} MiB/s` : null]]))}
    </div>${q.length ? `<table class="queue-table"><thead><tr><th>API</th><th>Model</th><th class="r">Prompt</th><th class="r">Waiting</th></tr></thead><tbody>${
      q.map(r => `<tr><td>${esc(API[r.api] || r.api)}</td><td>${esc(r.model)}</td><td class="r">${reading(r.prompt_tokens)}</td><td class="r">${reading(r.waited_s, " s", 1)}</td></tr>`).join("")}</tbody></table>` : ""}</div>`;
}
function memoryPane(m) {
  const e = m.engine || {}, h = m.hardware || {}, conv = m.conversation || {};
  const slots = m.slots, complete = slots.length && slots.length === m.live?.slots?.total && slots.every(s => num(s.n_ctx) && num(s.ctx_used));
  const used = slots.reduce((n, s) => n + (s.ctx_used || 0), 0), cap = slots.reduce((n, s) => n + (s.n_ctx || 0), 0);
  const context = complete ? box("Logical slot context · not physical KV occupancy", [
    ["Sum of used / limit", `${fmt(used)} / ${fmt(cap)} tokens`],
    ...slots.map(s => [`Slot ${s.id + 1} · ${slotPhase(s)}`, `${fmt(s.ctx_used)} / ${fmt(s.n_ctx)}`]),
  ]) : "";
  const gpus = (h.gpus || []).map(g => box(`GPU ${g.index} · VRAM`, [
    ["Device used / total", `${memorySize(g.mem_used)} / ${memorySize(g.mem_total)}`],
    ["Expert allocation", num(g.vram_parts?.experts) ? memorySize(g.vram_parts.experts) : null],
    ["Expert slots", num(g.expert_slots) ? fmt(g.expert_slots) : null],
  ])).join("");
  return `<div class="sched"><div class="sched-grid">${context}${box("KV pool · physical cells, not logical slot context", kvRows(m))}${gpus}
    ${box("Host memory", [
      ["System used / total", `${memorySize(h.ram_used)} / ${memorySize(h.ram_total)}`],
      ["Engine RAM expert complement", num(e.ram_experts_mib) ? memorySize(e.ram_experts_mib * 1024 ** 2) : null],
    ])}
    ${box("Conversation cache", [
      ["Parked", num(conv.parked) ? fmt(conv.parked) : null],
      ["Current bytes / configured budget", num(conv.bytes) && num(e.conversation_cache_mib) ? `${memorySize(conv.bytes)} / ${memorySize(e.conversation_cache_mib * 1024 ** 2)}` : null],
      ["Evictions", num(conv.evictions) ? fmt(conv.evictions) : null], ["Refused", num(conv.refused) ? fmt(conv.refused) : null],
      ["Last restore", num(conv.restored) ? `${fmt(conv.restored)} tokens${num(conv.restored_ms) ? ` in ${fmt(conv.restored_ms, 1)} ms` : ""}` : null],
    ])}</div></div>`;
}
const TABS = [["scheduler", "Scheduler"], ["req", "Requests"], ["memory", "Memory Detail"], ["slots", "Slots"]];   // the log lives in the API Monitor tab
function drawMain(hist, reqs, slots) {
  if (!TABS.some(t => t[0] === tab)) tab = "slots";
  html($("#tabs"), TABS.map(([id, label]) => `<button type="button" role="tab" id="tab-${id}" aria-controls="pane" data-t="${id}" aria-selected="${id === tab}" tabindex="${id === tab ? 0 : -1}">${label}</button>`).join(""));
  const pane = $("#pane");
  pane.setAttribute("aria-labelledby", `tab-${tab}`);
  if (!M) return html(pane, '<p class="empty">Waiting for telemetry.</p>');
  const series = Object.fromEntries(slots.map(s => [s.id, tail(hist.slot_tok_s?.[s.id])]));
  html(pane, tab === "scheduler" ? schedulerPane(M) : tab === "memory" ? memoryPane(M) :
    tab === "req" ? requestsPane(reqs, slots) : slotRows(slots, series));
}

function drawModel(name, slots, active) {
  text($("#model"), name || "");
  const root = $("#loras"), aliases = name ? adapterAliases(name) : [];
  root.hidden = !aliases.length;
  const running = slots.filter(s => s.is_processing);
  const known = active === running.length && running.every(s => s.model);
  /* one chip per variant: its ":looped" twin folds in as a marker, so the bar stays one short row */
  const groups = new Map();
  for (const a of aliases) {
    const v = variantParts(a.id, name), key = a.adapters.length ? v.name : variantParts(name, name).name;
    if (!groups.has(key)) groups.set(key, {ids: [], tags: [], adapters: a.adapters});
    const g = groups.get(key); g.ids.push(a.id); if (v.tag) g.tags.push(v.tag);
  }
  html(root, [...groups].map(([label, g]) => {
    const count = running.filter(s => g.ids.includes(s.model)).length;
    const status = known ? count ? `${count} active` : "Idle" : "Usage unavailable";
    const tip = `${g.ids.join(", ")} · ${g.adapters.length ? g.adapters.join(" + ") : "no adapters"} · ${status}`;
    return `<span class="lora" data-active="${known && count > 0}" title="${esc(tip)}">${esc(label)}${g.tags.length ? `<i title="${esc(g.tags.map(t => ":" + t).join(" "))}">⟳</i>` : ""}${known && count ? ` <b>${count}</b>` : ""}</span>`;
  }).join(""));
}

/* ---- the whole page ---- */
function draw() {
  if (!M) return drawMain({}, [], []);
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const name = (live.state || "idle")[0].toUpperCase() + (live.state || "idle").slice(1);
  const ld = live.state === "loading" ? live.load || {} : null, weights = ld && ld.kind !== "wake";
  const models = M.models || [];
  const none = models.length > 0 && !models.some(m => m.status.value === "loaded" || m.status.value === "loading");
  const [sw, swTip] = stateWord(live, name);
  $("#state").title = swTip;
  setState(live.state || "idle", weights ? "Loading" : ld ? "Waking up" : live.queued > 0 ? `${name} · ${live.queued} queued` : none ? models.some(m => m.status.value === "failed") ? "Load failed" : "No model" : sw);
  const pct = weights && num(ld.percent) ? ld.percent : null;
  text($("#pct"), pct === null ? "" : `${pct}%`); $("#pct").hidden = pct === null;
  $("#pbar").hidden = !weights; $("#pbar").firstElementChild.style.width = `${pct || 0}%`;
  drawModel(eng.model, slots, live.slots?.active);
  chip = cacheChip(M.conversation, live);
  drawTotals(M.totals);
  drawSide(M.hardware || {}, M.hardware_static || {}, hist);
  drawExperts(M.experts_map);
  drawHero(live, hist, reqs, M.best || {}, slots, total);
  drawMain(hist, reqs, slots);
  drawEngine(live, eng);
  drawVram(M.hardware || {});
  drawErrors();
}

/* ---- logs ---- */
// the engine's long conversation cache lines, shortened for the panel (the log and the API keep the raw line)
function shortLog(msg) {
  const k = n => n >= 1000 ? `${Math.round(n / 1000)}k` : String(n), g = b => `${(b / 1024 ** 3).toFixed(1)} GiB`;
  let m = /conversation cache: parked (\d+) tokens in [\d.]+ ms; parked=(\d+) bytes=(\d+)/.exec(msg);
  if (m) return `cache: parked ${k(+m[1])} tokens · ${m[2]} cached · ${g(+m[3])}`;
  m = /conversation cache: restored (\d+) tokens \(\w+\) in ([\d.]+) ms/.exec(msg);
  return m ? `cache: restored ${k(+m[1])} tokens in ${Math.round(+m[2])} ms` : msg;
}
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, follow = true, startupWide = null;
function lineEl(e, arrival, i) {
  const row = document.createElement("div");
  row.className = "log-entry";
  row.dataset.level = e.lvl;
  row.title = e.msg;
  const time = document.createElement("time");
  time.textContent = clock(e.t * 1000);
  const message = document.createElement("span");
  message.textContent = (e.src === "srv" ? "[server] " : "") + shortLog(e.msg);
  row.append(time, message);
  if (i >= arrival) {
    row.classList.add("log-arrival");
    row.style.setProperty("--arrival-delay", `${(i - arrival) * 24}ms`);
  }
  return row;
}
function append(lines, animate) {
  logEl.querySelector(".empty")?.remove();
  const arrival = animate && follow && !document.hidden ? Math.max(0, lines.length - 8) : lines.length;
  const oldHeight = logEl.scrollHeight;
  for (const line of lines) {
    const wide = /basalt serve: max thinking: (\d+) routed experts per thinking row in layers (\d+)-(\d+)$/.exec(line.msg);
    if (line.src === "eng" && wide) startupWide = { t: line.t, k: +wide[1], first: +wide[2], last: +wide[3] };
  }
  logEl.prepend(...lines.map((line, i) => lineEl(line, arrival, i)).reverse());
  noteErrors(lines);
  while (logEl.childElementCount > MAXLOG) logEl.lastChild.remove();
  logCount += lines.length;
  text($("#log-count"), `${fmt(logEl.childElementCount)} shown`);
  if (follow) logEl.scrollTop = 0;
  else logEl.scrollTop += logEl.scrollHeight - oldHeight;
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollTop < 12; });
function clearLog(note) {
  logCount = 0; follow = true; text($("#log-count"), "");
  const d = document.createElement("div"); d.className = "empty"; d.textContent = note; logEl.replaceChildren(d);
}

/* ---- polling ---- */
let lastLog = 0, logReady = false;
async function pollMetrics() {
  try {
    const [m, slots] = await Promise.all([get("metrics"), get("slots")]);
    const key = `${m.engine?.model}:${m.gaps?.engine_start}`;
    if (key !== catalogKey) {
      const [models, h] = await Promise.all([get("v1/models").catch(() => null), get("health").catch(() => null)]);
      catalog = models?.data || []; health = h;
      if (models && h) catalogKey = key;
    }
    m.slots = slots;
    M = m; $("#auth").hidden = true; $("#keyed").hidden = !health?.api_key;
    $(".lay").classList.remove("stale");
    if (!document.hidden) draw();
  } catch (e) {
    $("#auth").hidden = !e.locked;
    setState("offline", e.locked ? "Locked" : "Offline · stale");
    $(".lay").classList.add("stale");
  }
  setTimeout(pollMetrics, 1000);
}
async function pollLog() {
  try {
    const r = await get(`api/logs?after=${lastLog}&limit=500`);
    if (r.last < lastLog) {
      lastLog = 0;
      startupWide = null;
      logReady = false;
      clearLog("The server restarted.");
    } else {
      if (r.lines.length) { lastLog = r.last; append(r.lines, logReady); }
      else if (!logCount && !logEl.firstChild) clearLog("No log lines yet.");
      logReady = true;
    }
  } catch (e) { /* the metrics poll reports the connection */ }
  setTimeout(pollLog, 1000);
}
$("#auth").onsubmit = e => {
  e.preventDefault(); apiKey = $("#key").value.trim(); sessionStorage.setItem("basalt.key", apiKey);
};

$("#host").textContent = location.host;
function drawEngine(live, eng) {
  $("#tuner").dataset.mode = live.state === "reading" ? "prefill" : live.state || "idle";
  text($("#tuner-phase"), stateLabel(live.state));
  text($("#tuner-decision"), "Sampled experts by home tier · brightness = recent lookups");
  const counts = live.slots || {};
  text($("#tuner-slots"), num(counts.active) && num(counts.total) ? `${counts.active} / ${counts.total}` : "—");
  text($("#tuner-queued"), reading(counts.queue_depth));
  text($("#tuner-context"), reading(eng.max_context));
  text($("#tuner-kv"), eng.kv?.toUpperCase() || "—");
  drawWaves(M?.slots || []);
}

/* ---- Overview extras: VRAM total, notes summary, recent errors ---- */
function drawVram(hw) {
  const G = (hw.gpus || []).filter(g => num(g.mem_used) && num(g.mem_total));
  if (!G.length) { text($("#k-vram"), "-"); text($("#k-vram-sub"), ""); return; }
  const used = G.reduce((t, g) => t + g.mem_used, 0), total = G.reduce((t, g) => t + g.mem_total, 0);
  const part = k => G.reduce((t, g) => t + (num(g.vram_parts?.[k]) ? g.vram_parts[k] : 0), 0);
  html($("#k-vram"), `${gib(used)}<small>/ ${gib(total)} GiB</small>`);
  const ex = part("experts"), kv = part("kv");
  text($("#k-vram-sub"), ex || kv ? [ex ? `experts ${gib(ex)}` : "", kv ? `KV ${gib(kv)}` : ""].filter(Boolean).join(" · ") + " GiB" : `${G.length} GPU${G.length > 1 ? "s" : ""}`);
  $("#k-vram-sub").title = G.map(g => `GPU ${g.index}: ${gib(g.mem_used)} / ${gib(g.mem_total)} GiB`).join("\n");
}
const ERRMAX = 6;
let errs = [];   // newest first: {t, what, msg}
function noteErrors(lines) {
  for (const l of lines) if (l.lvl === "err") errs.push({ t: l.t, what: l.src === "srv" ? "server" : "engine", msg: l.msg });
  errs.sort((a, b) => b.t - a.t); errs = errs.slice(0, 50);
  drawErrors();
}
function drawErrors() {
  const box = $("#errs");
  const failed = (M?.requests || []).filter(r => r.finish === "error").map(r => ({ t: r.time, what: "request", msg: `${r.id} ${r.path || ""} failed${r.model ? ` · ${r.model}` : ""}` }));
  const all = [...errs, ...failed].sort((a, b) => b.t - a.t).slice(0, ERRMAX);
  const sig = all.map(e => `${e.t}${e.msg}`).join("|");
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  text($("#errs-meta"), all.length ? `newest ${all.length}` : "");
  if (!all.length) { const p = document.createElement("p"); p.className = "empty"; p.textContent = "No errors in the recent log or requests."; box.replaceChildren(p); return; }
  box.replaceChildren(...all.map(e => {
    const row = document.createElement("div"), time = document.createElement("time"), tag = document.createElement("span"), msg = document.createElement("span");
    row.className = "err-row"; row.title = e.msg;
    time.textContent = clock(e.t * 1000); tag.className = "badge err"; tag.textContent = e.what; msg.className = "err-msg"; msg.textContent = e.msg;
    row.append(time, tag, msg);
    return row;
  }));
}
// notes summary (the store's own counts); polled only while the Overview is shown
const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
let notesTimer = 0;
async function pollNotes() {
  clearTimeout(notesTimer);
  const shown = (window.basaltTab?.() || "overview") === "overview" && !document.hidden;
  if (shown) {
    try { drawNotes(await get("notes/overview")); }
    catch (e) { drawNotes(null, e.locked ? "Locked: enter the API key." : /404/.test(e.message) ? "Notes are off on this server." : "Notes store unavailable."); }
  }
  notesTimer = setTimeout(pollNotes, 15000);
}
function drawNotes(ov, problem) {
  const box = $("#ovn");
  if (!ov) {
    text($("#k-notes"), "-"); text($("#k-notes-sub"), problem || ""); text($("#ovn-meta"), "");
    box.replaceChildren(el("p", "empty", problem || "No notes data.")); return;
  }
  const st = ov.stats || {}, g = ov.global || {}, d = ov.dream || {};
  text($("#k-notes"), num(st.live) ? fmt(st.live) : "-");
  text($("#k-notes-sub"), num(g.tokens) && num(g.cap) ? `global ${fmt(g.tokens)} / ${fmt(g.cap)} tok` : "");
  text($("#ovn-meta"), num(g.rev) ? `global rev ${g.rev}` : "");
  const head = el("div", "ovn-figs");
  for (const [k, v] of [["Live", fmt(st.live)], ["Deleted", fmt(st.deleted)], ["Store", num(st.bytes) ? `${(st.bytes / 1024).toFixed(0)} KiB` : "-"]]) {
    const f = el("div", "ovn-fig"); f.append(el("span", "k", k), el("b", "", v)); head.append(f);
  }
  const glob = el("div", "ovn-glob");
  const gl = el("div", "ovn-gl"); gl.append(el("span", "k", "Global block"), el("span", "num", num(g.tokens) ? `${fmt(g.tokens)} / ${fmt(g.cap)} tok` : "-"));
  const meter = el("div", "meter"), fill = el("i"), mark = el("b", "meter-mark");
  const cap = num(g.cap) && g.cap > 0 ? g.cap : 0;
  fill.style.width = `${cap ? Math.min(100, g.tokens / cap * 100) : 0}%`;
  meter.dataset.level = cap && g.tokens > cap ? "err" : cap && num(g.target) && g.tokens > g.target ? "warn" : "";
  if (cap && num(g.target)) { mark.style.left = `${Math.min(100, g.target / cap * 100)}%`; mark.title = `dream target ${g.target} tokens`; meter.append(fill, mark); } else meter.append(fill);
  meter.setAttribute("role", "img"); meter.setAttribute("aria-label", `${g.tokens} of ${g.cap} tokens; dream target ${g.target}`);
  glob.append(gl, meter);
  const cats = el("div", "ovn-cats");
  for (const c of st.categories || []) { const b = el("span", "badge", c.slug); b.append(el("i", "", ` ${c.live}`)); cats.append(b); }
  const dream = el("div", "ovn-dream", d.active ? `Dream running${d.step ? ` · ${d.step}` : ""}` : d.last_night ? `Last dream night ${d.last_night} · window ${d.window || "-"}` : `No dream yet · window ${d.window || "-"}`);
  if (d.active) dream.classList.add("live");
  box.replaceChildren(head, glob, cats, dream);
}
window.addEventListener("basalt:tab", e => { if (e.detail === "overview") { pollNotes(); if (M) draw(); } syncCube(); });
window.addEventListener("basalt:theme", () => { if (M) draw(); paintCube(); });

draw();
pollMetrics(); pollLog(); pollNotes();
