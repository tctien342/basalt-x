/** Six pages with a game that never stands still, made up, each written another way: what a grid of them costs is the question (`dev/compare.html?games`). */
interface Way { name: string; ink: string; ground: string; draw: "canvas" | "cells"; /** Moves behind the game. */ behind: "stars" | "blobs" | "none"; glow: boolean; /** Milliseconds of work it does in every frame. */ busy?: number; sound?: boolean }
const WAYS: Way[] = [
  { name: "Neon Tetris", ink: "#7df9ff", ground: "#070716", draw: "canvas", behind: "stars", glow: true, sound: true },
  { name: "Tetris cổ điển", ink: "#f4d35e", ground: "#1d2d1f", draw: "cells", behind: "none", glow: false },
  { name: "Aurora Blocks", ink: "#c3f0ca", ground: "#0c1b2a", draw: "canvas", behind: "blobs", glow: true },
  { name: "Paper Tetris", ink: "#2b2b2b", ground: "#f3ecdc", draw: "cells", behind: "blobs", glow: false },
  { name: "Tetris Pro", ink: "#ffffff", ground: "#20123a", draw: "canvas", behind: "stars", glow: false, busy: 6 },
  { name: "Falling Bricks", ink: "#ffb86b", ground: "#2a1010", draw: "cells", behind: "stars", glow: true, sound: true },
]
const page = ({ name, ink, ground, draw, behind, glow, busy = 0, sound }: Way) => `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>${name}</title>
<style>
  :root { --ink: ${ink}; --ground: ${ground}; --panel: color-mix(in srgb, var(--ground) 82%, var(--ink)); --cell: 28px; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--ground); color: var(--ink); overflow: hidden; display: grid; place-items: center; }
  #sky { position: fixed; inset: 0; width: 100%; height: 100%; z-index: 0; }
  .blob { position: fixed; width: 46vmax; height: 46vmax; border-radius: 50%; filter: blur(60px); opacity: .35; animation: drift 14s ease-in-out infinite alternate; background: var(--ink); }
  .blob:nth-child(2) { animation-duration: 19s; left: 50%; top: 30%; }
  .blob:nth-child(3) { animation-duration: 11s; left: 20%; top: 60%; opacity: .2; }
  @keyframes drift { to { transform: translate(18vw, -12vh) scale(1.25); } }
  .game { position: relative; z-index: 1; display: flex; gap: 24px; align-items: flex-start; padding: 24px; border-radius: 20px; background: color-mix(in srgb, var(--panel) 70%, transparent); ${glow ? "backdrop-filter: blur(12px); box-shadow: 0 0 40px color-mix(in srgb, var(--ink) 40%, transparent);" : "border: 2px solid var(--ink);"} }
  .board { position: relative; width: calc(var(--cell) * 10); height: calc(var(--cell) * 20); background: rgb(0 0 0 / .35); border-radius: 8px; overflow: hidden; }
  .cells { display: grid; grid-template-columns: repeat(10, 1fr); width: 100%; height: 100%; }
  .cells i { border: 1px solid rgb(255 255 255 / .05); transition: background-color 80ms linear; }
  .cells i.on { border-radius: 4px; ${glow ? "box-shadow: 0 0 12px currentColor, inset 0 0 6px rgb(255 255 255 / .6);" : "box-shadow: inset 0 -4px rgb(0 0 0 / .25);"} }
  .side { width: 168px; display: grid; gap: 14px; }
  .card { padding: 12px 14px; border-radius: 12px; background: rgb(0 0 0 / .25); }
  .card h2 { font-size: 12px; letter-spacing: .14em; text-transform: uppercase; opacity: .7; }
  .card b { font-size: 28px; font-variant-numeric: tabular-nums; }
  h1 { font-size: 26px; ${glow ? "animation: pulse 2.4s ease-in-out infinite;" : ""} }
  @keyframes pulse { 50% { text-shadow: 0 0 22px var(--ink); } }
  button { padding: 10px 14px; border: 0; border-radius: 10px; background: var(--ink); color: var(--ground); font: 600 15px/1 inherit; cursor: pointer; }
  button:hover { filter: brightness(1.1); }
</style>
</head>
<body>
${behind === "stars" ? '<canvas id="sky"></canvas>' : behind === "blobs" ? '<div class="blob"></div><div class="blob"></div><div class="blob"></div>' : ""}
<main class="game">
  <div class="board">${draw === "canvas" ? '<canvas id="board" width="280" height="560"></canvas>' : '<div class="cells" id="cells"></div>'}</div>
  <aside class="side">
    <h1>${name}</h1>
    <div class="card"><h2>Điểm</h2><b id="score">0</b></div>
    <div class="card"><h2>Hàng</h2><b id="lines">0</b></div>
    <div class="card"><h2>Tiếp theo</h2><canvas id="next" width="112" height="84"></canvas></div>
    <button id="again">Chơi lại</button>
  </aside>
</main>
<script>
  const COLS = 10, ROWS = 20, SIZE = 28
  const SHAPES = { I: [[1,1,1,1]], O: [[1,1],[1,1]], T: [[0,1,0],[1,1,1]], S: [[0,1,1],[1,1,0]], Z: [[1,1,0],[0,1,1]], J: [[1,0,0],[1,1,1]], L: [[0,0,1],[1,1,1]] }
  const HUES = { I: '#4dd0e1', O: '#ffd54f', T: '#ba68c8', S: '#81c784', Z: '#e57373', J: '#64b5f6', L: '#ffb74d' }
  let grid, piece, next, score, lines, last = 0, wait = 0, over = false
  const pick = () => { const k = Object.keys(SHAPES)[Math.floor(Math.random() * 7)]; return { k, shape: SHAPES[k], x: 3, y: 0 } }
  const hits = (p, dx = 0, dy = 0, shape = p.shape) => shape.some((row, r) => row.some((v, c) => v && (p.x + c + dx < 0 || p.x + c + dx >= COLS || p.y + r + dy >= ROWS || grid[p.y + r + dy]?.[p.x + c + dx])))
  const turned = (s) => s[0].map((_, i) => s.map((row) => row[i]).reverse())
  function reset() { grid = Array.from({ length: ROWS }, () => Array(COLS).fill(0)); piece = pick(); next = pick(); score = lines = 0; over = false; for (let r = 15; r < ROWS; r++) for (let c = 0; c < COLS; c++) if (Math.random() < .6) grid[r][c] = Object.keys(HUES)[(r * c) % 7]; tell() }
  function tell() { document.getElementById('score').textContent = score.toLocaleString('vi-VN'); document.getElementById('lines').textContent = lines }
  function lock() {
    piece.shape.forEach((row, r) => row.forEach((v, c) => { if (v) grid[piece.y + r][piece.x + c] = piece.k }))
    const kept = grid.filter((row) => row.some((v) => !v)), gone = ROWS - kept.length
    while (kept.length < ROWS) kept.unshift(Array(COLS).fill(0))
    grid = kept; lines += gone; score += [0, 100, 300, 500, 800][gone]; piece = next; next = pick(); piece.x = Math.floor(Math.random() * 7); tell()
    ${sound ? "beep(gone ? 660 : 220)" : ""}
    if (hits(piece)) reset()
  }
  ${sound ? "let audio; function beep(f) { try { audio ??= new AudioContext(); const o = audio.createOscillator(), g = audio.createGain(); o.frequency.value = f; g.gain.value = .02; o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + .06) } catch {} }" : ""}
  function step() { if (hits(piece, 0, 1)) lock(); else piece.y++ }
  addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft' && !hits(piece, -1)) piece.x--
    if (e.key === 'ArrowRight' && !hits(piece, 1)) piece.x++
    if (e.key === 'ArrowDown') step()
    if (e.key === 'ArrowUp') { const t = turned(piece.shape); if (!hits(piece, 0, 0, t)) piece.shape = t }
  })
  ${draw === "canvas" ? `const board = document.getElementById('board'), ctx = board.getContext('2d')
  function cell(c, x, y, hue) { c.fillStyle = hue; ${glow ? "c.shadowColor = hue; c.shadowBlur = 16;" : ""} c.beginPath(); c.roundRect(x * SIZE + 1, y * SIZE + 1, SIZE - 2, SIZE - 2, 5); c.fill(); c.shadowBlur = 0; c.fillStyle = 'rgba(255,255,255,.25)'; c.fillRect(x * SIZE + 4, y * SIZE + 4, SIZE - 8, 4) }
  function paint() {
    ctx.clearRect(0, 0, board.width, board.height)
    ctx.strokeStyle = 'rgba(255,255,255,.06)'
    for (let x = 0; x <= COLS; x++) { ctx.beginPath(); ctx.moveTo(x * SIZE, 0); ctx.lineTo(x * SIZE, 560); ctx.stroke() }
    for (let y = 0; y <= ROWS; y++) { ctx.beginPath(); ctx.moveTo(0, y * SIZE); ctx.lineTo(280, y * SIZE); ctx.stroke() }
    grid.forEach((row, y) => row.forEach((k, x) => { if (k) cell(ctx, x, y, HUES[k]) }))
    piece.shape.forEach((row, r) => row.forEach((v, c) => { if (v) cell(ctx, piece.x + c, piece.y + r, HUES[piece.k]) }))
  }` : `const cells = document.getElementById('cells')
  for (let i = 0; i < ROWS * COLS; i++) cells.append(document.createElement('i'))
  function paint() {
    const now = grid.map((row) => [...row])
    piece.shape.forEach((row, r) => row.forEach((v, c) => { if (v && now[piece.y + r]) now[piece.y + r][piece.x + c] = piece.k }))
    now.flat().forEach((k, i) => { const el = cells.children[i]; el.className = k ? 'on' : ''; el.style.background = k ? HUES[k] : ''; el.style.color = k ? HUES[k] : '' })
  }`}
  const small = document.getElementById('next').getContext('2d')
  function coming() { small.clearRect(0, 0, 112, 84); next.shape.forEach((row, r) => row.forEach((v, c) => { if (v) { small.fillStyle = HUES[next.k]; small.fillRect(c * 24 + 8, r * 24 + 14, 22, 22) } })) }
  ${behind === "stars" ? `const sky = document.getElementById('sky'), sc = sky.getContext('2d'), stars = Array.from({ length: 420 }, () => ({ x: Math.random(), y: Math.random(), s: Math.random() * 2 + .4, v: Math.random() * .0008 + .0002 }))
  const fit = () => { sky.width = innerWidth; sky.height = innerHeight }
  addEventListener('resize', fit); fit()
  function heavens() { sc.fillStyle = 'rgba(0,0,0,.25)'; sc.fillRect(0, 0, sky.width, sky.height); sc.fillStyle = '${ink}'; for (const s of stars) { s.y = (s.y + s.v) % 1; sc.globalAlpha = .4 + .6 * Math.sin(s.x * 90 + s.y * 40) ** 2; sc.beginPath(); sc.arc(s.x * sky.width, s.y * sky.height, s.s, 0, 7); sc.fill() } sc.globalAlpha = 1 }` : ""}
  function frame(t) {
    wait += t - last; last = t
    if (wait > 420) { wait = 0; step(); if (Math.random() < .5) { const d = Math.random() < .5 ? -1 : 1; if (!hits(piece, d)) piece.x += d } }
    ${busy ? `const end = performance.now() + ${busy}; while (performance.now() < end) Math.sqrt(Math.random())` : ""}
    ${behind === "stars" ? "heavens();" : ""} paint(); coming(); requestAnimationFrame(frame)
  }
  document.getElementById('again').addEventListener('click', reset)
  reset(); requestAnimationFrame(frame)
</script>
</body>
</html>`
/** `heavy`: the fifth does 160 ms of work in every frame, so its thread has no time for anything else. */
export const games = (heavy = false): string[] => WAYS.map((w, i) => page(heavy && i === 4 ? { ...w, busy: 160 } : w))
