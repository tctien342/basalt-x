// Made-up replies for the Comparison page: a story in words, a coffee shop's page and a pelican, each in several hands. `hand` picks one.
const pick = <T>(all: readonly T[], hand: number) => all[hand % all.length]

const TEXTS = [
  `## Vì sao trời xanh?

Hãy tưởng tượng ánh nắng là **một hộp bút màu** đủ bảy sắc. Khi nắng đi qua không khí, nó va vào những hạt li ti. Màu xanh rất hiếu động: chạm vào là nảy đi khắp nơi, nên nhìn đâu em cũng thấy xanh.

### Còn hoàng hôn?

Buổi chiều, nắng phải đi một đường **dài hơn nhiều**. Màu xanh nảy đi hết dọc đường, chỉ còn đỏ và cam tới được mắt em.

> Thử ở nhà: nhỏ vài giọt sữa vào cốc nước rồi soi đèn pin. Nhìn ngang thấy hơi xanh, nhìn thẳng vào đèn thấy cam.

| Lúc nào | Đường đi của nắng | Màu em thấy |
| --- | --- | --- |
| Trưa | ngắn | xanh |
| Hoàng hôn | dài | đỏ, cam |
`,
  `Em có biết ánh nắng tuy trông màu trắng nhưng thật ra gồm rất nhiều màu không?

1. Nắng gặp không khí, và không khí **tán** màu xanh mạnh nhất.
2. Màu xanh tỏa ra khắp bầu trời, nên trời xanh.
3. Chiều xuống, mặt trời ở thấp, nắng đi xa hơn, màu xanh rơi rụng hết giữa đường.
4. Màu đỏ đi thẳng và về đích.

Giống như em rải bi trong phòng khách: bi nhỏ văng tứ tung, bi to lăn thẳng tới cửa.

\`\`\`python
# tán xạ tỉ lệ với 1 / bước sóng mũ 4
xanh, do = 450, 700
print(round((do / xanh) ** 4, 1))  # xanh bị tán mạnh hơn 5.9 lần
\`\`\`
`,
  `Trời xanh vì không khí thích chơi với màu xanh hơn các màu khác.

Ánh nắng mang theo mọi màu của cầu vồng. Những hạt khí bé xíu bắt lấy màu xanh rồi ném đi mọi phía, vì thế cả bầu trời như được sơn xanh.

Khi hoàng hôn, mặt trời đứng thấp. Nắng phải băng qua một lớp không khí dày, màu xanh bị ném đi gần hết trước khi tới chỗ em. Còn lại là màu đỏ, màu cam, ấm như bếp lửa.

**Ví dụ trong nhà:** chiếc đèn ngủ có chụp giấy. Đứng gần thấy sáng trắng, đứng sau nhiều lớp giấy thì thấy vàng cam.
`,
]
const THOUGHTS = ["The reader is eight years old, so no wavelength and no formula in the main text. One picture from the home, under 150 words.\n\nMilk in water with a torch is easy to try and shows both colours. A small table may help to compare noon and evening.", "They want one example from the house. Marbles on a floor? The small ones scatter, the big ones roll on. That is close to the physics and easy to see.", ""]

const MENU = [["Cà phê sữa đá", "35.000"], ["Bạc xỉu", "39.000"], ["Cold brew cam sả", "55.000"], ["Trà atisô mật ong", "45.000"], ["Bánh mì bơ tỏi", "30.000"]]
const PAGES = [
  `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sương Sớm</title>
<style>
  :root { --kem: #f6efe4; --nau: #3b2a20; --cam: #c8683a; --reu: #5e6b4a; }
  * { box-sizing: border-box; margin: 0; }
  body { background: var(--kem); color: var(--nau); font: 18px/1.65 Georgia, "Times New Roman", serif; }
  nav { display: flex; justify-content: space-between; align-items: center; padding: 22px 6vw; font-size: 16px; }
  nav b { font-size: 24px; letter-spacing: -.02em; } nav a { color: inherit; margin-left: 28px; text-decoration: none; }
  .bia { position: relative; height: 460px; margin: 0 6vw; border-radius: 24px; overflow: hidden; background: linear-gradient(#f3c9a0, #eab089 38%, #9aa88a 39%, #5e6b4a); }
  .troi { position: absolute; left: 62%; top: 70px; width: 130px; height: 130px; border-radius: 50%; background: #fff3dc; box-shadow: 0 0 80px 20px #fff0d0; }
  .doi { position: absolute; bottom: -120px; width: 70%; height: 320px; border-radius: 50%; background: #7d8b66; } .doi.b { left: 45%; background: #4d5a3b; bottom: -160px; }
  .bia h1 { position: absolute; left: 48px; bottom: 40px; font-size: 76px; line-height: 1; color: #fffaf0; font-weight: 400; max-width: 9em; }
  main { display: grid; grid-template-columns: 1.1fr 1fr; gap: 64px; padding: 64px 6vw; }
  h2 { font-weight: 400; font-size: 34px; margin-bottom: 14px; }
  li { display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid #d9cbb5; list-style: none; } li span:nth-child(2) { margin-left: auto; color: var(--cam); font-variant-numeric: tabular-nums; }
  ul { padding: 0; } .gio { background: var(--nau); color: var(--kem); padding: 40px 6vw; display: flex; gap: 48px; flex-wrap: wrap; }
  @media (max-width: 700px) { main { grid-template-columns: 1fr; gap: 36px; padding: 40px 6vw; } .bia { height: 340px; } .bia h1 { font-size: 44px; left: 24px; bottom: 24px; } nav a { margin-left: 14px; font-size: 14px; } }
</style>
</head>
<body>
<nav><b>Sương Sớm</b><span><a href="#chuyen">Câu chuyện</a><a href="#menu">Thực đơn</a><a href="#gio">Giờ mở cửa</a></span></nav>
<header class="bia"><div class="troi"></div><div class="doi"></div><div class="doi b"></div><h1>Cà phê trên lưng đồi</h1></header>
<main>
  <section id="chuyen"><h2>Câu chuyện</h2><p>Quán nằm cuối con dốc Đặng Thái Thân, trong căn nhà gỗ của bà ngoại. Sáng nào sương cũng tràn vào hiên, và mùi cà phê rang đi trước cả tiếng gà.</p><br><p>Chúng tôi rang từng mẻ nhỏ, hạt arabica Cầu Đất, và pha chậm như thời gian ở đây.</p></section>
  <section id="menu"><h2>Thực đơn</h2><ul id="mon"></ul></section>
</main>
<footer class="gio" id="gio"><div><b>Thứ hai đến thứ sáu</b><br>6:30 đến 21:00</div><div><b>Cuối tuần</b><br>6:00 đến 22:30</div><div><b>Tìm chúng tôi</b><br>27 Đặng Thái Thân, Đà Lạt</div></footer>
<script>
  const mon = ${JSON.stringify(MENU)}
  document.getElementById("mon").innerHTML = mon.map(([ten, gia]) => "<li><span>" + ten + "</span><span>" + gia + "đ</span></li>").join("")
</script>
</body>
</html>`,
  `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mây Rang</title>
<style>
  * { margin: 0; box-sizing: border-box; }
  body { background: #14110f; color: #f2e9dc; font: 17px/1.6 "Segoe UI", system-ui, sans-serif; }
  .hero { display: grid; grid-template-columns: 1fr 1fr; min-height: 560px; align-items: center; padding: 0 7vw; gap: 5vw; background: radial-gradient(circle at 78% 45%, #5b3218, #14110f 62%); }
  .hero small { color: #e0a15e; font-size: 16px; } h1 { font-size: 84px; line-height: .95; letter-spacing: -.04em; margin: 14px 0 22px; }
  .hero p { max-width: 30em; color: #cbbca8; } button { margin-top: 28px; padding: 14px 26px; border: 0; border-radius: 99px; background: #e0a15e; color: #14110f; font: 600 16px inherit; cursor: pointer; }
  canvas { width: 100%; max-width: 460px; justify-self: center; }
  .o { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; padding: 56px 7vw; }
  .o div { border: 1px solid #3a2f26; border-radius: 16px; padding: 22px; transition: transform .3s; } .o div:hover { transform: translateY(-4px); }
  .o b { display: block; font-size: 19px; } .o i { font-style: normal; color: #e0a15e; }
  footer { display: flex; justify-content: space-between; gap: 24px; flex-wrap: wrap; padding: 28px 7vw 48px; color: #a8998a; border-top: 1px solid #2a221c; }
  @keyframes vao { from { opacity: 0; transform: translateY(16px); } } .hero > div > * { animation: vao .7s both; } h1 { animation-delay: .1s !important; }
  @media (max-width: 700px) { .hero { grid-template-columns: 1fr; padding: 48px 7vw; } h1 { font-size: 54px; } canvas { order: -1; max-width: 240px; } }
</style>
</head>
<body>
<section class="hero"><div><small>Rang mộc, Đà Lạt, từ 2016</small><h1>Mây<br>Rang</h1><p>Một quán nhỏ giữa rừng thông. Chúng tôi rang bằng tay mỗi sáng thứ ba, và mở cửa sổ để cả con hẻm cùng thơm.</p><button onclick="this.textContent='Hẹn bạn sáng mai'">Giữ một bàn</button></div><canvas id="tach" width="460" height="460"></canvas></section>
<section class="o" id="mon"></section>
<footer><span>Mở cửa 6:30 đến 21:30 mỗi ngày</span><span>Hẻm 12, đường Triệu Việt Vương</span></footer>
<script>
  const c = document.getElementById("tach").getContext("2d")
  let t = 0
  function ve() {
    c.clearRect(0, 0, 460, 460)
    c.fillStyle = "#f2e9dc"; c.beginPath(); c.arc(220, 250, 150, 0, 7); c.fill()
    c.lineWidth = 22; c.strokeStyle = "#f2e9dc"; c.beginPath(); c.arc(378, 250, 46, -1.4, 1.4); c.stroke()
    c.fillStyle = "#3a1f10"; c.beginPath(); c.arc(220, 250, 126, 0, 7); c.fill()
    c.strokeStyle = "#c98d54"; c.lineWidth = 9; c.lineCap = "round"
    for (let r = 20; r < 110; r += 24) { c.beginPath(); c.arc(220, 250, r, t + r / 40, t + r / 40 + 4.2); c.stroke() }
    t += .008; requestAnimationFrame(ve)
  }
  ve()
  document.getElementById("mon").innerHTML = ${JSON.stringify(MENU)}.map(([a, b]) => "<div><b>" + a + "</b><i>" + b + "đ</i></div>").join("")
</script>
</body>
</html>`,
  `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Tiệm cà phê Đà Lạt</title>
<style>
body{font-family:Arial,sans-serif;margin:0;color:#223}
header{background:linear-gradient(135deg,#2e7d6b,#8fc9a8);color:#fff;text-align:center;padding:90px 20px}
header h1{margin:0;font-size:48px}
.wrap{max-width:900px;margin:0 auto;padding:30px 20px}
table{width:100%;border-collapse:collapse}td,th{padding:12px;border-bottom:1px solid #dde;text-align:left}td:last-child{text-align:right;font-weight:bold}
form{display:flex;gap:10px;margin-top:20px;flex-wrap:wrap}input,select{padding:10px;border:1px solid #bbc;border-radius:6px;font-size:16px}
form button{padding:10px 20px;background:#2e7d6b;color:#fff;border:0;border-radius:6px;font-size:16px}
footer{background:#eef4f0;text-align:center;padding:24px}
</style>
</head>
<body>
<header><h1>Tiệm cà phê Đà Lạt</h1><p>Ấm áp giữa thành phố ngàn hoa</p></header>
<div class="wrap">
<h2>Về chúng tôi</h2>
<p>Quán được mở năm 2015 với mong muốn mang đến không gian yên tĩnh và những ly cà phê ngon từ hạt cà phê Cầu Đất.</p>
<h2>Thực đơn</h2>
<table><tr><th>Món</th><th></th></tr>${MENU.map(([a, b]) => `<tr><td>${a}</td><td>${b}đ</td></tr>`).join("\n")}</table>
<h2>Đặt bàn</h2>
<form><input value="Minh Anh"><select><option>2 người</option><option selected>4 người</option></select><button type="button">Đặt</button></form>
</div>
<footer>Mở cửa: 7:00 đến 22:00 hằng ngày</footer>
</body>
</html>`,
]
const SKIES = [["#cfe8f3", "#f7d9a8", "#2f6f8f"], ["#1d2440", "#f3a65a", "#6f86d6"], ["#f4efe4", "#d9583b", "#30463c"]]
const pelican = ([sky, warm, dark]: string[], whole: boolean, ground: boolean) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600" ${whole ? "" : 'role="img" '}>
  ${ground ? `<rect width="800" height="600" fill="${sky}"/>\n  <circle cx="640" cy="120" r="54" fill="${warm}"/>\n  <path d="M0 470 Q200 440 400 468 T800 460 V600 H0Z" fill="${dark}" opacity=".28"/>` : "<!-- no ground -->"}
  <g fill="none" stroke="${dark}" stroke-width="10" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="250" cy="430" r="92"/><circle cx="560" cy="430" r="92"/>
    <path d="M250 430 L340 290 L500 290 L560 430 M340 290 L400 430 L500 290 M400 430 H250 M500 290 L488 240 H530"/>
    <path d="M325 262 H372 M348 262 V290"/>
  </g>
  <g stroke="${dark}" stroke-width="2.5" opacity=".6">${Array.from({ length: 12 }, (_, i) => { const a = (i * Math.PI) / 6, x = Math.cos(a) * 88, y = Math.sin(a) * 88; return `<path d="M250 430 l${x.toFixed(1)} ${y.toFixed(1)} M560 430 l${x.toFixed(1)} ${y.toFixed(1)}"/>` }).join("")}</g>
  <path d="M300 250 C300 170 400 150 440 210 C470 250 420 300 360 290 C320 284 300 274 300 250Z" fill="#fbfaf6" stroke="${dark}" stroke-width="5"/>
  <path d="M322 236 C350 200 410 206 418 240 C390 268 344 268 322 236Z" fill="#e6e2d6" stroke="${dark}" stroke-width="4"/>
  <path d="M424 214 C450 190 436 140 460 116 C484 96 516 112 512 142 C508 168 470 168 462 196 C458 214 446 228 436 232Z" fill="#fbfaf6" stroke="${dark}" stroke-width="5"/>
  <path d="M506 126 L640 170 C600 214 530 200 500 158Z" fill="${warm}" stroke="${dark}" stroke-width="5" stroke-linejoin="round"/>
  <path d="M508 144 L640 170" stroke="${dark}" stroke-width="4"/>
  <circle cx="488" cy="130" r="6" fill="#111"/>
  <path d="M372 288 L398 360 L392 426 M350 288 L352 350 L404 446" fill="none" stroke="${warm}" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
</svg>`

export interface Made { thinking: string; text: string }
export function made(kind: "text" | "html" | "svg", hand: number): Made {
  if (kind === "text") return { thinking: pick(THOUGHTS, hand), text: pick(TEXTS, hand) }
  const thinking = hand % 3 === 2 ? "" : "One file, no outside parts. First the ground and the big shapes, then the details. Colours: few and warm."
  if (kind === "svg") return { thinking, text: `${hand === 1 ? "Here is the drawing:\n\n" : ""}\`\`\`svg\n${pelican(pick(SKIES, hand), hand % 2 === 0, hand !== 2)}\n\`\`\`` }
  const page = pick(PAGES, hand), bare = hand % 3 === 1
  return { thinking, text: bare ? page : `\`\`\`html\n${page}\n\`\`\`` }
}
