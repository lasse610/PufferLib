#!/usr/bin/env python3
"""Build a self-contained HTML viewer from drone_fpv_viz JSON dumps.
usage: make_viewer.py out.html in1.json [in2.json ...]"""
import json
import sys

out = sys.argv[1]
datasets = []
for path in sys.argv[2:]:
    with open(path) as f:
        d = json.load(f); d["seed"] = path.rsplit("_", 1)[-1].split(".")[0]; datasets.append(d)

HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FPV Sim Viewer</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--ink:#e6e8ee;--mute:#8b93a7;--line:#2a2f3a;
--gate:#3ddc84;--clut:#ff5d5d;--refl:#b48cff;--pred:#38c8ff;--true:#ffffff;--est:#ffb347;--fake:#ff9f1c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.4 system-ui,sans-serif}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:15px;margin:0 12px 0 0}
select,button,input{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font:inherit}
button{cursor:pointer}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:12px;padding:12px 16px}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px}
.card h2{font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--mute);margin:0 0 6px}
canvas{width:100%;display:block;background:#0b0d11;border-radius:6px}
.legend{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px;color:var(--mute);font-size:12px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
#info{font-family:ui-monospace,monospace;font-size:12px;white-space:pre;color:var(--ink);margin-top:6px}
#slider{flex:1;min-width:200px}
</style></head><body>
<header>
<h1>FPV Sim Viewer</h1>
<select id="ds"></select>
<select id="drone"></select>
<button id="play">▶ Play</button>
<select id="speed"><option value="1">1×</option><option value="0.25">¼×</option><option value="4">4×</option></select>
<input type="range" id="slider" min="0" max="0" value="0">
<button id="nextdiv">Next error &gt; 50 cm</button>
<label><input type="checkbox" id="showpred" checked> EKF prediction</label>
</header>
<div class="wrap">
 <div>
  <div class="card"><h2>Room: top-down (x right, y up)</h2><canvas id="top" width="700" height="600"></canvas>
   <div class="legend"><span><span class="sw" style="background:var(--gate)"></span>gate (arrow = fly-through direction, ★ = current target)</span>
   <span><span class="sw" style="background:var(--clut)"></span>wall clutter / lamp</span><span><span class="sw" style="background:var(--fake)"></span>fake gate</span>
   <span><span class="sw" style="background:var(--true)"></span>true drone + camera view</span><span><span class="sw" style="background:var(--est)"></span>EKF estimate</span></div></div>
  <div class="card" style="margin-top:12px"><h2>Room: side view (x right, z up)</h2><canvas id="side" width="700" height="260"></canvas></div>
 </div>
 <div>
  <div class="card"><h2>Onboard camera: detections vs EKF prediction</h2><canvas id="cam" width="800" height="600"></canvas>
   <div class="legend"><span><span class="sw" style="background:var(--gate)"></span>detected gate outline</span><span><span class="sw" style="background:var(--clut)"></span>detected clutter</span>
   <span><span class="sw" style="background:var(--refl)"></span>detected floor reflection</span><span><span class="sw" style="background:var(--pred)"></span>EKF-predicted gate (dashed)</span>
   <span>hollow dot = corner not detected</span></div>
   <div id="info"></div></div>
 </div>
</div>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
let D, ticks, idx = 0, playing = false, timer = null;
DATA.forEach((d, i) => { const o = document.createElement('option'); o.value = i; o.textContent = d.scenario + ' (track ' + d.seed + ')'; $('ds').appendChild(o); });
function loadDs() {
  D = DATA[+$('ds').value];
  const nd = Math.max(...D.ticks.map(t => t.d)) + 1;
  $('drone').innerHTML = '';
  for (let i = 0; i < nd; i++) { const o = document.createElement('option'); o.value = i; o.textContent = 'drone ' + i; $('drone').appendChild(o); }
  loadDrone();
}
function loadDrone() {
  const di = +$('drone').value;
  ticks = D.ticks.filter(t => t.d === di);
  $('slider').max = ticks.length - 1; idx = 0; $('slider').value = 0; draw();
}
function lastFrame(i) { for (let k = i; k >= 0 && k > i - 3; k--) if (ticks[k].det) return ticks[k]; return null; }

function drawTop() {
  const c = $('top'), g = c.getContext('2d'); const W = c.width, H = c.height;
  const [rx, ry] = D.room; const s = Math.min((W - 40) / rx, (H - 40) / ry);
  const X = x => W / 2 + x * s, Y = y => H / 2 - y * s;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#3a4150'; g.lineWidth = 2; g.strokeRect(X(-rx / 2), Y(ry / 2), rx * s, ry * s);
  g.strokeStyle = '#1d222b'; g.lineWidth = 1;
  for (let x = Math.ceil(-rx / 2); x <= rx / 2; x++) { g.beginPath(); g.moveTo(X(x), Y(-ry / 2)); g.lineTo(X(x), Y(ry / 2)); g.stroke(); }
  for (let y = Math.ceil(-ry / 2); y <= ry / 2; y++) { g.beginPath(); g.moveTo(X(-rx / 2), Y(y)); g.lineTo(X(rx / 2), Y(y)); g.stroke(); }
  const t = ticks[idx];
  D.clutter.forEach(o => { g.strokeStyle = o.kind === 'fake' ? getCss('--fake') : getCss('--clut'); g.lineWidth = o.kind === 'fake' ? 4 : 3;
    g.beginPath(); g.moveTo(X(o.c[0][0]), Y(o.c[0][1])); g.lineTo(X(o.c[1][0]), Y(o.c[1][1])); g.stroke(); });
  D.gates.forEach((gt, i) => {
    g.strokeStyle = getCss('--gate'); g.lineWidth = i === t.g ? 6 : 4;
    g.beginPath(); g.moveTo(X(gt.c[0][0]), Y(gt.c[0][1])); g.lineTo(X(gt.c[1][0]), Y(gt.c[1][1])); g.stroke();
    const ax = gt.p[0] + gt.n[0] * 0.45, ay = gt.p[1] + gt.n[1] * 0.45;
    g.lineWidth = 2; g.beginPath(); g.moveTo(X(gt.p[0]), Y(gt.p[1])); g.lineTo(X(ax), Y(ay)); g.stroke();
    g.fillStyle = getCss('--gate'); g.font = '13px system-ui'; g.fillText((i === t.g ? '★' : '') + i + ' z' + gt.p[2].toFixed(1), X(gt.p[0]) + 6, Y(gt.p[1]) - 6);
  });
  // trails (same episode, last 3 s)
  for (const [key, col] of [['p', '--true'], ['pe', '--est']]) {
    g.strokeStyle = getCss(col); g.globalAlpha = .6; g.lineWidth = 1.5; g.beginPath(); let started = false;
    for (let k = Math.max(0, idx - 300); k <= idx; k++) { if (ticks[k].ep > t.ep) { started = false; continue; }
      const p = ticks[k][key]; if (!started) { g.moveTo(X(p[0]), Y(p[1])); started = true; } else g.lineTo(X(p[0]), Y(p[1])); }
    g.stroke(); g.globalAlpha = 1;
  }
  // camera FOV wedge (120 deg) on true pose
  const yaw = t.rpy[2], fl = 1.2;
  g.fillStyle = 'rgba(255,255,255,0.08)'; g.beginPath(); g.moveTo(X(t.p[0]), Y(t.p[1]));
  g.lineTo(X(t.p[0] + fl * Math.cos(yaw + 1.047)), Y(t.p[1] + fl * Math.sin(yaw + 1.047)));
  g.lineTo(X(t.p[0] + fl * Math.cos(yaw - 1.047)), Y(t.p[1] + fl * Math.sin(yaw - 1.047))); g.closePath(); g.fill();
  dot(g, X(t.p[0]), Y(t.p[1]), 6, getCss('--true'));
  dot(g, X(t.pe[0]), Y(t.pe[1]), 5, getCss('--est'));
  g.strokeStyle = getCss('--est'); g.beginPath(); g.moveTo(X(t.pe[0]), Y(t.pe[1]));
  g.lineTo(X(t.pe[0] + 0.5 * Math.cos(t.rpye[2])), Y(t.pe[1] + 0.5 * Math.sin(t.rpye[2]))); g.stroke();
}
function drawSide() {
  const c = $('side'), g = c.getContext('2d'); const W = c.width, H = c.height;
  const [rx, , rz] = D.room; const s = Math.min((W - 40) / rx, (H - 30) / rz);
  const X = x => W / 2 + x * s, Z = z => H - 15 - z * s;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#3a4150'; g.lineWidth = 2; g.strokeRect(X(-rx / 2), Z(rz), rx * s, rz * s);
  const t = ticks[idx];
  const quad = (cs, col, w) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); cs.forEach((p, k) => k ? g.lineTo(X(p[0]), Z(p[2])) : g.moveTo(X(p[0]), Z(p[2]))); g.closePath(); g.stroke(); };
  D.clutter.forEach(o => quad(o.c, o.kind === 'fake' ? getCss('--fake') : getCss('--clut'), 2));
  D.gates.forEach((gt, i) => quad(gt.c, getCss('--gate'), i === t.g ? 3 : 2));
  dot(g, X(t.p[0]), Z(t.p[2]), 5, getCss('--true')); dot(g, X(t.pe[0]), Z(t.pe[2]), 4, getCss('--est'));
}
function drawCam() {
  const c = $('cam'), g = c.getContext('2d'); const W = c.width, H = c.height;
  const U = u => (u + 1) / 2 * W, V = v => (v + 1) / 2 * H;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#1d222b'; g.lineWidth = 1; g.beginPath(); g.moveTo(W / 2, 0); g.lineTo(W / 2, H); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke();
  const f = lastFrame(idx);
  if (!f) { g.fillStyle = '#8b93a7'; g.fillText('no frame (dropped or between frames)', 10, 20); return; }
  if ($('showpred').checked && f.pred) f.pred.forEach(p => {
    g.setLineDash([6, 5]); g.strokeStyle = p.refl ? 'rgba(180,140,255,.45)' : getCss('--pred'); g.lineWidth = 1.5;
    g.beginPath(); for (let k = 0; k < 4; k++) { const x = U(p.c[2 * k]), y = V(p.c[2 * k + 1]); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.closePath(); g.stroke();
    g.setLineDash([]); g.fillStyle = getCss('--pred'); g.font = '12px system-ui';
    g.fillText((p.refl ? 'refl ' : 'pred ') + p.g, U(p.c[0]) + 3, V(p.c[1]) - 4);
  });
  g.setLineDash([]);
  (f.det || []).forEach(q => {
    const col = q.tr >= 0 ? getCss('--gate') : q.tr === -2 ? getCss('--refl') : getCss('--clut');
    g.strokeStyle = col; g.lineWidth = 2.5; g.beginPath();
    for (let k = 0; k < 4; k++) { const x = U(q.c[2 * k]), y = V(q.c[2 * k + 1]); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.closePath(); g.stroke();
    for (let k = 0; k < 4; k++) { const x = U(q.c[2 * k]), y = V(q.c[2 * k + 1]);
      g.beginPath(); g.arc(x, y, 4, 0, 6.3); if (q.v[k]) { g.fillStyle = col; g.fill(); } else { g.strokeStyle = col; g.lineWidth = 1; g.stroke(); } }
    g.fillStyle = col; g.font = 'bold 13px system-ui';
    g.fillText(q.tr >= 0 ? 'gate ' + q.tr : q.tr === -2 ? 'reflection' : 'clutter', U(q.c[0]) + 4, V(q.c[1]) + 16);
  });
}
function dot(g, x, y, r, col) { g.fillStyle = col; g.beginPath(); g.arc(x, y, r, 0, 6.3); g.fill(); }
const cssCache = {}; function getCss(n) { return cssCache[n] || (cssCache[n] = getComputedStyle(document.documentElement).getPropertyValue(n).trim()); }
function draw() {
  const t = ticks[idx]; drawTop(); drawSide(); drawCam();
  const d2 = a => (a * 57.3).toFixed(1).padStart(6);
  $('info').textContent =
    `t=${(t.t / 100).toFixed(2)} s   episode step ${t.ep}   target gate ${t.g}\n` +
    `pos err ${(t.err * 100).toFixed(1)} cm   fused: ${t.fused_ok} gate, ${t.fused_bad} wrong gate, ${t.clut} clutter\n` +
    `true  rpy deg ${d2(t.rpy[0])} ${d2(t.rpy[1])} ${d2(t.rpy[2])}\n` +
    `est   rpy deg ${d2(t.rpye[0])} ${d2(t.rpye[1])} ${d2(t.rpye[2])}\n` +
    `true  pos ${t.p.map(v => v.toFixed(2)).join(' ')}\nest   pos ${t.pe.map(v => v.toFixed(2)).join(' ')}`;
}
$('ds').onchange = loadDs; $('drone').onchange = loadDrone;
$('slider').oninput = e => { idx = +e.target.value; draw(); };
$('showpred').onchange = draw;
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '❚❚ Pause' : '▶ Play';
  clearInterval(timer); if (playing) timer = setInterval(() => { idx = Math.min(ticks.length - 1, idx + Math.max(1, Math.round(+$('speed').value * 2))); $('slider').value = idx; draw(); if (idx >= ticks.length - 1) $('play').click(); }, 20); };
$('nextdiv').onclick = () => { for (let k = idx + 1; k < ticks.length; k++) if (ticks[k].err > 0.5) { idx = k; $('slider').value = k; draw(); return; } };
loadDs();
</script></body></html>
"""
with open(out, "w") as f:
    f.write(HTML.replace("__DATA__", json.dumps(datasets, separators=(",", ":"))))
print("wrote", out)
