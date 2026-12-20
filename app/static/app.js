// Footprint web app. The model and the optimizer run in the browser (engine.js), so this works
// as a static site with no server.
const $ = (id) => document.getElementById(id);
const C = {
  y: "#A9DCFF", ink: "#FFFFFF", ink2: "#D6E5F7", muted: "#9DBDE3", bad: "#FF8F7A", face: "#1A4480",
  line: "rgba(255,255,255,0.28)", grid: "rgba(255,255,255,0.08)", grid2: "rgba(255,255,255,0.18)",
  back: "rgba(255,255,255,0.32)", floor: "rgba(255,255,255,0.45)",
};
const MONO = "IBM Plex Mono, ui-monospace, Menlo, monospace";

let meta = null;
const state = {
  height: 3.5, cIdx: 2, glazing: 0.25, orientation: "North", layout: "Uniform",
  budget: 330, footprint: 230, daylight: 0.10, wHeat: 1, wCool: 1,
};
let eng = null;
let last = null;          // last prediction
let baseline = null;      // total load before the latest optimization
let baselineOk = true;    // whether that design met every constraint
let animating = false;

// The shape slider snaps to the 12 real shapes (the model doesn't generalize between them,
// see notebook 04). Only the optimizer animation passes between them, through animC.
let animC = null;
const shapes = (h = state.height) => eng.shape(h).c;
function nearestIdx(c, h = state.height) {
  const n = shapes(h);
  let best = 0;
  n.forEach((v, i) => { if (Math.abs(v - c) < Math.abs(n[best] - c)) best = i; });
  return best;
}
const compactness = () => (animC !== null ? animC : shapes()[state.cIdx]);
const constraints = () => ({
  budget_k: state.budget, max_footprint: state.footprint, min_glazing: state.daylight,
  w_heat: state.wHeat, w_cool: state.wCool,
});
const currentDesign = () => ({
  height: state.height, compactness: compactness(), glazing: state.glazing,
  orientation: state.orientation, glazing_layout: state.layout,
});

function update() {
  try {
    last = eng.describe(currentDesign(), constraints());
    render();
    renderDrivers();
  } catch (e) {
    console.error(e);
    setStatus("err", "Model error");
  }
}

// Controls
function setStatus(cls, text) {
  const s = $("status");
  s.className = "status " + cls;
  s.lastChild.textContent = text;
}
function seg(id, onPick) {
  $(id).querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); onPick(b);
  }));
}
function setSeg(id, pred) { $(id).querySelectorAll("button").forEach((b) => b.classList.toggle("on", pred(b))); }

function syncInputs() {
  $("compactness").value = state.cIdx;
  $("glazing").value = state.glazing;
  $("orientation").value = state.orientation;
  $("layout").value = state.layout;
  setSeg("height", (b) => +b.dataset.v === state.height);
  labels();
}
function labels() {
  $("o-compactness").textContent = `${compactness().toFixed(2)} · ${state.cIdx + 1}/6`;
  $("g-warn").hidden = state.glazing >= 0.0995;
  $("o-glazing").textContent = `${Math.round(state.glazing * 100)}%`;
  $("o-budget").textContent = `$${state.budget}k`;
  $("o-footprint").textContent = `${state.footprint} m²`;
  $("o-daylight").textContent = `${Math.round(state.daylight * 100)}%`;
}
function onInput() {
  if (animating) return;
  labels();
  update();
}

function wire() {
  for (const o of meta.orientations) $("orientation").add(new Option(o, o));
  for (const l of meta.layouts) $("layout").add(new Option(l, l));
  seg("height", (b) => { state.height = +b.dataset.v; onInput(); });
  seg("climate", (b) => { state.wHeat = +b.dataset.h; state.wCool = +b.dataset.c; onInput(); });
  $("compactness").addEventListener("input", (e) => { state.cIdx = +e.target.value; onInput(); });
  $("glazing").addEventListener("input", (e) => { state.glazing = +e.target.value; onInput(); });
  $("orientation").addEventListener("change", (e) => { state.orientation = e.target.value; onInput(); });
  $("layout").addEventListener("change", (e) => { state.layout = e.target.value; onInput(); });
  $("budget").addEventListener("input", (e) => { state.budget = +e.target.value; onInput(); });
  $("footprint").addEventListener("input", (e) => { state.footprint = +e.target.value; onInput(); });
  $("daylight").addEventListener("input", (e) => { state.daylight = +e.target.value; onInput(); });
  $("optimize").addEventListener("click", optimize);
}

// Outputs
function meter(id, value, limit, scaleMax, text, bad) {
  const m = $(id);
  m.classList.toggle("bad", bad);
  m.querySelector("b").textContent = text;
  m.querySelector("i").style.width = `${Math.min(100, (value / scaleMax) * 100)}%`;
  m.querySelector("em").style.left = `${Math.min(100, (limit / scaleMax) * 100)}%`;
}
function render() {
  if (!last) return;
  $("total").textContent = last.total_load.toFixed(1);
  $("heat").textContent = last.heating.toFixed(1);
  $("cool").textContent = last.cooling.toFixed(1);
  const v = last.violations;
  meter("m-cost", last.cost_k, state.budget, state.budget * 1.25, `$${last.cost_k.toFixed(0)}k / $${state.budget}k`, v.cost > 2e-3);
  meter("m-fp", last.footprint, state.footprint, Math.max(state.footprint, last.footprint) * 1.2,
    `${last.footprint.toFixed(0)} / ${state.footprint} m²`, v.footprint > 2e-3);
  meter("m-day", last.glazing, state.daylight, 0.4, `${Math.round(last.glazing * 100)}% / min ${Math.round(state.daylight * 100)}%`, v.daylight > 2e-3);
  if (baseline && !animating) {
    const d = (last.total_load - baseline) / baseline * 100;
    $("delta").textContent = baselineOk
      ? `${d <= 0 ? "−" : "+"}${Math.abs(d).toFixed(0)}% vs your starting design`
      : "Meets every constraint · your starting design broke one";
  }
  const tot = last.heating + last.cooling;
  $("split-heat").style.flexGrow = last.heating / tot;
  $("split-cool").style.flexGrow = last.cooling / tot;
  const Lm = Math.max(last.length, last.width), Wm = Math.min(last.length, last.width);
  $("dims").innerHTML = `Plan ${Lm.toFixed(1)} × ${Wm.toFixed(1)} m · H ${state.height} m<br>` +
    `Footprint ${last.footprint.toFixed(0)} m² · ${state.height === 7 ? "2 stories" : "1 story"} · ${state.orientation}`;
}

// "What's driving the energy" panel
const fmt = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v) < 0.05 ? Math.abs(v).toFixed(2) : Math.abs(v).toFixed(1)}`;
function driverRow(label, delta, scale) {
  const w = scale > 0 ? Math.min(50, (Math.abs(delta) / scale) * 50) : 0;
  const side = delta >= 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`;
  return `<div class="drow"><span class="dl">${label}</span><span class="dbar"><i class="${delta >= 0 ? "up" : "down"}" style="${side}"></i><em></em></span><b class="${delta >= 0 ? "up" : "down"}">${fmt(delta)}</b></div>`;
}
function renderDrivers() {
  if (!last || !eng) return;
  const d = currentDesign();
  const cons = constraints(), base = last.total_load;
  const change = (edit) => eng.describe({ ...d, ...edit }, cons).total_load - base;

  // glazing: the network's gradient, the same one Adam follows
  const s = eng.sensitivity(d);
  const gStep = d.glazing + 0.01 <= 0.4 + 1e-9 ? 0.01 : -0.01;
  const local = [[`Glazing ${gStep > 0 ? "+" : "−"}1 pt`, s.dGlazing * gStep]];

  // what-ifs: change one choice and predict again
  const n = shapes(), j = state.cIdx < n.length - 1 ? state.cIdx + 1 : state.cIdx - 1;
  const other = state.height === 7 ? 3.5 : 7;
  const bestOf = (key, options) => options
    .filter((o) => o !== d[key])
    .map((o) => [o, change({ [key]: o })])
    .sort((a, b) => a[1] - b[1])[0];
  const [bo, dO] = bestOf("orientation", meta.orientations);
  const [bl, dL] = bestOf("glazing_layout", meta.layouts);
  const whatIf = [
    [j > state.cIdx ? "More compact shape" : "Less compact shape", change({ compactness: n[j] })],
    [other === 7 ? "2 stories" : "1 story", change({ height: other, compactness: shapes(other)[state.cIdx] })],
    [`Face ${bo}`, dO],
    [bl, dL],
  ];
  const sc1 = Math.max(...local.map((r) => Math.abs(r[1])));
  const sc2 = Math.max(...whatIf.map((r) => Math.abs(r[1])));
  $("drivers").innerHTML =
    `<div class="dgroup">Nudge a slider <span>network gradient</span></div>` + local.map((r) => driverRow(r[0], r[1], sc1)).join("") +
    `<div class="dgroup">Switch an option <span>re-predicted</span></div>` + whatIf.map((r) => driverRow(r[0], r[1], sc2)).join("");
}

// Optimizer
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
async function optimize() {
  const btn = $("optimize");
  btn.disabled = true;
  btn.textContent = "Searching…";
  setStatus("ok", "Adam running");
  baseline = last ? last.total_load : null;
  baselineOk = last ? last.feasible : true;
  const resetButton = () => { btn.disabled = false; btn.textContent = "Optimize design"; };
  let res;
  try {
    res = await eng.optimize(constraints(), {
      onProgress: (p) => { btn.textContent = `Searching… ${Math.round(p * 100)}%`; },
    });
  } catch (e) {
    console.error(e);
    setStatus("err", "Optimize failed");
    resetButton();
    return;
  }
  if (!res.ok) {
    $("runinfo").textContent = res.message;
    resetButton();
    return;
  }

  const b = res.best;
  $("runinfo").textContent = `Adam · ${res.stats.runs} runs × ${res.stats.iterations} iterations · ${res.stats.seconds}s · ${res.stats.feasible_runs} runs ended feasible`;
  // discrete choices jump to the winner, compactness and glazing animate along Adam's path
  state.height = b.height;
  state.orientation = b.orientation;
  state.layout = b.glazing_layout;
  const path = res.path, T = 2400, t0 = performance.now();
  animating = true;
  $("delta").textContent = "";
  $("result").classList.remove("hidden");
  $("alts").innerHTML = "";
  await new Promise((done) => {
    function step(now) {
      const p = ease(Math.min(1, Math.max(0, (now - t0) / T)));  // now can be slightly before t0
      const f = p * (path.length - 1), k = Math.floor(f), r = f - k;
      const a = path[k], z = path[Math.min(k + 1, path.length - 1)];
      animC = a.compactness + (z.compactness - a.compactness) * r;
      state.cIdx = nearestIdx(animC);
      state.glazing = a.glazing + (z.glazing - a.glazing) * r;
      syncInputs();
      update();
      $("iters").textContent = `iteration ${Math.round(a.iter + (z.iter - a.iter) * r)} / ${res.stats.iterations}`;
      drawSpark(path, f);
      if (p < 1) requestAnimationFrame(step); else done();
    }
    requestAnimationFrame(step);
  });
  animating = false;
  animC = null;
  state.cIdx = nearestIdx(b.compactness);
  state.glazing = b.glazing;
  syncInputs();
  update();

  const ul = $("alts");
  for (const a of res.alternatives) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${a.height === 7 ? "2" : "1"}-story · ${a.orientation} · ${a.glazing_layout} · ${Math.round(a.glazing * 100)}%</span><b>${a.total_load.toFixed(1)}</b>`;
    li.addEventListener("click", () => {
      state.height = a.height;
      state.orientation = a.orientation;
      state.layout = a.glazing_layout;
      state.cIdx = nearestIdx(a.compactness);
      state.glazing = a.glazing;
      syncInputs();
      update();
    });
    ul.appendChild(li);
  }
  resetButton();
  setStatus("ok", "Model ready · runs in your browser");
}

function drawSpark(path, upto) {
  const cv = $("spark"), dpr = devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const x = cv.getContext("2d"); x.scale(dpr, dpr);
  x.clearRect(0, 0, w, h);
  const vals = path.map((p) => p.loss).concat(path.map((p) => p.energy)).sort((a, b) => a - b);
  const lo = vals[0], hi = vals[Math.floor(vals.length * 0.97)];
  const X = (i) => 8 + (w - 16) * i / (path.length - 1);
  const Y = (v) => h - 10 - (h - 20) * (Math.min(v, hi) - lo) / (hi - lo || 1);
  for (const [key, col] of [["loss", C.muted], ["energy", C.y]]) {
    x.strokeStyle = col; x.lineWidth = 1.5; x.beginPath();
    for (let i = 0; i <= Math.min(upto, path.length - 1); i++) {
      const v = path[i][key];
      if (i === 0) x.moveTo(X(i), Y(v));
      else x.lineTo(X(i), Y(v));
    }
    x.stroke();
  }
}

// Building drawing (canvas)
const view = $("view"), ctx = view.getContext("2d");
let yaw = -0.7, dragging = false, lastX = 0, autoSpin = true, W = 0, H = 0;
const ELEV = 0.5, ce = Math.cos(ELEV), se = Math.sin(ELEV);
function resize() {
  const dpr = devicePixelRatio || 1; W = view.clientWidth; H = view.clientHeight;
  view.width = W * dpr; view.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
addEventListener("resize", resize);
view.addEventListener("pointerdown", (e) => { dragging = true; autoSpin = false; lastX = e.clientX; view.setPointerCapture(e.pointerId); });
view.addEventListener("pointermove", (e) => { if (dragging) { yaw += (e.clientX - lastX) * 0.008; lastX = e.clientX; } });
view.addEventListener("pointerup", () => { dragging = false; });

function proj(px, py, pz, s, cx, cy) {
  const ca = Math.cos(yaw), sa = Math.sin(yaw);
  const X = px * ca - py * sa, Yv = px * sa + py * ca;
  const D = 160, dz = Yv * ce - pz * se, f = D / (D + dz);
  return [cx + X * f * s, cy - (pz * ce + Yv * se) * f * s, dz];
}
function poly(pts) { ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]); ctx.closePath(); }
function line(a, b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }

const disp = { L: 20, Wd: 11, h: 3.5, g: 0.25, rot: 0, zoom: 30 };   // smoothed display values
const ROT = { North: 0, East: Math.PI / 2, South: Math.PI, West: -Math.PI / 2 };

function frame() {
  if (autoSpin && !dragging) yaw += 0.0015;
  if (last) {
    const k = 0.18;
    disp.L += (Math.max(last.length, last.width) - disp.L) * k;
    disp.Wd += (Math.min(last.length, last.width) - disp.Wd) * k;
    disp.h += (state.height - disp.h) * k;
    disp.g += (last.glazing - disp.g) * k;
    disp.zoom += (Math.max(disp.L * 1.15, disp.h * 3.2, 22) - disp.zoom) * 0.08;
    let dr = ROT[state.orientation] - disp.rot; dr = Math.atan2(Math.sin(dr), Math.cos(dr)); disp.rot += dr * k;
  }
  draw();
  requestAnimationFrame(frame);
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  const s = Math.min(W * 0.62, H * 0.9) / disp.zoom, cx = W / 2, cy = H * 0.6;
  const P = (x, y, z) => proj(x, y, z, s, cx, cy);
  // ground grid (3 m spacing)
  const G = Math.ceil(disp.zoom * 1.1 / 3) * 3;
  ctx.lineWidth = 1;
  for (let i = -G; i <= G; i += 3) {
    ctx.strokeStyle = i % 15 ? C.grid : C.grid2;
    line(P(i, -G, 0), P(i, G, 0)); line(P(-G, i, 0), P(G, i, 0));
  }
  // north arrow
  ctx.strokeStyle = C.ink2; ctx.fillStyle = C.ink2; ctx.lineWidth = 1;
  const n0 = P(-G * 0.85, -G * 0.55, 0), n1 = P(-G * 0.85, -G * 0.8, 0); line(n0, n1);
  ctx.beginPath(); ctx.arc(n0[0], n0[1], 2.5, 0, 7); ctx.fill();
  ctx.fillStyle = C.y; ctx.beginPath(); ctx.arc(n1[0], n1[1], 3, 0, 7); ctx.fill();
  ctx.fillStyle = C.ink2; ctx.font = `400 11px ${MONO}`; ctx.fillText("N", n1[0] + 8, n1[1] - 4);

  // building: a box L x Wd x h, rotated by orientation
  const L = disp.L / 2, Wd = disp.Wd / 2, h = disp.h, cr = Math.cos(disp.rot), sr = Math.sin(disp.rot);
  const B = (x, y, z) => P(x * cr - y * sr, x * sr + y * cr, z);

  // site footprint limit: the building's outline scaled to the allowed area
  const k = Math.sqrt(state.footprint / Math.max(1, disp.L * disp.Wd)), over = last && last.violations.footprint > 2e-3;
  ctx.setLineDash([6, 5]); ctx.strokeStyle = over ? C.bad : C.y; ctx.lineWidth = 1;
  ctx.fillStyle = over ? "rgba(255,143,122,0.10)" : "rgba(169,220,255,0.07)";
  poly([B(-L * k, -Wd * k, 0), B(L * k, -Wd * k, 0), B(L * k, Wd * k, 0), B(-L * k, Wd * k, 0)]); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
  const corners0 = [B(-L * k, -Wd * k, 0), B(L * k, -Wd * k, 0), B(L * k, Wd * k, 0), B(-L * k, Wd * k, 0)];
  const lab = corners0.reduce((a, b) => (b[0] > a[0] ? b : a));
  const siteText = over ? `Over site limit · ${state.footprint} m²` : `Site limit · ${state.footprint} m²`;
  const corners = [[-L, -Wd], [L, -Wd], [L, Wd], [-L, Wd]];
  // window share per face (face 0 = front, normal toward -y before rotation)
  const faceDir = (j) => { const a = disp.rot + [Math.PI, Math.PI / 2, 0, -Math.PI / 2][j]; return Math.atan2(Math.sin(a), Math.cos(a)); };
  const target = { "Mostly north": Math.PI, "Mostly east": Math.PI / 2, "Mostly south": 0, "Mostly west": -Math.PI / 2 }[state.layout];
  const share = [0, 1, 2, 3].map((j) => {
    if (target === undefined) return 0.25;
    const d = Math.abs(Math.atan2(Math.sin(faceDir(j) - target), Math.cos(faceDir(j) - target)));
    return d < Math.PI / 4 ? 0.55 : 0.15;
  });
  const centerDepth = B(0, 0, h / 2)[2];
  const faces = [0, 1, 2, 3].map((j) => {
    const a = corners[j], b = corners[(j + 1) % 4];
    const mid = B((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, h / 2);
    return { j, a, b, front: mid[2] < centerDepth, depth: mid[2] };
  }).sort((p, q) => q.depth - p.depth);
  const floors = Math.max(1, Math.round(h / 3.5));
  for (const f of faces) {
    const { a, b, front } = f;
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (front) { ctx.globalAlpha = 0.96; ctx.fillStyle = C.face; poly([B(...a, 0), B(...b, 0), B(...b, h), B(...a, h)]); ctx.fill(); }
    const bays = Math.max(2, Math.round(len / 3));
    const wf = Math.min(0.9, (disp.g / 0.4) * share[f.j] * 4 * 0.75);
    ctx.fillStyle = C.y;
    for (let fl = 0; fl < floors; fl++) {
      const za = fl * 3.5 + 0.9, zb = fl * 3.5 + 2.7;
      if (zb > h + 0.01) continue;
      for (let q = 0; q < bays; q++) {
        if (wf < 0.02) break;
        const ua = (q + 0.5 - wf / 2) / bays, ub = (q + 0.5 + wf / 2) / bays;
        const pa = [a[0] + (b[0] - a[0]) * ua, a[1] + (b[1] - a[1]) * ua], pb = [a[0] + (b[0] - a[0]) * ub, a[1] + (b[1] - a[1]) * ub];
        ctx.globalAlpha = front ? 0.62 : 0.14;
        poly([B(...pa, za), B(...pb, za), B(...pb, zb), B(...pa, zb)]); ctx.fill();
      }
    }
    ctx.globalAlpha = front ? 1 : 0.35;
    ctx.strokeStyle = front ? C.floor : C.line; ctx.lineWidth = 1;
    for (let fl = 1; fl < floors; fl++) line(B(...a, fl * 3.5), B(...b, fl * 3.5));
    ctx.strokeStyle = front ? C.ink : C.back; ctx.lineWidth = front ? 1.4 : 1;
    line(B(...a, 0), B(...a, h)); line(B(...a, h), B(...b, h)); line(B(...a, 0), B(...b, 0));
    ctx.globalAlpha = 1;
  }
  // roof outline on top
  ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; poly(corners.map((c) => B(c[0], c[1], h))); ctx.stroke();

  // dimension strings on the two visible faces + height, architectural style
  const OFF = Math.max(1.4, disp.zoom * 0.06);
  ctx.strokeStyle = C.muted; ctx.fillStyle = C.ink2; ctx.lineWidth = 1; ctx.font = `400 11px ${MONO}`; ctx.textAlign = "center";
  const tick = (p) => { ctx.beginPath(); ctx.moveTo(p[0] - 4, p[1] + 4); ctx.lineTo(p[0] + 4, p[1] - 4); ctx.stroke(); };
  const fronts = faces.filter((f) => f.front);
  for (const f of fronts) {
    const { a, b, j } = f, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, nl = Math.hypot(mx, my) || 1;
    const nx = mx / nl, ny = my / nl;
    const A0 = B(a[0] + nx * 0.4, a[1] + ny * 0.4, 0), A1 = B(a[0] + nx * (OFF + 0.5), a[1] + ny * (OFF + 0.5), 0);
    const B0 = B(b[0] + nx * 0.4, b[1] + ny * 0.4, 0), B1 = B(b[0] + nx * (OFF + 0.5), b[1] + ny * (OFF + 0.5), 0);
    const Da = B(a[0] + nx * OFF, a[1] + ny * OFF, 0), Db = B(b[0] + nx * OFF, b[1] + ny * OFF, 0);
    line(A0, A1); line(B0, B1); line(Da, Db); tick(Da); tick(Db);
    const lenm = j % 2 === 0 ? disp.L : disp.Wd;
    const T = B(mx + nx * (OFF + 2.2), my + ny * (OFF + 2.2), 0);
    ctx.fillText(`${lenm.toFixed(1)} m`, T[0], T[1] + 4);
  }
  if (fronts.length) {
    // height on the far end of the longest visible face, away from the other labels
    const nearest = corners.map((c) => [c, B(c[0], c[1], 0)]).reduce((p, q) => (q[1][2] < p[1][2] ? q : p))[0];
    const longF = fronts.reduce((p, q) => ((q.j % 2 === 0 ? disp.L : disp.Wd) > (p.j % 2 === 0 ? disp.L : disp.Wd) ? q : p));
    const near = (longF.a[0] === nearest[0] && longF.a[1] === nearest[1]) ? longF.b : longF.a;
    const nl = Math.hypot(near[0], near[1]) || 1, nx = near[0] / nl, ny = near[1] / nl;
    const H0 = B(near[0] + nx * OFF, near[1] + ny * OFF, 0), H1 = B(near[0] + nx * OFF, near[1] + ny * OFF, h);
    line(H0, H1); tick(H0); tick(H1);
    line(B(near[0] + nx * 0.4, near[1] + ny * 0.4, h), B(near[0] + nx * (OFF + 0.5), near[1] + ny * (OFF + 0.5), h));
    ctx.textAlign = H0[0] < cx ? "right" : "left";
    ctx.fillText(`${h.toFixed(1)} m`, (H0[0] + H1[0]) / 2 + (H0[0] < cx ? -10 : 10), (H0[1] + H1[1]) / 2 + 4);
  }
  // site-limit label last, so the building never covers it
  ctx.font = `400 11px ${MONO}`; ctx.textAlign = "left";
  const tw = ctx.measureText(siteText).width;
  ctx.fillStyle = "rgba(26,68,128,0.85)"; ctx.fillRect(lab[0] + 10, lab[1] - 9, tw + 8, 17);
  ctx.fillStyle = over ? C.bad : C.y; ctx.fillText(siteText, lab[0] + 14, lab[1] + 4);
}

// Start-up
(async function boot() {
  resize(); requestAnimationFrame(frame);
  try {
    const r = await fetch("model.json");
    if (!r.ok) throw new Error(r.status);
    eng = new FootprintEngine(await r.json());
    meta = { orientations: Object.values(eng.m.orientations), layouts: Object.values(eng.m.layouts) };
    setStatus("ok", "Model ready · runs in your browser");
  } catch (e) {
    console.error(e);
    setStatus("err", "Model failed to load");
    return;
  }
  wire();
  syncInputs();
  update();
})();
