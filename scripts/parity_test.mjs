// Checks the browser engine (app/static/engine.js) against the Python model and optimizer.
// Run from the repo root:  node scripts/parity_test.mjs
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const Engine = require("../app/static/engine.js");

const model = JSON.parse(readFileSync(new URL("../app/static/model.json", import.meta.url)));
const ref = JSON.parse(readFileSync(new URL("./parity_reference.json", import.meta.url)));
const eng = new Engine(model);

// 1. predictions on 40 real buildings
let worst = 0;
ref.predict.X.forEach((x, i) => {
  const fw = eng.forward(x);
  worst = Math.max(worst, Math.abs(fw.heat - ref.predict.Y[i][0]), Math.abs(fw.cool - ref.predict.Y[i][1]));
});
console.log(`predictions: largest difference from PyTorch ${worst.toExponential(2)} kWh/m²·yr`);

// 2. gradient check: backprop vs finite differences on compactness and glazing
const d = { height: 7, compactness: 0.8, glazing: 0.25, orientation: "South", glazing_layout: "Uniform" };
const s = eng.sensitivity(d), h = 1e-5;
const tot = (dd) => { const f = eng.features(dd.compactness, dd.glazing, 7, 4, 1).feats; const r = eng.forward(f); return r.heat + r.cool; };
const fdC = (tot({ ...d, compactness: d.compactness + h }) - tot({ ...d, compactness: d.compactness - h })) / (2 * h);
const fdG = (tot({ ...d, glazing: d.glazing + h }) - tot({ ...d, glazing: d.glazing - h })) / (2 * h);
console.log(`gradient: compactness ${s.dCompactness.toFixed(4)} vs finite diff ${fdC.toFixed(4)}; glazing ${s.dGlazing.toFixed(4)} vs ${fdG.toFixed(4)}`);

// 3. optimizer: same answers as the Python search
let maxGap = 0;
for (const [k, r] of Object.entries(ref.optimize)) {
  const res = await eng.optimize(r.constraints);
  const gap = Math.abs(res.best.energy - r.energy);
  maxGap = Math.max(maxGap, gap);
  console.log(`scenario ${k}: JS ${res.best.energy.toFixed(3)} (h ${res.best.height}, c ${res.best.compactness.toFixed(3)}, g ${res.best.glazing.toFixed(3)}) · Python ${r.energy.toFixed(3)} (h ${r.height}, c ${r.compactness.toFixed(3)}, g ${r.glazing.toFixed(3)}) · ${res.stats.seconds}s`);
}
// scenarios allow 0.1: the browser snaps each optimum to the nearest real shape (Python can stop at c=0.819 vs 0.82)
const ok = worst < 1e-3 && maxGap < 0.1 && Math.abs(s.dCompactness - fdC) < 1e-2 && Math.abs(s.dGlazing - fdG) < 1e-2;
console.log(ok ? "PASS" : "FAIL");
process.exit(ok ? 0 : 1);
