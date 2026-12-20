// Browser version of the trained network and the design optimizer (see src/footprint/optimize.py).
// Weights and scaler statistics are loaded from model.json, written by scripts/export_model.py.
(function (root) {
  "use strict";

  const relu = (v) => (v > 0 ? v : 0);

  class Engine {
    constructor(m) {
      this.m = m;
      this.L = m.layers.map((l) => ({ W: l.W, b: l.b, nin: l.W[0].length, nout: l.W.length }));
      this.heights = Object.keys(m.shapes).map(Number).sort((a, b) => a - b);
      this.orientCode = {};
      for (const [k, v] of Object.entries(m.orientations)) this.orientCode[v] = +k;
      this.layoutCode = {};
      for (const [k, v] of Object.entries(m.layouts)) this.layoutCode[v] = +k;
    }

    shape(h) { return this.m.shapes[(+h).toFixed(1)]; }
    cRange(h) { const s = this.shape(h); return [s.c[0], s.c[s.c.length - 1]]; }

    // areas interpolated between the real shapes of this height, plus their slopes d/dc
    areas(c, h) {
      const s = this.shape(h), n = s.c.length;
      const x = Math.min(Math.max(c, s.c[0]), s.c[n - 1]);
      let i = 1;
      while (i < n - 1 && s.c[i] < x) i++;
      const t = (x - s.c[i - 1]) / (s.c[i] - s.c[i - 1]);
      const inside = c >= s.c[0] && c <= s.c[n - 1] ? 1 : 0;
      const lerp = (a) => a[i - 1] + (a[i] - a[i - 1]) * t;
      const slope = (a) => inside * (a[i] - a[i - 1]) / (s.c[i] - s.c[i - 1]);
      return { A: lerp(s.A), W: lerp(s.W), R: lerp(s.R), dA: slope(s.A), dW: slope(s.W), dR: slope(s.R) };
    }

    // forward pass; keeps the pre-activations for backward()
    forward(feats) {
      const { x_mean, x_std } = this.m;
      let a = feats.map((v, k) => (v - x_mean[k]) / x_std[k]);
      const acts = [a], pre = [];
      this.L.forEach((l, li) => {
        const z = new Array(l.nout);
        for (let o = 0; o < l.nout; o++) {
          let sum = l.b[o];
          for (let k = 0; k < l.nin; k++) sum += l.W[o][k] * a[k];
          z[o] = sum;
        }
        pre.push(z);
        a = li < this.L.length - 1 ? z.map(relu) : z;
        acts.push(a);
      });
      const { y_mean, y_std } = this.m;
      return { heat: a[0] * y_std[0] + y_mean[0], cool: a[1] * y_std[1] + y_mean[1], acts, pre };
    }

    // gradient of (w_h*heat + w_c*cool) with respect to the raw input features
    backward(fw, wh, wc) {
      const { y_std, x_std } = this.m;
      let g = [wh * y_std[0], wc * y_std[1]];
      for (let li = this.L.length - 1; li >= 0; li--) {
        const l = this.L[li];
        if (li < this.L.length - 1) g = g.map((v, o) => (fw.pre[li][o] > 0 ? v : 0));  // ReLU
        const gin = new Array(l.nin).fill(0);
        for (let o = 0; o < l.nout; o++) {
          for (let k = 0; k < l.nin; k++) gin[k] += l.W[o][k] * g[o];
        }
        g = gin;
      }
      return g.map((v, k) => v / x_std[k]);
    }

    features(c, g, h, o, d) {
      const ar = this.areas(c, h);
      return { feats: [c, ar.A, ar.W, ar.R, h, o, g, d], ar };
    }

    costK(W, R, g) {
      const u = this.m.unit_costs, glass = g * this.m.floor_area;
      return (u.opaque_wall * (W - glass) + u.glazing * glass + u.roof * R + u.foundation * R) / 1000;
    }

    // everything the UI shows for one design
    describe(d, cons) {
      const h = +d.height, [lo, hi] = this.cRange(h);
      const c = Math.min(Math.max(d.compactness, lo), hi), g = Math.min(Math.max(d.glazing, 0), this.m.glazing_max);
      const o = this.orientCode[d.orientation], lay = this.layoutCode[d.glazing_layout];
      const { feats, ar } = this.features(c, g, h, o, lay);
      const fw = this.forward(feats);
      const cost = this.costK(ar.W, ar.R, g);
      const violations = {
        cost: relu(cost / cons.budget_k - 1),
        footprint: relu(ar.R / cons.max_footprint - 1),
        daylight: relu((cons.min_glazing - g) / this.m.glazing_max),
      };
      const [length, width] = boxDims(ar.W, ar.R, h);
      return {
        height: h, compactness: c, glazing: g, orientation: d.orientation, glazing_layout: d.glazing_layout,
        heating: fw.heat, cooling: fw.cool, energy: cons.w_heat * fw.heat + cons.w_cool * fw.cool,
        total_load: fw.heat + fw.cool, cost_k: cost, footprint: ar.R,
        surface_area: ar.A, wall_area: ar.W, roof_area: ar.R, length, width,
        violations, feasible: Math.max(violations.cost, violations.footprint, violations.daylight) <= 2e-3,
      };
    }

    // gradient of total load (heating + cooling) with respect to compactness and glazing
    sensitivity(d) {
      const h = +d.height, o = this.orientCode[d.orientation], lay = this.layoutCode[d.glazing_layout];
      const { feats, ar } = this.features(d.compactness, d.glazing, h, o, lay);
      const gx = this.backward(this.forward(feats), 1, 1);
      return { dCompactness: gx[0] + gx[1] * ar.dA + gx[2] * ar.dW + gx[3] * ar.dR, dGlazing: gx[6] };
    }

    // loss and its gradient with respect to (c, g) for one design
    lossGrad(c, g, h, o, lay, cons, lam) {
      const { feats, ar } = this.features(c, g, h, o, lay);
      const fw = this.forward(feats);
      const gx = this.backward(fw, cons.w_heat, cons.w_cool);
      let dc = gx[0] + gx[1] * ar.dA + gx[2] * ar.dW + gx[3] * ar.dR, dg = gx[6];
      const energy = cons.w_heat * fw.heat + cons.w_cool * fw.cool;
      const u = this.m.unit_costs, FA = this.m.floor_area, GM = this.m.glazing_max;
      const cost = this.costK(ar.W, ar.R, g);
      const vc = relu(cost / cons.budget_k - 1), vf = relu(ar.R / cons.max_footprint - 1), vd = relu((cons.min_glazing - g) / GM);
      if (vc > 0) {
        dc += 2 * lam * vc * ((u.opaque_wall * ar.dW + (u.roof + u.foundation) * ar.dR) / 1000) / cons.budget_k;
        dg += 2 * lam * vc * (((u.glazing - u.opaque_wall) * FA) / 1000) / cons.budget_k;
      }
      if (vf > 0) dc += 2 * lam * vf * ar.dR / cons.max_footprint;
      if (vd > 0) dg += 2 * lam * vd * (-1 / GM);
      return { loss: energy + lam * (vc * vc + vf * vf + vd * vd), energy, dc, dg, viol: Math.max(vc, vf, vd), heat: fw.heat, cool: fw.cool };
    }

    // Adam on (compactness, glazing) for every combination of height, orientation and layout,
    // from several starting points each. Same settings as the Python optimizer.
    async optimize(cons, opts = {}) {
      const iters = opts.iters ?? 600, lr0 = opts.lr ?? 0.02, decay = opts.lrDecay ?? 0.995;
      const lamStart = 1e2, lamEnd = 1e5, starts = opts.starts ?? 7, tol = 2e-3;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8, GM = this.m.glazing_max;
      const runs = [];
      const orients = Object.keys(this.m.orientations).map(Number);
      const layouts = Object.keys(this.m.layouts).map(Number);
      for (const h of this.heights) {
        const [lo, hi] = this.cRange(h);
        for (const o of orients) {
          for (const lay of layouts) {
            for (let s = 0; s < starts; s++) {
              const u = [0.05 + 0.9 * s / (starts - 1), 0.5];
              runs.push({ h, o, lay, lo, hi, u, m: [0, 0], v: [0, 0], path: [] });
            }
          }
        }
      }
      const t0 = performance.now();
      for (let t = 0; t < iters; t++) {
        const lam = lamStart * Math.pow(lamEnd / lamStart, t / (iters - 1)), lr = lr0 * Math.pow(decay, t);
        const bc1 = 1 - Math.pow(b1, t + 1), bc2 = 1 - Math.pow(b2, t + 1);
        for (const r of runs) {
          const c = r.lo + (r.hi - r.lo) * r.u[0], g = GM * r.u[1];
          const e = this.lossGrad(c, g, r.h, r.o, r.lay, cons, lam);
          r.path.push([c, g, e.energy, e.loss]);
          const grad = [e.dc * (r.hi - r.lo), e.dg * GM];
          for (let k = 0; k < 2; k++) {
            r.m[k] = b1 * r.m[k] + (1 - b1) * grad[k];
            r.v[k] = b2 * r.v[k] + (1 - b2) * grad[k] * grad[k];
            r.u[k] -= (lr / bc1) * r.m[k] / (Math.sqrt(r.v[k]) / Math.sqrt(bc2) + eps);
            r.u[k] = Math.min(1, Math.max(0, r.u[k]));
          }
        }
        if (opts.onProgress && t % 25 === 0) {
          opts.onProgress(t / iters);
          await new Promise((res) => setTimeout(res, 0));  // let the page repaint
        }
      }
      const table = runs.map((r, i) => {
        // snap to the nearest real shape, since the model is only validated on those (notebook 04)
        const c0 = r.lo + (r.hi - r.lo) * r.u[0];
        const c = nearest(this.shape(r.h).c, c0), g = GM * r.u[1];
        const e = this.lossGrad(c, g, r.h, r.o, r.lay, cons, 0);
        return {
          run: i, height: r.h, orientation: this.m.orientations[r.o], glazing_layout: this.m.layouts[r.lay],
          compactness: c, glazing: g, energy: e.energy, feasible: e.viol <= tol,
        };
      });
      const ok = table.filter((r) => r.feasible).sort((a, b) => a.energy - b.energy);
      const seconds = (performance.now() - t0) / 1000;
      if (!ok.length) return { ok: false, message: "No design satisfies these constraints. Try a larger budget or site." };
      const b = ok[0], path = runs[b.run].path;
      const best = this.describe(b, cons);
      const seen = new Set([`${b.height}|${b.orientation}|${b.glazing_layout}`]), alternatives = [];
      for (const r of ok) {
        const key = `${r.height}|${r.orientation}|${r.glazing_layout}`;
        if (seen.has(key)) continue;
        seen.add(key);
        alternatives.push(this.describe(r, cons));
        if (alternatives.length === 3) break;
      }
      return {
        ok: true, best, alternatives,
        path: logSteps(iters, 60).map((k) => ({
          iter: k + 1, compactness: path[k][0], glazing: path[k][1], energy: path[k][2], loss: path[k][3],
        })),
        stats: { runs: runs.length, iterations: iters, seconds: +seconds.toFixed(2), feasible_runs: ok.length },
      };
    }
  }

  function nearest(values, x) {
    return values.reduce((best, v) => (Math.abs(v - x) < Math.abs(best - x) ? v : best), values[0]);
  }

  // about n step indices spaced evenly on a log scale, so the animation shows the early steps in detail
  function logSteps(iters, n) {
    const idx = new Set([iters - 1]);
    for (let k = 0; k < n; k++) idx.add(Math.round(Math.pow(iters, k / (n - 1))) - 1);
    return [...idx].sort((a, b) => a - b);
  }

  // approximate the shape as a box with footprint R and wall area W, for drawing only
  function boxDims(W, R, h) {
    const s = W / (2 * h), disc = Math.max(s * s - 4 * R, 0);
    const a = (s + Math.sqrt(disc)) / 2, b = a > 0 ? R / a : Math.sqrt(R);
    return [+a.toFixed(3), +b.toFixed(3)];
  }

  root.FootprintEngine = Engine;
  if (typeof module !== "undefined") module.exports = Engine;
})(typeof window !== "undefined" ? window : globalThis);
