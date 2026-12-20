"""Optional FastAPI server: serves the web app plus the Python model as an API.

Run from the repo root: uvicorn app.server:app --reload
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from footprint import design, model as M, optimize as O  # noqa: E402

net, xs, ys = M.load()
opt = O.DesignOptimizer(net, xs, ys)
ORIENT_CODE = {v: k for k, v in design.ORIENTATIONS.items()}
LAYOUT_CODE = {v: k for k, v in design.DISTRIBUTIONS.items()}

app = FastAPI(title="Footprint")
STATIC = Path(__file__).parent / "static"


class ConstraintsIn(BaseModel):
    budget_k: float = Field(330, ge=150, le=500)
    max_footprint: float = Field(230, ge=100, le=300)
    min_glazing: float = Field(0.10, ge=0, le=design.GLAZING_MAX)
    w_heat: float = Field(1.0, ge=0, le=5)
    w_cool: float = Field(1.0, ge=0, le=5)

    def to_cons(self):
        return O.Constraints(**self.model_dump())


class DesignIn(BaseModel):
    height: float = 3.5
    compactness: float = 0.70
    glazing: float = 0.25
    orientation: str = "North"
    glazing_layout: str = "Uniform"
    constraints: ConstraintsIn = ConstraintsIn()


def box_dims(W, R, h):
    """Approximate the shape as a box with footprint R and wall area W, for drawing only."""
    s = W / (2 * h)                     # a + b
    disc = max(s * s - 4 * R, 0.0)
    a = (s + disc ** 0.5) / 2
    b = R / a if a > 0 else R ** 0.5
    return round(a, 3), round(b, 3)


def describe(c, g, h, o, d, cons: O.Constraints):
    c_t, g_t = torch.tensor([float(c)]), torch.tensor([float(g)])
    with torch.no_grad():
        out = opt.evaluate(c_t, g_t, h, float(ORIENT_CODE[o]), float(LAYOUT_CODE[d]), cons)
        A, W, R = (float(v) for v in opt.geo.areas(c_t, h))
    viol = {k: float(v) for k, v in out["viol"].items()}
    length, width = box_dims(W, R, h)
    return {
        "height": h, "compactness": float(c), "glazing": float(g), "orientation": o, "glazing_layout": d,
        "heating": float(out["heat"]), "cooling": float(out["cool"]), "energy": float(out["energy"]),
        "total_load": float(out["heat"]) + float(out["cool"]),
        "cost_k": float(out["cost"]), "footprint": float(out["footprint"]),
        "surface_area": A, "wall_area": W, "roof_area": R, "length": length, "width": width,
        "violations": viol, "feasible": max(viol.values()) <= 2e-3,
    }


@app.get("/api/meta")
def meta():
    return {
        "heights": {str(h): opt.geo.c_range(h) for h in sorted(opt.geo.groups)},
        "glazing_max": design.GLAZING_MAX,
        "orientations": list(design.ORIENTATIONS.values()),
        "layouts": list(design.DISTRIBUTIONS.values()),
        "unit_costs": design.UNIT_COST,
        "defaults": ConstraintsIn().model_dump(),
    }


@app.post("/api/predict")
def predict(d: DesignIn):
    lo, hi = opt.geo.c_range(d.height)
    c = float(np.clip(d.compactness, lo, hi))
    g = float(np.clip(d.glazing, 0, design.GLAZING_MAX))
    return describe(c, g, d.height, d.orientation, d.glazing_layout, d.constraints.to_cons())


@app.post("/api/optimize")
def optimize(cin: ConstraintsIn):
    cons = cin.to_cons()
    t0 = time.time()
    res = opt.run(cons)
    elapsed = time.time() - t0
    if res.design is None:
        return {"ok": False, "message": "No design satisfies these constraints. Try a larger budget or site."}
    b, i = res.design, res.design["run"]
    best = describe(b["compactness"], b["glazing"], b["height"], b["orientation"], b["glazing_layout"], cons)
    # the winning run's path, thinned to ~60 frames for the animation
    steps = len(res.history["c"])
    idx = sorted(set(np.unique(np.geomspace(1, steps, 60).astype(int) - 1).tolist() + [steps - 1]))
    path = [{"iter": int(k + 1), "compactness": float(res.history["c"][k, i]), "glazing": float(res.history["g"][k, i]),
             "energy": float(res.history["energy"][k, i]), "loss": float(res.history["loss"][k, i])} for k in idx]
    seen, alts = {(b["height"], b["orientation"], b["glazing_layout"])}, []
    for r in sorted((r for r in res.table if r["feasible"]), key=lambda r: r["energy"]):
        key = (r["height"], r["orientation"], r["glazing_layout"])
        if key in seen:
            continue
        seen.add(key)
        alts.append(describe(r["compactness"], r["glazing"], r["height"], r["orientation"], r["glazing_layout"], cons))
        if len(alts) == 3:
            break
    return {"ok": True, "best": best, "path": path, "alternatives": alts,
            "stats": {"runs": len(res.table), "iterations": steps, "seconds": round(elapsed, 2),
                      "feasible_runs": sum(r["feasible"] for r in res.table)}}


# mounted last so the /api routes take priority
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
