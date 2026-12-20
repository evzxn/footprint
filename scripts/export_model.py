"""Export the trained network + everything the browser engine needs to app/static/model.json,
plus reference outputs (scripts/parity_reference.json) that scripts/parity_test.mjs checks the
JavaScript engine against.

Run from the repo root:  python scripts/export_model.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from footprint import data, design, model as M, optimize as O  # noqa: E402

net, xs, ys = M.load()
layers = [m for m in net.net if isinstance(m, torch.nn.Linear)]
shapes = {}
for h, g in design.shape_table().groupby("overall_height"):
    shapes[f"{h:.1f}"] = {"c": g.relative_compactness.tolist(), "A": g.surface_area.tolist(),
                          "W": g.wall_area.tolist(), "R": g.roof_area.tolist()}
out = {
    "features": data.FEATURES, "targets": data.TARGETS,
    "x_mean": xs.mean.tolist(), "x_std": xs.std.tolist(), "y_mean": ys.mean.tolist(), "y_std": ys.std.tolist(),
    "layers": [{"W": l.weight.detach().numpy().round(7).tolist(), "b": l.bias.detach().numpy().round(7).tolist()} for l in layers],
    "shapes": shapes, "floor_area": design.FLOOR_AREA, "glazing_max": design.GLAZING_MAX,
    "unit_costs": design.UNIT_COST,
    "orientations": {str(k): v for k, v in design.ORIENTATIONS.items()},
    "layouts": {str(k): v for k, v in design.DISTRIBUTIONS.items()},
}
(ROOT / "app" / "static" / "model.json").write_text(json.dumps(out))

# reference outputs for the parity test
opt = O.DesignOptimizer(net, xs, ys)
df = data.load()
sample = df.sample(40, random_state=1)
with torch.no_grad():
    pred = opt.predict(torch.tensor(sample[data.FEATURES].values, dtype=torch.float32)).numpy()
scen = {"A": O.Constraints(), "B": O.Constraints(max_footprint=150),
        "C": O.Constraints(budget_k=270, max_footprint=150, min_glazing=0.25),
        "D": O.Constraints(budget_k=300, max_footprint=200, min_glazing=0.20),
        "E": O.Constraints(budget_k=275, min_glazing=0.15, w_cool=2.0)}
ref = {"predict": {"X": sample[data.FEATURES].values.tolist(), "Y": pred.tolist()}, "optimize": {}}
for k, c in scen.items():
    b = opt.run(c).design
    ref["optimize"][k] = {"constraints": c.__dict__, "energy": b["energy"], "height": b["height"],
                          "compactness": b["compactness"], "glazing": b["glazing"]}
(ROOT / "scripts" / "parity_reference.json").write_text(json.dumps(ref, indent=1))
print("wrote app/static/model.json and scripts/parity_reference.json")
