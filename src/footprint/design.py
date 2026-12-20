"""Turning a few design choices into the network's 8 input features, plus cost and footprint.

Every building in the dataset has the same volume (771.75 m³) and the same total floor area.
Its shape is fully described by relative compactness and height: surface, wall and roof area
follow from the shape. Areas for a compactness value between two real shapes are interpolated,
so the network never sees an impossible combination of areas.
"""
import numpy as np
import pandas as pd
import torch

from .data import load

FLOOR_AREA = 220.5      # m², identical for every building in the dataset
GLAZING_MAX = 0.40      # glazing area as a fraction of floor area (dataset range 0 - 0.40)
ORIENTATIONS = {2: "North", 3: "East", 4: "South", 5: "West"}
DISTRIBUTIONS = {1: "Uniform", 2: "Mostly north", 3: "Mostly east", 4: "Mostly south", 5: "Mostly west"}

# Illustrative unit costs (USD per m²), not real quotes.
UNIT_COST = {"opaque_wall": 450.0, "glazing": 900.0, "roof": 350.0, "foundation": 400.0}


def shape_table(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 12 base shapes: compactness, surface/wall/roof area, height."""
    df = load() if df is None else df
    cols = ["relative_compactness", "surface_area", "wall_area", "roof_area", "overall_height"]
    return df[cols].drop_duplicates().sort_values(["overall_height", "relative_compactness"]).reset_index(drop=True)


def _interp(x, xp, fp):
    """Differentiable piecewise-linear interpolation (torch), clamped to the end points."""
    x = x.clamp(xp[0], xp[-1])
    i = torch.searchsorted(xp, x.detach().contiguous()).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


class Geometry:
    """Height-specific lookup: compactness -> (surface, wall, roof) areas."""

    def __init__(self, shapes: pd.DataFrame | None = None):
        shapes = shape_table() if shapes is None else shapes
        self.groups = {}
        for h, g in shapes.groupby("overall_height"):
            t = lambda c: torch.tensor(g[c].values, dtype=torch.float32)
            self.groups[float(h)] = dict(c=t("relative_compactness"), A=t("surface_area"),
                                         W=t("wall_area"), R=t("roof_area"))

    def c_range(self, h):
        g = self.groups[float(h)]
        return float(g["c"][0]), float(g["c"][-1])

    def areas(self, c, h):
        g = self.groups[float(h)]
        return _interp(c, g["c"], g["A"]), _interp(c, g["c"], g["W"]), _interp(c, g["c"], g["R"])

    def features(self, c, g, h, orientation, distribution):
        """Assemble the network's 8 raw (unscaled) features. c and g may carry gradients."""
        A, W, R = self.areas(c, h)
        full = lambda v: torch.full_like(c, float(v)) if not torch.is_tensor(v) else v.to(c)
        return torch.stack([c, A, W, R, full(h), full(orientation), g, full(distribution)], dim=-1)


def cost_k(W, R, g):
    """Envelope + foundation cost in $k (illustrative unit costs above)."""
    glass = g * FLOOR_AREA
    total = (UNIT_COST["opaque_wall"] * (W - glass) + UNIT_COST["glazing"] * glass
             + UNIT_COST["roof"] * R + UNIT_COST["foundation"] * R)
    return total / 1000.0
