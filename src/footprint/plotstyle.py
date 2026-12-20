"""Shared matplotlib style so every figure in the notebooks matches."""
import matplotlib as mpl

INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e4e3dd"
HEAT = "#2a78d6"   # heating load (categorical slot 1)
COOL = "#eb6834"   # cooling load (categorical slot 2)
NEUTRAL = "#9a9990"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "legend.frameon": False,
        "lines.linewidth": 2,
    })
