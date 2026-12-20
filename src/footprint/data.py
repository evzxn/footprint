"""Loading and splitting the UCI Energy Efficiency dataset (Tsanas & Xifara, 2012)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "energy_efficiency.csv"

FEATURES = [
    "relative_compactness",       # X1
    "surface_area",               # X2  (m²)
    "wall_area",                  # X3  (m²)
    "roof_area",                  # X4  (m²)
    "overall_height",             # X5  (m)
    "orientation",                # X6  (2=N, 3=E, 4=S, 5=W)
    "glazing_area",               # X7  (fraction of floor area)
    "glazing_area_distribution",  # X8  (0=none, 1=uniform, 2-5=mostly N/E/S/W)
]
TARGETS = ["heating_load", "cooling_load"]  # kWh/m² per year

SEED = 42


def load() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def split(df: pd.DataFrame, seed: int = SEED):
    """70% train / 15% validation / 15% test, fixed seed so every notebook sees the same split."""
    train, rest = train_test_split(df, test_size=0.30, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class Standardizer:
    """Zero-mean, unit-variance scaling fit on the training set only."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, a):
        a = np.asarray(a, dtype=np.float32)
        self.mean, self.std = a.mean(0), a.std(0) + 1e-8
        return self

    def transform(self, a):
        return (np.asarray(a, dtype=np.float32) - self.mean) / self.std

    def inverse(self, a):
        return np.asarray(a, dtype=np.float32) * self.std + self.mean

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}
