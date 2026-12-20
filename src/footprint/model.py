"""Step 1 (function), Step 2 (loss) and Step 3 (optimization) for the energy surrogate network."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import FEATURES, TARGETS, Standardizer

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


class EnergyNet(nn.Module):
    """Step 1: y_hat = f(x; theta). 8 design features in, [heating, cooling] load out."""

    def __init__(self, n_in=8, hidden=64, n_out=2, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def l2_penalty(model):
    """Sum of squared weights (biases excluded)."""
    return sum((p ** 2).sum() for n, p in model.named_parameters() if n.endswith("weight"))


def train(model, Xtr, Ytr, Xval, Yval, *, lr=1e-3, l2=1e-4, epochs=3000, batch=32,
          patience=150, lr_decay=0.999, seed=0, verbose=True):
    """Step 2 + Step 3.

    Loss  = MSE(y_hat, y) + l2 * sum(w^2)          (L2 regularization: only Step 2 changes)
    Optim = Adam (beta1=0.9, beta2=0.999, eps=1e-8) with exponential learning-rate decay
    Early stopping on validation MSE with `patience` epochs; best weights are restored.
    """
    torch.manual_seed(seed)
    Xtr, Ytr = torch.as_tensor(Xtr), torch.as_tensor(Ytr)
    Xval, Yval = torch.as_tensor(Xval), torch.as_tensor(Yval)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=lr_decay)
    mse = nn.MSELoss()
    hist = {"train": [], "val": [], "lr": []}
    best, best_state, wait = float("inf"), None, 0
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = mse(model(Xtr[idx]), Ytr[idx]) + l2 * l2_penalty(model)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            tr = mse(model(Xtr), Ytr).item()
            va = mse(model(Xval), Yval).item()
        hist["train"].append(tr)
        hist["val"].append(va)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if va < best - 1e-7:
            best, best_state, wait = va, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"early stop at epoch {ep + 1}; best val MSE {best:.5f} at epoch {ep + 1 - patience}")
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"])) + 1
    return model, hist


def save(model, x_scaler: Standardizer, y_scaler: Standardizer, name="energy_net"):
    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
    meta = {"features": FEATURES, "targets": TARGETS,
            "x_scaler": x_scaler.to_dict(), "y_scaler": y_scaler.to_dict()}
    (MODEL_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))


def load(name="energy_net"):
    meta = json.loads((MODEL_DIR / f"{name}.json").read_text())
    model = EnergyNet()
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", weights_only=True))
    model.eval()
    return model, Standardizer(**meta["x_scaler"]), Standardizer(**meta["y_scaler"])
