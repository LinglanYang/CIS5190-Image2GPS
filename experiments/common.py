"""
Shared pieces for every experiment, so all methods are scored the same way:
- the same 1140 photos (preprocess.prepare_data, cached once to disk)
- the same 5 location-grouped folds (whole 15 m cells per fold, seed 0)
- the same metric: mean Haversine distance in meters
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess import prepare_data  # noqa: E402

CACHE = ROOT / "experiments" / ".cache_my_data.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_data():
    """(inputs float32 [N,3,224,224] normalized, targets float64 [N,2] degrees)."""
    if CACHE.exists():
        d = torch.load(CACHE)
        return d["x"].float(), d["y"]
    x, y = prepare_data(str(ROOT / "my_data"))
    y = y.double()
    torch.save({"x": x.half(), "y": y}, CACHE)
    return x, y


def cell_ids(y: torch.Tensor, cell_m: float) -> np.ndarray:
    lat, lon = y[:, 0].numpy(), y[:, 1].numpy()
    cy = np.floor(lat * 111_320.0 / cell_m).astype(np.int64)
    cx = np.floor(lon * 111_320.0 * math.cos(math.radians(39.9515)) / cell_m).astype(np.int64)
    return cy * 1_000_003 + cx


def folds(y: torch.Tensor, n_folds: int = 5, cell_m: float = 15.0, seed: int = 0) -> np.ndarray:
    cid = cell_ids(y, cell_m)
    keys = np.unique(cid)
    np.random.default_rng(seed).shuffle(keys)
    fold = np.zeros(len(y), dtype=int)
    sizes = np.zeros(n_folds, dtype=int)
    for k in keys:
        f = int(sizes.argmin())
        m = cid == k
        fold[m] = f
        sizes[f] += m.sum()
    return fold


def haversine_m(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000.0 * np.arcsin(np.sqrt(h))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Light train-time augmentation on a normalized batch (on device)."""
    n = x.shape[0]
    # random resized crop (scale 0.6-1), same box for the batch, then back to 224
    s = float(np.random.uniform(0.6, 1.0))
    h = int(224 * math.sqrt(s))
    i, j = np.random.randint(0, 224 - h + 1, size=2)
    x = nn.functional.interpolate(x[:, :, i:i + h, j:j + h], size=(224, 224), mode="bilinear", align_corners=False)
    # brightness / contrast jitter per image, done in pixel space
    mean, std = IMAGE_MEAN.to(x.device), IMAGE_STD.to(x.device)
    px = x * std + mean
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    m = px.mean(dim=(1, 2, 3), keepdim=True)
    px = ((px - m) * c + m) * b
    return (px.clamp(0, 1) - mean) / std


def run_cv(name: str, fit_predict, out_dir: Path, **info) -> dict:
    """fit_predict(x_tr, y_tr, x_va) -> predictions [n_va, 2] in degrees."""
    x, y = load_data()
    fold = folds(y)
    errs, per_fold, t0 = np.zeros(len(y)), [], time.time()
    for f in range(fold.max() + 1):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        torch.manual_seed(f)
        np.random.seed(f)
        pred = np.asarray(fit_predict(x[tr], y[tr], x[va]), dtype=np.float64)
        e = haversine_m(y[va].numpy(), pred)
        errs[va] = e
        per_fold.append(float(e.mean()))
        print(f"[{name}] fold {f}: {e.mean():.2f} m  ({time.time() - t0:.0f}s)", flush=True)
    res = {
        "method": name,
        "mean_m": float(np.mean(per_fold)),
        "std_m": float(np.std(per_fold)),
        "median_m": float(np.median(errs)),
        "within_25m": float((errs < 25).mean()),
        "per_fold_m": per_fold,
        "seconds": round(time.time() - t0),
        **info,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cv_result.json").write_text(json.dumps(res, indent=2))
    print(f"[{name}] 5-fold mean {res['mean_m']:.2f} ± {res['std_m']:.2f} m, median {res['median_m']:.2f} m")
    return res


def train_loop(net: nn.Module, loss_fn, x: torch.Tensor, t: torch.Tensor, epochs: int,
               lr: float, bs: int = 32, wd: float = 1e-4, aug: bool = True) -> nn.Module:
    """Generic AdamW + cosine LR loop. loss_fn(net_output, target_batch)."""
    net = net.to(DEVICE).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(x) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for s in range(0, len(x), bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:
                continue
            xb = x[idx].to(DEVICE)
            if aug:
                xb = augment(xb)
            loss = loss_fn(net(xb), t[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def batched(fn, x: torch.Tensor, bs: int = 64) -> torch.Tensor:
    return torch.cat([fn(x[i:i + bs].to(DEVICE)).float().cpu() for i in range(0, len(x), bs)])


def knn(q: torch.Tensor, db: torch.Tensor, db_y: torch.Tensor, k: int = 5, temp: float = 0.02) -> torch.Tensor:
    q, db = nn.functional.normalize(q, dim=1), nn.functional.normalize(db, dim=1)
    s, i = (q @ db.T).topk(min(k, len(db)), dim=1)
    w = torch.softmax(s / temp, dim=1).double()
    return (w.unsqueeze(-1) * db_y[i]).sum(1)
