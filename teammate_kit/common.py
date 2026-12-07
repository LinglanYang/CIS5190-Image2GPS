"""Shared helpers used by recipe.py (data loading, map cells, folds, metric, weak augmentation)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from preprocess import prepare_data

DATA_DIR = "my_data"  # set by build_submission.py
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_cache = {}


def load_data():
    """(inputs float32 [N,3,224,224], targets float64 [N,2] degrees) for DATA_DIR."""
    if DATA_DIR not in _cache:
        x, y = prepare_data(DATA_DIR)
        _cache[DATA_DIR] = (x, y.double())
    return _cache[DATA_DIR]


def cell_ids(y: torch.Tensor, cell_m: float) -> np.ndarray:
    lat, lon = y[:, 0].numpy(), y[:, 1].numpy()
    cy = np.floor(lat * 111_320.0 / cell_m).astype(np.int64)
    cx = np.floor(lon * 111_320.0 * math.cos(math.radians(39.9515)) / cell_m).astype(np.int64)
    return cy * 1_000_003 + cx


def folds(y: torch.Tensor, n_folds: int = 5, cell_m: float = 15.0, seed: int = 0) -> np.ndarray:
    """Location-grouped folds: whole 15 m cells per fold, balanced by photo count."""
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
    """Weak augmentation (kept for recipe.py's 'weak' level)."""
    n = x.shape[0]
    s = float(np.random.uniform(0.6, 1.0))
    h = int(224 * math.sqrt(s))
    i, j = np.random.randint(0, 224 - h + 1, size=2)
    x = nn.functional.interpolate(x[:, :, i:i + h, j:j + h], size=(224, 224), mode="bilinear", align_corners=False)
    mean, std = IMAGE_MEAN.to(x.device), IMAGE_STD.to(x.device)
    px = x * std + mean
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    m = px.mean(dim=(1, 2, 3), keepdim=True)
    px = ((px - m) * c + m) * b
    return (px.clamp(0, 1) - mean) / std
