"""
kNN retrieval for Image2GPS, evaluated with 5-fold cross-validation.

Each fold holds out 1/5 of the photos as validation; the other 4/5 is the
retrieval database. Folds are built from whole 15 m map cells, so the 8 angles
shot at one stop never sit in both the database and the validation fold.

Usage:
    python knn_cv.py --data my_data                  # compare backbones / k / temperature
    python knn_cv.py --data my_data --build resnet50 --k 5 --temp 0.05 --tta
        # builds model.pth from ALL photos with the chosen setting
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from preprocess import prepare_data

BACKBONES = {
    "resnet18": lambda: models.resnet18(weights=models.ResNet18_Weights.DEFAULT),
    "resnet50": lambda: models.resnet50(weights=models.ResNet50_Weights.DEFAULT),
    "efficientnet_b0": lambda: models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT),
    "efficientnet_b3": lambda: models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT),
    "convnext_tiny": lambda: models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT),
    "regnet_y_1_6gf": lambda: models.regnet_y_1_6gf(weights=models.RegNet_Y_1_6GF_Weights.DEFAULT),
    "swin_t": lambda: models.swin_t(weights=models.Swin_T_Weights.DEFAULT),
}


def make_backbone(name: str) -> nn.Module:
    net = BACKBONES[name]()
    if hasattr(net, "fc"):
        net.fc = nn.Identity()
    elif hasattr(net, "head"):
        net.head = nn.Identity()
    elif isinstance(net.classifier[-1], nn.Linear) and len(net.classifier) == 3:
        net.classifier[-1] = nn.Identity()  # convnext: keep its LayerNorm + Flatten
    else:
        net.classifier = nn.Identity()
    return net.eval()


@torch.no_grad()
def extract(net: nn.Module, inputs: torch.Tensor, device, tta: bool, bs: int = 64) -> torch.Tensor:
    net = net.to(device)
    out = []
    for i in range(0, len(inputs), bs):
        x = inputs[i : i + bs].to(device)
        f = net(x)
        if tta:
            f = f + net(torch.flip(x, dims=[3]))
        out.append(nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(out)


def haversine_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000.0 * np.arcsin(np.sqrt(h))


def knn_predict(q: torch.Tensor, db: torch.Tensor, db_xy: torch.Tensor, k: int, temp: float) -> torch.Tensor:
    sims = q @ db.T
    k = min(k, db.shape[0])
    top_s, top_i = sims.topk(k, dim=1)
    w = torch.softmax(top_s / temp, dim=1).double()
    return (w.unsqueeze(-1) * db_xy[top_i]).sum(1)


def cell_folds(targets: torch.Tensor, n_folds: int, cell_m: float, seed: int) -> np.ndarray:
    """Fold id per photo; whole 15 m cells go to one fold, folds balanced by photo count."""
    lat = targets[:, 0].double().numpy()
    lon = targets[:, 1].double().numpy()
    cy = np.floor(lat * 111_320.0 / cell_m).astype(int)
    cx = np.floor(lon * 111_320.0 * math.cos(math.radians(lat.mean())) / cell_m).astype(int)
    cells: dict = {}
    for i, key in enumerate(zip(cy, cx)):
        cells.setdefault(key, []).append(i)
    keys = list(cells)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    fold = np.zeros(len(targets), dtype=int)
    sizes = np.zeros(n_folds, dtype=int)
    for key in keys:  # each cell goes to the currently smallest fold
        f = int(sizes.argmin())
        fold[cells[key]] = f
        sizes[f] += len(cells[key])
    return fold


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="my_data")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cell-m", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random-folds", action="store_true",
                   help="Plain random folds (same-spot photos can leak across folds).")
    p.add_argument("--backbones", default="resnet18,resnet50,efficientnet_b0")
    p.add_argument("--build", default=None, help="Backbone name: build model.pth from all photos.")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--temp", type=float, default=0.05)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--output", default="model.pth")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    inputs, targets = prepare_data(args.data)
    xy = targets.double()
    print(f"{len(targets)} photos, device {device}")

    if args.build:
        net = make_backbone(args.build)
        feats = extract(net, inputs, device, args.tta)
        state = {f"backbone.{k}": v.cpu() for k, v in net.state_dict().items()}
        state["db_feats"] = feats.half()          # halves the file size, no accuracy change
        state["db_coords"] = xy                   # float64 keeps sub-meter precision
        state["knn_k"] = torch.tensor(args.k)
        state["knn_temp"] = torch.tensor(args.temp)
        state["knn_tta"] = torch.tensor(int(args.tta))
        torch.save(state, args.output)  # flat state_dict, keys match knn_submission/model.py
        mb = Path(args.output).stat().st_size / 1e6
        print(f"saved {args.output} ({mb:.1f} MB): {args.build}, k={args.k}, temp={args.temp}, tta={args.tta}")
        return

    if args.random_folds:
        fold = np.random.default_rng(args.seed).permutation(len(targets)) % args.folds
    else:
        fold = cell_folds(targets, args.folds, args.cell_m, args.seed)
    print("fold sizes:", np.bincount(fold).tolist())
    base = [haversine_m(xy[fold == f].numpy(), xy[fold != f].mean(0, keepdim=True).expand(int((fold == f).sum()), 2).numpy()).mean()
            for f in range(args.folds)]
    print(f"reference, always predict the mean location: {np.mean(base):.2f} m")
    ks = [1, 3, 5, 10, 20]
    temps = [0.01, 0.02, 0.05, 0.1, 1.0]
    results = []
    for name in args.backbones.split(","):
        net = make_backbone(name)
        for tta in (False, True):
            feats = extract(net, inputs, device, tta)
            for k in ks:
                for t in temps:
                    per_fold = []
                    for f in range(args.folds):
                        va, tr = fold == f, fold != f
                        pred = knn_predict(feats[va], feats[tr], xy[tr], k, t).numpy()
                        per_fold.append(haversine_m(xy[va].numpy(), pred).mean())
                    results.append((float(np.mean(per_fold)), float(np.std(per_fold)), name, tta, k, t))
            best = min(r for r in results if r[2] == name and r[3] == tta)
            print(f"{name:16s} tta={tta!s:5s} best: {best[0]:.2f} m (±{best[1]:.2f}) k={best[4]} temp={best[5]}")

    print("\nTop 10 settings (mean ± std of the 5 folds):")
    for m, s, name, tta, k, t in sorted(results)[:10]:
        print(f"  {m:6.2f} ± {s:5.2f} m  {name:16s} tta={tta!s:5s} k={k:<3d} temp={t}")


if __name__ == "__main__":
    main()
