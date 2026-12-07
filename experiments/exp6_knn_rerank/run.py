"""
Exp6: kNN + parameter-free graph re-ranking (a light stand-in for a GNN).
  qe   : query expansion - average the query with its top-m neighbors' features, search again
  geo  : geo-clustering - among the top-K neighbors, group those within R meters of each other,
         keep the group with the largest total similarity weight, average only that group
         (stops predictions landing halfway between two different buildings)
Run on both pretrained features (exp3) and fine-tuned features (exp5, saved by exp4).
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torchvision import models
from common import run_cv, batched, load_data, folds, DEVICE

HERE = Path(__file__).parent
M_LAT, M_LON = 111_320.0, 111_320.0 * np.cos(np.radians(39.9515))


def predict(q, db, db_y, k=10, temp=0.02, qe_m=0, geo_r=None):
    q, db = nn.functional.normalize(q, dim=1), nn.functional.normalize(db, dim=1)
    if qe_m:
        s, i = (q @ db.T).topk(qe_m, dim=1)
        q = nn.functional.normalize(q + (torch.softmax(s / temp, 1).unsqueeze(-1) * db[i]).sum(1), dim=1)
    s, i = (q @ db.T).topk(k, dim=1)
    w = torch.softmax(s / temp, dim=1).double()
    xy = db_y[i]  # [n, k, 2]
    if geo_r:
        dy = (xy[:, :, None, 0] - xy[:, None, :, 0]) * M_LAT
        dx = (xy[:, :, None, 1] - xy[:, None, :, 1]) * M_LON
        near = (dy ** 2 + dx ** 2).sqrt() <= geo_r              # [n, k, k]
        score = (near.double() * w[:, None, :]).sum(-1)         # weight of each neighbor's group
        best = score.argmax(1)
        mask = near[torch.arange(len(q)), best].double()
        w = w * mask
        w = w / w.sum(1, keepdim=True)
    return (w.unsqueeze(-1) * xy).sum(1)


SETTINGS = {
    "plain k5": dict(k=5),
    "qe m3 k5": dict(k=5, qe_m=3),
    "geo r20 k10": dict(k=10, geo_r=20.0),
    "geo r30 k10": dict(k=10, geo_r=30.0),
    "geo r30 k20": dict(k=20, geo_r=30.0),
    "qe m3 + geo r30 k10": dict(k=10, qe_m=3, geo_r=30.0),
}

if __name__ == "__main__":
    # features per fold: pretrained (computed here) and fine-tuned (from exp4)
    x, y = load_data()
    fold = folds(y)
    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    net.classifier = nn.Identity()
    net = net.to(DEVICE).eval()
    pre_all = batched(lambda b: net(b) + net(torch.flip(b, dims=[3])), x)
    sources = {"pretrained": None}
    ft_path = HERE.parent / ".cache_finetuned_feats.pt"
    if ft_path.exists():
        sources["finetuned"] = torch.load(ft_path)
    results = []
    for src, ft in sources.items():
        for name, kw in SETTINGS.items():
            it = iter(range(5))

            def fp(x_tr, y_tr, x_va, kw=kw, ft=ft):
                f = next(it)
                if ft is None:
                    va, tr = fold == f, fold != f
                    return predict(pre_all[va], pre_all[tr], y_tr, **kw)
                return predict(ft[f]["va"], ft[f]["tr"], y_tr, **kw)

            r = run_cv(f"exp6 {src} {name}", fp, HERE / src / name.replace(" ", "_"), source=src, **kw)
            results.append((r["mean_m"], r["std_m"], src, name))
    print("\nexp6 summary:")
    for m, s, src, name in sorted(results):
        print(f"  {m:6.2f} ± {s:5.2f} m  {src:10s} {name}")
