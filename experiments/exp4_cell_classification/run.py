"""
Exp4: geolocation as CLASSIFICATION. The training photos are grouped into
~CELL_M meter map cells; EfficientNet-B0 (ImageNet) is fine-tuned to predict
the cell (cross-entropy, label smoothing). The prediction is the
probability-weighted mean of the top-5 cells' photo centroids.

Exp5 (same run, saved to ../exp5_finetuned_knn): the fine-tuned network is
reused as a feature extractor for kNN retrieval. Fine-tuning on "which place
is this" should make the features more about location than ImageNet features.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torchvision import models
from common import run_cv, train_loop, batched, knn, cell_ids

EPOCHS, LR, CELL_M = 15, 5e-4, 20.0
HERE = Path(__file__).parent
_feats = []
_cache = {}  # fold's val inputs -> (cls_pred, knn_pred), to score both methods from one training


def build(n_classes):
    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, n_classes))
    return net


def train_and_predict(x_tr, y_tr, x_va):
    key = (x_va.shape[0], float(x_va[0, 0, 0, 0]))
    if key in _cache:
        return _cache[key]
    cid = cell_ids(y_tr, CELL_M)
    uniq, label = np.unique(cid, return_inverse=True)
    centers = torch.stack([y_tr[torch.from_numpy(label == c)].mean(0) for c in range(len(uniq))])
    net = train_loop(build(len(uniq)), nn.CrossEntropyLoss(label_smoothing=0.1),
                     x_tr, torch.from_numpy(label), EPOCHS, LR)
    # classification prediction
    logits = batched(net, x_va)
    p, i = torch.softmax(logits, 1).topk(5, dim=1)
    cls_pred = ((p / p.sum(1, keepdim=True)).double().unsqueeze(-1) * centers[i]).sum(1)
    # fine-tuned features -> kNN
    feat = nn.Sequential(net.features, net.avgpool, nn.Flatten())
    embed = lambda x: feat(x) + feat(torch.flip(x, dims=[3]))
    f_va, f_tr = batched(embed, x_va), batched(embed, x_tr)
    knn_pred = knn(f_va, f_tr, y_tr, k=5, temp=0.02)
    _cache[key] = (cls_pred, knn_pred)
    _feats.append({"va": f_va, "tr": f_tr})  # for exp6 (re-ranking), in fold order
    return _cache[key]


if __name__ == "__main__":
    info = dict(epochs=EPOCHS, lr=LR, cell_m=CELL_M)
    run_cv("exp4 cell classification", lambda a, b, c: train_and_predict(a, b, c)[0], HERE, **info)
    run_cv("exp5 fine-tuned kNN", lambda a, b, c: train_and_predict(a, b, c)[1],
           HERE.parent / "exp5_finetuned_knn", k=5, temp=0.02, **info)
    torch.save(_feats, HERE.parent / ".cache_finetuned_feats.pt")
