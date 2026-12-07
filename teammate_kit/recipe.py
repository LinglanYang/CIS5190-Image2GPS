"""
Shared training recipe for exp7 / exp12 / exp13 / exp16.

One network = pretrained backbone body -> pooling (avg or GeM) -> embedding, with
  - a cell-classification head (20 m map cells, cross-entropy)          [always]
  - optional multi-similarity metric loss on the embedding (PK batches) [ms_w > 0]
  - optional regression head on normalized lat/lon                      [reg_w > 0]
Each fold is trained once and several prediction variants are scored from it
(cell classification, kNN with different k, regression, kNN/regression fusion).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from common import DEVICE, IMAGE_MEAN, IMAGE_STD, augment as weak_augment, cell_ids, folds, haversine_m, load_data

CELL_M = 20.0

# Workaround for a PyTorch-on-MPS backward bug with ConvNeXt's permuted tensors
# ("view size is not compatible..."): make the permuted tensors contiguous.
# Training-only; numerically identical, and the submission runs on CPU anyway.
from torchvision.ops import misc as _misc
from torchvision.models import convnext as _cnx

class _GradContig(torch.autograd.Function):
    """Identity whose backward hands a contiguous gradient to the layer before it."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.contiguous()


_misc.Permute.forward = lambda self, x: torch.permute(_GradContig.apply(x), self.dims).contiguous()


def _ln2d_forward(self, x):
    x = _GradContig.apply(x).permute(0, 2, 3, 1).contiguous()
    x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
    return x.permute(0, 3, 1, 2).contiguous()


_cnx.LayerNorm2d.forward = _ln2d_forward


# ----------------------------------------------------------------- augmentation
def _u(n, a, b, dev, shape=(1, 1, 1)):
    return torch.empty(n, *shape, device=dev).uniform_(a, b)


def _gray(px):
    return 0.299 * px[:, 0:1] + 0.587 * px[:, 1:2] + 0.114 * px[:, 2:3]


def _blur(px, sigma):
    r = max(1, int(round(2 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=px.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    px = F.conv2d(F.pad(px, (r, r, 0, 0), mode="reflect"), k, groups=3)
    return F.conv2d(F.pad(px, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=3)


def strong_augment(x: torch.Tensor, level: str) -> torch.Tensor:
    """Per-image augmentation of a normalized batch. level: 'medium' or 'strong'."""
    n, dev = x.shape[0], x.device
    # geometry: per-image random crop (50-100% area), rotation +-10 deg, h-flip 50%
    s = torch.empty(n, device=dev).uniform_(0.5, 1.0).sqrt()
    ang = torch.empty(n, device=dev).uniform_(-10, 10) * math.pi / 180
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    tx = (torch.rand(n, device=dev) * 2 - 1) * (1 - s)
    ty = (torch.rand(n, device=dev) * 2 - 1) * (1 - s)
    c, si = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([c * flip, -si, tx], 1), torch.stack([si * flip, c, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # color, in pixel space
    mean, std = IMAGE_MEAN.to(dev), IMAGE_STD.to(dev)
    px = x * std + mean
    px = px * _u(n, 0.7, 1.3, dev)                                       # brightness
    m = px.mean(dim=(1, 2, 3), keepdim=True)
    px = (px - m) * _u(n, 0.7, 1.3, dev) + m                             # contrast
    g = _gray(px)
    px = (px - g) * _u(n, 0.7, 1.3, dev) + g                             # saturation
    px = px * (1 + _u(n, -0.06, 0.06, dev, (3, 1, 1)))                   # white balance / tint
    if level == "strong":
        gray = (torch.rand(n, device=dev) < 0.1).view(n, 1, 1, 1)
        px = torch.where(gray, _gray(px).expand_as(px), px)              # random grayscale
        sel = (torch.rand(n, device=dev) < 0.2).view(n, 1, 1, 1)
        px = torch.where(sel, _blur(px, float(np.random.uniform(0.6, 1.6))), px)  # blur
        noisy = (torch.rand(n, device=dev) < 0.3).view(n, 1, 1, 1)
        px = px + noisy * torch.randn_like(px) * 0.03                    # sensor noise
        # random erasing: a box of 2-20% area in half of the images (people / cars / trees)
        area = torch.empty(n, device=dev).uniform_(0.02, 0.2)
        ar = torch.exp(torch.empty(n, device=dev).uniform_(math.log(0.3), math.log(3.3)))
        h = (area * ar).sqrt().clamp(max=1.0)
        w = (area / ar).sqrt().clamp(max=1.0)
        cy, cx = torch.rand(n, device=dev) * (1 - h) + h / 2, torch.rand(n, device=dev) * (1 - w) + w / 2
        lin = (torch.arange(224, device=dev).float() + 0.5) / 224
        my = ((lin[None] - cy[:, None]).abs() <= h[:, None] / 2)
        mx = ((lin[None] - cx[:, None]).abs() <= w[:, None] / 2)
        box = (my[:, :, None] & mx[:, None, :]).unsqueeze(1)
        on = (torch.rand(n, device=dev) < 0.5).view(n, 1, 1, 1)
        px = torch.where(box & on, torch.rand(n, 3, 1, 1, device=dev), px)
    return (px.clamp(0, 1) - mean) / std


def get_augment(level: str):
    if level == "none":
        return lambda x: x
    if level == "weak":
        return weak_augment
    return lambda x: strong_augment(x, level)


# ----------------------------------------------------------------- network
class GeM(nn.Module):
    """Generalized-mean pooling (place-recognition standard); p is learned."""

    def __init__(self, p: float = 3.0) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.clamp(min=1e-6).pow(self.p).mean(dim=(-2, -1)).pow(1.0 / self.p)


def make_body(arch: str):
    if arch == "efficientnet_b0":
        return models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT).features, 1280
    if arch == "convnext_tiny":
        return models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT).features, 768
    raise ValueError(arch)


class GeoNet(nn.Module):
    def __init__(self, arch: str, n_cls: int, gem: bool) -> None:
        super().__init__()
        self.body, dim = make_body(arch)
        self.pool = GeM() if gem else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, n_cls))
        self.reg = nn.Linear(dim, 2)

    def embed(self, x):
        return self.pool(self.body(x))

    def forward(self, x):
        e = self.embed(x)
        return e, self.cls(e), self.reg(e)


def ms_loss(e, lab, a=2.0, b=50.0, lam=0.5, margin=0.1):
    """Multi-Similarity loss (Wang et al., CVPR 2019) with its hard-pair mining."""
    e = F.normalize(e, dim=1)
    S = e @ e.T
    same = lab[:, None] == lab[None, :]
    eye = torch.eye(len(e), dtype=torch.bool, device=e.device)
    pos, neg = same & ~eye, ~same
    min_pos = torch.where(pos, S, torch.full_like(S, 1e4)).min(1, keepdim=True).values
    max_neg = torch.where(neg, S, torch.full_like(S, -1e4)).max(1, keepdim=True).values
    pos_k = pos & (S - margin < max_neg)
    neg_k = neg & (S + margin > min_pos)
    lp = torch.log1p((torch.exp(-a * (S - lam)) * pos_k).sum(1)) / a
    ln = torch.log1p((torch.exp(b * (S - lam)) * neg_k).sum(1)) / b
    valid = pos.any(1)
    return (lp + ln)[valid].mean() if bool(valid.any()) else S.sum() * 0


def pk_batches(label: np.ndarray, n_batches: int, p: int = 8, k: int = 4):
    """Batches of p cells x k photos each, so every photo has positives in its batch."""
    groups = [np.where(label == c)[0] for c in np.unique(label)]
    groups = [g for g in groups if len(g) >= 2]
    for _ in range(n_batches):
        cells = np.random.choice(len(groups), size=min(p, len(groups)), replace=False)
        yield np.concatenate([np.random.choice(groups[c], size=k, replace=len(groups[c]) < k) for c in cells])


# ----------------------------------------------------------------- train + predict
def fit_fold(x_tr, y_tr, cfg):
    cid = cell_ids(y_tr, cfg.get("cell_m", CELL_M))
    uniq, label = np.unique(cid, return_inverse=True)
    centers = torch.stack([y_tr[torch.from_numpy(label == c)].mean(0) for c in range(len(uniq))])
    mu, sd = y_tr.mean(0), y_tr.std(0)
    t_reg = ((y_tr - mu) / sd).float()
    lab_t = torch.from_numpy(label)

    net = GeoNet(cfg["arch"], len(uniq), cfg["gem"]).to(DEVICE).train()
    aug = get_augment(cfg["aug"])
    bs, epochs = 32, cfg["epochs"]
    per_epoch = math.ceil(len(x_tr) / bs)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * per_epoch, pct_start=0.1)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        if cfg["ms_w"] > 0:
            batches = list(pk_batches(label, per_epoch))
        else:
            perm = torch.randperm(len(x_tr)).numpy()
            batches = [perm[s:s + bs] for s in range(0, len(perm), bs) if len(perm[s:s + bs]) > 1]
        for idx in batches:
            idx = torch.from_numpy(np.asarray(idx))
            xb = aug(x_tr[idx].to(DEVICE))
            e, logits, reg = net(xb)
            lb = lab_t[idx].to(DEVICE)
            loss = ce(logits, lb)
            if cfg["ms_w"] > 0:
                loss = loss + cfg["ms_w"] * ms_loss(e, lb)
            if cfg["reg_w"] > 0:
                loss = loss + cfg["reg_w"] * F.mse_loss(reg, t_reg[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval(), centers, mu, sd


@torch.no_grad()
def _run(net, x, bs=64):
    E, L, R = [], [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(DEVICE)
        e1, l1, r1 = net(xb)
        e2, l2, r2 = net(torch.flip(xb, dims=[3]))  # flip TTA, same as the submission
        E.append((e1 + e2).float().cpu())
        L.append(((l1.softmax(1) + l2.softmax(1)) / 2).float().cpu())
        R.append(((r1 + r2) / 2).float().cpu())
    return torch.cat(E), torch.cat(L), torch.cat(R)


FUSE_TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)


def predict_variants(net, centers, mu, sd, x_tr, y_tr, x_va, cfg):
    e_tr, _, _ = _run(net, x_tr)
    e_va, prob, reg = _run(net, x_va)
    out = {}
    p, i = prob.topk(5, dim=1)
    out["cls"] = ((p / p.sum(1, keepdim=True)).double().unsqueeze(-1) * centers[i]).sum(1)
    q, db = F.normalize(e_va, dim=1), F.normalize(e_tr, dim=1)
    S = q @ db.T
    for k in cfg.get("ks", (3, 5, 10)):
        for t in cfg.get("temps", (0.02,)):
            s, j = S.topk(k, dim=1)
            w = torch.softmax(s / t, dim=1).double()
            name = f"knn_k{k}" if t == 0.02 else f"knn_k{k}_t{t}"
            out[name] = (w.unsqueeze(-1) * y_tr[j]).sum(1)
    if cfg["reg_w"] > 0:
        out["reg"] = reg.double() * sd + mu
        top = S.max(1).values.double().unsqueeze(1)
        for tau in FUSE_TAUS:  # trust kNN when the best match is confident, else regression
            a = torch.sigmoid((top - tau) / 0.02)
            out[f"fuse_tau{tau}"] = a * out["knn_k5"] + (1 - a) * out["reg"]
    return out


def run(cfg: dict, out_dir: Path) -> dict:
    """Train once per fold, score every prediction variant, save cv_results.json."""
    x, y = load_data()
    fold = folds(y)
    errs: dict = {}
    t0 = time.time()
    for f in range(fold.max() + 1):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        torch.manual_seed(f)
        np.random.seed(f)
        net, centers, mu, sd = fit_fold(x[tr], y[tr], cfg)
        preds = predict_variants(net, centers, mu, sd, x[tr], y[tr], x[va], cfg)
        for name, p in preds.items():
            errs.setdefault(name, []).append(haversine_m(y[va].numpy(), p.numpy()))
        msg = "  ".join(f"{n} {np.mean(e[-1]):.1f}" for n, e in errs.items())
        print(f"[{cfg['tag']}] fold {f} ({time.time() - t0:.0f}s): {msg}", flush=True)
        del net
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
    res = {}
    for name, e in errs.items():
        per = [float(v.mean()) for v in e]
        allv = np.concatenate(e)
        res[name] = {"mean_m": float(np.mean(per)), "std_m": float(np.std(per)),
                     "median_m": float(np.median(allv)), "per_fold_m": per}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cv_results.json").write_text(json.dumps({"config": cfg, "results": res}, indent=2))
    best = min(res, key=lambda n: res[n]["mean_m"])
    print(f"[{cfg['tag']}] DONE {time.time() - t0:.0f}s | best variant {best}: "
          f"{res[best]['mean_m']:.2f} ± {res[best]['std_m']:.2f} m | "
          + "  ".join(f"{n} {r['mean_m']:.2f}" for n, r in res.items()), flush=True)
    return res


def base_cfg(**kw):
    cfg = dict(tag="?", arch="efficientnet_b0", gem=False, aug="weak", ms_w=0.0, reg_w=0.0, epochs=15, lr=5e-4, cell_m=CELL_M)
    cfg.update(kw)
    return cfg
