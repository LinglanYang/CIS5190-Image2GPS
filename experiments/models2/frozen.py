"""Frozen backbones + kNN on the same 5 folds, queries clean and with a simulated lighting/camera shift."""
import sys, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
for p in (R / "teammate_kit", HERE.parent / "dino", HERE):
    sys.path.insert(0, str(p))
import common
common.DATA_DIR = str(R / "my_data_v2")
from recipe import _blur
from dino_vit import load_pretrained
from megaloc_model import MegaLoc, DINOv2
CK = Path.home() / ".cache/torch/hub/checkpoints"
DEV = common.DEVICE

def shifted(x, seed=0):
    """Per-image zoom, exposure, contrast, colour cast, blur: same shift for every model."""
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    u = lambda a, b, *s: torch.rand(n, *(s or (1, 1, 1)), generator=g) * (b - a) + a
    out = []
    z, br, ct, wb, bl = u(.75, 1.), u(.45, 1.5), u(.6, 1.4), u(.85, 1.15, 3, 1, 1), u(0, 1.5)
    for i in range(n):
        s = int(224 * float(z[i]))
        o = (224 - s) // 2
        im = F.interpolate(x[i:i+1, :, o:o+s, o:o+s], size=(224, 224), mode="bilinear", align_corners=False)
        px = (im * common.IMAGE_STD + common.IMAGE_MEAN) * br[i] * wb[i]
        m = px.mean()
        px = (px - m) * ct[i] + m
        if float(bl[i]) > .6:
            px = _blur(px, float(bl[i]))
        out.append((px.clamp(0, 1) - common.IMAGE_MEAN) / common.IMAGE_STD)
    return torch.cat(out)

class B(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.net = DINOv2()
        sd = torch.load(CK / "dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True)
        sd.pop("mask_token", None)
        s.net.load_state_dict(sd)
    def forward(s, x):
        f, c = s.net(x)
        return torch.cat([F.normalize(c, dim=1), F.normalize(f.mean((2, 3)), dim=1)], 1)

def mega():
    m = MegaLoc()
    sd = torch.load(CK / "megaloc.torch", map_location="cpu", weights_only=True)
    m.load_state_dict({k.replace("backbone.model.", "backbone."): v for k, v in sd.get("state_dict", sd).items() if "mask_token" not in k})
    return m
MODELS = {"dinov2_s": load_pretrained, "dinov2_b": B, "megaloc": mega}

@torch.no_grad()
def embed(net, x, bs=32):
    return F.normalize(torch.cat([net(x[i:i+bs].to(DEV)).float().cpu() for i in range(0, len(x), bs)]), dim=1)

def knn(S, ytr, k, t):
    s, j = S.topk(k, 1)
    return (torch.softmax(s / t, 1).double()[..., None] * ytr[j]).sum(1).numpy()

def cv(db, q, y, fold, k, t):
    e = np.zeros(len(y))
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        e[va] = common.haversine_m(y[va].numpy(), knn(q[va] @ db[tr].T, y[tr], k, t))
    return e.mean(), np.median(e)

if __name__ == "__main__":
    x, y = common.load_data()
    fold = np.asarray(common.folds(y))
    xs = shifted(x)
    res = {}
    for name, mk in MODELS.items():
        if (HERE / f"{name}.pt").exists():
            continue
        net = mk().to(DEV).eval()
        t0 = time.time()
        a, b = embed(net, x), embed(net, xs)
        torch.save({"clean": a, "shift": b}, HERE / f"{name}.pt")
        r = {(k, t): (cv(a, a, y, fold, k, t), cv(a, b, y, fold, k, t)) for k in (1, 3, 5, 10, 20) for t in (.01, .02, .05)}
        for tag, i in (("clean", 0), ("shifted", 1)):
            kt = min(r, key=lambda q: r[q][i][0])
            print(f"{name:9s} {tag:7s} best mean {r[kt][i][0]:.2f} median {r[kt][i][1]:.1f} (k,t)={kt} | other metric {r[kt][1-i][0]:.2f}", flush=True)
        print(f"   {a.shape[1]}-d, {time.time()-t0:.0f}s", flush=True)
        del net
        torch.mps.empty_cache()
