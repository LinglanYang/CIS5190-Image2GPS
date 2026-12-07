"""Frozen DINOv2 + kNN on our 5 folds; saves embeddings to frozen_feats.pt."""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / "teammate_kit"))
sys.path.insert(0, str(HERE))
import common
common.DATA_DIR = str(R / "my_data_v2")
from dino_vit import load_pretrained
x, y = common.load_data()
fold = np.asarray(common.folds(y))
Y = y.numpy()
net = load_pretrained().to(common.DEVICE).eval()
with torch.no_grad():
    a, b = [torch.cat([net(g(x[i:i+64].to(common.DEVICE))).cpu() for i in range(0, len(x), 64)]) for g in (lambda t: t, lambda t: torch.flip(t, dims=[3]))]
torch.save({"plain": a, "flip": b}, HERE / "frozen_feats.pt")
def score(f, k, t):
    f = F.normalize(f, dim=1)
    e = []
    for q in range(5):
        tr, va = np.where(fold != q)[0], np.where(fold == q)[0]
        s, j = (f[va] @ f[tr].T).topk(k, 1)
        p = (torch.softmax(s / t, 1).double()[..., None] * y[tr][j]).sum(1)
        e.append(common.haversine_m(Y[va], p.numpy()).mean())
    return float(np.mean(e))
res = {}
for n, f in (("plain", a), ("flip_tta", a + b)):
    for k in (3, 5, 10, 20):
        for t in (.01, .02, .05):
            res[f"{n}_k{k}_t{t}"] = score(f, k, t)
for n, v in sorted(res.items(), key=lambda p: p[1])[:8]:
    print(f"{n} {v:.2f}")
print("plain_k5_t0.02", res["plain_k5_t0.02"])
(HERE / "frozen_cv.json").write_text(json.dumps(res, indent=1))
