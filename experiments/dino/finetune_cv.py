"""5-fold CV of fine-tuned DINOv2 (same recipe as ConvNeXt) and ConvNeXt; saves per-fold embeddings for fusion."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch import nn
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / "teammate_kit"))
sys.path.insert(0, str(HERE))
import common, recipe
common.DATA_DIR = str(R / "my_data_v2")
from dino_vit import load_pretrained
OrigNet = recipe.GeoNet

class DinoGeo(nn.Module):
    def __init__(self, arch, n_cls, gem):
        super().__init__()
        self.body = load_pretrained()
        # MPS backward bug: the conv needs a contiguous gradient
        self.body.patch.register_forward_hook(lambda m, i, o: o.register_hook(lambda g: g.contiguous()) and None if o.requires_grad else None)
        n = int(arch.split("_last")[1]) if "_last" in arch else 12
        if n < 12:
            for p in self.body.parameters():
                p.requires_grad_(False)
            for m in (*self.body.blocks[-n:], self.body.norm):
                for p in m.parameters():
                    p.requires_grad_(True)
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(768, n_cls))
        self.reg = nn.Linear(768, 2)
    def forward(self, x):
        e = self.body(x)
        h = e * 20  # unit-norm tokens -> usual feature scale for the heads
        return e, self.cls(h), self.reg(h)

recipe.GeoNet = lambda arch, n, gem: (DinoGeo if arch.startswith("dino") else OrigNet)(arch, n, gem)
CFG = {"dino_last4": 1e-4, "dino_all": 5e-5, "convnext_tiny": 2e-4}

if __name__ == "__main__":
    x, y = common.load_data()
    fold = np.asarray(common.folds(y))
    Y = y.numpy()
    (HERE / "emb").mkdir(exist_ok=True)
    for arch, lr in CFG.items():
        if (HERE / f"cv_{arch}.json").exists():
            continue
        t0 = time.time()
        errs = {}
        for q in range(5):
            tr, va = np.where(fold != q)[0], np.where(fold == q)[0]
            torch.manual_seed(q)
            np.random.seed(q)
            net, *_ = recipe.fit_fold(x[tr], y[tr], recipe.base_cfg(aug="strong", reg_w=1.0, arch=arch, lr=lr))
            f = F.normalize(recipe._run(net, x)[0], dim=1)
            torch.save(f, HERE / "emb" / f"{arch}_{q}.pt")
            for k in (5, 10, 20):
                for t in (.02, .05):
                    s, j = (f[va] @ f[tr].T).topk(k, 1)
                    p = (torch.softmax(s / t, 1).double()[..., None] * y[tr][j]).sum(1)
                    errs.setdefault(f"k{k}_t{t}", []).append(float(common.haversine_m(Y[va], p.numpy()).mean()))
            print(f"[{arch}] fold {q} ({time.time()-t0:.0f}s) " + " ".join(f"{n} {e[-1]:.1f}" for n, e in errs.items()), flush=True)
            del net
            torch.mps.empty_cache()
        print(f"[{arch}] DONE " + " ".join(f"{n} {np.mean(e):.2f}" for n, e in errs.items()), flush=True)
        (HERE / f"cv_{arch}.json").write_text(json.dumps(errs, indent=1))
