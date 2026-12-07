"""5-fold CV: gently fine-tune MegaLoc (last 2 blocks + aggregation) with our recipe; score clean and shifted queries."""
from frozen import *
from torch import nn
import recipe
class MegaGeo(nn.Module):
    def __init__(s, arch, n_cls, gem):
        super().__init__()
        s.body = mega()
        for p in s.body.parameters():
            p.requires_grad_(False)
        for m in (*s.body.backbone.blocks[-2:], s.body.backbone.norm, s.body.aggregator.agg):
            for p in m.parameters():
                p.requires_grad_(True)
        for m in s.body.modules():  # MPS conv backward needs contiguous gradients
            if isinstance(m, nn.Conv2d):
                m.register_forward_hook(lambda m, i, o: (o.register_hook(lambda g: g.contiguous()), None)[1] if o.requires_grad else None)
        s.cls = nn.Sequential(nn.Dropout(.3), nn.Linear(8448, n_cls))
        s.reg = nn.Linear(8448, 2)
    def forward(s, x):
        e = s.body(x)
        h = e * 90
        return e, s.cls(h), s.reg(h)
recipe.GeoNet = MegaGeo
CFG = dict(aug="strong", reg_w=1.0, arch="megaloc", lr=3e-5, epochs=8)
if __name__ == "__main__":
    x, y = common.load_data()
    fold = np.asarray(common.folds(y))
    xs = shifted(x)
    Z = torch.load(HERE / "megaloc.pt", weights_only=True)
    tot = {}
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        torch.manual_seed(f)
        np.random.seed(f)
        t0 = time.time()
        net, *_ = recipe.fit_fold(x[tr], y[tr], recipe.base_cfg(**CFG))
        net.eval()
        db, qc, qs = embed(net.body, x[tr]), embed(net.body, x[va]), embed(net.body, xs[va])
        sc = {"frozen": (Z["clean"][va] @ Z["clean"][tr].T, Z["shift"][va] @ Z["clean"][tr].T), "tuned": (qc @ db.T, qs @ db.T)}
        sc["both"] = tuple((a + b) / 2 for a, b in zip(sc["frozen"], sc["tuned"]))
        for n, (c, s) in sc.items():
            for k, t in ((5, .05), (10, .05), (10, .02)):
                for tag, S in (("clean", c), ("shift", s)):
                    tot.setdefault(f"{n}_k{k}_t{t}_{tag}", []).append(float(common.haversine_m(y[va].numpy(), knn(S, y[tr], k, t)).mean()))
        print(f"fold {f} {time.time()-t0:.0f}s " + " ".join(f"{n} {v[-1]:.1f}" for n, v in tot.items() if "k5" in n), flush=True)
        del net
        torch.mps.empty_cache()
    for n, v in tot.items():
        print(f"MEAN {n} {np.mean(v):.2f}")
    (HERE / "finetune_mega.json").write_text(json.dumps(tot, indent=1))
