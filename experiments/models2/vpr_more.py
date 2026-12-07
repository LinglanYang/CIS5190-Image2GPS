"""Other public place-recognition models, alone and combined with MegaLoc (224x224 input, cleaned database, leave-one-stop-out)."""
import itertools
from frozen import *
from torch import nn
import torchvision, pandas as pd
from megaloc_model import FeatureAggregator
ld = lambda f: torch.load(CK / f, map_location="cpu", weights_only=True)
class Salad(nn.Module):
    def __init__(s):
        super().__init__()
        s.backbone = DINOv2()
        s.aggregator = FeatureAggregator(768, 64, 128, 256, 512)
    def forward(s, x):
        return s.aggregator(s.backbone(x))
# BoQ network, adapted from https://github.com/amaralibey/Bag-of-Queries (MIT license)
class BoQBlock(nn.Module):
    def __init__(s, d, n, h):
        super().__init__()
        s.encoder = nn.TransformerEncoderLayer(d, h, 4 * d, batch_first=True, dropout=0.)
        s.queries = nn.Parameter(torch.randn(1, n, d))
        s.self_attn = nn.MultiheadAttention(d, h, batch_first=True)
        s.norm_q = nn.LayerNorm(d)
        s.cross_attn = nn.MultiheadAttention(d, h, batch_first=True)
        s.norm_out = nn.LayerNorm(d)
    def forward(s, x):
        x = s.encoder(x)
        q = s.queries.repeat(len(x), 1, 1)
        q = s.norm_q(q + s.self_attn(q, q, q)[0])
        return x, s.norm_out(s.cross_attn(q, x, x)[0])
class Agg(nn.Module):
    def __init__(s):
        super().__init__()
        s.proj_c = nn.Conv2d(768, 384, 3, padding=1)
        s.norm_input = nn.LayerNorm(384)
        s.boqs = nn.ModuleList(BoQBlock(384, 64, 6) for _ in range(2))
        s.fc = nn.Linear(128, 32)
    def forward(s, x):
        x = s.norm_input(s.proj_c(x).flatten(2).permute(0, 2, 1))
        o = []
        for b in s.boqs:
            x, q = b(x)
            o.append(q)
        return F.normalize(s.fc(torch.cat(o, 1).permute(0, 2, 1)).flatten(1), dim=1)
class BoQ(nn.Module):
    def __init__(s, norm):
        super().__init__()
        s.backbone = DINOv2()
        s.aggregator = Agg()
        s.norm = norm
    def forward(s, x):
        return s.aggregator(s.backbone(x)[0].contiguous())
def salad():
    m = Salad()
    m.load_state_dict({k.replace("backbone.model.", "backbone."): v for k, v in ld("dino_salad.ckpt").items() if "mask_token" not in k})
    return m
def boq(norm):
    m = BoQ(norm)
    m.load_state_dict({k.replace("backbone.dino.", "backbone."): v for k, v in ld("dinov2_12288.pth").items() if "mask_token" not in k})
    if not norm:
        m.backbone.norm = nn.Identity()
    return m
class Eigen(nn.Module):
    def __init__(s):
        super().__init__()
        s.backbone = nn.Sequential(*list(torchvision.models.resnet50().children())[:-2])
        sd = ld("ResNet50_2048_eigenplaces.pth")
        s.backbone.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")})
        s.p = float(sd["aggregation.1.p"])
        s.fc = nn.Linear(2048, 2048)
        s.fc.load_state_dict({"weight": sd["aggregation.3.weight"], "bias": sd["aggregation.3.bias"]})
    def forward(s, x):
        x = F.normalize(s.backbone(x), dim=1)
        return F.normalize(s.fc(x.clamp(min=1e-6).pow(s.p).mean((2, 3)).pow(1 / s.p)), dim=1)
MORE = {"salad": salad, "boq_norm": lambda: boq(True), "boq_nonorm": lambda: boq(False), "eigenplaces": Eigen}
if __name__ == "__main__":
    m = pd.read_csv(R / "my_data_v2/metadata.csv")
    x, y = common.load_data()
    Y = y.numpy()
    X = {"clean": x, "shift": shifted(x)}
    loc = m.location_id.values
    for n, mk in MORE.items():
        if (HERE / f"{n}.pt").exists():
            continue
        net = mk().to(DEV).eval()
        t0 = time.time()
        torch.save({q: embed(net, X[q]) for q in X}, HERE / f"{n}.pt")
        print(n, f"{time.time()-t0:.0f}s", flush=True)
        del net
        torch.mps.empty_cache()
    good = ~m.location_id.isin(pd.read_csv(HERE / "suspect_stops.csv").location_id).values
    D = np.stack([common.haversine_m(np.repeat(Y[i:i+1], len(Y), 0), Y) for i in range(len(Y))])
    ban = torch.tensor((loc[:, None] == loc[None]) | (D < 3) | ~good[None])
    E = {n: torch.load(HERE / f"{n}.pt", weights_only=True) for n in ("megaloc", *MORE)}
    SIM = {n: {q: e[q] @ e["clean"].T for q in X} for n, e in E.items()}
    def sc(w, k, t):
        return [common.haversine_m(Y, knn(sum(a * SIM[n][q] for n, a in w.items()).masked_fill(ban, -9) / sum(w.values()), y, k, t))[good].mean() for q in X]
    G = list(itertools.product((2, 3, 4, 5, 8), (.03, .05, .08, .1, .15)))
    def show(name, w):
        r = min((np.mean(sc(w, k, t)), k, t) for k, t in G)
        a, b = sc(w, r[1], r[2])
        c, d = sc(w, 5, .05)
        e, f = sc(w, 3, .1)
        print(f"{name:34s} best {a:.2f}/{b:.2f} (k{r[1]} t{r[2]}) | k3 t.1 {e:.2f}/{f:.2f} | k5 t.05 {c:.2f}/{d:.2f}", flush=True)
    for n in SIM:
        show(n, {n: 1})
    for n in MORE:
        for a in (.25, .5, 1):
            show(f"megaloc + {a} {n}", {"megaloc": 1, n: a})
    b = min(("boq_norm", "boq_nonorm"), key=lambda n: np.mean(sc({n: 1}, 5, .05)))
    for a in (.5, 1):
        show(f"megaloc + {a} salad + {a} {b}", {"megaloc": 1, "salad": a, b: a})
    show(f"megaloc+.5 salad+.5 {b}+.5 eigen", {"megaloc": 1, "salad": .5, b: .5, "eigenplaces": .5})
