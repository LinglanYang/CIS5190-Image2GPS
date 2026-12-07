"""Two submissions from the cleaned MegaLoc one: (a) k=3, temp 0.1; (b) the same plus half-weight BoQ."""
import inspect, shutil, pandas as pd
from vpr_more import *
from package_mega import basis
from build_submission import self_test
src_dir = R / "submission_megaloc_clean"
sd = torch.load(src_dir / "model.pth", map_location="cpu", weights_only=True)
sd.update(knn_k=torch.tensor(3), knn_temp=torch.tensor(0.1))
x, y = common.load_data()
a = R / "submission_megaloc_k3"
a.mkdir(exist_ok=True)
torch.save(sd, a / "model.pth")
[shutil.copy(src_dir / f, a / f) for f in ("model.py", "preprocess.py")]
self_test(a, x[:64], y[:64])
m = pd.read_csv(R / "my_data_v2/metadata.csv")
good = torch.tensor(~m.location_id.isin(pd.read_csv(HERE / "suspect_stops.csv").location_id).values)
db = torch.load(HERE / "boq_nonorm.pt", weights_only=True)["clean"][good]
V = basis(db)
wm, wb = (2 / 3) ** .5, (1 / 3) ** .5
out = {k: v for k, v in sd.items() if not k.startswith("net.")}
out.update({"net.mega." + k[4:]: v for k, v in sd.items() if k.startswith("net.")})
b = boq(False)
out.update({"net.boq." + k: v.half() for k, v in b.state_dict().items()})
out["net.proj"] = V.half()
out["db_feats"] = torch.cat([F.normalize(sd["db_feats"].float(), dim=1) * wm, F.normalize(db @ V, dim=1) * wb], 1).half()
o = R / "submission_megaloc_boq"
o.mkdir(exist_ok=True)
torch.save(out, o / "model.pth")
shutil.copy(src_dir / "preprocess.py", o / "preprocess.py")
fusion = '''
class Fusion(nn.Module):
    """MegaLoc and BoQ side by side; cosine similarity = 2/3 MegaLoc + 1/3 BoQ."""

    def __init__(self):
        super().__init__()
        self.mega = MegaLoc(feat_dim=1024)
        self.boq = BoQ(False)
        self.boq.backbone.norm = nn.Identity()
        self.proj = nn.Parameter(torch.zeros(12288, 1024))

    def forward(self, x):
        a = F.normalize(self.mega(x), dim=1)
        b = F.normalize(self.boq(x) @ self.proj, dim=1)
        return torch.cat([a * (2 / 3) ** 0.5, b * (1 / 3) ** 0.5], 1)


'''
s = (src_dir / "model.py").read_text()
cls = "# BoQ network, adapted from https://github.com/amaralibey/Bag-of-Queries (MIT license)\n" + "\n\n".join(inspect.getsource(c) for c in (BoQBlock, Agg, BoQ))
for u, v in (("class Model(nn.Module):", cls + fusion + "class Model(nn.Module):"), ("self.net = MegaLoc(feat_dim=FEAT_DIM)", "self.net = Fusion()"), ("FEAT_DIM = 1024", "FEAT_DIM = 2048"),
             ("MegaLoc (DINOv2-B with SALAD aggregation) turns", "MegaLoc and BoQ (two place-recognition networks) turn"), ("Built by experiments/models2/package_mega.py.", "Built by experiments/models2/build_fusion.py.")):
    assert s.count(u) == 1, (u, s.count(u))
    s = s.replace(u, v)
(o / "model.py").write_text(s)
self_test(o, x[:64], y[:64])
