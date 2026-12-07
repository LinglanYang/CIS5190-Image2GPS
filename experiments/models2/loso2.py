from frozen import *
import pandas as pd
m = pd.read_csv(R / "my_data_v2/metadata.csv")
x, y = common.load_data()
Y = y.numpy()
N = len(Y)
xs = shifted(x)
X = {"clean": x, "shift": xs}
Z = torch.load(HERE / "megaloc.pt", weights_only=True)
LAT, LON = 111320., 111320. * np.cos(np.radians(39.9515))
P = np.stack([(Y[:, 0] - Y[:, 0].mean()) * LAT, (Y[:, 1] - Y[:, 1].mean()) * LON], 1)
loc = pd.factorize(m.location_id)[0]
D = np.linalg.norm(P[:, None] - P[None], axis=2)
ban = (loc[:, None] == loc[None]) | (D < 3)
tb = torch.tensor(ban)
def est(S, lab, k, t):
    j = np.argsort(-S, 1)[:, :k]
    s = np.take_along_axis(S, j, 1)
    w = np.exp((s - s[:, :1]) / t)
    return (w[..., None] * lab[j]).sum(1) / w.sum(1)[:, None]
err = lambda p: np.linalg.norm(p - P, axis=1)
def show(n, Sc, Ss, ks=(2, 3, 5, 8), ts=(.03, .05, .08, .12)):
    S = [np.where(ban, -9, np.asarray(s)) for s in (Sc, Ss)]
    r = min((np.mean([err(est(s, P, k, t)).mean() for s in S]), k, t) for k in ks for t in ts)
    print(f"{n}: clean {err(est(S[0], P, r[1], r[2])).mean():.2f} shifted {err(est(S[1], P, r[1], r[2])).mean():.2f} (k{r[1]} t{r[2]})", flush=True)
sim = lambda A: (A["clean"] @ A["clean"].T, A["shift"] @ A["clean"].T)
base = sim(Z)
show("megaloc", *base)
B_ = sim(torch.load(HERE / "dinov2_b.pt", weights_only=True))
for a in (.1, .25, .5):
    show(f"+{a} dinov2_b", *(s + a * b for s, b in zip(base, B_)))
net = mega().to(DEV).eval()
crop = lambda t, s: F.interpolate(t[:, :, (224-s)//2:(224-s)//2+s, (224-s)//2:(224-s)//2+s], size=(224, 224), mode="bilinear", align_corners=False)
up = lambda t, s: F.interpolate(t, size=(s, s), mode="bicubic", align_corners=False)
def emb2(f, bs=16):
    return {q: F.normalize(torch.cat([net(f(X[q][i:i+bs]).to(DEV)).float().cpu() for i in range(0, N, bs)]), dim=1) for q in X}
with torch.no_grad():
    A = {"crop180": emb2(lambda t: crop(t, 180)), "up322": emb2(lambda t: up(t, 322))}
torch.save(A, HERE / "mega_tta.pt")
for n, a in A.items():
    show(n + " alone", *sim(a))
    show("megaloc+" + n, *((s + b) / 2 for s, b in zip(base, sim(a))))
show("all three", *((s + b + c) / 3 for s, b, c in zip(base, sim(A["crop180"]), sim(A["up322"]))))
# leak-free label cleaning: when scoring a stop, database labels are cleaned without using any photo of that stop
S0 = [np.where(ban, -9, np.asarray(s)) for s in base]
order = np.argsort(-S0[0], 1)[:, :60]
for al in (.25, .5):
    out = np.zeros((2, N))
    for l in range(loc.max() + 1):
        q = np.where(loc == l)[0]
        need = np.unique(np.concatenate([np.argsort(-s[q], 1)[:, :5].ravel() for s in S0]))
        lab = P.copy()
        for j in need:
            o = [i for i in order[j] if loc[i] != l][:5]
            s = S0[0][j, o]
            w = np.exp((s - s[0]) / .05)
            lab[j] = P[j] + al * ((w[:, None] * P[o]).sum(0) / w.sum() - P[j])
        for c in (0, 1):
            out[c, q] = np.linalg.norm(est(S0[c][q], lab, 5, .05) - P[q], axis=1)
    print(f"label cleaning {al}, leak-free: clean {out[0].mean():.2f} shifted {out[1].mean():.2f} (k5 t.05)", flush=True)
p = est(S0[0], P, 5, .05)
e = err(p)
for l in ("loc_0043", "loc_0044", "new_0025", "new_0016", "loc_0045"):
    i = np.where(m.location_id == l)[0]
    print(l, m.file_name[i[0]], "n", len(i), "top sim %.2f" % S0[0][i].max(1).mean(), "err", e[i].round(0), "label m", P[i].mean(0).round(0), "pred m", p[i].mean(0).round(0))
