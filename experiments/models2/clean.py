from frozen import *
import pandas as pd
m = pd.read_csv(R / "my_data_v2/metadata.csv")
x, y = common.load_data()
Y = y.numpy()
N = len(Y)
X = {"clean": x, "shift": shifted(x)}
LAT, LON = 111320., 111320. * np.cos(np.radians(39.9515))
P = np.stack([(Y[:, 0] - Y[:, 0].mean()) * LAT, (Y[:, 1] - Y[:, 1].mean()) * LON], 1)
loc = m.location_id.values
D = np.linalg.norm(P[:, None] - P[None], axis=2)
ban = (loc[:, None] == loc[None]) | (D < 3)
def est(S, k=3, t=.1):
    j = np.argsort(-S, 1)[:, :k]
    s = np.take_along_axis(S, j, 1)
    w = np.exp((s - s[:, :1]) / t)
    return (w[..., None] * P[j]).sum(1) / w.sum(1)[:, None], s[:, 0]
A = {224: torch.load(HERE / "megaloc.pt", weights_only=True), 322: torch.load(HERE / "mega_tta.pt", weights_only=True)["up322"]}
net = mega().to(DEV).eval()
with torch.no_grad():
    for sz in (392, 448):
        A[sz] = {q: F.normalize(torch.cat([net(F.interpolate(X[q][i:i+8], size=(sz, sz), mode="bicubic", align_corners=False).to(DEV)).float().cpu() for i in range(0, N, 8)]), dim=1) for q in X}
torch.save(A, HERE / "mega_sizes.pt")
S = {s: [np.where(ban, -9, (a[q] @ a["clean"].T).numpy()) for q in X] for s, a in A.items()}
# a stop is suspect when its photos confidently match other stops that agree on a place >25 m away
p, top = est(S[322][0])
bad = []
for l in pd.unique(loc):
    i = np.where(loc == l)[0]
    c = i[top[i] > .35]
    if len(c) < 2:
        continue
    off = p[c] - P[c]
    o = np.median(off, 0)
    agree = np.linalg.norm(off - o, axis=1)
    if np.linalg.norm(o) > 25 and np.median(agree) < 15 and len(c) >= len(i) / 2:
        bad.append(l)
        print(f"suspect {l}: {len(c)}/{len(i)} photos, offset {np.linalg.norm(o):.0f} m, top sim {top[c].mean():.2f}, first {m.file_name[i[0]]}")
B = np.isin(loc, bad)
print("suspect stops", len(bad), "photos", B.sum())
pd.Series(bad).to_csv(HERE / "suspect_stops.csv", index=False, header=["location_id"])
g = ~B  # score only on trusted photos, for both databases
for s in S:
    for tag, drop in (("all photos in DB", False), ("suspects removed", True)):
        r = []
        for k, t in ((3, .05), (3, .1), (5, .05), (5, .1)):
            r.append([np.linalg.norm(est(np.where(B[None] & drop, -9, z), k, t)[0] - P, axis=1)[g].mean() for z in S[s]])
        print(s, tag, " ".join(f"k{k},t{t} {a:.2f}/{b:.2f}" for (k, t), (a, b) in zip(((3, .05), (3, .1), (5, .05), (5, .1)), r)), flush=True)
