"""Leave-one-stop-out (closer to the leaderboard: the rest of the database stays) + GPS label cleaning."""
from frozen import *
import pandas as pd
m = pd.read_csv(R / "my_data_v2/metadata.csv")
_, y = common.load_data()
Y = y.numpy()
Z = torch.load(HERE / "megaloc.pt", weights_only=True)
LAT, LON = 111320., 111320. * np.cos(np.radians(39.9515))
P = np.stack([(Y[:, 0] - Y[:, 0].mean()) * LAT, (Y[:, 1] - Y[:, 1].mean()) * LON], 1)
loc = pd.factorize(m.location_id)[0]
D = np.linalg.norm(P[:, None] - P[None], axis=2)
sp = pd.Series(np.linalg.norm(P - pd.DataFrame(P).groupby(loc).transform("median").values, axis=1))
print("stops", loc.max() + 1, "| GPS spread within a stop: median %.1f p90 %.1f max %.1f m" % (sp.median(), sp.quantile(.9), sp.max()))
ban = (loc[:, None] == loc[None]) | (D < 3)  # own stop and anything within 3 m
print("nearest allowed photo: median %.1f m" % np.median(np.where(ban, 1e9, D).min(1)))
S = {q: np.where(ban, -9, (Z[q] @ Z["clean"].T).numpy()) for q in ("clean", "shift")}
def pred(S, lab, k, t):
    j = np.argsort(-S, 1)[:, :k]
    s = np.take_along_axis(S, j, 1)
    w = np.exp((s - s[:, :1]) / t)
    return (w[..., None] * lab[j]).sum(1) / w.sum(1)[:, None], s[:, 0], lab[j]
def show(n, lab):
    r = sorted((np.mean([np.linalg.norm(pred(S[q], lab, k, t)[0] - P, axis=1).mean() for q in S]), k, t) for k in (1, 3, 5, 8, 10, 15) for t in (.03, .05, .08, .12))[0]
    e = [np.linalg.norm(pred(S[q], lab, r[1], r[2])[0] - P, axis=1) for q in S]
    e5 = [np.linalg.norm(pred(S[q], lab, 5, .05)[0] - P, axis=1).mean() for q in S]
    print(f"{n}: best k{r[1]} t{r[2]} clean {e[0].mean():.2f} (med {np.median(e[0]):.1f}) shifted {e[1].mean():.2f} | k5 t.05 {e5[0]:.2f}/{e5[1]:.2f}", flush=True)
    return e[0]
e = show("raw labels", P)
med = pd.DataFrame(P).groupby(loc).transform("median").values
show("stop-median labels", med)
p, conf, nb = pred(S["clean"], P, 5, .05)
spread = np.linalg.norm(nb - np.median(nb, 1, keepdims=True), axis=2).mean(1)
bad = (np.linalg.norm(p - P, axis=1) > 25) & (spread < 8)
print("photos whose GPS disagrees with 5 agreeing matches:", bad.sum(), "in", len(set(loc[bad])), "stops")
for a in (.25, .5):
    show(f"labels pulled {a} toward visual neighbours", P + a * (p - P) * 1.)
print("error by old/new batch:", {b: round(e[(m.batch == b).values].mean(), 1) for b in ("old", "new")}, "| >50 m off: %d photos, %.0f%% of total error" % ((e > 50).sum(), 100 * e[e > 50].sum() / e.sum()))
w = pd.Series(e).groupby(m.location_id.values).agg(["mean", "size"]).sort_values("mean", ascending=False)
print(w.head(8).round(1).to_string())
