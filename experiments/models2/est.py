"""Training-free estimators on frozen MegaLoc similarities."""
from frozen import *
_, y = common.load_data()
fold = np.asarray(common.folds(y))
Z = torch.load(HERE / "megaloc.pt", weights_only=True)
Y = y.numpy()
LAT, LON = 111320., 111320. * np.cos(np.radians(39.9515))
P = np.stack([(Y[:, 0] - Y[:, 0].mean()) * LAT, (Y[:, 1] - Y[:, 1].mean()) * LON], 1)
def ev(fn):
    r = []
    for key in ("clean", "shift"):
        e = np.zeros(len(Y))
        for f in range(5):
            tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
            e[va] = np.linalg.norm(fn((Z[key][va] @ Z["clean"][tr].T).numpy(), P[tr]) - P[va], axis=1)
        r += [e.mean(), np.median(e)]
    return r
def top(S, p, k):
    j = np.argsort(-S, 1)[:, :k]
    return np.take_along_axis(S, j, 1), p[j]
def soft(k, t):
    def g(S, p):
        s, q = top(S, p, k)
        w = np.exp((s - s[:, :1]) / t)
        return (w[..., None] * q).sum(1) / w.sum(1)[:, None]
    return g
def geomed(k, t, it=20):  # weighted geometric median: minimises expected distance, ignores outliers
    def g(S, p):
        s, q = top(S, p, k)
        w = np.exp((s - s[:, :1]) / t)
        c = (w[..., None] * q).sum(1) / w.sum(1)[:, None]
        for _ in range(it):
            u = w / np.maximum(np.linalg.norm(q - c[:, None], axis=2), 1.)
            c = (u[..., None] * q).sum(1) / u.sum(1)[:, None]
        return c
    return g
def mode(k, t, h):  # pick the strongest spatial cluster of neighbours, average inside it
    def g(S, p):
        s, q = top(S, p, k)
        w = np.exp((s - s[:, :1]) / t)
        K = np.exp(-((q[:, :, None] - q[:, None]) ** 2).sum(-1) / (2 * h * h))
        b = (K * w[:, None]).sum(2).argmax(1)
        u = w * K[np.arange(len(S)), b]
        return (u[..., None] * q).sum(1) / u.sum(1)[:, None]
    return g
for name, G in (("softmax", [(soft, (k, t)) for k in (3, 5, 8, 10, 20) for t in (.03, .05, .08, .12)]),
                ("geo-median", [(geomed, (k, t)) for k in (5, 8, 10, 20, 40) for t in (.03, .05, .08, .12)]),
                ("cluster", [(mode, (k, t, h)) for k in (10, 20, 40) for t in (.03, .05, .08) for h in (10, 15, 25)])):
    R_ = sorted((sum(ev(f(*a))[::2]) / 2, a, ev(f(*a))) for f, a in G)[:2]
    for m, a, r in R_:
        print(f"{name} {a}: clean {r[0]:.2f} (med {r[1]:.1f})  shifted {r[2]:.2f} (med {r[3]:.1f})", flush=True)
