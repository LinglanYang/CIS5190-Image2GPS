"""Crop TTA and patch-level re-ranking on top of frozen MegaLoc."""
from frozen import *
x, y = common.load_data()
fold = np.asarray(common.folds(y))
Y = y.numpy()
N = len(x)
xs = shifted(x)
X = {"clean": x, "shift": xs}
Z = torch.load(HERE / "megaloc.pt", weights_only=True)
net = mega().to(DEV).eval()
crop = lambda t, s: F.interpolate(t[:, :, (224-s)//2:(224-s)//2+s, (224-s)//2:(224-s)//2+s], size=(224, 224), mode="bilinear", align_corners=False)
def cvS(Sfull, k=5, t=.05):
    e = np.zeros(N)
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        e[va] = common.haversine_m(Y[va], knn(Sfull[va][:, tr], y[tr], k, t))
    return e.mean()
def rep(n, Sc, Ss):
    print(f"{n}: " + " ".join(f"k{k},t{t} {cvS(Sc,k,t):.2f}/{cvS(Ss,k,t):.2f}" for k, t in ((3, .05), (5, .05), (5, .1))), flush=True)
S0 = {q: Z[q] @ Z["clean"].T for q in X}
rep("baseline clean/shift", S0["clean"], S0["shift"])
C = {q: embed(net, crop(X[q], 180)) for q in X}
T = {q: F.normalize(Z[q] + C[q], dim=1) for q in X}
rep("crop-TTA avg", T["clean"] @ T["clean"].T, T["shift"] @ T["clean"].T)
H = {q: embed(net, torch.flip(X[q], [3])) for q in X}
U = {q: F.normalize(Z[q] + H[q], dim=1) for q in X}
rep("flip-TTA avg", U["clean"] @ U["clean"].T, U["shift"] @ U["clean"].T)
store = {}
net.backbone.blocks[8].register_forward_hook(lambda m, i, o: store.__setitem__(8, o[:, 1:]))
net.backbone.norm.register_forward_hook(lambda m, i, o: store.__setitem__(12, o[:, 1:]))
gx = torch.stack(torch.meshgrid(torch.arange(16.), torch.arange(16.), indexing="ij"), -1).reshape(-1, 2).to(DEV)
D2 = ((gx[:, None] - gx[None]) ** 2).sum(-1)
same = torch.tensor(fold[:, None] == fold[None])
K = 20
for layer in (8, 12):
    L = {}
    V = None
    with torch.no_grad():
        for q in X:
            o = []
            for i in range(0, N, 32):
                net.backbone(X[q][i:i+32].to(DEV))
                p = store[layer].float()
                if V is None:
                    a = F.normalize(p, dim=2).reshape(-1, 768).cpu()
                    V = torch.linalg.svd(a, full_matrices=False)[2][:128].T.to(DEV)
                o.append(F.normalize(F.normalize(p, dim=2) @ V, dim=2).half().cpu())
            L[q] = torch.cat(o)
        loc = {}
        for q in X:
            cand = S0[q].masked_fill(same, -9).topk(K, 1).indices
            M = torch.zeros(3, N, K)
            for i in range(N):
                a = L[q][i].to(DEV).float()
                b = L["clean"][cand[i]].to(DEV).float()
                s = torch.einsum("pd,kqd->kpq", a, b)
                m1, j = s.max(2)
                back = torch.gather(s.max(1).indices, 1, j)
                mut = back == torch.arange(256, device=DEV)[None]
                d = torch.gather(D2[None].expand(K, -1, -1), 2, j[..., None])[..., 0]
                M[0, i] = ((m1 * mut).sum(1) / 256).cpu()
                M[1, i] = ((m1 * mut * torch.exp(-d / 18)).sum(1) / 256).cpu()
                M[2, i] = (s - D2[None] * .01).max(2).values.mean(1).cpu()
            loc[q] = (cand, M)
    for v, n in enumerate(("mutual-NN", "mutual-NN near", "soft-aligned")):
        best = []
        for lam in (.25, .5, 1, 2, 4):
            for k in (3, 5, 10):
                for t in (.03, .05, .1, .2):
                    r = []
                    for q in X:
                        cand, M = loc[q]
                        s = torch.gather(S0[q], 1, cand) + lam * M[v]
                        ss, o = s.topk(k, 1)
                        ids = torch.gather(cand, 1, o)
                        r.append(common.haversine_m(Y, (torch.softmax(ss / t, 1).double()[..., None] * y[ids]).sum(1).numpy()).mean())
                    best.append((sum(r) / 2, lam, k, t, *r))
        b = min(best)
        print(f"rerank layer{layer} {n}: clean {b[4]:.2f} shifted {b[5]:.2f} (lam {b[1]}, k {b[2]}, t {b[3]})", flush=True)
    torch.save({"loc": loc, "V": V.cpu()}, HERE / f"rerank{layer}.pt")
