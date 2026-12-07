import itertools,numpy as np,torch
from frozen import *
_,y=common.load_data()
fold=np.asarray(common.folds(y))
Y=y.numpy()
E={n:torch.load(HERE/f"{n}.pt",weights_only=True) for n in MODELS}
ft=[torch.load(HERE.parent/f"dino/emb/dino_last4_{q}.pt",weights_only=True) for q in range(5)]
def score(w,key,k,t):
    e=np.zeros(len(y))
    for f in range(5):
        tr,va=np.where(fold!=f)[0],np.where(fold==f)[0]
        S=0
        for n,a in w.items():
            q,d=(ft[f],ft[f]) if n=="ft_s" else (E[n][key],E[n]["clean"])
            s=q[va]@d[tr].T
            S=S+a*(s-s.mean())/s.std()   # put models on one scale
        e[va]=common.haversine_m(Y[va],knn(S,y[tr],k,t))
    return e.mean()
def best(w,key):
    return min((score(w,key,k,t),k,t) for k in(5,10,20) for t in(.1,.2,.4,.8))
for w in ({"megaloc":1},{"dinov2_b":1},{"megaloc":1,"dinov2_b":1},{"megaloc":1,"dinov2_s":1},{"megaloc":1,"dinov2_b":1,"dinov2_s":1}):
    c,s=best(w,"clean"),best(w,"shift")
    print("+".join(w),"clean %.2f k%d t%g"%c,"| shifted %.2f k%d t%g"%s,flush=True)
for w in ({"ft_s":1},{"ft_s":1,"dinov2_s":1},{"ft_s":1,"megaloc":1},{"ft_s":1,"megaloc":1,"dinov2_b":1}):
    print("+".join(w),"clean %.2f k%d t%g"%best(w,"clean"),flush=True)
