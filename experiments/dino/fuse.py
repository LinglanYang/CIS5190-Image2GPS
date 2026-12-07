import sys,glob,numpy as np,torch,torch.nn.functional as F
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/"teammate_kit"))
import common,pandas as pd
m=pd.read_csv(R/"my_data_v2/metadata.csv")
y=torch.tensor(m[["Latitude","Longitude"]].values).float().double()
fold=np.asarray(common.folds(y))
Y=y.numpy()
print("fold sizes",np.bincount(fold))
fz=F.normalize(torch.load("frozen_feats.pt",weights_only=True)["plain"],dim=1)
for w in (0,.25,.5,.75,1):
    o={}
    for k in (5,10):
        for t in (.02,.05):
            e=[]
            for q in range(5):
                f=torch.load(f"emb/dino_last4_{q}.pt",weights_only=True)
                tr,va=np.where(fold!=q)[0],np.where(fold==q)[0]
                S=w*(f[va]@f[tr].T)+(1-w)*(fz[va]@fz[tr].T)
                s,j=S.topk(k,1)
                p=(torch.softmax(s/t,1).double()[...,None]*y[tr][j]).sum(1)
                e.append(common.haversine_m(Y[va],p.numpy()).mean())
            o[f"k{k}_t{t}"]=round(float(np.mean(e)),2)
    print("finetuned weight",w,o)
