import sys,numpy as np,torch,torch.nn.functional as F,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/"teammate_kit"))
import common
m=pd.read_csv(R/"my_data_v2/metadata.csv")
y=torch.tensor(m[["Latitude","Longitude"]].values).float().double()
fold=np.asarray(common.folds(y))
Y=y.numpy()
fz=F.normalize(torch.load("frozen_feats.pt",weights_only=True)["plain"],dim=1)
n=len(Y)
err=np.zeros(n)
near=np.zeros(n)
orc={k:np.zeros(n) for k in(1,5,10,20,50)}
for q in range(5):
    f=torch.load(f"emb/dino_last4_{q}.pt",weights_only=True)
    tr,va=np.where(fold!=q)[0],np.where(fold==q)[0]
    S=.5*(f[va]@f[tr].T)+.5*(fz[va]@fz[tr].T)
    s,j=S.topk(50,1)
    p=(torch.softmax(s[:,:10]/.02,1).double()[...,None]*y[tr][j[:,:10]]).sum(1)
    err[va]=common.haversine_m(Y[va],p.numpy())
    D=np.stack([common.haversine_m(np.repeat(Y[i:i+1],len(tr),0),Y[tr]) for i in va])
    near[va]=D.min(1)
    dj=np.take_along_axis(D,j.numpy(),1)
    for k in orc:
        orc[k][va]=dj[:,:k].min(1)
print("mean %.1f median %.1f"%(err.mean(),np.median(err)))
for a in(10,20,30,50,100):
    print(f"<{a}m: {(err<a).mean():.0%}",end="  ")
print("\nshare of total error from photos >50m off: %.0f%%"%(100*err[err>50].sum()/err.sum()), "| mean of the rest %.1f"%err[err<=50].mean())
print("nearest DB photo distance: mean %.1f median %.1f"%(near.mean(),np.median(near)))
for k,v in orc.items():
    print(f"oracle best-of-top{k}: mean {v.mean():.1f} m")
