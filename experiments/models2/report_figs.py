import sys
sys.argv=[""]
from frozen import *
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
OUT=R/"report/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
m=pd.read_csv(R/"my_data_v2/metadata.csv")
_,y=common.load_data()
Y=y.numpy()
loc=m.location_id.values
D=np.stack([common.haversine_m(np.repeat(Y[i:i+1],len(Y),0),Y) for i in range(len(Y))])
ban=torch.tensor((loc[:,None]==loc[None])|(D<3))
fold=np.asarray(common.folds(y))
res={}
keep={}
for n,(k,t) in {"dinov2_s":(5,.02),"dinov2_b":(10,.01),"megaloc":(5,.05)}.items():
    Z=torch.load(HERE/f"{n}.pt",weights_only=True)
    r={}
    for q in ("clean","shift"):
        s=(Z[q]@Z["clean"].T).masked_fill(ban,-9)
        e=common.haversine_m(Y,knn(s,y,k,t))
        r["loso_"+q]=dict(mean=e.mean(),median=np.median(e),lt10=(e<10).mean(),lt25=(e<25).mean(),gt50=(e>50).mean())
        if q=="clean":
            keep[n]=(e,s)
        r["cv5_"+q]=cv(Z["clean"],Z[q],y,fold,k,t)
    res[n]=r
    print(n,(k,t))
    [print("  ",a,b if isinstance(b,tuple) else {i:round(float(j),3) for i,j in b.items()}) for a,b in r.items()]
mean=common.haversine_m(Y,np.repeat(Y.mean(0)[None],len(Y),0)).mean()
print("predict mean",mean)
# Fig 1 map
fig,ax=plt.subplots(1,2,figsize=(7,2.9),gridspec_kw=dict(width_ratios=[1,1.35]))
for b,col,l in (("old","#2a78d6","First batch (1,140 photos)"),("new","#eb6834","Second batch (547 photos)")):
    g=m[m.batch==b]
    ax[0].scatter(g.Longitude,g.Latitude,s=5,c=col,label=l,linewidths=0)
ax[0].set_aspect(1/np.cos(np.radians(39.95)))
ax[0].set_xticks([])
ax[0].set_yticks([])
ax[0].legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.02),frameon=False,markerscale=2)
x0,y0=m.Longitude.min(),m.Latitude.min()
ax[0].plot([x0,x0+50/(111320*np.cos(np.radians(39.95)))],[y0-1e-4]*2,c="k",lw=2)
ax[0].text(x0,y0-2.6e-4,"50 m",fontsize=7)
[s.set_visible(False) for s in ax[0].spines.values()]
for n,col,l in (("dinov2_s","#8a8a86","DINOv2-S"),("dinov2_b","#eda100","DINOv2-B"),("megaloc","#2a78d6","MegaLoc")):
    e=np.sort(keep[n][0])
    ax[1].plot(e,np.arange(1,len(e)+1)/len(e)*100,c=col,lw=2,label=l)
ax[1].set_xlim(0,100)
ax[1].set_ylim(0,100)
ax[1].set_xlabel("Error (m)")
ax[1].set_ylabel("Photos within this error (%)")
ax[1].grid(alpha=.25)
ax[1].legend(frameon=False,loc="lower right")
fig.tight_layout()
fig.savefig(OUT/"fig1_data_cdf.png",dpi=220)
plt.close()
# Fig 2 examples: median-ish successes chosen by seed, plus the confirmed wrong-GPS stop
e,s=keep["megaloc"]
rng=np.random.default_rng(3)
ok=rng.choice(np.where((e<12)&(m.batch.values=="old"))[0],2,False)
rows=[*ok,int(np.where(m.file_name=="IMG_9469.jpg")[0][0])]
fig,ax=plt.subplots(3,4,figsize=(5.2,5.4))
for r,i in enumerate(rows):
    j=s[i].topk(3).indices.numpy()
    for c_,a in enumerate([i,*j]):
        ax[r,c_].imshow(Image.open(R/"my_data_v2"/m.file_name[a]).convert("RGB").resize((240,320)).crop((0,20,240,270)))
        ax[r,c_].axis("off")
        ax[r,c_].set_title(f"Query (error {e[i]:.0f} m)" if c_==0 else f"sim {float(s[i,a]):.2f}, {D[i,a]:.0f} m",fontsize=7.5)
fig.tight_layout(pad=.4)
fig.savefig(OUT/"fig2_examples.png",dpi=200)
json.dump(res,open(HERE/"report_numbers.json","w"),default=float,indent=1)
print("near 10/20 m counts", [(D+1e9*np.eye(len(D))<3).any(1).mean()])
