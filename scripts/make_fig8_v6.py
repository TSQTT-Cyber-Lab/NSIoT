"""Fig. 8 (v6): IoT-23 operating points, FAR vs FNR of the attack-vs-benign decision.
Values: Table VII (run 4) and results/run5_2026-12-16/extra_ids_* (run 5, E6). Per-seed points for the three E6 models.
Usage: python scripts/make_fig8_v6.py [results/run5_2026-12-16] [figures]"""
import csv, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"axes.edgecolor":"#666666",
 "xtick.color":"#666666","ytick.color":"#666666","axes.labelcolor":"#191919","text.color":"#191919"})
COL={"CG-Former":"#257de0","CG-Former + Lcons":"#6a4ce2","FT-Transformer":"#f47230","MLP":"#00b894",
     "Random Forest":"#008a17","XGBoost":"#ec4647","LightGBM":"#f2a600"}
# Table VII, IoT-23 column (mean over five seeds)
t7={"MLP":(0.258,0.036),"Random Forest":(0.124,0.092),"XGBoost":(0.021,0.148),"LightGBM":(0.031,0.144),
    "FT-Transformer":(0.254,0.042),"CG-Former":(0.253,0.042),"CG-Former + Lcons":(0.220,0.059)}
R=sys.argv[1] if len(sys.argv)>1 else "results/run5_2026-12-16"
F=sys.argv[2] if len(sys.argv)>2 else "figures"
seeds={}
for r in csv.DictReader(open(os.path.join(R,"extra_ids_iot23_per_seed_from_log.csv"))):
    seeds.setdefault(r["model"],[]).append((float(r["FAR"]),float(r["FNR"])))
mean=lambda v:(sum(a for a,_ in v)/len(v),sum(b for _,b in v)/len(v))
fig,(ax,az)=plt.subplots(1,2,figsize=(6.3,2.6),gridspec_kw={"width_ratios":[1.15,1]})
lab={"MLP":"MLP","Random Forest":"RF","XGBoost":"XGB","LightGBM":"LGBM","FT-Transformer":"FT d=32",
     "CG-Former":"CG","CG-Former + Lcons":"CG+L"}
cw=seeds["XGBoost (class-weighted)"]; ft=seeds["FT-Transformer (d=64)"]; mc=mean(cw); mf=mean(ft)
def draw(a,zoom):
    a.grid(color="#e5e5e5",lw=0.5); a.set_axisbelow(True)
    for m,(far,fnr) in t7.items():
        a.scatter(far,fnr,s=30,color=COL[m],edgecolor="white",lw=0.6,zorder=3)
    for (x,y) in cw: a.scatter(x,y,s=12,facecolor="none",edgecolor=COL["XGBoost"],lw=0.7,zorder=2)
    for (x,y) in ft: a.scatter(x,y,s=12,facecolor="none",edgecolor=COL["FT-Transformer"],lw=0.7,zorder=2)
    a.scatter(*mc,s=40,marker="D",color=COL["XGBoost"],edgecolor="white",lw=0.6,zorder=4)
    a.scatter(*mf,s=40,marker="D",color=COL["FT-Transformer"],edgecolor="white",lw=0.6,zorder=4)
    for sp in ("top","right"): a.spines[sp].set_visible(False)
    a.set_xlabel("False alarm rate (FAR)")
draw(ax,False); draw(az,True)
ax.set_ylabel("False negative rate (FNR)")
ax.set_xlim(-0.01,0.30); ax.set_ylim(0.0,0.165)
ax.annotate("XGB",t7["XGBoost"],xytext=(6,2),textcoords="offset points",fontsize=6.5)
ax.annotate("LGBM",t7["LightGBM"],xytext=(6,-8),textcoords="offset points",fontsize=6.5)
ax.annotate("RF",t7["Random Forest"],xytext=(6,-2),textcoords="offset points",fontsize=6.5)
ax.annotate("",xy=mc,xytext=t7["XGBoost"],arrowprops=dict(arrowstyle="->",color="#666666",lw=0.8,
            shrinkA=5,shrinkB=6,connectionstyle="arc3,rad=-0.2"))
ax.text(0.115,0.128,"same XGBoost,\nclass-weighted loss",fontsize=6.5,color="#666666")
ax.add_patch(plt.Rectangle((0.205,0.026),0.065,0.040,fill=False,ec="#999999",lw=0.6,ls="--"))
ax.text(0.205,0.069,"right panel",fontsize=6,color="#666666")
az.set_xlim(0.205,0.270); az.set_ylim(0.026,0.066)
pos={"MLP":(4,-8),"FT-Transformer":(-36,-10),"CG-Former":(5,6),"CG-Former + Lcons":(5,3)}
for m,o in pos.items():
    az.annotate(lab[m],t7[m],xytext=o,textcoords="offset points",fontsize=6.5,
                arrowprops=dict(arrowstyle="-",color="#999999",lw=0.5))
az.annotate("XGB, class-weighted",mc,xytext=(-62,14),textcoords="offset points",fontsize=6.5,
            arrowprops=dict(arrowstyle="-",color="#999999",lw=0.5))
az.annotate("FT d=64",mf,xytext=(6,-14),textcoords="offset points",fontsize=6.5,
            arrowprops=dict(arrowstyle="-",color="#999999",lw=0.5))
az.text(0.207,0.0275,"hollow: single seeds; diamond: mean",fontsize=6,color="#666666")
fig.tight_layout(); fig.savefig(os.path.join(F,"fig8_iot23_operating_points.png"),dpi=300)
print("saved")
