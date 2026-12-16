import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=sys.argv[1]; F=sys.argv[2]
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"axes.edgecolor":"#666666",
 "xtick.color":"#666666","ytick.color":"#666666","axes.labelcolor":"#191919","text.color":"#191919"})
DS=["TON_IoT","Edge-IIoTset","BoT-IoT","IoT-23","CICIoT2023"]
MODELS=["CG-Former","CG-Former + Lcons","FT-Transformer","MLP","Random Forest","XGBoost","LightGBM"]
COL={"CG-Former":"#257de0","CG-Former + Lcons":"#6a4ce2","FT-Transformer":"#f47230","MLP":"#00b894",
     "MLP (log input)":"#00b894","Random Forest":"#008a17","XGBoost":"#ec4647","LightGBM":"#f2a600"}
MK={"CG-Former":"o","CG-Former + Lcons":"D","FT-Transformer":"s","MLP":"^","MLP (log input)":"^",
    "Random Forest":"v","XGBoost":"P","LightGBM":"X"}
def grid(ax,axis="x"):
    ax.grid(axis=axis,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
m=pd.read_csv(f"{R}/metrics_summary.csv")
# Fig 3
mc=m[m.metric=="MCC"]
fig,axs=plt.subplots(1,5,figsize=(7.0,2.3),sharey=True)
for ax,d in zip(axs,DS):
    s=mc[mc.dataset==d].set_index("model")
    for i,mo in enumerate(MODELS):
        r=s.loc[mo]; ax.errorbar(r["mean"],i,xerr=r["ci95"],fmt=MK[mo],color=COL[mo],ms=5,
            mec="white",mew=0.6,elinewidth=1,capsize=2)
    ax.set_title(d,fontsize=8); grid(ax); ax.set_xlabel("MCC")
    lo=(s["mean"]-s["ci95"]).min(); hi=(s["mean"]+s["ci95"]).max(); pad=0.08*(hi-lo); ax.set_xlim(max(0,lo-pad),min(1.0,hi+pad))
axs[0].set_yticks(range(len(MODELS))); axs[0].set_yticklabels(MODELS); axs[0].invert_yaxis()
fig.tight_layout(); fig.savefig(f"{F}/fig3_e1_mcc_ci.png",dpi=300); plt.close(fig)
# Fig 4 recall heatmap (families as rows, models as columns)
p=pd.read_csv(f"{R}/per_class.csv"); SHOW=["CG-Former","FT-Transformer","XGBoost"]
fig,axs=plt.subplots(1,5,figsize=(7.0,2.6))
for ax,d in zip(axs,DS):
    s=p[(p.dataset==d)&(p.model.isin(SHOW))].pivot(index="family",columns="model",values="recall_mean")
    fam=[f for f in ["Benign","DoS","Recon","Exploit","Malware","Spoof"] if f in s.index]
    s=s.loc[fam,SHOW]; n=len(fam)
    ax.imshow(s.values,cmap="Blues",vmin=0,vmax=1,aspect="auto",extent=(-.5,2.5,5.5,-.5) if n==6 else (-.5,2.5,n-.5,-.5))
    for j in range(n):
        for i in range(3):
            v=s.values[j,i]; ax.text(i,j,f"{v:.2f}",ha="center",va="center",fontsize=6.5,
               color="white" if v>0.6 else "#191919")
    ax.set_ylim(5.5,-.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["CG","FT","XGB"],fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(fam,fontsize=7)
    ax.set_title(d,fontsize=8); [sp.set_visible(False) for sp in ax.spines.values()]
    for x in (0.5,1.5): ax.axvline(x,color="white",lw=2)
    for y in np.arange(n-1)+.5: ax.axhline(y,color="white",lw=2)
    ax.tick_params(length=0)
fig.tight_layout(w_pad=0.6); fig.savefig(f"{F}/fig4_perclass_recall.png",dpi=300); plt.close(fig)
# Fig 5 per-class FNR with CI, XGB vs CG
fig,axs=plt.subplots(1,5,figsize=(7.0,2.4),sharex=True)
for ax,d in zip(axs,DS):
    s=p[(p.dataset==d)&(p.model.isin(["CG-Former","XGBoost"]))]
    fam=[f for f in ["Benign","DoS","Recon","Exploit","Malware","Spoof"] if f in set(s.family)]
    for k,mo in enumerate(["XGBoost","CG-Former"]):
        t=s[s.model==mo].set_index("family").loc[fam]
        y=np.arange(len(fam))+(k-0.5)*0.3
        ax.errorbar(t.FNR_mean,y,xerr=t.recall_ci95,fmt=MK[mo],color=COL[mo],ms=4.5,mec="white",mew=0.5,
                    elinewidth=0.9,capsize=1.5,label=mo)
    ax.set_yticks(range(len(fam))); ax.set_yticklabels(fam,fontsize=6.5); ax.invert_yaxis()
    ax.set_xlim(-0.05,1.05); ax.set_title(d,fontsize=8); grid(ax); ax.set_xlabel("FNR$_k$")
axs[0].legend(loc="lower right",fontsize=6,frameon=False)
fig.tight_layout(); fig.savefig(f"{F}/fig5_perclass_fnr.png",dpi=300); plt.close(fig)
# Fig 6 E2
e=pd.read_csv(f"{R}/e2_transfer.csv"); o=e[e.source!=e.target]
M2=["XGBoost","MLP","CG-Former","CG-Former + Lcons"]
lab=[f"{a} → {b}" for a,b in zip(o.source,o.target)]
fig,ax=plt.subplots(figsize=(6.0,3.0))
for k,mo in enumerate(M2):
    y=np.arange(len(o))+(k-1.5)*0.18
    ax.scatter(o[mo],y,marker=MK[mo],color=COL[mo],s=22,edgecolor="white",lw=0.5,label=mo,zorder=3)
ax.axvline(0,color="#999999",lw=0.6); ax.set_yticks(range(len(o))); ax.set_yticklabels(lab,fontsize=7)
ax.invert_yaxis(); ax.set_xlabel("Out-of-domain attack-vs-benign MCC (mean of five seeds)")
ind=e[e.source==e.target][M2].values; ax.axvspan(ind.min(),ind.max(),color="#e5e5e5",zorder=0)
ax.text((ind.min()+ind.max())/2,-0.8,"in-domain range",ha="center",fontsize=6.5,color="#666666")
ax.set_xlim(-0.25,1.0); grid(ax); ax.legend(fontsize=6.5,frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig(f"{F}/fig6_e2_transfer.png",dpi=300); plt.close(fig)
# Fig 7 E5
q=pd.read_csv(f"{R}/e5_noise_exact_full.csv"); M5=["XGBoost","MLP (log input)","CG-Former","CG-Former + Lcons"]
fig,axs=plt.subplots(2,2,figsize=(6.0,4.0),sharey="row")
for i,d in enumerate(["IoT-23","CICIoT2023"]):
    for j,nz in enumerate(["label","feature"]):
        ax=axs[i,j]; s=q[(q.dataset==d)&(q.noise==nz)]
        for k,mo in enumerate(M5):
            t=s[s.model==mo].sort_values("level")
            x=t.level+(k-1.5)*0.006*(4 if nz=="feature" else 1.2)
            ax.errorbar(x,t.mcc,yerr=t.ci95,marker=MK[mo],color=COL[mo],ms=4.5,lw=1.6 if mo!="CG-Former + Lcons" else 1.0,
                        ls="-" if mo!="CG-Former + Lcons" else "--",mec="white",mew=0.5,capsize=1.5,label=mo)
        ax.set_title(f"{d}, {'training-label noise η' if nz=='label' else 'test-feature noise σ'}",fontsize=8)
        ax.set_xlabel("η" if nz=="label" else "σ"); grid(ax,"y")
        if j==0: ax.set_ylabel("Test MCC")
axs[0,0].legend(fontsize=6.5,frameon=False,loc="lower left")
fig.tight_layout(); fig.savefig(f"{F}/fig7_e5_noise.png",dpi=300); plt.close(fig)
print("ok")
