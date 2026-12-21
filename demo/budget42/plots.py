"""Matched PNG / vector PDF diagnostics for Step 4A.2."""
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd
import numpy as np
from budget42.run import (B,T,TOPS,ROOT,REPORT,METHODS,read_npz,csv,jread)
from budget42.analysis import TAB,CASES,KEY,ORDER
from boundary41.metrics import TH

FIG=REPORT/"figures"
PAIRS=[(m,b) for m in METHODS for b in B]
COLORS=["#bf5329","#e39718","#205881","#008d86"]
NAMES=["Random B1","Random B2","NN B1","NN B2"]
STYLES=[dict(color=c,label=n,linestyle="--" if i%2 else "-",lw=1.7) for i,(c,n) in enumerate(zip(COLORS,NAMES))]
plt.rcParams.update({"font.size":9,"axes.titleweight":"bold","axes.spines.top":False,
        "axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True,
        "text.color":"#18394c","axes.labelcolor":"#243e50","pdf.fonttype":42,"axes.edgecolor":"#859bae"})


def make(r,c,title,w=4.1,h=3.1):
    fig,axes=plt.subplots(r,c,figsize=(w*c,h*r+.55),squeeze=False)
    fig.suptitle(title,fontsize=13,weight="bold",y=.99)
    return fig,axes


def save(fig,path,legend=True):
    if legend:
        lines=[plt.Line2D([],[],**s) for s in STYLES]
        fig.legend(handles=lines,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.5,1-.33/fig.get_figheight()))
    fig.tight_layout(rect=(0,0,1,1-(.64 if legend else .38)/fig.get_figheight()))
    for ext in ["png","pdf"]:
        fig.savefig(path.with_suffix("."+ext),dpi=160,bbox_inches="tight")
    plt.close(fig)


def part(df,idx):
    m,b=PAIRS[idx]
    return df[(df.method==m)&(df.boundary==b)]


def axis(ax,label,budget=True):
    if budget:
        ax.set_xscale("log")
        ax.set_xticks(T,[str(v) for v in T])
        ax.minorticks_off()
    ax.set(xlabel="Adam updates",ylabel=label)


def series(ax,df,x,y,label,log=False):
    for i,s in enumerate(STYLES):
        d=part(df,i).sort_values(x)
        ax.plot(d[x],d[y],marker="o",ms=3.5,**s)
    if log:
        ax.set_yscale("log")
    if x=="step":
        ax.set_xscale("symlog",linthresh=50)
        ax.set_xticks([0,50,200,500,1000,2000],["0","50","200","500","1k","2k"])
    axis(ax,label,x=="budget")


def figures(run):
    FIG.mkdir(parents=True,exist_ok=True)
    a=csv(TAB/"summary.csv").query("level=='winner' and topology=='All'")
    conv=csv(TAB/"convergence.csv").query("level=='continuous_winner'")
    conv0=conv[conv.topology=="All"]
    frame=csv(run/"candidate_results.csv")
    for file,y,title in [("01_quantized","rmse","Quantized winners | mean per-target RMSE"),
                         ("02_continuous","best_weighted","Best continuous start to date | weighted RMSE")]:
        fig,axs=make(1,3,title)
        for ax,g in zip(axs.flat,ORDER):
            d=a[a.scope==g]
            ax.set_title(f"{g}   n={int(d.n.iloc[0])}")
            if y=="rmse":
                series(ax,d,"budget",y,"Full band (dB)")
            else:
                series(ax,conv0[conv0.scope==g],"step",y,"Weighted (dB, log)",True)
        save(fig,FIG/file)
    for file,terms,heading in [
       ("03_bands",[("rmse","Full-band mean (dB)"),("core","10–40 GHz mean (dB)")],"Quantized prediction errors"),
       ("08_boundary",[("quant_hit","Quantized at wall (%)"),("persistent","Persistent outward (%)")],"Boundary effects on selected starts")]:
        fig,axs=make(2,3,heading)
        for j,g in enumerate(ORDER):
            d=a[a.scope==g].copy()
            axs[0,j].set_title(f"{g}   n={int(d.n.iloc[0])}")
            for i,(y,label) in enumerate(terms):
                if "%" in label:
                    d[y]*=100
                series(axs[i,j],d,"budget",y,label)
        save(fig,FIG/file)
    rates=csv(TAB/"predicted_pass_rates.csv").query("level=='winner' and topology=='All' and band=='both'")
    fig,axs=make(3,5,"GNN Predicted Pass Rate | full and core jointly",w=3.1,h=2.3)
    for j,v in enumerate(TH):
        for i,g in enumerate(ORDER):
            d=rates[(rates.scope==g)&(rates.threshold_db==v)]
            ax=axs[i,j]
            ax.set_title(f"{g} n={int(d.n.iloc[0])}  |  {v:g} dB")
            series(ax,d,"budget","pct","Pass (%)")
            ax.set_ylim(-4,104)
    save(fig,FIG/"04_thresholds")
    fig,axs=make(1,3,"Random minus NN | paired full-band gap at equal budgets")
    for ax,g in zip(axs.flat,ORDER):
        d=a[a.scope==g]
        for i,b in enumerate(B):
            gap=part(d,i).sort_values("budget").rmse.values-part(d,i+2).sort_values("budget").rmse.values
            ax.plot(T,gap,"o-",color=COLORS[i],label=b)
        ax.axhline(0,lw=.8,color="#343d4b")
        ax.set_title(f"{g}   n={int(d.n.iloc[0])}")
        axis(ax,"Gap (dB)")
        ax.legend(frameon=False)
    save(fig,FIG/"05_gap",False)
    fig,axs=make(2,4,"Continuous best weighted RMSE | topology and stratum",w=3.6)
    for j,t in enumerate(TOPS):
        for i,g in enumerate(["Regular","Difficult"]):
            x=conv[(conv.scope==g)&(conv.topology==t)]
            ax=axs[i,j]
            ax.set_title(f"{t} · {g} n={int(x.n.iloc[0])}")
            series(ax,x,"step","best_weighted","Weighted (dB, log)",True)
    save(fig,FIG/"06_topologies")
    fig,axs=make(2,4,"Matched quantized candidates | one line per target",w=3.45)
    for i in range(4):
        d=part(frame,i)
        for j,diff in enumerate([False,True]):
            u=d[d.category.eq("difficult")==diff]
            ax=axs[j,i]
            for _,p in u.groupby("target_uid"):
                ax.plot(p.budget,p.rmse,alpha=.48,color=COLORS[i],lw=.85,marker=".",ms=3)
            ax.plot(T,u.groupby("budget").rmse.mean(),color="#192f44",lw=2.2)
            ax.set_yscale("log")
            ax.set_title(NAMES[i]+(" · Difficult n=8" if diff else " · Regular n=32"))
            axis(ax,"Full (dB, log)")
    save(fig,FIG/"07_pairs",False)
    fig,axs=make(2,2,"Training support and error | 40 targets per panel")
    for i,ax in enumerate(axs.flat):
        x=part(frame,i)
        for k,t in enumerate(T):
            d=x[x.budget==t]
            for risk,m in [(False,"o"),(True,"x")]:
                u=d[d.risk==risk]
                ax.scatter(u.k20,u.rmse,color=COLORS[k],s=19,marker=m,alpha=.7,label=str(t) if not risk else None)
        ax.set_yscale("log")
        ax.set_title(NAMES[i]+"   |   × flagged")
        ax.set(xlabel="K20 distance (normalized RMS)",ylabel="Full (dB, log)")
        ax.legend(fontsize=7,ncol=2,frameon=False)
    save(fig,FIG/"09_support",False)
    fig,axs=make(2,3,"Influence and synchronized exclusion | full-band RMSE")
    influence=csv(TAB/"influence.csv").query("scope=='Full' and metric=='rmse'")
    for j,g in enumerate(["Full","B38","C37","D_clean","AllClean"]):
        d=a[a.scope==g]
        ax=axs.flat[j]
        ax.set_title(f"{g}   n={int(d.n.iloc[0])}")
        series(ax,d,"budget","rmse","Mean full (dB)")
    ax=axs.flat[5]
    ax.set_title("Full n=40 · largest UID")
    series(ax,influence.groupby(KEY,as_index=False).share_pct.max(),"budget","share_pct","Squared error share (%)")
    for threshold in (10,25,50):
        ax.axhline(threshold,color="#777777",ls=":",lw=.8)
    save(fig,FIG/"10_sensitivity")
    fig,axs=make(1,3,"GPU time and quantized mean RMSE | cumulative time per three starts")
    for ax,g in zip(axs.flat,ORDER):
        d=a[a.scope==g]
        series(ax,d,"seconds","rmse","Mean full (dB)")
        ax.set_title(f"{g}   n={int(d.n.iloc[0])}")
        ax.set_xlabel("Optimization (s per target)")
    save(fig,FIG/"12_time")


def cases(run):
    candidates=csv(run/"candidate_results.csv")
    starts=csv(run/"all_starts.csv")
    devices=csv(run/"parameter_diagnostics.csv")
    targets=csv(run/"targets.csv")
    pack=read_npz(run/"targets.npz")
    pred=read_npz(run/"predictions.npz")
    hz=pack["hz200"]/1e9
    for short in jread(REPORT/"analysis_summary.json")["cases"]:
        path=CASES/short
        path.mkdir(exist_ok=True)
        d=candidates[candidates.short==short]
        ensure_size=len(d)
        if ensure_size!=16:
            raise ValueError(short)
        d.to_csv(path/"candidates.csv",index=False)
        starts[starts.short==short].to_csv(path/"starts.csv",index=False)
        v=devices[devices.short==short]
        v.to_csv(path/"devices.csv",index=False)
        y=pack["target_db"][targets.index[targets.target_uid==d.target_uid.iloc[0]][0]]
        fig,axs=make(2,2,f"{short}   |   target and quantized predictions (one target)",w=5.6)
        for ax,t in zip(axs.flat,T):
            ax.semilogx(hz,y,color="black",lw=2.1,label="Target")
            for i,s in enumerate(STYLES):
                p=part(d[d.budget==t],i).iloc[0]
                ax.semilogx(hz,pred["quantized_db"][int(p.prediction_row)],**s)
            ax.axvspan(10,40,color="#61778a",alpha=.10)
            ax.set(title=f"{t} updates · black = target",xlabel="Frequency (GHz)",ylabel="Magnitude (dB)")
        save(fig,path/"response")
        fig,axs=make(2,2,f"{short}   |   continuous loss by start",w=5.5)
        traces=[]
        for i,ax in enumerate(axs.flat):
            u=part(d,i).sort_values("budget")
            a=read_npz(run/"batches"/(u.batch.iloc[0]+".npz"))
            traces.append(a)
            for j in range(3):
                ax.semilogy(a["loss"][:,j],lw=1,color=COLORS[j],label=f"Start {j+1}")
            ax.set(title=NAMES[i]+" | winners "+" → ".join(map(str,u.start)),ylabel="Continuous loss (dB²)",xlabel="Adam updates")
            ax.legend(frameon=False,fontsize=8)
        save(fig,path/"loss",False)
        names=v.field.unique()
        fig,axs=make(len(names),4,f"{short}   |   SI trajectories, three starts per panel",w=3.5,h=1.65)
        for i,a in enumerate(traces):
            for h,name in enumerate(names):
                ax=axs[h,i]
                for j in range(3):
                    ax.plot(a["si"][:,j,h],color=COLORS[j],lw=.85)
                if h==0:
                    ax.set_title(NAMES[i]+" · starts 1/2/3")
                if i==0:
                    ax.set_ylabel(name,fontsize=8)
                if h==len(names)-1:
                    ax.set_xlabel("Adam updates")
                ax.tick_params(labelsize=7)
        save(fig,path/"parameters",False)
        print(short,flush=True)


if __name__=="__main__":
    directory=ROOT/sys.argv[1]
    figures(directory)
    cases(directory)
