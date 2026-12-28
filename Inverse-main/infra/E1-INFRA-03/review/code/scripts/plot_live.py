"""Local report figure from completed jobs and archived references. No worker calls."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from accept_after_install import OUT,EXP,references

def main():
    selected,hist=references()
    with (OUT/"timing_summary.csv").open(encoding="utf8") as s:
        rows=list(csv.DictReader(s))
    with (OUT/"dataset/sampling_manifest.csv").open(encoding="utf8") as s:
        names={r["candidate_uid"]:r["sample_id"] for r in csv.DictReader(s)}
    f=np.load(OUT/"dataset/frequency_raw.npy",allow_pickle=False)
    with np.load(OUT/"dataset/ac_response.npz",allow_pickle=False) as z:
        results=dict(zip(z["sample_ids"].tolist(),z["H_real"]+1j*z["H_imag"]))
    colors=["#0C6B9C","#B8511A","#008675"]
    labels=["A1   001_BASE","A2   005_POS","B1   003_NEG"]
    ink="#172D43"
    matplotlib.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
        "text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"font.size":10.5})
    fig=plt.figure(figsize=(12.8,7.65),facecolor="white")
    fig.text(.082,.942,"三组实测频响与历史值逐点一致",fontsize=21,weight="bold")
    fig.text(.082,.893,"CTLE-IND    /    100 kHz 至 100 GHz    /    每组 1,201 点    /    实线为本次仿真，空心圆为历史抽样",color="#425C70",fontsize=11)
    fig.text(.952,.95,"E1-INFRA-03",ha="right",fontsize=12,color="#42627A",weight="bold")
    a=fig.add_axes([.082,.505,.397,.289])
    b=fig.add_axes([.572,.505,.38,.289])
    for i,row in enumerate(rows):
        cid=row["candidate_id"]
        new=results[names[cid]]
        ref=hist[selected[cid]["sample_id"]]
        assert np.array_equal(new,ref)
        for ax,fn in [(a,lambda v:20*np.log10(np.abs(v))),(b,lambda v:np.angle(v,deg=True))]:
            ax.semilogx(f,fn(new),lw=2.1,color=colors[i],label=labels[i])
            idx=np.arange(14+i*10,len(f),80)
            ax.plot(f[idx],fn(ref)[idx],linestyle="none",marker="o",ms=4,mec=colors[i],mfc="white",mew=1.3)
    for ax,title in [(a,"增益  /  dB"),(b,"相位主值  /  °")]:
        ax.set_xlim(1e5,1e11)
        ax.set_xticks(10.**np.arange(5,12),["100 k","1 M","10 M","100 M","1 G","10 G","100 G"])
        ax.minorticks_off()
        ax.set_title(title,loc="left",fontsize=12,pad=10,weight="bold")
        ax.set_xlabel("频率  /  Hz")
        ax.grid(color="#DDE6EB",linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.legend(handles=a.get_lines()[::2],loc="upper right",bbox_to_anchor=(.964,.881),ncol=3,frameon=False,fontsize=10)
    ax=fig.add_axes([.082,.108,.87,.195])
    ax.set_title("端到端耗时  /  秒",loc="left",weight="bold",fontsize=12,pad=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#DDE6EB",lw=.7)
    ax.spines[:].set_visible(False)
    ax.set_yticks([0,1,2],["A1","A2","B1"])
    ax.set_xlim(0,6.65)
    ax.set_ylim(2.52,-.55)
    for i,row in enumerate(rows):
        spec,ocean,total=map(float,[row["spectre_s"],row["ocean_s"],row["wall_s"]])
        left=0
        for j,(stage,v,clr) in enumerate([("Spectre",spec,"#255778"),("OCEAN",ocean,"#158775"),("其他",total-spec-ocean,"#DBE5EB")]):
            ax.barh(i,v,height=.63,left=left,color=clr)
            ax.text(left+v/2,i,stage+"   %.3f"%v,fontsize=9.4,ha="center",va="center",color="white" if j<2 else ink)
            left+=v
        ax.text(total+.07,i,"%.3f"%total,va="center",weight="bold",fontsize=10)
    fig.text(.082,.031,"其他耗时包含请求受理、排队、回传、校验和确认。三组均开启四路 AC 审计，样本量不足以判断性能趋势。",fontsize=10,color="#425C70")
    fig.savefig(EXP/"reports/live_summary.png",dpi=140)
if __name__=="__main__":main()
