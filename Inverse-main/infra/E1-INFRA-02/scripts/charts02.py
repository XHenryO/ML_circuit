"""Offline plots using true error values. Horizontal scales use test limits or actual units."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Rectangle

NAVY="#122e48"; BLUE="#2866a5"; TEAL="#00786a"; GOLD="#d5762b"; SLATE="#506980"; GRID="#e0e9ef"
def text(fig,x,y,s,size=11,color=NAVY,bold=False,align="left"):
    fig.text(x,y,s,fontsize=size,color=color,weight="bold" if bold else "normal",ha=align,va="center")
def base(n,title,sub,stat="",size=(12,6.7)):
    fig=plt.figure(figsize=size,dpi=155)
    text(fig,.054,.946,"E1-INFRA-02    /    CTLE-IND     •     24 组串行验证",10,TEAL,True)
    text(fig,.945,.946,f"{n:02d}    /    10",10,SLATE,True,"right")
    text(fig,.054,.878,title,20,NAVY,True)
    text(fig,.945,.878,stat,13,TEAL,True,"right")
    text(fig,.054,.815,sub,11,SLATE)
    return fig
def axes(fig,rect=(.106,.214,.835,.53)):
    ax=fig.add_axes(rect)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0,labelsize=10,colors=SLATE,pad=7)
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.set_xlim(-.6,23.6)
    return ax
def finish(fig,path):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    w,h=fig.canvas.get_width_height()
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        b=t.get_window_extent(renderer)
        if b.x0<-.1 or b.x1>w+1 or b.y0<-.1 or b.y1>h+1: raise ValueError(t.get_text())
    for i,t in enumerate(fig.texts):
        if any(t.get_window_extent(renderer).overlaps(v.get_window_extent(renderer)) for v in fig.texts[:i]):
            raise ValueError("text overlap "+t.get_text())
    fig.savefig(path,dpi=fig.dpi,facecolor="white")
    plt.close(fig)
    print(path.name,w,h)
def draw(folder,ids,f,old,new,per,mag,cx,timing,op):
    folder.mkdir(parents=True,exist_ok=True)
    avail={x.name for x in font_manager.fontManager.ttflist}
    font=next(k for k in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC"] if k in avail)
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"text.parse_math":False})
    short=lambda n:n.split("_")[1][-2:]+n.split("_")[2][0]
    labels=[short(x) for x in ids]
    xx=np.arange(24)
    key="01 至 06 表示起始电路。B、N、P、R 依次代表 BASE、NEG、POS、RAND。"
    for j,title,field,limit,unit,file in [(1,"幅频复现误差","gain_rmse_db",.001,"dB","gain_rmse"),
                                        (2,"相频复现误差","phase_rmse_deg",.01,"°","phase_rmse")]:
        y=np.array([v[field] for v in per])
        fig=base(j,title,"每组采用全部 1201 个频点，纵轴按验收上限显示。",f"最大 RMSE   {max(y):.4g} {unit}")
        ax=axes(fig)
        for i in [3.5,7.5,11.5,15.5,19.5]: ax.axvline(i,color=GRID)
        ax.set_ylim(-.05*limit,1.10*limit)
        ax.set_yticks(np.linspace(0,limit,5))
        ax.set_xticks(xx,labels,rotation=50)
        ax.axhline(limit,ls="--",color=GOLD,lw=1.8)
        ax.scatter(xx,y,c=[BLUE if i<16 else TEAL for i in xx],s=48,zorder=3)
        ax.set_ylabel("RMSE（"+unit+"）",color=NAVY,labelpad=8)
        text(fig,.054,.055,key+"   蓝色为 Regular，绿色为 Difficult，橙色虚线为上限。",10,SLATE)
        finish(fig,folder/f"{j:02d}_{file}.png")
    for j,title,mat,file,unit in [(3,"幅频交叉误差","mag","gain_cross","RMSE（dB）"),
                                   (4,"复数频响交叉误差","cx","complex_cross","归一化复数 RMSE")]:
        v=mag if mat=="mag" else cx
        positive=v[v>0]
        fig=base(j,title,"行表示本次样本，列表示历史样本。白格为精确零值，非零误差采用对数色阶。",
                 "唯一对角线最小值    24 / 24",size=(10.6,10))
        ax=fig.add_axes([.135,.117,.619,.655])
        cmap=plt.get_cmap("viridis").copy()
        cmap.set_bad("#ffffff")
        im=ax.imshow(np.ma.masked_equal(v,0),norm=colors.LogNorm(positive.min(),positive.max()),cmap=cmap,interpolation="nearest")
        ax.set_xticks(xx,labels,rotation=62)
        ax.set_yticks(xx,labels)
        ax.tick_params(labelsize=8.6,length=0,pad=5,colors=NAVY)
        for k in [3.5,7.5,11.5,15.5,19.5]:
            ax.axhline(k,color="white",alpha=.65,lw=.8)
            ax.axvline(k,color="white",alpha=.65,lw=.8)
        cb=fig.colorbar(im,cax=fig.add_axes([.789,.242,.020,.45]))
        cb.set_ticks([q for q in [.005,.01,.03,.1,.3,1.,3.,10.,30.] if positive.min()<=q<=positive.max()])
        cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        cb.minorticks_off()
        cb.ax.tick_params(labelsize=10,colors=SLATE)
        cb.ax.set_ylabel(unit,color=SLATE,fontsize=11,labelpad=10)
        text(fig,.789,.19,"非对角最小值",10,SLATE)
        text(fig,.789,.158,f"{positive.min():.6g}",13,TEAL,True)
        text(fig,.055,.035,key,10,SLATE)
        finish(fig,folder/f"{j:02d}_{file}.png")
    durations=np.array([r["end_to_end_s"] for r in timing])
    order=[short(r["candidate_uid"]) for r in timing]
    for j,title,stat,file in [(5,"每组端到端耗时",f"均值   {durations.mean():.3f} s","durations"),
                              (6,"仿真、提取与其他开销","按任务实测分解","stages"),
                              (7,"连续运行的耗时变化",f"后 12 组均值   {durations[12:].mean():.3f} s","trend")]:
        fig=base(j,title,"按 Windows 提交顺序排列。前两组为先导任务，组间间隔单列，不计入柱高或折线。",stat)
        ax=axes(fig)
        ax.set_ylim(0,7.65)
        ax.set_ylabel("端到端耗时（秒）",color=NAVY)
        ax.set_xticks(xx,order,rotation=50)
        ax.axvline(1.5,color=SLATE,lw=1,ls=":")
        if j==5:
            ax.bar(xx,durations,width=.70,color=[GOLD if r["long_duration_flag"] else BLUE for r in timing])
            ax.axhline(np.percentile(durations,95),color=TEAL,ls="--",lw=1.4)
            text(fig,.055,.051,"橙色标记偏慢任务。横向虚线表示全体 P95。   "+key,10,SLATE)
        elif j==6:
            bottom=np.zeros(24)
            for k,name,col in [("spectre_s","Spectre",BLUE),("ocean_s","OCEAN",TEAL),("other_s","其他",GOLD)]:
                v=np.array([r[k] for r in timing])
                ax.bar(xx,v,bottom=bottom,color=col,label=f"{name}   {v.sum()/durations.sum():.1%}",width=.76)
                bottom+=v
            ax.legend(loc="upper right",frameon=False,ncol=3,labelcolor=NAVY,fontsize=10)
            text(fig,.055,.051,"其他开销含共享目录轮询、文件处理及 Windows 验证，无法由现有接口分离纯通信时间。",10,SLATE)
        else:
            ax.plot(xx,durations,marker="o",ms=5.5,lw=1.8,color=BLUE,label="实测")
            ax.plot(xx[3:],np.convolve(durations,np.ones(4)/4,mode="valid"),color=GOLD,lw=2.3,label="最近 4 组均值")
            ax.legend(loc="upper right",frameon=False,ncol=2)
            text(fig,.055,.051,"两阶段任务均保留。首组耗时最长，后续时长随任务小幅波动。",10,SLATE)
        finish(fig,folder/f"{j:02d}_{file}.png")

    for j,title,file in [(8,"典型样本的幅频响应","gain_overlay"),(9,"典型样本的展开相位","phase_overlay")]:
        fig=base(j,title,"选择本次两个先导样本，分别来自原始 Regular 和 Difficult 组。","历史与本次逐点重合")
        ax=axes(fig,(.115,.20,.803,.53))
        ax.set_xscale("log")
        ax.set_xlim(f[0],f[-1])
        ax.grid(axis="x",color=GRID)
        ax.set_xticks(np.logspace(5,11,7),["100 kHz","1 MHz","10 MHz","100 MHz","1 GHz","10 GHz","100 GHz"])
        ax.set_ylabel("增益（dB）" if j==8 else "展开相位（°）",color=NAVY,labelpad=7)
        for name,col in [("E1B04A_001_BASE",BLUE),("E1B04A_005_POS",TEAL)]:
            i=ids.index(name)
            for side,series in enumerate([old[i],new[i]]):
                vals=20*np.log10(abs(series)) if j==8 else np.rad2deg(np.unwrap(np.angle(series)))
                ax.plot(f,vals,color=GOLD if side else col,lw=1.9 if side else 4.2,ls=(0,(5,3)) if side else "-",
                        label=("本次仿真" if i==0 else "_") if side else name[7:]+"  "+per[i]["difficulty"])
        ax.margins(y=.16)
        ax.legend(loc="upper left",frameon=False,ncol=3,fontsize=10)
        text(fig,.055,.060,"横轴为对数频率。橙色虚线为本次仿真，蓝色与绿色实线为对应的历史数据。",10,SLATE)
        finish(fig,folder/f"{j:02d}_{file}.png")
    fig=base(10,"工作点复现汇总","8 项电路量每项比较 24 次，11 项器件量每项比较 48 次（M2 和 M3）。",
             f'{sum(x["exact"] for x in op)} / {len(op)} 项完全相同',size=(11,9.6))
    cols=[.074,.313,.51,.713,.921]
    names=["VDD","输入共模","输出共模","输出差分直流","电源电流","偏置 I8","偏置 I9","供电功耗",
           "VGS","VDS","VTH","VDSAT","ID","gm","gds","cgs","cgd","cdb","region"]
    values=[["项目","单位","比较次数","完全相同","最大绝对误差"]]
    for label,k in zip(names,dict.fromkeys(x["quantity"] for x in op)):
        sel=[x for x in op if x["quantity"]==k]
        values.append([label,sel[0]["unit"],str(len(sel)),str(sum(x["exact"] for x in sel)),f'{max(x["abs_error"] for x in sel):.4g}'])
    for i,parts in enumerate(values):
        y=.745-i*.0337
        if i%2==0:
            fig.add_artist(Rectangle((.054,y-.016),.892,.032,transform=fig.transFigure,color=NAVY if not i else "#eef4f7",zorder=-1))
        for idx,(x,s) in enumerate(zip(cols,parts)):
            text(fig,x,y,s,11,("white" if not i else TEAL if idx==4 else NAVY),idx==4 or i==0,"left" if idx==0 else "right")
    text(fig,.055,.046,"电源电流按供电方向取正，电容保留原符号，region 仅比较编码。详细容差见 op_comparison.csv。",10,SLATE)
    finish(fig,folder/"10_op_summary.png")

