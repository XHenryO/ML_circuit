"""Noninteractive scientific figures with fixed physical scales and text-bound checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib import font_manager as fm
import numpy as np

NAVY="#142D47"
INK="#17354E"
BLUE="#245797"
TEAL="#00796D"
ORANGE="#DC611B"
GREY="#4C6679"
GRID="#DDE6EC"

def label(fig,x,y,s,size=12,c=INK,weight="normal",ha="left"):
    return fig.text(x,y,s,fontsize=size,color=c,weight=weight,ha=ha,va="center")

def box(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor="none",transform=fig.transFigure,zorder=-1))

def heading(fig,no,title,metric):
    box(fig,.054,.857,.006,.096,TEAL)
    label(fig,.076,.937,"E1-INFRA-01    /    CTLE-IND    /    C3B_041",11,TEAL,"bold")
    label(fig,.076,.878,title,21,NAVY,"bold")
    label(fig,.948,.932,"%02d   /   06"%no,11,GREY,"bold","right")
    label(fig,.948,.873,metric,14,TEAL,"bold","right")

def finish(fig,path):
    fig.canvas.draw()
    rend=fig.canvas.get_renderer()
    w,h=fig.canvas.get_width_height()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            b=t.get_window_extent(rend)
            if b.x0 < -1 or b.y0 < -1 or b.x1>w+1 or b.y1>h+1:
                raise ValueError("clipped label "+repr(t.get_text()))
    # Compare every pair of figure-level labels (e.g. table cells) at the rendered size.
    for i,t in enumerate(fig.texts):
        b=t.get_window_extent(rend)
        for other in fig.texts[:i]:
            if b.overlaps(other.get_window_extent(rend)):
                raise ValueError(f"label overlap {t.get_text()} / {other.get_text()}")
    fig.savefig(path,dpi=fig.dpi,facecolor="white",metadata={"Title":path.stem,"Author":"E1-INFRA-01"})
    print(path.name,w,h)
    plt.close(fig)

def axis():
    fig=plt.figure(figsize=(11.6,6.4),dpi=160)
    ax=fig.add_axes([.113,.207,.817,.515])
    ax.set_xscale("log")
    ax.set_xlim(1e5,1e11)
    ax.xaxis.set_major_locator(FixedLocator(10.**np.arange(5,12)))
    ax.xaxis.set_major_formatter(FixedFormatter(["100 kHz","1 MHz","10 MHz","100 MHz","1 GHz","10 GHz","100 GHz"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major",color=GRID,lw=.85)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both",which="major",labelsize=11,colors=GREY,length=0,pad=9)
    ax.tick_params(which="minor",length=2,color=GRID)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("频率（对数坐标）",fontsize=11,color=GREY,labelpad=10)
    return fig,ax

def draw(folder,f,series,rows,m):
    folder.mkdir(exist_ok=True)
    available={x.name for x in fm.fontManager.ttflist}
    font=next((v for v in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC"] if v in available),None)
    if not font:
        raise ValueError("Install a Chinese font for --plots, or omit that option.")
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"text.parse_math":False})
    g0,g1,u0,u1,ge,pe,ce=series
    for no,stem,title,y0,y1,unit,metric,caption in [
        (1,"gain_overlay","差分增益",g0,g1,"增益（dB）",
         f'峰值  {m["peak_gain_replay_db"]:.4f} dB    /    {m["peak_replay_raw_hz"]/1e9:.5f} GHz',
         f'100 kHz 增益 {g1[0]:.6f} dB。全频 RMSE 为 {m["gain_rmse_db"]:.3g} dB，峰值频率差为 {m["peak_raw_delta_hz"]:.3g} Hz。'),
        (2,"phase_overlay","展开后的差分相位",u0,u1,"相位（°）",
         f'全频相位 RMSE   {m["phase_rmse_deg"]:.3g}°',
         '两条曲线分别从 100 kHz 起沿频率轴展开。误差由复数共轭乘积的主值计算，避免跨越 ±180° 时产生假跳变。')]:
        fig,ax=axis()
        heading(fig,no,title,metric)
        ax.plot(f,y0,color=BLUE,lw=3.7,label="历史 Spectre",solid_capstyle="round")
        ax.plot(f,y1,color=ORANGE,lw=2.0,ls=(0,(5,3)),label="本次 Spectre")
        ax.margins(y=.13)
        ax.set_ylabel(unit,fontsize=12,color=INK,labelpad=10)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1.015),frameon=False,ncol=2,
                  fontsize=11,labelcolor=INK,handlelength=3.2,borderaxespad=0.)
        label(fig,.932,.774,"1201 个频点   /   每十倍频程 200 点",10.5,GREY,ha="right")
        if no==1:
            j=int(np.argmax(y1))
            ax.scatter([f[j]],[y1[j]],s=65,edgecolors=BLUE,facecolors="white",linewidth=2,zorder=5)
        label(fig,.056,.044,caption,10.5,GREY)
        finish(fig,folder/f"{no:02d}_{stem}.png")

    for no,stem,title,values,unit,scale,suffix,caption in [
        (3,"gain_error","幅频误差",ge,"增益差（dB）",.01," dB",
         "虚线为单点绝对误差上限 ±0.01 dB。全频 RMSE 的验收上限为 0.001 dB。"),
        (4,"phase_error","相频误差",pe,"相位差（°）",.1,"°",
         "虚线为单点绝对误差上限 ±0.1°。浮点舍入产生的微小残差按原值绘制，在此尺度上与零线重合。"),
        (5,"complex_error","复数频响绝对误差",ce,"|H 本次 − H 历史|",1e-4,"",
         "纵轴表示无量纲绝对误差。验收采用全频归一化复数 RMSE，上限 1e-4，不对单点设限。")]:
        fig,ax=axis()
        heading(fig,no,title,f"最大绝对误差   {max(abs(values)):.4g}{suffix}")
        label(fig,.113,.774,"本次减历史" if no!=5 else "本次与历史之差的模",11,TEAL,"bold")
        label(fig,.932,.774,"全频保留 1201 点   /   纵轴为线性刻度",10.5,GREY,ha="right")
        if no!=5:
            for val in (-scale,scale):
                ax.axhline(val,color=ORANGE,ls=(0,(5,4)),lw=1.25)
            ax.set_ylim(-1.18*scale,1.18*scale)
            ax.set_yticks(np.linspace(-scale,scale,5))
        else:
            ax.set_ylim(0,scale*1.08)
            ax.set_yticks(np.linspace(0,scale,5),["0","2.5e-5","5.0e-5","7.5e-5","1.0e-4"])
        ax.set_ylabel(unit,fontsize=12,color=INK,labelpad=11)
        ax.plot(f,values,color=TEAL,lw=2.6,clip_on=False)
        label(fig,.056,.044,caption,10.5,GREY)
        finish(fig,folder/f"{no:02d}_{stem}.png")
    op_table(folder,rows)

def op_table(folder,rows):
    fig=plt.figure(figsize=(12,10.2),dpi=160)
    heading(fig,6,"直流与器件工作点对照",f'{sum(r["exact"] for r in rows)} / {len(rows)} 项完全相同')
    fields={(r["scope"],r["quantity"]):r for r in rows}
    ctle=["VDD","输入共模","输出共模","输出差分直流","电源供电电流","偏置电流 I8","偏置电流 I9","供电功耗"]
    def fmt(x):
        return f"{x:.10g}"
    def line(y,parts,xpos,head=False,band=False):
        if head or band:
            box(fig,.054,y-.015,.894,.030,NAVY if head else "#F0F5F7")
        for j,(part,x) in enumerate(zip(parts,xpos)):
            label(fig,x,y,part,10.5,"white" if head else (TEAL if j==len(parts)-1 else INK),
                  "bold" if head else "normal","left" if j==0 else "right")
    ccols=[.071,.36,.56,.76,.93]
    line(.807,["电路量","单位","历史","本次","绝对误差"],ccols,True)
    for i,(r,n) in enumerate(zip(rows,ctle)):
        line(.775-.031*i,[n,r["unit"],fmt(r["history"]),fmt(r["replay"]),fmt(r["abs_error"])],ccols,band=i%2==1)
    mcols=[.071,.209,.362,.515,.67,.824,.93]
    line(.494,["器件量","单位","M2 历史","M2 本次","M3 历史","M3 本次","误差最大值"],mcols,True)
    names=["VGS","VDS","VTH","VDSAT","ID","gm","gds","cgs","cgd","cdb","region"]
    for i,(r,n) in enumerate(zip(rows[8:19],names)):
        s=fields["M3",r["quantity"]]
        line(.462-i*.031,[n,r["unit"] if r["unit"]!="code" else "编码",fmt(r["history"]),
             fmt(r["replay"]),fmt(s["history"]),fmt(s["replay"]),fmt(max(r["abs_error"],s["abs_error"]))],
             mcols,band=i%2==1)
    label(fig,.055,.093,"电源电流按供电方向取正。电容保持模型原始符号，region 按原始编码比较。",11,GREY)
    label(fig,.055,.057,"表中数值保留最多 10 位有效数字，完整精度及各项容差见 op_comparison.csv。",11,GREY)
    finish(fig,folder/"06_operating_points.png")
