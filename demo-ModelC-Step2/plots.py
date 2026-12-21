from data import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9db3c2','text.color':'#163451','axes.labelcolor':'#143451','xtick.color':'#426071','ytick.color':'#426071','axes.grid':True,'grid.alpha':.17,'font.size':10,'axes.titlelocation':'left','axes.titlepad':8})
colors={'y':'#142d4b','C0':'#d06a27','C1':'#8965a7','C6':'#008875'}
models=['C0','C1','C6']
Path('fig').mkdir(exist_ok=True)
def export(fig,key):
    fig.tight_layout(pad=1.25)
    fig.savefig('fig/'+key+'.png',dpi=126,bbox_inches='tight')
    plt.close(fig)
def trace(ax):
    ax.set_xscale('log')
    ax.set_xlim(.0001,100)
    ax.set_xticks([.0001,.001,.01,.1,1,10,100],['100k','1M','10M','100M','1G','10G','100G'])
    ax.axvspan(10,40,color='#a8c8d4',alpha=.22,lw=0)
data=pd.read_csv('per_uid.csv')
cases=pd.read_csv('cases.csv')
for split in ['test','val','train']:
    a=dict(np.load('curves_'+split+'.npz'))
    f=a['f']/1e9
    d=data[data.split==split]
    z=cases[cases.split==split].drop_duplicates('row')
    for start in range(0,len(z),6):
        page=z.iloc[start:start+6]
        fig,axes=plt.subplots((len(page)+1)//2,2,figsize=(12,3.25*((len(page)+1)//2)),squeeze=False)
        for ax in axes.flat:ax.set_visible(False)
        for ax,r in zip(axes.flat,page.itertuples()):
            ax.set_visible(True)
            for k,sty,wd in [('y','-',2.8),('C0',':',1.5),('C1','-.',1.4),('C6','--',1.5)]:
                ax.plot(f,a[k][r.row],sty,lw=wd,color=colors[k],label='Spectre' if k=='y' else k)
            ax.set_title(f"{r.uid.split('|')[-1]}   {r.case}    C6  {r.C6_full:.3f} dB",fontsize=10)
            ax.set_ylabel('增益 / dB')
            ax.legend(fontsize=8,loc='best',ncol=2)
            trace(ax)
        export(fig,'cases_'+split+str(start//6))
    if split!='test':continue
    fig,axes=plt.subplots(1,3,figsize=(13,3.45))
    res=pd.read_csv('residual_test.csv')
    for ax,k in zip(axes,models):
        p,q,m,v,u=[res[k+'_'+str(j)].values for j in [5,25,50,75,95]]
        ax.axhline(0,color='#334451',lw=.8)
        ax.fill_between(f,p,u,color=colors[k],alpha=.15,label='P5–P95')
        ax.fill_between(f,q,v,color=colors[k],alpha=.3,label='P25–P75')
        ax.plot(f,m,color=colors[k],label='中位数')
        trace(ax)
        ax.set_title(k+'    预测 − Spectre / dB')
        ax.legend(fontsize=8,loc='best')
    export(fig,'bands')
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.4))
    for ax,band in zip(axes,['full','core']):
        for k in models:
            e=np.sort(d[k+'_'+band])
            ax.step(e,np.arange(1,len(e)+1)/len(e)*100,color=colors[k],label=k)
        ax.set_xscale('log')
        ax.set_title(('全带' if band=='full' else '10–40 GHz')+'   累计占比 / %')
        ax.set_xlabel('逐曲线 RMSE / dB')
        ax.legend()
    export(fig,'cdf')
    extra={'IND':['zeta','fLC_GHz'],'RC':['fc_GHz','gap_dec'],'Path':['cancel_ratio','filter_MHz']}[top]
    fields=order+['drop_V','true_boost']+extra
    nr=(len(fields)+2)//3
    fig,axes=plt.subplots(nr,3,figsize=(12,2.7*nr))
    for ax in axes.flat:ax.set_visible(False)
    for ax,n in zip(axes.flat,fields):
        ax.set_visible(True)
        for flag,color,lab in [(True,'#008875','OP 通过'),(False,'#cb6327','OP 未通过')]:
            h=d[d.passed==flag]
            ax.scatter(h[n],h.C6_full,c=color,s=9,alpha=.5,label=lab,edgecolors='none')
        ax.set_xlabel(n)
        ax.set_ylabel('C6 全带 / dB')
        ax.set_yscale('log')
    axes[0,0].legend(fontsize=8)
    export(fig,'parameters')
    if top=='Path':
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,n,label in zip(axes,['cancel_ratio','drop_V'],['主辅抵消比','负载压降 / V']):
            ax.scatter(d[n],abs(d.C6_err_lf),s=13,color='#157a8b',alpha=.65)
            c=d.loc[d.C6_full.idxmax()]
            ax.scatter([c[n]],[abs(c.C6_err_lf)],s=45,color='#c4502e',label='MP_4B_001097')
            ax.set_xlabel(label)
            ax.set_yscale('log')
            ax.set_ylabel('100 kHz 绝对偏差 / dB')
            ax.legend(loc='lower left')
        export(fig,'cancellation')

