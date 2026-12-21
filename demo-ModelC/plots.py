from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b2bec8','text.color':'#132f43','axes.labelcolor':'#132f43','xtick.color':'#426071','ytick.color':'#426071','axes.grid':True,'grid.alpha':.18,'font.size':10,'axes.titlelocation':'left','axes.titlepad':9})
colors={'y':'#132f43','C0':'#cb6327','C1':'#7961ac','C8':'#008875'}
def export(fig,name):
    fig.tight_layout(pad=1.45)
    fig.savefig('fig/'+name+'.png',dpi=142,bbox_inches='tight')
    plt.close(fig)
def trace(ax,f):
    ax.set_xscale('log')
    ax.set_xlim(.0001,100)
    ax.set_xticks([.0001,.001,.01,.1,1,10,100],['100k','1M','10M','100M','1G','10G','100G'])
    ax.axvspan(10,40,color='#b9cbd4',alpha=.22,lw=0)
cases=pd.read_csv('cases.csv')
data=pd.read_csv('per_uid.csv')
Path('fig').mkdir(exist_ok=True)
for split in ['test','val','train']:
    a=dict(np.load('curves_'+split+'.npz'))
    f=a['f']/1e9
    d=data[data.split==split]
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    quant={'Hz':a['f']}
    for ax,k in zip(axes,['C0','C1','C8']):
        r=a[k]-a['y']
        p,q,m,v,u=np.percentile(r,[5,25,50,75,95],axis=0)
        quant.update({k+str(i):b for i,b in zip([5,25,50,75,95],[p,q,m,v,u])})
        ax.axhline(0,color='#334451',lw=.9)
        ax.fill_between(f,p,u,color=colors[k],alpha=.15,label='P5–P95')
        ax.fill_between(f,q,v,color=colors[k],alpha=.28,label='P25–P75')
        ax.plot(f,m,color=colors[k],label='中位数')
        trace(ax,f)
        ax.set_title(k+'   预测值 − Spectre  / dB')
        ax.legend(fontsize=8,loc='lower left')
    pd.DataFrame(quant).to_csv('residual_'+split+'.csv',index=False)
    export(fig,'bands_'+split)
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.5))
    for ax,band in zip(axes,['full','core']):
        for k in ['C0','C1','C8']:
            e=np.sort(d[k+'_'+band])
            ax.step(e,np.arange(1,len(e)+1)/len(e)*100,color=colors[k],label=k)
        ax.set_xscale('log')
        ax.set_title(('全带' if band=='full' else '10–40 GHz')+'   累计占比 / %')
        ax.set_xlabel('逐曲线 RMSE / dB')
        ax.legend()
    export(fig,'cdf_'+split)
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,v,scale,n in zip(axes.flat,a['x'].T,[1e6,1e9,1,1,1e15,1e3],['W / μm','L / nm','RL / Ω','Rs / Ω','CS / fF','ibias / mA']):
        for m,col,label in [(a['passed'],'#008875','OP 通过'),(~a['passed'],'#cb6327','OP 未通过')]:
            ax.scatter(v[m]*scale,d.C8_full.to_numpy()[m],s=9,alpha=.43,label=label,c=col,edgecolors='none')
        ax.set_yscale('log')
        ax.set_xlabel(n)
        ax.set_ylabel('C8 全带 RMSE / dB')
    axes[0,0].legend(fontsize=8)
    export(fig,'params_'+split)
    z=cases[cases.split==split].drop_duplicates('row')
    for page in range(0,len(z),6):
        fig,axes=plt.subplots(3,2,figsize=(12,9))
        for ax in axes.flat:ax.set_visible(False)
        for ax,row in zip(axes.flat,z.iloc[page:page+6].itertuples()):
            ax.set_visible(True)
            i=row.row
            ax.set_title(row.uid.split('|')[-1]+'     '+row.case+'      C8 %.3f dB'%row.C8_full,fontsize=10)
            for k,sty,wd in [('y','-',2.7),('C0',':',1.6),('C1','-.',1.5),('C8','--',1.4)]:
                ax.plot(f,a[k][i],sty,color=colors[k],lw=wd,label='Spectre' if k=='y' else k)
            ax.set_ylabel('增益 / dB')
            trace(ax,f)
            ax.legend(loc='best',fontsize=8,ncol=2)
        export(fig,'curves_'+split+str(page//6))

