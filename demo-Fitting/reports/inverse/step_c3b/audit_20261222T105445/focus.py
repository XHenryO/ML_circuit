from pathlib import Path
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
out=Path(__file__).resolve().parent
with (out/'curves_200.csv').open(encoding='utf8',newline='') as stream:
    rows=list(csv.DictReader(stream))
keys=list(rows[0])[8:];freq=np.array(keys,float)/1e9
cases=[('MP_4A_000767','C'),('PATH_4C_D_001218','C'),('RC_4C_D_001651','D'),('IND_4A_000731','B')]
fig,ax=plt.subplots(4,2,figsize=(12,12),layout='constrained')
for i,(short,group) in enumerate(cases):
    pool={(r['model'],r['curve']):np.array([r[k] for k in keys],float) for r in rows if r['group']==group and r['target_uid'].split('|')[-1]==short}
    y=pool['C','target']
    for j in range(2):
        a=ax[i,j]
        a.axvspan(10,40,color='#d3e8f6',alpha=.6)
        a.semilogx(freq,y if not j else y*0,color='#263644',lw=1.4,label='Target')
        for m,color in [('C','#007e74'),('GNN','#c04e24')]:
            for name,style in [('Spectre','-'),('prediction','--')]:
                v=pool[m,name]
                a.semilogx(freq,v-y if j else v,style,color=color,lw=1.5,label=m+' '+name)
        a.set_title(short+'  /  '+group if not j else 'Residual to target (dB)',loc='left',fontsize=11)
        a.set_ylabel('dB');a.grid(alpha=.2);a.set_xlim(freq[0],freq[-1])
        if i==3:a.set_xlabel('Frequency (GHz)')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=5,frameon=False)
fig.savefig(out/'focus.png',dpi=150)

