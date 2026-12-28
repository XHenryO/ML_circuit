"""Build the meeting figure directly from the sealed B tables."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from e2e.physical.plots import canvas,COL,finish
from e2e.physical.store import verify
out=Path(__file__).resolve().parent
(out/'figures').mkdir(exist_ok=True)
v=root/'review/e1b02b/B-20261228T015610Z-49e98d'
verify(v)
def table(k):return pd.read_csv(v/(k+'.csv'),dtype={'series':str})
d=table('topk_regret').query("fc==40 and rule=='cal' and metric=='mse' and series=='pooled' and pool=='Pass'")
fig,ax=canvas('40 GHz    /    High correlation can hide top-candidate errors',
    '1,472 OP-pass designs   /   calibration MSE selects candidates   /   AC test MSE evaluates them   /   no test-based tuning')
for t,g in d.groupby('topology'):
    g=g.sort_values('count')
    ax[0].semilogx(g['count'],g.recall*100,'o-',ms=4,lw=2 if t=='All' else 1,label=t)
    ax[1].semilogx(g['count'],g.regret*1e3,'o-',ms=4,lw=2 if t=='All' else 1,label=t)
ax[0].legend(fontsize=7,ncol=2)
ax[0].set(title='8 SPS   /   Top-K recall (%)',xlabel='K')
ax[1].set(title='8 SPS   /   Regret after AC review (x 1000)',xlabel='K')
z=table('best_candidates').query("fc==40 and rule=='cal' and metric=='mse' and series=='42' and pool=='Pass' and topology=='All'").sort_values('s')
x=table('coarse_to_fine').query('fc==40 and k==1').sort_values('s')
ax[2].bar(np.arange(4)-.17,z.pred_best_rank,.34,label='Same-grid AC rank')
ax[2].bar(np.arange(4)+.17,x.pred_rank,.34,label='64 SPS AC rank')
ax[2].set(xticks=np.arange(4),xticklabels=['8   IND','16   IND','32   SD','64   SD'],xlabel='Prediction grid and chosen topology',title='First pick under two references   /   seed 42')
ax[2].legend(fontsize=8)
r=table('sensitivity128').query("fc==40").groupby('uid').mean(numeric_only=True).nsmallest(5,'P1_cal_mse')
for i,k in enumerate(['P1_cal_mse','AC80_mse','AC90_mse']):
    ax[3].bar(np.arange(5)+i*.25,r[k]*1e3,.25,label=['P1 cal','P3 test, 80 GHz','P3 test, 90 GHz'][i])
ax[3].set(title='128 SPS shortlist   /   MSE (x 1000)',xticks=np.arange(5)+.25,xlabel='Ordered by P1 calibration MSE')
ax[3].set_xticklabels([k.split('|')[-1] for k in r.index],fontsize=7)
ax[3].legend(fontsize=7)
finish(fig,out,'focus40')

