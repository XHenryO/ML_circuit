"""Supplementary checks of RC dependence, drift and wall attribution."""
from pathlib import Path
import pandas as pd, numpy as np,sys
D=Path(__file__).resolve().parents[1]
R=D/'results/inverse/STEP4A_1'/sys.argv[1]
T=D/'reports/inverse_step4a_1_boundary_analysis/tables'
def read(f):return pd.read_csv(T/(f+'.csv'),float_precision='round_trip')
def save(f,x):x.to_csv(T/(f+'.csv'),index=False)
keys=['target_uid','method','start','field']
p=pd.concat([pd.read_csv(f) for f in R.glob('B*/gradient_summary.csv')])
b=read('boundary_audit')
u=p[p.boundary=='B0'].merge(b[b.boundary=='B0'][keys+['zmin','zmax','z0']],on=keys,validate='one_to_one')
u['pure_local']=u.persistent&np.where(u.grad_final<0,u.zmax<1-1e-9,u.zmin>1e-9)
u['local_wall']=u.persistent&np.where(u.grad_final<0,abs(u.zmax-u.z0-.12)<1e-9,abs(u.zmin-u.z0+.12)<1e-9)
save('persistent_source',u)
print(u.groupby(keys[:3])[['pure_local','local_wall','persistent']].max().groupby('method').sum())
print(u.groupby(['method','topology','field']).pure_local.mean().reset_index().sort_values('pure_local',ascending=False).groupby(['method','topology']).head(2))
x=read('candidates')
w=x.pivot(index='short',columns=['method','boundary'],values='rmse')
rows=[]
for k,z in [('Full',w),('omit_RC_001651',w.drop('RC_4C_D_001651')),('omit_RC_and_Path_cases',w.drop(['RC_4C_D_001651','MP_4A_000767','PATH_4C_D_001218']))]:
    for m in ['Random_GNN','NN_GNN']:
        v=z[m];gain=v.B1-v.B2
        ci=np.quantile(np.random.default_rng(42).choice(gain.to_numpy(),(10000,len(gain))).mean(1),[.025,.975])
        rows.append(dict(scope=k,method=m,n=len(v),**v.mean().to_dict(),gain=gain.mean(),low=ci[0],high=ci[1]))
print(pd.DataFrame(rows))
save('rc_sensitivity',pd.DataFrame(rows))
for t in ['B1','B2']:
    r=read('prefix_validation')
    print(r[r.comparison.eq(t+'-B0')].nlargest(1,'grad_max').to_string(index=False))
hist=pd.concat([pd.read_csv(f) for f in R.glob('B*/optimization_history.csv')])
save('mean_curves',hist.groupby(['method','boundary','iteration'])[['loss_db2','best_loss','full','core']].agg(['mean','median']).reset_index())
save('trajectory_pair_transitions',read('trajectory_paired_comparison').query("scope=='Full'").groupby(['method','comparison']).agg({'gained_0.5':'sum','lost_0.5':'sum','gained_0.25':'sum','lost_0.25':'sum'}).reset_index())
print(read('prefix_validation').query('comparison!="B2-B1"').max(numeric_only=True))
