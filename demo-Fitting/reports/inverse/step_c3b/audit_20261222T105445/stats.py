from official import *
from generate import table,write,STEMS
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=table(out/'observations.csv')
W='true_200_weighted';F='true_200_full';K='true_200_core';P='power_mW'
metrics=[f'{kind}_{n}_{m}' for kind in ('true','predicted','proxy') for n in [200,1201] for m in ('full','core','weighted')]
methods=sorted({r['model']+'-'+r['group'] for r in rows})
tops=['All']+list(STEMS)
def vals(rr,m):return np.array([float(r[m]) for r in rr if r[m]])
def op(r):return r['numeric_op']=='PASS'
def subsets(rr):
 for top in tops:
    x=[r for r in rr if top=='All' or r['topology']==top]
    for part,sub in [('Full',x),('Regular',[r for r in x if r['category']!='difficult']),('Difficult',[r for r in x if r['category']=='difficult']),('4A+4B',[r for r in x if r['stage']!='4C']),('4C',[r for r in x if r['stage']=='4C'])]:
        if sub:yield dict(topology=top,subset=part),sub
def stat(x):
 if not len(x):return {}
 return dict(mean=x.mean(),median=np.median(x),p90=np.percentile(x,90),p95=np.percentile(x,95),maximum=x.max())
lookup={m:{} for m in methods}
for r in rows:
 m=r['model']+'-'+r['group'];lookup[m][r['target_uid']]=r
assert all(len(z)==40 and set(z)==set(lookup['C-A']) for z in lookup.values())
fig,axs=plt.subplots(3,2,figsize=(12,11),layout='constrained')
for ax,top in zip(axs.flat,tops):
 x=[vals([r for r in d.values() if top=='All' or r['topology']==top],W) for d in lookup.values()]
 boxes=ax.boxplot(x,patch_artist=True,showfliers=False)
 for j,(v,b) in enumerate(zip(x,boxes['boxes'])):
    b.set_facecolor(['#90d9cc','#ffc283'][j>=5])
    ax.scatter(j+1+np.linspace(-.14,.14,len(v)),v,s=9,color='#1c344d',alpha=.75)
 ax.set_xticks(range(1,10),methods,rotation=30);ax.set_title(top);ax.set_yscale('log');ax.set_ylim(.006,6);ax.grid(axis='y',alpha=.25)
axs.flat[-1].axis('off');axs.flat[-1].text(.1,.6,'Spectre vs target · 200 points\nWeighted RMSE (dB, log axis)\nBoxes: Q1–Q3, whiskers: 1.5 IQR\nDots: all targets',fontsize=14)
fig.savefig(out/'distributions.png',dpi=150);plt.close()
summary=[];th=[];ol=[];sens=[];high=set();cs=[]
def ranks(v):return [1+sum(b<a-1e-12 for b in v) for a in v]
for info,g in subsets(list(lookup['C-A'].values())):
 keys=[r['target_uid'] for r in g]
 for m,d in lookup.items():
    sub=[d[k] for k in keys];n=len(sub); ok=np.array([op(r) for r in sub])
    base=dict(method=m,**info,planned=n,ac=n,op_pass=ok.sum(),op_fail=n-ok.sum(),op_unknown=0)
    for col in metrics+[P]:
        x=vals(sub,col)
        summary.append(dict(base,metric=col,n=len(x),**stat(x)))
    for tag in ['true_200','true_1201','predicted_200','proxy_200','predicted_1201','proxy_1201']:
        x,y=[vals(sub,tag+'_'+c) for c in ['full','core']]
        if not len(x):continue
        for t in ev.LEVELS:
            a,b=x<=t,y<=t
            for name,mask in [('full',a),('core',b),('both',a&b),('both_op',a&b&ok)]:
                th.append(dict(base,kind_grid=tag,threshold=t,criterion=name,hits=mask.sum(),ac_pct=100*mask.mean(),plan_pct=100*mask.sum()/n))
    if info['subset']=='Full':
        for col in [F,K,W]:
            v=vals(sub,col);q1,med,q3=np.percentile(v,[25,50,75]);iqr=q3-q1;mad=np.median(abs(v-med))
            for r,x in zip(sub,v):
                share=x*x/(v@v);flag=x<q1-1.5*iqr or x>q3+1.5*iqr;mf=bool(mad>0 and abs(x-med)>3.5*1.4826*mad)
                ol.append(dict(base,target_uid=r['target_uid'],metric=col,value=x,q1=q1,q3=q3,iqr=iqr,mad=mad,iqr_flag=flag,mad_flag=mf,squared_share=share,loo_mean=(sum(v)-x)/(n-1)))
                if col==W:
                    pre='all_' if info['topology']=='All' else 'top_'
                    r.update({pre+'iqr':flag,pre+'mad':mf,pre+'share':share})
                    if info['topology']=='All' and (share>=.10 or flag or mf):high.add(r['target_uid'])
    for mask in [sub,[r for r in sub if op(r)]]:
        if mask:
            a=vals(mask,'C_same_design_proxy');b=vals(mask,'GNN_same_design_proxy')
            cs.append(dict(base,scope='all' if mask is sub else 'OP',n=len(a),C=a.mean(),GNN=b.mean(),C_wins=sum(a<b)))
 if info['subset']=='Full':
    for col in [W,F,K]:
        mat=np.stack([vals([d[k] for k in keys],col) for d in lookup.values()])
        means=mat.mean(1);rank=ranks(means)
        for j,k in enumerate(keys):
            loo=np.delete(mat,j,axis=1).mean(1);rank2=ranks(loo)
            for i,m in enumerate(methods):
                sens.append(dict(info,method=m,metric=col,omitted=k,mean=means[i],loo=loo[i],change=loo[i]-means[i],rank=rank[i],new_rank=rank2[i]))
write(out/'per_candidate.csv',rows)
write(out/'outliers.csv',ol);write(out/'sensitivity.csv',sens)
write(out/'high_impact.csv',[r for r in rows if r['target_uid'] in high or r['short'] in ev.FOCUS])
write(out/'summary.csv',summary);write(out/'thresholds.csv',th);write(out/'cross_summary.csv',cs)
# Reconcile the original AC-only denominators, independent of OP.
rates={(r['group'].replace('GNN_','GNN-') if '_' in r['group'] else 'C-'+r['group'],r['topology'],r['subset'],r['kind']+'_'+r['grid'],float(r['threshold_db']),r['criterion']):r for r in table(out/'official/evaluation/thresholds.csv')}
rc=[]
for r in th:
 if r['method'].startswith('GNN') or r['subset'] in ('4A+4B','4C') or r['criterion']=='both_op':continue
 a=rates[r['method'],r['topology'],r['subset'],r['kind_grid'],r['threshold'],r['criterion']]
 assert r['hits']==int(a['hits_with_ac']) and r['planned']==int(a['planned']) and r['ac']==int(a['valid_ac']) and r['op_pass']==int(a['op_pass'])
 assert abs(float(a['end_to_end'])*100-r['plan_pct'])<1e-10 and abs(float(a['conditional_ac'])*100-r['ac_pct'])<1e-10
 rc.append(dict(r,official=a['hits_with_ac'],delta=0))
assert len(rc)==len(rates)
write(out/'rate_reconcile.csv',rc)
pairs=[('C-'+k,'GNN-'+k) for k in 'ABCD']+[('C-'+k,'C-'+l) for k,l in ['DE','DC','EB','BA']]
pcols=[F,K,W,'true_1201_full','true_1201_core','true_1201_weighted',P]
pr=[];ps=[];pl=[];common=[]
for u in lookup['C-A']:
 for m in methods:
    r=lookup[m][u]
    common.append(dict(target_uid=u,method=m,numeric_op=r['numeric_op'],**{q:r[q] for q in pcols}))
write(out/'common_targets.csv',common)
for left,right in pairs:
 for u,l in lookup[left].items():
    r=lookup[right][u]
    assert all(l[k]==r[k] for k in ('topology','stage','category','target_uid'))
    row=dict(pair=left+'/'+right,target_uid=u,short=l['short'],topology=l['topology'],stage=l['stage'],category=l['category'],left_id=l['simulation_uid'],right_id=r['simulation_uid'],shared=l['parameter_sha256']==r['parameter_sha256'],left_op=op(l),right_op=op(r))
    for q in pcols:
        a,b=float(l[q]),float(r[q]);row.update({q+'_left':a,q+'_right':b,q+'_delta':a-b,q+'_abs':abs(a-b)})
    pr.append(row)
write(out/'paired.csv',pr)
from functools import lru_cache
@lru_cache(None)
def draws(n):
 return np.random.default_rng(20261222).multinomial(n,[1/n]*n,size=10000)
for pair in [a+'/'+b for a,b in pairs]+['AD_cluster']:
 pool=[r for r in pr if ('GNN' in r['pair'] if pair=='AD_cluster' else r['pair']==pair)]
 for info,sub in subsets(pool):
    for scope in ['all','both_OP']:
        a=[r for r in sub if scope=='all' or r['left_op'] and r['right_op']]
        if not a:continue
        keys=sorted(set(r['target_uid'] for r in a));n=len(keys)
        l=np.array([[r[q+'_left'] for q in pcols] for r in a]);b=np.array([[r[q+'_right'] for q in pcols] for r in a])
        delta=l-b
        mat=np.array([[u==r['target_uid'] for r in a] for u in keys],float)
        sd=mat@delta;counts=mat.sum(1);weights=draws(n)
        boot=(weights@sd)/(weights@counts)[:,None]
        ci=np.percentile(boot,[2.5,97.5],axis=0)
        for j,q in enumerate(pcols):
            d=delta[:,j];x=l[:,j];y=b[:,j]
            ps.append(dict(info,pair=pair,scope=scope,metric=q,planned=len(sub),n=len(d),targets=n,shared=sum(r['shared'] for r in a),changed=sum(not r['shared'] for r in a),left=x.mean(),right=y.mean(),delta=d.mean(),abs_mean=np.mean(abs(d)),reduction_pct=-100*d.mean()/y.mean(),win=sum(d< -1e-12),tie=sum(abs(d)<=1e-12),loss=sum(d>1e-12),median=np.median(d),lo=ci[0,j],hi=ci[1,j]))
            if info['subset']=='Full' and n>1:
                for i,u in enumerate(keys):
                    pl.append(dict(info,pair=pair,scope=scope,metric=q,omitted=u,delta=d.mean(),loo_delta=(sum(d)-sd[i,j])/(len(d)-counts[i])))
write(out/'paired_summary.csv',ps);write(out/'paired_loo.csv',pl)
print(len(rc),len(ps),len(high))

