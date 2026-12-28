"""Strict rank comparison and fractional boundary selections. No OP fail in any pool."""
from .common import *
from ..physical.study import select_stat,weights
from scipy.stats import rankdata,kendalltau
from numba import njit
import itertools

metrics=['mse','eh','ew','isi','ber']
@njit(cache=True)
def count(x,y,n):
    win=loss=tie=ref_tie=0
    for i in range(n):
        for j in range(i+1 if n==len(x) else n,len(x)):
            v=(x[i]-x[j])*(y[i]-y[j])
            if y[i]==y[j]:ref_tie+=1
            elif v<0:loss+=1
            elif v>0:win+=1
            else:tie+=1
    return win,loss,tie,ref_tie

def corr(x,y):
    a=x-x.mean()
    b=y-y.mean()
    return a@b/(np.linalg.norm(a)*np.linalg.norm(b)) if np.ptp(x) and np.ptp(y) else np.nan
def score(x,y,n=None):
    a,b,c,e=count(x,y,len(y) if n is None else n)
    return dict(n=len(x),pearson=corr(x,y),spearman=corr(rankdata(x),rankdata(y)),
        kendall_b=kendalltau(x,y).statistic if np.ptp(x) and np.ptp(y) else np.nan,
        wins=a,reversals=b,tied=c,ref_tied=e,pair_accuracy=(a+.5*c)/(a+b+c) if a+b+c else np.nan,
        reversed_fraction=b/(a+b+c) if a+b+c else np.nan)

def hits(x,y,types):
    a,b=weights(x,1),weights(y,1)
    return dict(top1=a@b,topology_hit=sum(a[types==t].sum()*b[types==t].sum() for t in np.unique(types)),
        pred_rank=a@rankdata(y),ref_rank=b@rankdata(x),pred_ties=(a>0).sum(),best_ref_ties=(b>0).sum())
def stable(x,y,versions):
    i,j=np.triu_indices(len(x),1)
    d=versions[:,i]-versions[:,j]
    sign=(d.min(axis=0)>0)|(d.max(axis=0)<0)
    z=(x[i]-x[j])*(y[i]-y[j])
    return dict(total=len(i),unstable=(~sign).sum(),discordant=(z<0).sum(),stable_pairs=sign.sum(),stable_wrong=((z<0)&sign).sum())
def series(folder):
    keys=['uid','fc','s','seed']
    cols=[f'{p}_{r}_{m}' for p in ['V1','V2','AC'] for r in ['cal','own'] for m in metrics]
    df=pd.concat([csv(p,usecols=keys+cols) for p in (folder/'per_seed_metrics').glob('*.csv')])
    agg=df.groupby(keys[:-1],as_index=False).mean()
    agg['seed']=0
    d=designs().query('numeric_op_pass')
    return pd.concat([agg,df]).merge(d[['uid','topology','sample_id']],on='uid',validate='many_to_one')
def execute(out,smoke):
    df=series(out.parent/'stats')
    rr=[];tt=[];cross=[];elite=[];pick=[];choices=[];sens=[];sps=[]
    for (fc,s,seed),g in df.groupby(['fc','s','seed']):
        if seed and s in [16,32]:continue
        for t,d in [('All',g),*list(g.groupby('topology'))]:
            if len(d)<2:continue
            d=d.reset_index(drop=True)
            d=d.sort_values('uid')
            for m in metrics if not seed else ['mse']:
                sign=-1 if m in ['eh','ew'] else 1
                y=sign*d['AC_own_'+m].values
                xp=[sign*d[name+'_cal_'+m].values for name in ['V1','V2']]
                tag=dict(fc=fc,s=s,seed=seed,scope=t,metric=m)
                for name in ['V1','V2','AC']:
                    for rule in ['cal','own'] if name!='AC' else ['cal']:
                        x=sign*d[name+'_'+rule+'_'+m].values
                        rec=dict(**tag,version=name,rule=rule)
                        top=hits(x,y,d.topology.values)
                        q=score(x,y)
                        rr.append(dict(**rec,**q,**top,regret=weights(x,1)@y-y.min(),truth=y.min()*sign,
                            proxy_uid=d.uid.iat[x.argmin()],best_uid=d.uid.iat[y.argmin()]))
                        for k in K['selection']:
                            L=min(len(d),int(np.ceil(len(d)*int(k[:-1])/100)) if isinstance(k,str) else k)
                            o=select_stat(x,y,L)
                            o['expected_ref_best']*=sign
                            o['mean_ref']*=sign
                            tt.append(dict(**rec,K=k,slots=L,**o,relative=o['regret']/abs(y.min()) if abs(y.min())>1e-11 else np.nan))
                        if rule!='cal':continue
                        if m=='mse':
                            L=min(len(x),20)
                            for j in np.flatnonzero(weights(x,L)>0):
                                choices.append(dict(**rec,uid=d.uid.iat[j],pool_rank=rankdata(x)[j],p3_rank=rankdata(y)[j],p3=y[j],pred=x[j]))
                        if seed:continue
                        if t=='All':
                            for a,b in itertools.combinations(sorted(d.topology.unique()),2):
                                u,v=d.topology.values==a,d.topology.values==b
                                ii=np.r_[np.flatnonzero(u),np.flatnonzero(v)]
                                cross.append(dict(**rec,left=a,right=b,**score(x[ii],y[ii],int(u.sum()))))
                        if m=='mse':
                            for percent in [1,5,10,0]:
                                mask=weights(y,max(1,int(np.ceil(len(y)*(percent or 5)/100))))>0
                                if not percent:
                                    for a in xp:mask|=weights(a,int(np.ceil(len(a)*.05)))>0
                                elite.append(dict(**rec,percent=percent,**score(x[mask],y[mask])))
                            if s==64:
                                alt=df[(df.fc==fc)&(df.seed>0)].pivot(index='uid',columns=['s','seed'],values='AC_own_mse').loc[d.uid]
                                for sel,cond in [('seeds',alt[64].values.T),('grid32_64',alt.loc[:,[(32,42),(64,42)]].values.T)]:
                                    mask=(weights(y,int(np.ceil(len(d)*.1)))>0)
                                    sens.append(dict(**rec,perturb=sel,**stable(x[mask],y[mask],cond[:,mask])))
            if seed==0:
                for v in ['V1','V2','AC']:
                    x=d[v+'_cal_mse'].to_numpy()
                    ref=df[(df.fc==fc)&(df.seed==0)&(df.s==64)].set_index('uid').loc[d.uid]
                    y=ref.AC_own_mse.to_numpy()
                    for k in [1,5,10,20]:
                        sps.append(dict(scope=t,fc=fc,s=s,version=v,K=k,**hits(x,y,d.topology.values),**select_stat(x,y,min(k,len(y)))))
        print('ranking',fc,s,seed,flush=True)
    for k,data in [('ranking_metrics',rr),('topk',tt),('pairwise_ranking',cross),('elite_rank',elite),('best_candidates',choices),('ranking_reversals',sens),('cross_sps',sps)]:
        save(data,out/(k+'.csv'))
    pd.DataFrame(rr).query("scope=='All'").to_csv(out/'topology_selection.csv',index=False)

