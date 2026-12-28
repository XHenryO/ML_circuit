"""Post-processing. A single UID, not each receiver observation, is the sampling unit."""
import numpy as np
import pandas as pd
from scipy import stats
from .audit import *
from .store import where,verify

OBJECTIVES=['mse','eh','ew','isi','ber']
GROUPS=['topology','fc','s','pool','series','rule','metric']
ERRORS=['wave','eh','ew','isi','mse','ber','time','sample']
KEY=['uid','fc','s']
TAGS=['topology','sample_id','difficulty','numeric_op_pass','drop_v']
FREQ='mag_rmse phase_rmse complex_nrmse delay_rmse mag_28 phase_28 core high low link weighted dc_gain slow_ui lf_gd_ps nearest_pz_rel rhp_zeros highest_pole_hz cancel_ratio'.split()
def read_designs(folder):return pd.read_csv(folder/'designs.csv',float_precision='round_trip')
def save(x,folder,name):
    if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
    x.to_csv(folder/(name+'.csv'),index=False,float_format='%.14g')

def pooled(data,design):
    cols=['13_nrmse','12_nrmse','23_nrmse','13_diag_shift_ui','13_diag_nrmse','13_fixed_sample','13_shared_sample','13_own_sample','13_own_disagree','weighted','low','core','high','link','dc_gain','slow_ui','lf_gd_ps']
    cols+=[p+'_'+m+'_'+k for p in ['P1','P2','P3'] for m in ['cal','own','fixed','shared'] for k in OBJECTIVES+([] if m=='cal' else ['time','open','raw_eh','gain','main','tail4096'])]
    frames=[]
    for r,v in [('pooled',data[data.s==8]),('42',data[data.seed==42])]:
        d=v[KEY+cols].copy()
        d['wave']=d['13_nrmse']
        d['sample']=d['13_own_sample']
        for mode in ('fixed','shared','own'):
            for k in OBJECTIVES+['time','raw_eh']:
                d[('' if mode=='own' else mode+'_')+k]=abs(d['P1_'+mode+'_'+k]-d['P3_'+mode+'_'+k])
        for k in OBJECTIVES:
            x,y=d['P1_own_'+k],d['P3_own_'+k]
            d['sym_'+k]=2*d[k]/np.maximum(1e-11,abs(x)+abs(y))
            for i,j in [(1,2),(2,3)]:d[str(i)+str(j)+'_'+k]=abs(d[f'P{i}_own_'+k]-d[f'P{j}_own_'+k])
        d=d.groupby(KEY,as_index=False).mean()
        d['series']=r
        frames.append(d)
    cols=TAGS+[k for k in FREQ if k in design]+['uid']
    df=pd.concat(frames).merge(design[cols],on='uid',validate='many_to_one')
    df['channel_group']=np.where(df.fc==10,'Difficult','Regular')
    return df

def flags(data,df,folder):
    # Pre-analysis integrity and outliers including flat distributions.
    check=[]
    for (t,s),d in data.groupby([data.uid.str.split('|').str[0],data.s]):
        z=d.select_dtypes('number').to_numpy()
        check.append(dict(topology=t,s=s,n=len(d),nan=np.isnan(z).sum(),infinite=np.isinf(z).sum(),
          cursor=(abs(d.P1_own_main)<1e-11).sum(),gain_abs_max=abs(d.P1_own_gain).max(),jump=(abs(d.P1_own_time-d.P3_own_time)>.25).sum(),
          seed_wave_range=d.groupby(['uid','fc'])['13_nrmse'].agg(lambda x:x.max()-x.min()).max(),
          closed=(d.P3_own_ew==0).sum(),zero_bit=(d.P3_own_bit_errors==0).sum(),min_bits=d.P3_own_bits.min()))
    save(check,folder,'integrity')
    assert sum(v['infinite']+v['nan'] for v in check)==0
    rows=[]
    for (t,fc),v in df[df.series=='pooled'].groupby(['topology','fc']):
        for k in ERRORS:
            x=v[k].to_numpy()
            q,m,r=np.quantile(x,[.25,.5,.75])
            mad=np.median(abs(x-m))
            u=v[['uid','topology','sample_id','numeric_op_pass','fc','difficulty','drop_v']].copy()
            u['metric']=k
            u['error']=x
            u['iqr']=x>r+1.5*(r-q)
            u['mad']=(x-m)>3.5*mad/.67448975
            u['sse_share']=x*x/max(x@x,1e-30)
            u['mean_full']=x.mean()
            u['mean_loo']=(x.sum()-x)/max(1,len(x)-1)
            u['rank']=stats.rankdata(-x,method='min')
            rows.append(u)
    out=pd.concat(rows)
    save(out,folder,'outlier_analysis')
    save(out[out['rank']<=5],folder,'worst_samples')

def weights(x,k):
    cut=np.partition(x,k-1)[k-1]
    return (x<cut)+((x==cut)*(k-(x<cut).sum())/(x==cut).sum())

def select_stat(x,y,k):
    w=weights(x,k)
    ref=weights(y,k)
    # Boundary ties drawn uniformly without replacement. Minimum attainable in a top-k subset.
    sure=y[w==1]
    tied=np.sort(y[(w>0)&(w<1)])
    m=len(tied)
    floor=sure.min(initial=np.inf)
    if m:
        slots=k-len(sure)
        prob=slots/m
        val=0.
        for j in range(m-slots+1):
            val+=prob*min(tied[j],floor)
            if j<m-slots:prob*= (m-j-slots)/(m-j-1)
    else:val=floor
    return dict(recall=w@ref/k,regret=max(0.,val-y.min()),expected_ref_best=val,
                mean_ref=w@y/k,boundary=m,ref_ties=int((ref>0).sum()-k),optimistic=max(0.,min(y[w>0])-y.min()))

def corr(a,b,fn):
    return fn(a,b).statistic if np.ptp(a) and np.ptp(b) else np.nan

def rankings(df,folder):
    ranks=[]
    top=[]
    best=[]
    for (fc,s,series),v in df.groupby(['fc','s','series']):
        for label,z in [('Pass',v[v.numeric_op_pass]),('Full',v)]:
            for t,d in [('All',z),*list(z.groupby('topology'))]:
                d=d.sort_values('uid')
                for metric in OBJECTIVES:
                    sign=-1 if metric in ['eh','ew'] else 1
                    for rule in ['own','cal']:
                        x=d['P1_'+rule+'_'+metric].values*sign
                        y=d['P3_own_'+metric].values*sign
                        tag=dict(topology=t,fc=fc,s=s,series=series,pool=label,rule=rule,metric=metric,n=len(d))
                        i,j=x.argmin(),y.argmin()
                        wi,wj=weights(x,1),weights(y,1)
                        xs=stats.rankdata(x)
                        ys=stats.rankdata(y)
                        summary=dict(**tag,pearson=corr(x,y,stats.pearsonr),spearman=corr(x,y,stats.spearmanr),
                            kendall=corr(x,y,stats.kendalltau),pred_best_rank=wi@ys,ref_best_rank=wj@xs,
                            pred_ties=(wi>0).sum(),truth_ties=(wj>0).sum(),top1=wi@wj,
                            topology_overlap=sum(wi[d.topology==g].sum()*wj[d.topology==g].sum() for g in d.topology.unique()),
                            ref_best_value=y[j]*sign,top1_regret=wi@y-y.min(),zero_pred=(x==0).sum(),zero_ref=(y==0).sum())
                        ranks.append(summary)
                        best.append(dict(**summary,pred_uid=d.uid.iat[i],ref_uid=d.uid.iat[j],pred_topology=d.topology.iat[i],ref_topology=d.topology.iat[j],
                            pred_value=x[i]*sign,actual_at_pred=y[i]*sign,actual_expected=wi@y*sign))
                        for label_k,k in [('1',1),('5',5),('10',10),('20',20),('1%',int(np.ceil(len(x)*.01))),('5%',int(np.ceil(len(x)*.05)))]:
                            k=min(k,len(x))
                            q=select_stat(x,y,k)
                            q['expected_ref_best']*=sign
                            q['mean_ref']*=sign
                            top.append(dict(**tag,K=label_k,count=k,**q))
    save(ranks,folder,'ranking_metrics')
    save(top,folder,'topk_regret')
    best=pd.DataFrame(best)
    save(best,folder,'best_candidates')
    flip=best[(best.pool=='Pass')&(best.series=='42')].pivot(index=['topology','fc','metric','rule'],columns='s',values=['pred_uid','ref_uid','pred_topology','ref_topology','pred_ties','truth_ties'])
    flip.columns=['_'.join(map(str,v)) for v in flip.columns]
    save(flip.reset_index(),folder,'sps_rank')

def summaries(df,data,folder):
    base=df[df.series=='pooled'].copy()
    stats_cols=ERRORS+['12_nrmse','23_nrmse','13_diag_nrmse','13_diag_shift_ui','13_own_disagree','13_fixed_sample','13_shared_sample',
        'fixed_mse','shared_mse','fixed_eh','shared_eh','fixed_ber','shared_ber','raw_eh','P3_own_tail4096']
    rows=[]
    for group,x in [('Full',base),('Regular',base[base.difficulty=='Regular']),('Difficult',base[base.difficulty=='Difficult']),
        ('OP Pass',base[base.numeric_op_pass]),('OP Fail',base[~base.numeric_op_pass]),('Grid42',df[df.series=='42'])]:
        for fields in [['topology','fc','s'],['topology','s'],['fc','s'],['channel_group','s'],['s']]:
            for key,g in x.groupby(fields):
                for c in stats_cols:
                    u=g[c].to_numpy()
                    rows.append(dict(group=group,**dict(zip(fields,key)),metric=c,mean=u.mean(),median=np.median(u),
                        p95=np.quantile(u,.95),p99=np.quantile(u,.99),worst=u.max(),rows=len(g),uids=g.uid.nunique()))
    save(rows,folder,'summaries')
    tables=[]
    for mode in ['own','shared','fixed']:
        for i,j in [(1,3),(1,2),(2,3)]:
            a,b=f'P{i}_{mode}_',f'P{j}_{mode}_'
            labels=pd.DataFrame(dict(topology=data.uid.str.split('|').str[0],fc=data.fc,s=data.s,mode=mode,pair=f'{i}{j}',
              ref_open=data[b+'open'],pred_open=data[a+'open']))
            tables.append(labels.value_counts().rename('count').reset_index())
    save(pd.concat(tables),folder,'eye_confusion')
    cor=[]
    for (t,fc),x in base.groupby(['topology','fc']):
        x=x.copy()
        x['rank_delta']=abs(x.P1_own_mse.rank()-x.P3_own_mse.rank())
        for m in ['mag_28','phase_28']:x[m]=x[m].abs()
        freq=[k for k in FREQ if k in x and x[k].notna().all()]
        e=ERRORS+['rank_delta']
        for method in ['pearson','spearman']:
            mat=x[freq+e].corr(method=method)
            for k in freq:
                for j in e:cor.append(dict(topology=t,fc=fc,method=method,freq=k,metric=j,r=mat.loc[k,j]))
    save(cor,folder,'frequency_system_correlation')
    t=data.copy(deep=False)
    t['topology']=t.uid.str.split('|').str[0]
    perf=t.groupby(['topology','seed','s'])[['rx_s','shared_forward_s']].median().reset_index()
    save(perf,folder,'performance_benchmark')

def compute(src,dest):
    d=read_designs(src)
    data=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted((src/'batches').glob('*.csv'))],ignore_index=True)
    assert len(data)==36000 and not data.duplicated(KEY+['seed']).any()
    assert len(d)==d.uid.nunique()==2000 and set(d.uid)==set(data.uid)
    assert data.groupby(['s','seed']).size().eq(6000).all()
    df=pooled(data,d)
    flags(data,df,dest)
    save(df,dest,'per_design_metrics')
    for (s,k),g in data.groupby(['s','seed']):save(g,dest,f'per_seed_s{s}_{k}')
    summaries(df,data,dest)
    rankings(df,dest)
    return df

