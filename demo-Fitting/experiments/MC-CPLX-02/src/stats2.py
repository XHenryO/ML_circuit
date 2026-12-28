from score2 import *
from scipy.stats import spearmanr
import warnings
PLAN2=read(PLAN)
MET=PLAN2['metrics']
CUTS=[.05,1,1,1,1,1,1,1]
def masks(b,g):
    test=b.split=='test';op=b.numeric_op_pass
    whole=b.index>=0
    for dom,mask in [('AB',b.domain=='AB'),('C',b.domain=='C'),('ABC',whole)]:
        for split in ['train','val','test','all']:
            a=mask&(whole if split=='all' else b.split==split)
            yield dom,split,'Full','All',a
            for name,v in [('Pass',op),('Fail',~op)]:
                yield dom,split,'Full',name,a&v
            if split in ['test','val','train','all']:
                for df in ['Regular','Difficult']:
                    h=a&(b.difficulty==df)
                    yield dom,split,df,'All',h
                    if split=='test':
                        for name,v in [('Pass',op),('Fail',~op)]:yield dom,split,df,name,h&v
    yield 'Fitted','train','Full','All',b[g if g not in ['G0','G1'] else 'G2']
def special(b):
    z={'boundary':b.boundary,'drop>0.5':b.drop_v>.5,'lf<-30':b.lf_gain_db< -30,'peak>=40G':b.peak_frequency_hz>=40e9}
    if 'cancel_ratio' in b:
        q=b.cancel_ratio
        z.update({'ratio<.05':q<.05,'[.05,.10)':(q>=.05)&(q<.1),'[.10,.20)':(q>=.1)&(q<.2),'ratio>=.2':q>=.2,'ratio<.10':q<.1,'ratio>=.10':q>=.1})
    return z
def extra(b):
    z={**{k:b.stage==k for k in ['4A','4B','4C']},**{s+'/'+k:(b.stage==s)&(b.sampling_group==k) for s,k in b.groupby(['stage','sampling_group']).groups},**special(b)}
    for scope,mask in z.items():
        for split,m0 in [('test',mask&(b.split=='test')),('all',mask)]:
            for df in ['Full','Regular','Difficult']:
                h=m0 if df=='Full' else m0&(b.difficulty==df)
                for name,v in [('All',h),('Pass',h&b.numeric_op_pass),('Fail',h&~b.numeric_op_pass)]:
                    yield scope,split,df,name,v
def summary(a,keys,cols):
    rr=a[cols].values
    sse=a[[k.replace('complex_pct','complex_sse') for k in cols if k.endswith('complex_pct')]].values
    eng=a[[k.replace('complex_pct','reference_energy') for k in cols if k.endswith('complex_pct')]].values
    out=[]
    for scope,split,df,op,mask in keys:
        ix=np.flatnonzero(mask)
        if not len(ix):continue
        y=rr[ix]
        mean=y.mean(0);std=y.std(0);med,p90,p95,p99=np.quantile(y,[.5,.9,.95,.99],axis=0)
        worst=y.max(0);pool=np.sqrt((y*y).mean(0))
        pool[[i for i,k in enumerate(cols) if k.endswith('complex_pct')]]=100*np.sqrt(sse[ix].sum(0)/eng[ix].sum(0))
        for j,col in enumerate(cols):
            base=next(k for k in MAIN if col.endswith(k))
            a1=PLAN2['thresholds'][base]
            rates=np.sum(y[:,j,None]<=a1,axis=0)/len(ix)
            out.append([scope,split,df,op,len(ix),col,mean[j],std[j],med[j],p90[j],p95[j],p99[j],worst[j],pool[j],*rates,*([np.nan]*(6-len(rates))),1-rates[-1]])
    return pd.DataFrame(out,columns='scope split difficulty op n metric mean std median p90 p95 p99 worst pooled le1 le2 le3 le4 le5 le6 above'.split())
def flags(y):
    lo,med,hi=np.quantile(y,[.25,.5,.75],axis=0)
    mad=np.median(abs(y-med),axis=0)
    return y>hi+1.5*(hi-lo),y>med+3.5*mad/.6744897501960817
def abnormal(t,k,b,a,base,dom,ix,details):
    names=MET+['complex_sse']
    y=a.loc[ix,names].values;x=base.loc[ix,names].values
    iqr,mad=flags(y);bad=iqr|mad
    u,v=flags(x)
    ex=(y>x.max(0))&~(u|v)
    severe=(y>1.5*x)&((y-x)>np.array(CUTS+[0]))
    w=y**2;w[:,-1]=y[:,-1]
    w=w/w.sum(0);importance=np.sort(w,axis=0)[::-1].cumsum(0)
    out=[];worst=[]
    for j,m in enumerate(names):
        z=y[:,j];i=z.argmax()
        keep=~bad[:,j]
        out.append([t,k,dom,m,len(ix),iqr[:,j].sum(),mad[:,j].sum(),bad[:,j].sum(),z.mean(),z[keep].mean() if keep.any() else np.nan,z.max(),b.sample_id[ix[i]],*importance[[0,4,9],j],np.delete(z,i).mean(),severe[:,j].sum(),ex[:,j].sum()])
        for rank,h in enumerate(np.argsort(-z)[:10]):worst.append([t,k,dom,m,rank+1,b.uid[ix[h]],z[h],x[h],w[h,j]])
        if details is not None:
            sel=np.flatnonzero((bad|ex|severe)[:,j]|(w[:,j]>=.01)|b.sample_id.iloc[ix].isin(TRACK).values)
            for h in sel:details.append([t,k,dom,m,b.uid[ix[h]],z[h],x[h],iqr[h,j],mad[h,j],w[h,j],(z.sum()-z[h])/(len(ix)-1),severe[h,j],ex[h,j]])
    return out,worst
def seedkeys(g,pr):
    if g in ['G3','G5_4000','G5_5800']:return [f'{g}_s{s}_{pr}' for s in SEEDS]
    return [label(g,pr if g not in ['G0','G1'] else 'fixed')]
def comparisons(pr):
    for a,b in [('G0','G1'),('G1','G2'),('G2','G3'),('G2','G4'),('G3','G4'),('G1','G4'),('G5_4000','G5_5800'),('G5_4000','G5_7600'),('G5_5800','G5_7600')]:
        for seed in (['mean',*SEEDS] if max(len(seedkeys(k,pr)) for k in (a,b))>1 else ['fixed']):
            yield a,b,str(seed)
def pairing(t,b,jj,metrics):
    out=[]
    for j,(dom,op,ix) in enumerate(jj):
        N=len(ix)
        seed=PLAN2['seed_bootstrap']+100*list(REG).index(t)+j
        rng=np.random.default_rng(seed)
        weights=np.empty((10000,N),dtype=float)
        for start in range(0,10000,200):
            ids=rng.integers(0,N,size=(200,N),dtype=np.int32)
            weights[start:start+200]=np.bincount((ids+N*np.arange(200)[:,None]).ravel(),minlength=200*N).reshape(200,N)/N
        samples={k:z[ix] for k,z in metrics.items()}
        res={k:weights@z for k,z in samples.items()}
        for pr in ['P1','P2']:
            for a,c,s in comparisons(pr):
                def pull(g,store):
                    kk=seedkeys(g,pr)
                    if len(kk)==1:return store[kk[0]]
                    if s=='mean':return np.mean([store[k] for k in kk],0)
                    return store[kk[SEEDS.index(int(s))]]
                x,y=pull(a,samples),pull(c,samples)
                boot=pull(c,res)-pull(a,res)
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                xx=np.quantile(x,[.5,.95,.99,1],axis=0)
                yy=np.quantile(y,[.5,.95,.99,1],axis=0)
                u,v=flags(x);extreme=(y>x.max(0))&~(u|v)
                bad=(y>1.5*x)&((y-x)>CUTS)
                for k,m in enumerate(MET):
                    i=x[:,k];h=y[:,k]
                    out.append([t,pr,dom,op,a,c,s,m,N,i.mean(),h.mean(),(h-i).mean(),100*(1-h.mean()/i.mean()),(h<i).mean(),(h>i).mean(),bad[:,k].sum(),extreme[:,k].sum(),*xx[:,k],*yy[:,k],*(yy-xx)[:,k],lo[k],hi[k],seed])
    return pd.DataFrame(out,columns='topology protocol scope op before after seed metric n old new delta improve_pct improved degraded severe extreme old_median old_p95 old_p99 old_worst new_median new_p95 new_p99 new_worst d_median d_p95 d_p99 d_worst ci_low ci_high rng'.split())

def pathdiag(b,t,k,a,p,base):
    ans=[]
    for dom,v in [('AB',b.domain=='AB'),('C',b.domain=='C'),('ABC',b.index>=0)]:
        for split in ['all','test','train','val']:
            for region,reg in {'all':b.index>=0,**special(b),'pass_gt5':b.numeric_op_pass&(a.complex_pct>5),'OP Pass':b.numeric_op_pass}.items():
                i=np.flatnonzero(v&reg&((split=='all')|(b.split==split)))
                if not len(i):
                    ans.append(dict(model=k,scope=dom,split=split,region=region,n=0))
                    continue
                aa=a.iloc[i];pp=p.iloc[i]
                ans.append(dict(model=k,scope=dom,split=split,region=region,n=len(i),delay=aa.delay_rmse.mean(),delay_sum=aa.delay_rmse.sum(),d_vs_V2=(aa.delay_rmse-base.delay_rmse.iloc[i]).sum(),delay_p95=aa.delay_rmse.quantile(.95),delay_max=aa.delay_rmse.max(),link_delay=aa.link_delay_rmse.mean(),cplx=aa.complex_pct.mean(),link=aa.link_complex_pct.mean(),rhp=pp.rhp_zeros.mean(),decay_med=pp.decay_ui.median(),decay_max=pp.decay_ui.max(),correlation=spearmanr(b.cancel_ratio.iloc[i],aa.delay_rmse).statistic if len(i)>2 else None))
    return ans
def summarize(R):
    Q,_=paths(R)
    frames=[];bands=[];extra_tables=[];st=[];tail=[];worst=[];details=[];path=[];pairs=[];extra_stat=[]
    cols=[('' if key=='full' else key+'_')+k for key in BANDS for k in MAIN]
    for t in REG:
        b=csv(R/t/'designs.csv');reg=regset(Q,t)
        base=retrieve(Q,t,'G1')
        jj=[(dom,op,np.flatnonzero((b.split=='test')&((dom=='ABC')|(b.domain==dom))&((op=='All')|b.numeric_op_pass))) for dom in ['AB','C','ABC'] for op in ['All','Pass']]
        metrics={}
        for row in reg.drop_duplicates('alias').itertuples():
            k=row.alias
            a=retrieve(Q,t,k);p=retrieve(Q,t,k,'pole_zero_metrics')
            assert b.uid.equals(a.uid) and b.uid.equals(p.uid)
            for dom,op,ix in jj:
                if op!='All':continue
                u,z=abnormal(t,k,b,a,base,dom,ix,details if k in ['G0','G1'] or 'G4_P2' in set(reg.loc[reg.alias==k,'key']) else None)
                tail.extend(u);worst.extend(z)
            stable=dict(n=len(p),unstable=(p.stable==0).sum(),rhp_poles=p.rhp_poles.sum(),rhp_zeros=p.rhp_zeros.sum(),with_rhp=(p.rhp_zeros>0).sum(),proper=p.strictly_proper.sum(),min_tau=p.tau_s.min(),max_real=p.pole_real_max.max(),min_damping=p.min_damping.min(),near_pairs=p.near_pair.sum(),above_THz=p.high_poles.sum(),slow_min=p.decay_ui.min(),slow_median=p.decay_ui.median(),slow_p95=p.decay_ui.quantile(.95),slow_max=p.decay_ui.max(),root_residual=p.root_residual.max(),crosscheck=p.root_crosscheck.max(),polarity_mismatch=(a.polarity_match==0).sum(),max_step=a.step_deg.max(),gd_diff_med=a.gd_diff_rmse.median(),gd_diff_max=a.gd_diff_max.max(),gd_relative_p99=a.gd_relative.quantile(.99),gd_relative_max=a.gd_relative.max(),no_pred_cut=a.pred_cutoff_hz.isna().sum(),no_ref_cut=a.ref_cutoff_hz.isna().sum())
            if t=='CTLE-Path':path+=pathdiag(b,t,k,a,p,base)
            keys=list(masks(b,row.group))
            u=summary(a,keys,MET)
            v=summary(a,[z for z in keys if z[2]=='Full' and z[1] in ['test','val','train','all']],cols)
            y=summary(a,extra(b),MET)
            z=a.drop(columns='uid')
            for dom,op,ix in jj:
                w=z.iloc[ix]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    vals=w.values
                    for stat,fn in [('mean',np.nanmean),('abs_mean',lambda v,axis:np.nanmean(abs(v),axis=axis)),('p95',lambda v,axis:np.nanquantile(v,.95,axis=axis)),('valid',lambda v,axis:np.isfinite(v).sum(axis=axis))]:
                        extra_stat.append(dict(topology=t,alias=k,scope=dom,op=op,stat=stat,**dict(zip(z.columns,fn(vals,axis=0)))))
            for rr in reg[reg.alias==k].itertuples():
                metrics[rr.key]=a[MET].to_numpy()
                meta=dict(topology=t,model=rr.key,group=rr.group,protocol=rr.protocol,qualified=rr.qualified,train_n=rr.n)
                st.append({**meta,**stable})
                # Aliased predictions can have a different set of fitted UIDs.
                for frame,dest in [(u,frames),(v,bands),(y,extra_tables)]:
                    if rr.group!=row.group and (frame.scope=='Fitted').any():
                        assert set(b.uid[b.G2])==set(b.uid[b[rr.group]])
                    dest.append(frame.assign(**meta))
        print(t,'summaries',flush=True)
        pairs.append(pairing(t,b,jj,metrics))
        print(t,'bootstrap',flush=True)
    def write(key,df):table(Q/(key+'.csv'),df)
    write('additional_band_metrics',extra_stat)
    write('outlier_summary',pd.DataFrame(tail,columns='topology alias scope metric n iqr mad union mean cleaned worst worst_id top1 top5 top10 loo_worst severe extreme'.split()))
    write('worst_samples',pd.DataFrame(worst,columns='topology alias scope metric rank uid value v2 share'.split()))
    write('outlier_analysis',pd.DataFrame(details,columns='topology alias scope metric uid value v2 iqr mad share loo severe extreme'.split()))
    write('path_special_analysis',path);write('stability_summary',st)
    big=pd.concat(frames,ignore_index=True)
    write('summary_regular_difficult_full',big)
    spec=pd.concat(extra_tables,ignore_index=True)
    for t in REG:write('regions_'+t,spec[spec.topology==t])
    write('summary_by_stage',spec[spec.scope.isin(['4A','4B','4C'])])
    full=big[big.difficulty=='Full']
    write('summary_by_op',full)
    simple=full[full.op=='All']
    write('summary_by_split',simple)
    write('summary_by_topology',simple[(simple.scope=='ABC')&(simple.split=='test')])
    write('summary_by_band',pd.concat(bands,ignore_index=True))
    write('v1_v2_v3_comparison',full[full.model.isin(['G0','G1','G4_P2'])])
    tests=full[(full.split=='test')].copy()
    write('scaling_summary',tests)
    tests['family']=tests.group.str.split('_s').str[0]
    groups=['topology','protocol','family','train_n','scope','op','metric']
    sd=tests.groupby(groups).agg(seeds=('model','size'),qualified=('qualified','sum'),avg=('mean','mean'),sd=('mean','std'),low=('mean','min'),high=('mean','max'),p95=('p95','mean'),p99=('p99','mean'),worst=('worst','max')).reset_index()
    write('seed_summary',sd)
    tests['weighted']=tests['mean']*tests.n
    avg=tests.groupby(['model','scope','op','metric']).agg(equal=('mean','mean'),total=('weighted','sum'),n=('n','sum')).reset_index()
    avg['sample_weighted']=avg.total/avg.n
    write('four_topologies',avg)
    pa=pd.concat(pairs,ignore_index=True)
    write('paired_improvement',pa)
    write('bootstrap_comparison',pa['topology protocol scope op before after seed metric n delta ci_low ci_high rng'.split()])


