from .matrix import *
from .rank import stable
from ..physical.base import run,zoh
from ..physical.stage_a import modes,step

def shortlist(root):
    hist=csv(B/'shortlist.csv')
    chosen=csv(root/'rank/best_candidates.csv')
    cal=chosen[(chosen.scope=='All')&(chosen.seed==0)&chosen.version.isin(P[:2])]
    picked=set(zip(hist.uid,hist.fc))|set(zip(cal.uid,cal.fc))
    focus=set()
    d=designs()
    hard=csv(root/'stats/special_cases.csv')
    for row in hard.itertuples():
        if 'all_worst_wave' in row.reason or 'pass_worst_wave' in row.reason or 'all_worst_eh' in row.reason:focus.add((row.uid,row.fc))
    for uid in d[d.sample_id.isin(K['historical'])].uid:
        for fc in C['channels']:focus.add((uid,fc))
    return pd.DataFrame([dict(uid=u,fc=fc,in_pool=(u,fc) in picked,historical=(u,fc) in set(zip(hist.uid,hist.fc)),diagnostic=(u,fc) in focus) for u,fc in sorted(picked|focus)]).merge(d[['uid','sample_id','topology','numeric_op_pass']])

def alternative(uid,h,f,fc,seed,y,p,cal,s):
    c,X=symbols(seed,0)
    t,U=symbols(seed,1)
    z=t[80:16464]
    r=dict(uid=uid,fc=fc,seed=seed,s=s)
    for name,edge in [('base',80),('edge90',90),('zero',0)]:
        if edge==0:
            a=cal-h[0].real*c.mean()
            b=y-h[0].real*t.mean()
            q=p-h[0].real/len(t)
        elif edge==80:a,b,q=cal,y,p
        else:
            f0,w0=grid(len(c),fc,edge,100)
            f1,w1=grid(len(t),fc,edge,100)
            gain=response_grid(f,h,f1)*w1
            a=synth(response_grid(f,h,f0)*w0,len(c),s,X)
            b=synth(gain,len(t),s,U)
            q=synth(gain,len(t),s)
        d=calibrate(a,c[80:4176],s)
        vals=measures(b,z,q,s,(d,))[0][0]
        for item in MET+['time']:r[name+'_'+item]=vals[NAMES.index(item)]
        if name!='base':
            r[name+'_wave']=err(b[80*s:16464*s],y[80*s:16464*s])
            for item in MET:r[name+'_delta_'+item]=abs(r[name+'_'+item]-r['base_'+item])
    return r

def repeat(uid,pair,fc,h,f):
    results=[]
    for L in [16,64,256,1024,4096,8192]:
        t=np.repeat([-3.,3.],L)
        g,w=grid(len(t),fc)
        y=synth(w*response_grid(f,h,g),len(t),8,fft.fft(t))
        tag=dict(uid=uid,fc=fc,length=L,AC_end=y[-4],AC_drift=y[-4]-y[8*L+60])
        for v,q in zip(P,pair):
            ss=system(q,fc)
            pred=periodic(ss,t,8)
            zero=run(zoh(ss,8),np.repeat(t,8))[0]
            tag.update({v+'_end':pred[-4],v+'_wave':err(pred,y),v+'_zero_delta':err(zero,pred),v+'_drift':pred[-4]-pred[8*L+60]})
        results.append(tag)
    return results

def execute(out,smoke):
    T=runtime()
    gpu=T.cuda.is_available()
    sel=shortlist(out.parent)
    assert sel[sel.in_pool].numeric_op_pass.all()
    save(sel,out/'shortlist.csv')
    print(sel.groupby(['fc','in_pool']).size(),flush=True)
    extra=[];samples=[];detail=[];rows0=[];repeat0=[];pulse=[];spectra=[]
    meta=designs().set_index('uid')
    start=time.perf_counter()
    rare=csv(out.parent/'stats/special_cases.csv')
    target=set(rare[rare.reason.str.contains('pass_worst_wave')].uid)
    target.update(sel[sel.sample_id.isin(K['historical'])].uid)
    target.update(csv(out.parent/'rank/ranking_metrics.csv').query("scope=='All' and metric=='mse' and s==64 and version=='V2' and rule=='cal' and seed==0").proxy_uid)
    buffers=[T.empty((3+i,5,n*128),dtype=T.float64,pin_memory=gpu) for i,n in enumerate(C['period'])] if gpu else None
    with ThreadPoolExecutor(3) as pool:
        for t,sub in sel.groupby('topology'):
            a,z=load(t)
            f,H,ids=ac_data(t)
            ii=pd.Index(ids).get_indexer(sub.uid)
            assert min(ii)>=0
            for j,(r,i,pair) in enumerate(zip(sub.itertuples(),ii,pairs(t,a,z,ii))):
                uid,fc=r.uid,r.fc
                sid=r.sample_id
                h=H[i]
                resp=prepare(pair,f,h)
                c,y=generate(pair,resp,fc,128,gpu,buffers)
                def ev(k):
                    d=task(uid,fc,k,c,y,128)[0]
                    e=alternative(uid,h,f,fc,C['seeds'][k],y[k,4],y[3,4],c[k,4],128)
                    return d,e
                for q,e in pool.map(ev,range(3)):
                    rows0.append(q);extra.append(e)
                if t=='CTLE-Path' and sid in K['historical']:repeat0.extend(repeat(uid,pair,fc,h,f))
                if uid in target:
                    tag=dict(id=sid,fc=fc)
                    timeui=np.arange(96*64)/64
                    i0=80*128
                    samples.append(pd.DataFrame(dict(**tag,ui=timeui,**{p:y[0,k,i0:i0+96*128:2].copy() for k,p in enumerate(P)})))
                    span=np.unique(np.r_[np.arange(2048),np.geomspace(2048,4096*128,400).astype(int)])
                    pulse.append(pd.DataFrame(dict(**tag,ui=span/128,**{p:y[3,k,span] for k,p in enumerate(P)})))
                    if not any(u['id'].iat[0]==sid for u in spectra):
                        q=dict(id=sid,hz=f)
                        for name,hh in zip(['V1','V2','AC'],[ac(v,f) for v in pair]+[h]):
                            q[name+'_r']=hh.real
                            q[name+'_i']=hh.imag
                            q[name+'_gd']=-np.gradient(np.unwrap(np.angle(hh)),f)*1e12/(2*np.pi)
                        spectra.append(pd.DataFrame(q))
                if j%20==0:print(t,j,round(time.perf_counter()-start,2),flush=True)
            del H
    save(rows0,out/'per_seed128.csv')
    save(extra,out/'reference_sensitivity.csv')
    save(repeat0,out/'long_runs.csv')
    for name,data in [('wave',samples),('pulse',pulse),('frequency',spectra)]:
        save(pd.concat(data),out/'representative_cases'/(name+'.csv'))
    base=pd.DataFrame(rows0).groupby(['uid','fc']).mean(numeric_only=True).reset_index()
    alt=pd.DataFrame(extra).groupby(['uid','fc']).mean(numeric_only=True).reset_index()
    assert len(rows0)==len(sel)*3 and np.isfinite(base.select_dtypes('number')).all().all()
    vals=sel.merge(base).merge(alt,on=['uid','fc'],suffixes=('','_alt'))
    for fc,d in vals[vals.in_pool].groupby('fc'):
        for metric in MET:
            sign=-1 if metric in ['eh','ew'] else 1
            v=np.stack([d[k+'_'+metric].values*sign for k in ['base','edge90','zero']])
            for method in ['V1','V2']:
                pred=d[method+'_cal_'+metric].values*sign
                for k,name in enumerate(['base','edge90','zero']):
                    from ..physical.study import select_stat
                    from .rank import hits,score
                    ref=v[k]
                    detail.append(dict(fc=fc,metric=metric,version=method,band=name,best_uid=d.uid.iat[ref.argmin()],selected=d.uid.iat[pred.argmin()],
                        best_loss=ref.min()*sign,**score(pred,ref),**hits(pred,ref,d.topology.values),
                        **stable(pred,v[0],v[:2]),**{'regret'+str(i):select_stat(pred,ref,min(i,len(d)))['regret'] for i in (1,5,10,20)}))
    save(detail,out/'band_ranking.csv')
    save(vals,out/'fine_designs.csv')

