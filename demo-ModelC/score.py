from data import *
bands=dict(full=slice(None),core=slice(1000,1121),low=slice(601),high=slice(1121,None),project200=idx)
def errors(p,y):
    assert np.isfinite(p).all(),'nonfinite prediction'
    r=p-y
    return {key:np.sqrt(np.mean(r[:,v]**2,axis=1)) for key,v in bands.items()}
def stats(v):
    if len(v)==0:return dict(n=0,flag='empty')
    return dict(n=len(v),mean=v.mean(),median=np.median(v),p90=np.quantile(v,.9),p95=np.quantile(v,.95),maximum=v.max(),pooled=np.mean(v**2)**.5,flag='small' if len(v)<20 else 'ok')
def peak(y,f):
    p=y.argmax(1)
    z=y.max(1)
    m=y>=z[:,None]-.05
    edge=(p==0)|(p==1200)
    flat=1200-m[:,::-1].argmax(1)-m.argmax(1)>=60
    return dict(lf=y[:,0],peak=z,fp=f[p],edge=edge,flat=flat,shape=np.where(edge,'edge',np.where(flat,'flat','interior')))
def tables(arr):
    rows,rates,peaks,outliers,details,important=[],[],[],[],[],[]
    cfg=read('coefficients.json')
    final=cfg['selected']
    keys=list(dict.fromkeys(['C0','C1',final]))
    for split,a in arr.items():
        y,f=a['y'],a['f']
        df=pd.DataFrame(a['x'],columns=order)
        df['uid']=a['uid']
        df['split']=split
        df['pass']=ok=a['passed']
        df['sampling_group']=a['group']
        df['difficult']=dif=a['difficult']
        pk=peak(y,f)
        for name,v in pk.items():df['true_'+name]=v
        es={k:errors(a[k],y) for k in keys}
        union=np.zeros(len(df),bool)
        for k in keys:
            e=es[k]['full']
            q1,med,q3=np.quantile(e,[.25,.5,.75])
            mad=np.median(abs(e-med))
            iq=e>q3+1.5*(q3-q1)
            md=e>med+3.5*1.4826*mad
            union|=iq|md
            share=e**2/(e@e)
            drop=(e-e.mean())/(len(e)-1)
            for n,v in dict(iqr=iq,mad=md,share=share,drop=drop,**es[k]).items():df[k+'_'+n]=v
            outliers.append(dict(split=split,model=k,iqr=q3-q1,mad=mad,iqr_cut=q3+1.5*(q3-q1),mad_cut=med+3.5*1.4826*mad,n_iqr=iq.sum(),n_mad=md.sum(),max_share=share.max(),max_drop=drop.max()))
        df['union']=union
        groups=dict(Full=np.ones(len(df),bool),Difficult=dif,Regular=~dif,Pass=ok,Fail=~ok,Sensitivity=~union)
        for name,mask in list(groups.items())[1:3]:
            groups[name+'Pass']=mask&ok
            groups[name+'Fail']=mask&~ok
        for k in keys:
            pred=peak(a[k],f)
            for n,v in pred.items():df[k+'_'+n]=v
            m=dict(lf_db=pred['lf']-pk['lf'],peak_db=pred['peak']-pk['peak'],fp_GHz=(pred['fp']-pk['fp'])/1e9,log10_ratio=np.log10(pred['fp']/pk['fp']))
            for n,v in m.items():df[k+'_err_'+n]=v
            for shape in ['all','interior','edge','flat']:
                mask=np.ones(len(df),bool) if shape=='all' else pk['shape']==shape
                for n,v in m.items():
                    z=v[mask]
                    peaks.append(dict(split=split,model=k,shape=shape,metric=n,n=len(z),bias=z.mean() if len(z) else None,mae=abs(z).mean() if len(z) else None,p95abs=np.quantile(abs(z),.95) if len(z) else None))
            for group,mask in groups.items():
                info=dict(split=split,model=k,group=group)
                for band,e in es[k].items():
                    rows.append(dict(**info,band=band,**stats(e[mask])))
                for t in read('protocol.json')['thresholds']:
                    u,v=es[k]['full']<=t,es[k]['core']<=t
                    item=dict(**info,threshold=t,N=mask.sum())
                    for name,b in dict(full=u,core=v,both=u&v).items():
                        item[name]=(b&mask).sum()
                        item[name+'_pct']=100*item[name]/item['N'] if item['N'] else None
                    rates.append(item)
        e=es[final]['full']
        cases={'median':abs(e-np.median(e)).argmin(),'p95':abs(e-np.quantile(e,.95)).argmin(),'worst':e.argmax()}
        for k in keys:
            delta=es[k]['full']-e
            if k!=final:
                cases[k+'_best']=delta.argmax()
                cases[k+'_least']=delta.argmin()
            for j,i in enumerate(es[k]['full'].argsort()[::-1][:3]):cases[k+'_top'+str(j+1)]=i
        for name,i in cases.items():
            r=df.iloc[i].to_dict()
            r.update(case=name,row=i)
            for k in keys:
                j=abs(a[k][i]-y[i]).argmax()
                r[k+'_max_abs_at_GHz']=f[j]/1e9
                r[k+'_signed_at_max']=a[k][i,j]-y[i,j]
            important.append(r)
        details.append(df)
    for file,items in [('metrics',rows),('rates',rates),('peaks',peaks),('outliers',outliers),('cases',important)]:
        pd.DataFrame(items).to_csv(file+'.csv',index=False)
    pd.concat(details).to_csv('per_uid.csv',index=False)
    print(pd.DataFrame(rows).query("group=='Full' and band in ['full','core']").round(6).to_string(index=False))

