from data import *
from forward import *
bands=dict(full=slice(None),core=slice(1000,1121),low=slice(601),high=slice(1121,None),p200=idx)
def errors(p,y):
    assert np.isfinite(p).all()
    return {n:np.mean((p[:,b]-y[:,b])**2,1)**.5 for n,b in bands.items()}
def stat(v):
    if len(v)==0:return dict(n=0,flag='empty')
    return dict(n=len(v),mean=v.mean(),median=np.median(v),p90=np.quantile(v,.9),p95=np.quantile(v,.95),p99=np.quantile(v,.99),maximum=v.max(),pooled=np.mean(v*v)**.5,flag='small' if len(v)<20 else 'ok')
def peaks(y,f):
    m=y.max(1)
    j=y.argmax(1)
    b=y>=m[:,None]-.05
    kind=np.where((j==0)|(j==1200),'edge',np.where(1200-b.argmax(1)-b[:,::-1].argmax(1)>=60,'flat','interior'))
    return dict(lf=y[:,0],peak=m,fp=f[j],boost=m-y[:,0],kind=kind)
def regions(df,x,cfg):
    R,rs,cs,I=x[:,ri:ri+4].T
    drop=R*(I+(x[:,10]/2 if top=='Path' else 0))
    df['drop_V']=drop
    q={'dropHigh':drop>.5,'dropOther':drop<=.5,'LF30':df.true_lf<-30,'LFnear0':abs(df.true_lf)<=1,'peak6':df.true_boost>=6}
    if top=='IND':
        df['fLC_GHz']=1e-9/(2*np.pi*np.sqrt(40e-15*x[:,6]))
        df['zeta']=R*np.sqrt(40e-15/x[:,6])/2
        q.update(under035=df.zeta<.35,over1=df.zeta>=1,LCcore=df.fLC_GHz.between(10,40))
    if top=='RC':
        r,c=x[:,6:].T
        df['fc_GHz']=1e-9/(2*np.pi*r*c)
        df['ratio']=c/cs
        u=1/rs
        gm=parts(T.tensor(x),T.tensor(cfg['theta'],dtype=T.float64),cfg['selected'])[0][0].numpy()
        def rates(G):
            a=cs*r*c
            b=cs+c+G*r*c
            d=np.sqrt(b*b-4*a*G)
            return np.stack([2*G/(b+d),(b+d)/(2*a)],1)
        Z=rates(u)
        P=np.column_stack((rates(u+gm/2),1/(40e-15*R)))
        df['gap_dec']=np.min(abs(np.log10(Z[:,:,None]/P[:,None,:])),axis=(1,2))
        q.update(close=df.gap_dec<.02,dominant=c>cs,Rlow=r<250,Chigh=c>80e-15,extraCore=df.fc_GHz.between(10,40))
    if top=='Path':
        m,a=parts(T.tensor(x),T.tensor(cfg['theta'],dtype=T.float64),cfg['selected'])
        u=2/rs
        g=m[0].numpy()*u/(u+m[0].numpy()+m[1].numpy())
        h=a[0].numpy()
        df['cancel_ratio']=abs(g-h)/(g+h)
        df['filter_MHz']=1e-6/(4*np.pi*x[:,8]*x[:,9])
        df['HFminusLF']=df.true_last-df.true_lf
        q.update(cancel=df.cancel_ratio<.1,uncancel=df.cancel_ratio>=.1,tailHigh=x[:,10]>=85e-6,auxLong=x[:,3]>=150e-9,auxWide=x[:,2]>=2e-6)
    return q
def process(arr,cfg):
    final='C'+str(cfg['selected'])
    keys=list(dict.fromkeys(['C0','C1',final]))
    mt,rt,pt,ot,ct,st,dt,reg=[],[],[],[],[],[],[],[]
    for split,a in arr.items():
        x,y,f=a['x'],a['y'],a['f']
        df=pd.DataFrame(x,columns=order)
        df['uid']=a['uid']
        df['split']=split
        df['passed']=ok=a['passed']
        df['group']=a['group']
        df['difficult']=dif=a['difficult']
        pk=peaks(y,f)
        for n,v in pk.items():df['true_'+n]=v
        df['true_last']=y[:,-1]
        regmask=regions(df,x,cfg)
        regmask.update({'sample_'+g:a['group']==g for g in np.unique(a['group'])})
        for j,n in enumerate(order):
            v=(x[:,j]-a['lo'][:,j])/(a['hi'][:,j]-a['lo'][:,j])
            regmask[n+'_edge']=(v<.05)|(v>.95)
        sets=dict(Full=np.ones(len(x),bool),Regular=~dif,Difficult=dif,Pass=ok,Fail=~ok,RegularPass=~dif&ok,RegularFail=~dif&~ok,DifficultPass=dif&ok,DifficultFail=dif&~ok)
        flags={'full':{},'core':{}}
        quant={'Hz':f}
        for key in keys:
            pred=a[key]
            r=pred-y
            e=errors(pred,y)
            pp=peaks(pred,f)
            for n,v in pp.items():df[key+'_'+n]=v
            for n,v in e.items():df[key+'_'+n]=v
            j=abs(r).argmax(1)
            df[key+'_max_hz']=f[j]
            df[key+'_signed_max']=r[np.arange(len(j)),j]
            for q,b in zip([5,25,50,75,95],np.percentile(r,[5,25,50,75,95],axis=0)):quant[key+'_'+str(q)]=b
            for n in ['lf','peak','fp','boost']:
                delta=pp[n]-pk[n]
                df[key+'_err_'+n]=delta
                for shape in ['all','edge','interior','flat']:
                    v=delta if shape=='all' else delta[pk['kind']==shape]
                    pt.append(dict(split=split,model=key,shape=shape,metric=n,n=len(v),bias=v.mean() if len(v) else None,mae=abs(v).mean() if len(v) else None,p95=np.quantile(abs(v),.95) if len(v) else None))
            for band in flags:
                v=e[band]
                q1,med,q3=np.quantile(v,[.25,.5,.75])
                mad=np.median(abs(v-med))
                iq=v>q3+1.5*(q3-q1)
                md=v>med+3.5*1.4826*mad
                share=v**2/(v@v)
                drop=(v-v.mean())/(len(v)-1)
                flags[band][key]=iq|md
                for n,u in dict(iqr=iq,mad=md,share=share,drop=drop).items():df[key+'_'+band+'_'+n]=u
                ot.append(dict(split=split,model=key,band=band,iqr=q3-q1,mad=mad,iqr_cut=q3+1.5*(q3-q1),mad_cut=med+3.5*1.4826*mad,n_iqr=iq.sum(),n_mad=md.sum(),max_share=share.max(),max_drop=drop.max()))
            for g,mask in sets.items():
                info=dict(split=split,model=key,group=g)
                for n,v in e.items():mt.append(dict(**info,band=n,**stat(v[mask])))
                for t in read(root/'protocol.json')['thresholds']:
                    u,v=e['full']<=t,e['core']<=t
                    item=dict(**info,threshold=t,N=mask.sum())
                    for n,b in dict(full=u,core=v,both=u&v).items():
                        item[n]=(mask&b).sum()
                        item[n+'_pct']=100*item[n]/item['N'] if item['N'] else None
                    rt.append(item)
            for group,m in regmask.items():
                reg.append(dict(split=split,model=key,region=group,n=m.sum(),**{n:v[m].mean() if m.sum() else None for n,v in e.items()},lf_mae=abs(r[m,0]).mean() if m.sum() else None))
        for band,fl in flags.items():
            union=np.any(list(fl.values()),0)
            df['union_'+band]=union
            for k in keys:
                v=df[k+'_'+band].values
                for g,m in dict(Full=sets['Full'],DropOne=np.arange(len(y))!=v.argmax(),DropFinal=~fl[final],DropUnion=~union).items():
                    for target in ['full','core']:
                        st.append(dict(split=split,model=k,mask_band=band,group=g,band=target,**stat(df[k+'_'+target].values[m])))
        e=df[final+'_full'].values
        cases=dict(median=abs(e-np.median(e)).argmin(),p95=abs(e-np.quantile(e,.95)).argmin(),lf_worst=abs(df[final+'_err_lf']).argmax(),lf_min=df.true_lf.argmin())
        for key in keys:
            for band in flags:
                v=df[key+'_'+band].values
                for j,i in enumerate(v.argsort()[::-1][:(3 if key==final else 1)]):cases[key+'_'+band+str(j+1)]=i
            if key!=final:
                delta=df[key+'_full'].values-e
                cases[key+'_improved']=delta.argmax()
                cases[key+'_regressed']=delta.argmin()
        for case,i in cases.items():ct.append(dict(case=case,row=i,**df.iloc[i].to_dict()))
        pd.DataFrame(quant).to_csv('residual_'+split+'.csv',index=False)
        dt.append(df)
    for file,items in [('metrics',mt),('rates',rt),('peaks',pt),('outliers',ot),('cases',ct),('sensitivity',st),('regions',reg)]:
        pd.DataFrame(items).to_csv(file+'.csv',index=False)
    pd.concat(dt).to_csv('per_uid.csv',index=False)
    print(pd.DataFrame(mt).query("group=='Full' and split=='test' and band in ['full','core']").round(6).to_string(index=False))

