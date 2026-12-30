"""Frozen post-training P2 and dynamic R2. Actual stored inputs, one reset per trial."""
from .common import *
from ..e1b06c01.feedback import track,synchronize,SYNC,score,W,add_stats,diagnose
from ..e1b06b.receiver import search as phase_search
from ..e1b06b.interpolation import sample as interpolate
from ..e1b04b.paths import spectrum_stats

MEAN='mse ber ser eh1 eh2 eh3 eye_height eye_width time_unwrapped jitter lock first_lock residual_ppm acq_mse full_mse acq_ber full_ber'.split()
TOTAL='bit_errors symbol_errors total_bits slip reloss capture_slip false_lock acq_bit_errors acq_total_bits full_bit_errors full_total_bits'.split()
def metrics(g):
    z={n:g[n].mean() for n in MEAN}
    z.update({n:int(g[n].sum()) for n in TOTAL})
    return dict(z,runs=len(g),success=int(g.lock.sum()),phase_mod=z['time_unwrapped']%1)

def calibrate(x):
    tf=a.pair(x)
    need(max(np.roots(tf[1]).real)<0,'unstable')
    h=a.ac(tf,FREQ)
    u=a.reference(FREQ,h,CAL);m=choose(u)
    ag=phase_search(u,a.target(CAL),m['time'],m['gain'])[0]['R1-G']
    return h,dict(gain=m['gain'],r0_d=m['d'],ag_delay=ag[1],ag_mse=ag[0],r0_gap=m['gap'],
        noise_gain=noise06.factor(noise06.transfer('P2',h),'P2'),**spectrum_stats(h))

def run_one(row,d,inputs):
    slot,it,route=row['slot'],row['iteration'],row['route']
    x=params(row)
    need(legal(x) and param_hash(x)==row['parameter_hash'],'checkpoint hash')
    key=f'{route}_{slot:03}_{it:02}'
    h,fit=calibrate(x)
    info=dict(slot=slot,iteration=it,route=route,parameter_hash=row['parameter_hash'],**fit)
    c,b,_=sig.spectra(N,(FREQ,h))
    out=[]
    for group in ['test','confirm']:
        for seed in P[group]:
            _,s,w=inputs[seed]
            y=sig.signal(s,c)
            for rep in range(8):
                z=fit['gain']*(y+sig.noise(w[rep],b)*sigmas('20'))
                for ph in conf['phases']:
                    trace=track(z,CAP+STEADY+48,ph,0,conf['kp'],conf['ki'])
                    u,delta,data=synchronize(trace,s,CAP,STEADY,1.,fit['ag_delay'])
                    met=score(z,s,delta,data,CAP,STEADY,W,True)
                    out.append(dict(cohort=group,seed=seed,rep=rep,initial=ph,**dict(zip(SYNC,u,strict=True)),
                                    **add_stats(met),failure=diagnose(u,CAP+STEADY)))
                    if slot in [4,6] and it in [0,50] and route=='C' and seed==P[group][0] and rep==0 and ph==0:
                        idx=CAP+np.arange(1024)
                        dt=np.arange(-32,33)/32
                        samples=interpolate(z,(80+idx[:,None]+delta[idx,None]+dt).ravel()).reshape(len(idx),-1)
                        np.testing.assert_allclose(samples[:,32],data[idx],rtol=0,atol=1e-7)
                        dump(d/'eyes',group+'_'+key,pd.DataFrame(dict(seed=seed,rep=rep,initial=ph,ui=idx,
                            symbol=s[80+idx],clock_ui=delta[idx],sample=data[idx],**{f'v{i}':samples[:,i] for i in range(65)})))
    raw=pd.DataFrame(out)
    need(len(raw)==384 and np.isfinite(raw.mse).all() and raw.total_bits.eq(32768).all() and raw.min_spacing.gt(0).all(),key)
    need(not raw.duplicated(['seed','rep','initial']).any(),'pairing')
    dump(d/'trials',key,raw)
    p=np.unwrap(np.angle(h))
    dump(d/'ac',key,pd.DataFrame(dict(frequency_hz=FREQ,re=h.real,im=h.imag,db=20*np.log10(abs(h)),
        phase_deg=np.degrees(p),gd_ps=-np.gradient(p,FREQ)/(2*np.pi)*1e12)))
    m=[];draw=[]
    for group,g in raw.groupby('cohort'):
        need(len(g)==192,group)
        m.append(dict(info,cohort=group,**metrics(g)))
        for rep,q in g.groupby('rep'):
            need(len(q)==24,rep)
            draw.append(dict(info,cohort=group,rep=rep,**metrics(q)))
    fail=raw[(raw.lock==0)|(raw.reloss!=0)|(raw.slip!=0)|(raw.false_lock!=0)|(raw.capture_slip!=0)]
    return m,draw,fail.assign(**info)

def batch(r,d,steps):
    for sub in ['trials','ac','eyes']:(d/sub).mkdir()
    inputs={i:shared().stream(i) for i in P['test']+P['confirm']}
    tasks=[]
    for file,route in [(r/'train/checkpoints.csv','C'),(r/'prepare/old006.csv','historical05')]:
        rows=df(file)
        tasks+=rows[rows.iteration.isin(steps)].assign(route=route).to_dict('records')
    m=[];draw=[];bad=[]
    with ThreadPoolExecutor(5) as pool:
        for q,a0,b0 in pool.map(lambda z:run_one(z,d,inputs),tasks):
            m.extend(q);draw.extend(a0);bad.append(b0)
            print(q[0]['route'],q[0]['slot'],q[0]['iteration'],' '.join(z['cohort']+'='+str(round(z['mse'],8)) for z in q),flush=True)
    dump(d,'receiver_metrics',m);dump(d,'paired_draws',draw);dump(d,'events',pd.concat(bad,ignore_index=True))
    need(len(m)==len(steps)*10,'evaluation count')
    return pd.DataFrame(m)

def ends(r,d):
    m=batch(r,d,[0,50])
    ix=m.set_index(['cohort','route','slot','iteration'])
    rows=[]
    for label in ['test','confirm']:
        for s in SLOTS:
            x,y=[ix.loc[(label,'C',s,i)] for i in (0,50)]
            rows.append(dict(slot=s,cohort=label,initial=x.mse,final=y.mse,drop_pct=100*(x.mse-y.mse)/x.mse,
                ber0=x.ber,ber50=y.ber,errors0=x.bit_errors,errors50=y.bit_errors,eye0=x.eye_height,eye50=y.eye_height,
                width0=x.eye_width,width50=y.eye_width,locks0=x.success,locks50=y.success))
    dump(d,'endpoint_summary',rows)
    print(pd.DataFrame(rows).to_string(index=False))
    for label in ['test','confirm']:
        old,new=[ix.loc[(label,z,6,0)] for z in ('historical05','C')]
        need(old.parameter_hash==new.parameter_hash and old.mse==new.mse,'same initial 006')
    pd.testing.assert_frame_equal(get(d/'trials','C_006_00'),get(d/'trials','historical05_006_00'))

def middle(r,d):
    m=pd.concat([get(r/'ends','receiver_metrics'),batch(r,d,[1,5,10,20])],ignore_index=True)
    old=get(CV,'one_step_receiver_metrics').query("path=='P2'").set_index(['cohort','candidate'])
    history=get(CV,'one_step_comparison').query("method=='C' and mode=='history' and iteration==0").set_index(['cohort','slot'])
    checks=[]
    for z in m.itertuples():
        if z.route=='C' and z.iteration>1:continue
        row=old.loc[(z.cohort,z.parameter_hash)]
        fields=list(set(row.index)&set(MEAN+TOTAL+['runs','success','gain','ag_delay']))
        for k in fields:
            need(abs(row[k]-getattr(z,k))<=(0 if k in TOTAL+['runs','success'] else P['metrics_atol']),[z.slot,z.iteration,k])
        if z.route=='C':
            ref=history.loc[(z.cohort,z.slot)]
            prefix='base_' if z.iteration==0 else ''
            need(z.parameter_hash==ref['parameter_hash' if not z.iteration else 'candidate'],'historical hash')
            for k in fields:
                if prefix+k in ref.index:need(abs(getattr(z,k)-ref[prefix+k])<=P['metrics_atol'],k)
            if z.cohort=='confirm':need(abs(z.mse-P['confirm_reference'][z.slot-3][z.iteration])<5.1e-9,'display reference')
        checks.append(dict(route=z.route,slot=z.slot,iteration=z.iteration,cohort=z.cohort,parameter_hash=z.parameter_hash,
           mse=z.mse,reference=row.mse,mse_abs_diff=abs(z.mse-row.mse),max_error=max(abs(row[k]-getattr(z,k)) for k in fields),
           fields=len(fields),passed=True))
    need(len(checks)==28,'regression size')
    dump(d,'receiver_regression',checks)

